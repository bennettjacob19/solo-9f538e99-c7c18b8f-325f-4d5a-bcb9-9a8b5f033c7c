"""试算：让排队单拿区所需的最少暂停单与继续顺序（只读、纯函数）。

业务问题
--------
一张线扫单 QUEUED 在排队时，值班员想知道：把当前哪些"已拿区暂停"
（READY）的单子依次继续推理（每张算完释放后再继续下一张），能让目标
排队单拿到工作区？要求暂停单数量最少，并给出继续顺序。

本模块不改工作区、不碰单据状态，只在内存副本上模拟：

* 分配规则与 ``WorkspaceManager._try_allocate_locked`` 逐条一致——
  first-fit，容得下额外一列就借宽按 ``W=n+1`` 独占（借宽也占字节），
  否则按精确 n 切；
* 释放规则与 ``_release_locked`` 一致——归还区段后按起点排序、合并
  相邻空闲段；
* 每次释放后按 ``_dispatch_locked`` 的原规则重新安置全部排队单：
  按提交顺序扫描，能放就放、不做队头阻塞，试算期间新拿到区的排队单
  同样独占，会影响目标单能否拿区；
* 正在推理（RUNNING）的单不参与试算，按查询时的占区固定保留；
* 试算只从**查询时**的暂停单里选，每张都假定算完（DONE 释放）再继续
  下一张。

搜索
----
最多 8 张暂停单时，用"按使用张数迭代加深 + 状态去重"的 DFS 枚举继续
顺序，第一张让目标拿区的路径即暂停单最少的顺序；找不到可行顺序时
返回原因。暂停单超过 8 张直接拒绝试算，避免阶乘级枚举拖慢接单/出分。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

# 试算允许枚举的暂停单上限（8! = 40320，已接近可接受的最坏情况）。
MAX_PAUSED_FOR_TRIAL = 8


class TrialStatus(str, Enum):
    FEASIBLE = "feasible"          # 找到继续顺序
    ALREADY_READY = "already_ready"  # 不用继续任何暂停单，目标已能拿区
    INFEASIBLE = "infeasible"      # 枚举完所有顺序仍拿不到区
    TOO_MANY_PAUSED = "too_many_paused"  # 暂停单超过 8 张，不试算
    TARGET_OVERSIZED = "target_oversized"  # 目标单单独也放不下


class SimState(str, Enum):
    QUEUED = "queued"
    HOLDING = "holding"  # 模拟中占着区（查询时 READY/RUNNING，或模拟安置的排队单）
    RELEASED = "released"  # 模拟中已继续并释放


@dataclass
class SimJob:
    """试算副本里的一张单（只保留分配所需信息）。"""

    id: str
    width: int
    state: SimState
    region: Optional[tuple[int, int]] = None  # 独占区段 [start, end)，元素下标
    compute_width: Optional[int] = None

    @property
    def need_elements(self) -> int:
        """实占需求（不含借宽）：输入/中间/输出三段等长。"""
        return 3 * self.width


@dataclass
class TrialStep:
    """一次"继续某暂停单"后的模拟结果。"""

    resumed_job_id: str
    released_region: list[int]            # 该单释放的区段 [start, end)
    free_regions: list[list[int]]         # 释放并合并后的空闲段
    # 本次释放后新拿到区的排队单（按提交顺序），含各自的区段与借宽
    allocated: list[dict] = field(default_factory=list)
    target_state: str = SimState.QUEUED.value
    target_region: Optional[list[int]] = None


@dataclass
class TrialPlan:
    status: str
    reason: Optional[str] = None
    target_job_id: Optional[str] = None
    paused_count: int = 0
    resume_order: list[str] = field(default_factory=list)
    steps: list[TrialStep] = field(default_factory=list)
    target_region: Optional[list[int]] = None
    target_compute_width: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "target_job_id": self.target_job_id,
            "paused_count": self.paused_count,
            "resume_order": self.resume_order,
            "steps": [
                {
                    "resumed_job_id": s.resumed_job_id,
                    "released_region": s.released_region,
                    "free_regions": s.free_regions,
                    "allocated": s.allocated,
                    "target_state": s.target_state,
                    "target_region": s.target_region,
                }
                for s in self.steps
            ],
            "target_region": self.target_region,
            "target_compute_width": self.target_compute_width,
        }


class _Simulation:
    """工作区分配的内存副本，规则与 WorkspaceManager 严格一致。"""

    def __init__(self, capacity_elements: int, jobs: list[SimJob],
                 free_regions: list[tuple[int, int]], queue_order: list[str]):
        self.capacity = capacity_elements
        self.jobs: dict[str, SimJob] = {j.id: j for j in jobs}
        self.free: list[tuple[int, int]] = list(free_regions)
        # 排队单的提交顺序（仅 QUEUED 状态的单，按 WorkspaceManager 字典顺序）
        self.queue_order: list[str] = list(queue_order)

    def clone(self) -> "_Simulation":
        jobs = [
            SimJob(j.id, j.width, j.state,
                   None if j.region is None else tuple(j.region),
                   j.compute_width)
            for j in self.jobs.values()
        ]
        return _Simulation(self.capacity, jobs, self.free, self.queue_order)

    def _try_allocate(self, job: SimJob) -> bool:
        """镜像 WorkspaceManager._try_allocate_locked。"""
        need = job.need_elements
        for idx, (start, end) in enumerate(self.free):
            region_len = end - start
            if region_len < need:
                continue
            # 借宽：容得下额外一列（三段共 +3 元素）就按 n+1 列独占
            compute_width = job.width + 1 if region_len >= need + 3 else job.width
            take = 3 * compute_width
            alloc_end = start + take
            if alloc_end < end:
                self.free[idx] = (alloc_end, end)
            else:
                self.free.pop(idx)
            job.region = (start, alloc_end)
            job.compute_width = compute_width
            job.state = SimState.HOLDING
            return True
        return False

    def _release(self, job: SimJob) -> tuple[int, int]:
        """镜像 WorkspaceManager._release_locked：归还并合并相邻空闲段。"""
        assert job.region is not None
        region = job.region
        self.free.append(region)
        self.free.sort()
        merged: list[tuple[int, int]] = []
        for start, end in self.free:
            if merged and merged[-1][1] == start:
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        self.free = merged
        job.region = None
        job.compute_width = None
        job.state = SimState.RELEASED
        return region

    def _dispatch(self, target_id: str) -> list[dict]:
        """镜像 _dispatch_locked：按提交顺序扫队列，能放就放。"""
        allocated: list[dict] = []
        still_queued: list[str] = []
        for jid in self.queue_order:
            job = self.jobs[jid]
            if job.state != SimState.QUEUED:
                continue
            if self._try_allocate(job):
                allocated.append({
                    "job_id": job.id,
                    "width": job.width,
                    "compute_width": job.compute_width,
                    "region": list(job.region),  # type: ignore[arg-type]
                })
            else:
                still_queued.append(jid)
        self.queue_order = still_queued
        return allocated

    def target_holding(self, target_id: str) -> bool:
        return self.jobs[target_id].state == SimState.HOLDING

    def fingerprint(self) -> tuple:
        """状态指纹：空闲段 + 各单（状态/区段），用于 DFS 去重。"""
        parts = [tuple(self.free), tuple(self.queue_order)]
        for jid, job in sorted(self.jobs.items()):
            parts.append((jid, job.state.value, job.region))
        return tuple(parts)


def build_simulation(snapshot: dict, target_job_id: str) -> _Simulation:
    """从 WorkspaceManager.trial_snapshot() 的只读快照构造试算副本。

    快照约定见 workspace.py：capacity_elements / free_regions_elements /
    jobs（id, width, state, region_start, region_end, compute_width）/
    queue_order（QUEUED 单的提交顺序）。
    """
    # 真实 JobState -> 试算 SimState：
    # QUEUED 排队；READY/RUNNING 占区（RUNNING 按查询时占区固定保留）；
    # DONE/REJECTED 不占区，试算里视为已释放，不会被选为暂停单。
    state_map = {
        "queued": SimState.QUEUED,
        "ready": SimState.HOLDING,
        "running": SimState.HOLDING,
        "done": SimState.RELEASED,
        "rejected": SimState.RELEASED,
    }
    jobs: list[SimJob] = []
    for item in snapshot["jobs"]:
        state = state_map[item["state"]]
        region = None
        if item["region_start"] is not None:
            region = (item["region_start"], item["region_end"])
        jobs.append(SimJob(
            id=item["id"],
            width=item["width"],
            state=state,
            region=region,
            compute_width=item["compute_width"],
        ))
    free = [tuple(r) for r in snapshot["free_regions_elements"]]
    sim = _Simulation(
        snapshot["capacity_elements"], jobs, free,
        list(snapshot["queue_order"]),
    )
    if target_job_id not in sim.jobs:
        raise KeyError(target_job_id)
    return sim


def plan_trial(snapshot: dict, target_job_id: str,
               max_paused: int = MAX_PAUSED_FOR_TRIAL) -> TrialPlan:
    """试算主入口：返回让 target 拿区的最少暂停单继续顺序。"""
    target = next((j for j in snapshot["jobs"] if j["id"] == target_job_id), None)
    if target is None:
        raise KeyError(target_job_id)

    # 试算只从查询时"已拿区暂停"（READY）的单里选；RUNNING 按查询时
    # 占区固定保留，不可被选来继续。
    paused = [j for j in snapshot["jobs"] if j["state"] == "ready"]
    paused_ids = [j["id"] for j in paused]

    plan = TrialPlan(status=TrialStatus.INFEASIBLE.value,
                     target_job_id=target_job_id,
                     paused_count=len(paused_ids))

    # 暂停单超过上限：不枚举，直接说明原因，保证试算不会拖慢接单/出分
    if len(paused_ids) > max_paused:
        plan.status = TrialStatus.TOO_MANY_PAUSED.value
        plan.reason = (
            f"查询时有 {len(paused_ids)} 张暂停单，超过试算上限 {max_paused} 张；"
            "继续顺序组合过多，已跳过试算，请先继续或清理部分暂停单后重查"
        )
        return plan

    # 目标单独也放不下（需求超过工作区总上限），任何顺序都无意义
    if 3 * target["width"] > snapshot["capacity_elements"]:
        plan.status = TrialStatus.TARGET_OVERSIZED.value
        plan.reason = (
            f"目标单原宽 {target['width']} 需 {3 * target['width']} 个元素，"
            f"超过工作区 {snapshot['capacity_elements']} 个元素的总上限，"
            "即使全部暂停单释放也拿不到区"
        )
        return plan

    sim0 = build_simulation(snapshot, target_job_id)

    # 不继续任何暂停单，先按原规则安置一次排队单（目标可能本来就能拿区）
    sim0._dispatch(target_job_id)
    if sim0.target_holding(target_job_id):
        tjob = sim0.jobs[target_job_id]
        plan.status = TrialStatus.ALREADY_READY.value
        plan.reason = "当前空闲区段已能容纳目标单，无需继续任何暂停单"
        plan.target_region = list(tjob.region)  # type: ignore[arg-type]
        plan.target_compute_width = tjob.compute_width
        return plan

    # 迭代加深 DFS：按"用掉的暂停单张数"从 1 到 N 枚举继续顺序，
    # 首次命中即最少张数方案。
    for depth_limit in range(1, len(paused_ids) + 1):
        seen: set[tuple] = set()
        found = _dfs(sim0, target_job_id, paused_ids, [], depth_limit, seen)
        if found is not None:
            order, steps = found
            final_sim = _replay(sim0, target_job_id, order)
            tjob = final_sim.jobs[target_job_id]
            plan.status = TrialStatus.FEASIBLE.value
            plan.resume_order = order
            plan.steps = steps
            plan.target_region = list(tjob.region)  # type: ignore[arg-type]
            plan.target_compute_width = tjob.compute_width
            return plan

    plan.status = TrialStatus.INFEASIBLE.value
    plan.reason = (
        "已枚举全部暂停单的所有继续顺序（含借宽与排队单重新分区），"
        "目标单仍拿不到区；可等待新单释放或调整排队单后重查"
    )
    return plan


def _dfs(sim: _Simulation, target_id: str, paused_ids: list[str],
         path: list[str], depth_limit: int, seen: set[tuple]
         ) -> Optional[tuple[list[str], list[TrialStep]]]:
    """返回第一条让目标拿区的继续顺序（当前深度 <= depth_limit）。"""
    if sim.target_holding(target_id):
        return list(path), []
    if len(path) >= depth_limit:
        return None
    fp = sim.fingerprint()
    if fp in seen:
        return None
    seen.add(fp)

    for jid in paused_ids:
        job = sim.jobs[jid]
        if job.state != SimState.HOLDING:
            continue  # 每张暂停单只继续一次
        child = sim.clone()
        released = child._release(child.jobs[jid])
        allocated = child._dispatch(target_id)
        tjob = child.jobs[target_id]
        step = TrialStep(
            resumed_job_id=jid,
            released_region=list(released),
            free_regions=[list(r) for r in child.free],
            allocated=allocated,
            target_state=tjob.state.value,
            target_region=None if tjob.region is None else list(tjob.region),
        )
        result = _dfs(child, target_id, paused_ids, path + [jid],
                      depth_limit, seen)
        if result is not None:
            order, rest_steps = result
            return order, [step] + rest_steps
    return None


def _replay(sim0: _Simulation, target_id: str,
            order: list[str]) -> _Simulation:
    """按给定顺序在新副本上重放，用于取目标单最终分区。"""
    sim = sim0.clone()
    for jid in order:
        sim._release(sim.jobs[jid])
        sim._dispatch(target_id)
    return sim

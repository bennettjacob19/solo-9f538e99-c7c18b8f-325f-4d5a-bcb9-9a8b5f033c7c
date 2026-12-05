"""试算模块：最少暂停单搜索、顺序敏感、上限/超限/无解、镜像一致性。

试算是纯函数模拟器，规则必须与 WorkspaceManager 的真实分配严格一致，
test_trial_mirror_matches_real_manager 在随机布局上逐动作对照两边的
空闲区段、排队结果与目标分区。
"""

import random

import numpy as np
import pytest

from app.trial import (
    MAX_PAUSED_FOR_TRIAL,
    TrialStatus,
    plan_trial,
)
from app.workspace import JobState, WorkspaceManager


# --------------------------------------------------------------------------- #
# 构造真实 WorkspaceManager 布局，再取试算快照
# --------------------------------------------------------------------------- #
def _snapshot(mgr: WorkspaceManager) -> dict:
    return mgr.trial_snapshot()


def _submit_many(mgr: WorkspaceManager, widths: list[int]) -> list:
    jobs = []
    for n in widths:
        jobs.append(mgr.submit(np.arange(n, dtype=np.float64) + 1))
    return jobs


# --------------------------------------------------------------------------- #
# 顺序敏感场景（容量 12 元素，工作区打满）：
#   暂停 A(宽2, 首段容得下额外列 → 借宽 W=3，区段[0,9))、
#        B(宽1, 剩余 3 元素容不下额外列 → 精确 W=1，区段[9,12))；
#   Q(宽1)、T(宽3) 均排队，Q 排在 T 前。
#   先 B 后 A：B 释放 [9,12)，Q first-fit 精确切走 [9,12)（W=1）；
#     A 再释放 [0,9)，T 正好拿整段 [0,9)（W=3）→ 目标拿区；
#   先 A 后 B：A 释放 [0,9)，Q first-fit 借宽切走 [0,6)（W=2），
#     留洞 [6,9)；B 再释放 [9,12)，与洞合成 [6,12) 仅 6 元素，
#     T 需 9 元素 → 拿不到区；
#   只继续任意一张都不够 → 最少需要 2 张，且有效顺序唯一（先 B 后 A）。
# --------------------------------------------------------------------------- #
@pytest.fixture()
def order_sensitive_mgr():
    mgr = WorkspaceManager(96)  # 12 个 float64
    a = mgr.submit(np.array([1.0, 2.0]))       # 宽 2 → 借宽 W=3，占 [0,9)
    b = mgr.submit(np.array([3.0]))            # 宽 1 → 精确 W=1，占 [9,12)
    q = mgr.submit(np.array([4.0]))            # 宽 1，排队
    t = mgr.submit(np.array([5.0, 6.0, 7.0]))  # 宽 3，排队（目标）
    assert a.state == b.state == JobState.READY
    assert (a.region_start, a.region_end) == (0, 9)
    assert (b.region_start, b.region_end) == (9, 12)
    assert q.state == t.state == JobState.QUEUED
    assert mgr.snapshot()["free_regions_elements"] == []
    return mgr, a, b, q, t


def test_trial_finds_minimum_order(order_sensitive_mgr):
    mgr, a, b, q, t = order_sensitive_mgr
    plan = plan_trial(_snapshot(mgr), t.id)
    assert plan.status == TrialStatus.FEASIBLE.value
    assert plan.resume_order == [b.id, a.id]  # 唯一有效顺序：先 B 后 A
    assert len(plan.resume_order) == 2         # 最少两张
    assert plan.target_region == [0, 9]        # Q 占 [9,12)，T 拿 [0,9)
    assert plan.target_compute_width == 3
    # 分步明细完整
    assert [s.resumed_job_id for s in plan.steps] == [b.id, a.id]
    first, second = plan.steps
    assert [item["job_id"] for item in first.allocated] == [q.id]
    assert first.target_state == "queued"
    assert [item["job_id"] for item in second.allocated] == [t.id]
    assert second.target_state == "holding"


def test_swap_order_changes_outcome(order_sensitive_mgr):
    """自测要求：交换两张暂停单的继续顺序会改变目标能否拿区。"""
    mgr, a, b, q, t = order_sensitive_mgr

    # 试算给出的顺序：先 B 后 A → 目标拿区
    mgr.resume(b.id)
    assert t.state == JobState.QUEUED          # 只放 B 还不够
    assert q.state == JobState.READY and (q.region_start, q.region_end) == (9, 12)
    mgr.resume(a.id)
    assert t.state == JobState.READY            # 再放 A，目标自动拿区
    assert (t.region_start, t.region_end) == (0, 9)
    mgr.resume(t.id)

    # 重造同一布局，交换成先 A 后 B → 目标拿不到区
    mgr2 = WorkspaceManager(96)
    a2 = mgr2.submit(np.array([1.0, 2.0]))
    b2 = mgr2.submit(np.array([3.0]))
    q2 = mgr2.submit(np.array([4.0]))
    t2 = mgr2.submit(np.array([5.0, 6.0, 7.0]))
    mgr2.resume(a2.id)                          # 先 A：Q 借宽吃掉 [0,6)
    assert q2.state == JobState.READY and q2.region_start == 0
    mgr2.resume(b2.id)                          # 再 B：只合成 6 元素洞
    assert t2.state == JobState.QUEUED          # 交换顺序后目标拿不到区
    assert mgr2.snapshot()["free_regions_elements"] == [[6, 12]]


def test_trial_is_readonly(order_sensitive_mgr):
    mgr, a, b, q, t = order_sensitive_mgr
    before = mgr.snapshot()
    plan = plan_trial(_snapshot(mgr), t.id)
    after = mgr.snapshot()
    assert plan.status == TrialStatus.FEASIBLE.value
    # 真实状态、占用、空闲区段、分配次数、版本号全部不变
    assert before == after
    assert a.state == b.state == JobState.READY
    assert q.state == t.state == JobState.QUEUED
    assert mgr.total_allocations == 2


def test_trial_already_ready_without_pausing_any_job():
    mgr = WorkspaceManager(120)  # 15 元素
    mgr.submit(np.arange(2, dtype=np.float64) + 1)  # 占 [0,9)
    target = mgr.submit(np.arange(1, dtype=np.float64) + 1)  # 剩余 [9,15) 放得下
    assert target.state == JobState.READY
    plan = plan_trial(_snapshot(mgr), target.id)
    assert plan.status == TrialStatus.ALREADY_READY.value
    assert plan.resume_order == []
    assert plan.target_region == [9, 15]


def test_trial_target_oversized():
    mgr = WorkspaceManager(96)  # 12 元素，最大宽 4
    mgr.submit(np.ones(2))
    # 宽 5 需 15 元素 > 12：提交即 REJECTED（submit 抛错但单据留档）
    with pytest.raises(Exception):
        mgr.submit(np.arange(5, dtype=np.float64) + 1)
    target = [j for j in mgr.snapshot()["jobs"] if j["state"] == "rejected"][0]
    plan = plan_trial(_snapshot(mgr), target["id"])
    assert plan.status == TrialStatus.TARGET_OVERSIZED.value
    assert "总上限" in plan.reason


def test_trial_too_many_paused():
    # 容量 90 元素：9 张宽 1 暂停单后，再排一张宽 25（需 75）的单
    mgr = WorkspaceManager(720)
    paused_jobs = _submit_many(mgr, [1] * (MAX_PAUSED_FOR_TRIAL + 1))
    target = mgr.submit(np.arange(25, dtype=np.float64) + 1)
    assert target.state == JobState.QUEUED
    plan = plan_trial(_snapshot(mgr), target.id)
    assert plan.status == TrialStatus.TOO_MANY_PAUSED.value
    assert "8 张" in plan.reason
    # 没做任何枚举，真实状态不变
    assert all(j.state == JobState.READY for j in paused_jobs)


def test_trial_infeasible_when_even_total_capacity_cannot_serve_queue():
    """排队单总需求超过工作区：释放全部暂停单也无法同时安置 → 无解。"""
    mgr = WorkspaceManager(96)  # 12 元素
    mgr.submit(np.ones(1))                # 占 [0,3)
    # 两张宽 4 的排队单各需 12 元素，目标即使独占整区也只能一张拿
    mgr.submit(np.arange(4, dtype=np.float64) + 1)
    q2 = mgr.submit(np.arange(4, dtype=np.float64) + 1)
    assert q2.state == JobState.QUEUED
    plan = plan_trial(_snapshot(mgr), q2.id)
    assert plan.status == TrialStatus.INFEASIBLE.value
    assert plan.resume_order == []
    assert "枚举" in plan.reason


def test_trial_running_job_region_is_fixed_and_not_selectable():
    mgr = WorkspaceManager(96)  # 12 元素
    runner = mgr.submit(np.ones(2))               # 占 [0,9)，置为推理中
    runner.state = JobState.RUNNING
    mgr.submit(np.ones(1))                        # 占 [9,12)，READY
    target = mgr.submit(np.arange(3, dtype=np.float64) + 1)  # 需 9，排队
    plan = plan_trial(_snapshot(mgr), target.id)
    # RUNNING 不可选，候选只有 paused 一张；放它只腾出 3 元素 → 无解
    assert plan.paused_count == 1
    assert plan.status == TrialStatus.INFEASIBLE.value


def test_trial_unknown_target_raises():
    mgr = WorkspaceManager(96)
    with pytest.raises(KeyError):
        plan_trial(_snapshot(mgr), "nope")


# --------------------------------------------------------------------------- #
# 随机对照：试算模拟器的分配/释放/分区结果必须与真实 WorkspaceManager 一致
# --------------------------------------------------------------------------- #
def test_trial_mirror_matches_real_manager():
    rng = random.Random(20261205)
    for round_no in range(40):
        cap = rng.choice([12, 15, 18, 21, 30, 45, 60])
        mgr = WorkspaceManager(cap * 8)
        # 随机提交若干单，宽度 1..cap//3
        jobs = _submit_many(
            mgr, [rng.randint(1, cap // 3) for _ in range(rng.randint(1, 8))]
        )
        queued = [j for j in jobs if j.state == JobState.QUEUED]
        if not queued:
            continue
        target = queued[-1]
        plan = plan_trial(_snapshot(mgr), target.id)
        if plan.status != TrialStatus.FEASIBLE.value:
            continue

        # 按试算顺序在真实管理器上逐步继续，每步对照空闲区段
        for step, jid in zip(plan.steps, plan.resume_order):
            mgr.resume(jid)
            real_free = sorted(
                tuple(r) for r in mgr.snapshot()["free_regions_elements"]
            )
            sim_free = sorted(tuple(r) for r in step.free_regions)
            assert real_free == sim_free, (
                f"第 {round_no} 轮、继续 {jid} 后空闲区段不一致："
                f"real={real_free} sim={sim_free}"
            )
        # 终态：目标单在真实系统里拿到的区段必须等于试算预测
        assert target.state == JobState.READY
        assert [target.region_start, target.region_end] == plan.target_region
        assert target.compute_width == plan.target_compute_width


def test_trial_minimality_across_random_layouts():
    """随机布局下：试算声称的最少张数，与穷举所有更短排列的结论一致。"""
    import itertools

    from app.trial import build_simulation

    rng = random.Random(77)
    checked = 0
    for _ in range(60):
        cap = rng.choice([12, 18, 24, 30])
        mgr = WorkspaceManager(cap * 8)
        jobs = _submit_many(
            mgr, [rng.randint(1, cap // 3) for _ in range(rng.randint(2, 6))]
        )
        queued = [j for j in jobs if j.state == JobState.QUEUED]
        paused = [j for j in jobs if j.state == JobState.READY]
        if not queued or len(paused) < 2:
            continue
        target = queued[-1]
        plan = plan_trial(_snapshot(mgr), target.id)
        if plan.status != TrialStatus.FEASIBLE.value:
            continue
        checked += 1
        k = len(plan.resume_order)
        # 任何少于 k 张的排列都不应成功
        for fewer in range(0, k):
            for perm in itertools.permutations([j.id for j in paused], fewer):
                sim = build_simulation(_snapshot(mgr), target.id)
                sim._dispatch(target.id)
                for jid in perm:
                    sim._release(sim.jobs[jid])
                    sim._dispatch(target.id)
                assert not sim.target_holding(target.id), (
                    f"试算给出 {k} 张，但排列 {perm}（{fewer} 张）已能拿区"
                )
    assert checked >= 5

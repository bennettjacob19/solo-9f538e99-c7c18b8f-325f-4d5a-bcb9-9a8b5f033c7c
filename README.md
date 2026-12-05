# 线扫灰度行缺陷推理服务

线扫产线换料后灰度行宽度可能变窄。本服务让值班员提交灰度行，由 NumPy
跑内置的两层一维卷积（核宽均为 3、左右系数非零、每层两侧补零保宽），
在固定字节上限的共享工作区上完成推理，并通过 Flask 页面展示各单状态、
实算宽度、工作区占用与分配次数。

## 关键语义

- **宽区复用与分数一致性**：短行被分到宽度 W ≥ n 的工作区段，按全宽 W
  计算；每层卷积前屏蔽该层缓冲的闲置区（清零），使原宽 n 列的计算邻域
  与"按原宽 n 单算"逐元素相同，返回的 n 列分数严格一致。
  屏蔽若缺失，第一层会在行尾带出非零中间值并污染第二层末列
  （`tests/test_model.py::test_without_idle_masking_result_diverges` 反证）。
- **字节记账**：底层只有一块 `WS_TOTAL_BYTES` 字节的 float64 缓冲，
  输入/中间/输出三段都从其中切。按需切分、first-fit；单子独占的字节
  （含闲置列）全额计入占用，释放后相邻区段合并。
- **暂停/继续**：提交只完成分配，单子停在 `READY`，即"拿到工作区后暂停"，
  期间持续独占该区；`POST /api/jobs/<id>/resume` 继续推理。
- **放不下的两种处理**：
  - 需求超过工作区总上限（单独也放不下）→ 立即 `REJECTED`（HTTP 422）；
  - 总量够但当前被占满（暂时放不下）→ `QUEUED` 排队，其他单释放后自动安置，
    暂停期间放得下的其他单照常并行分配。
- **拿区试算（只读）**：值班员在推理页选中一张排队单，可试算出让它拿区
  所需的**最少暂停单数量与继续顺序**。规则与约束：
  - 只从**查询时**的暂停单（READY）里选，假定每张都算完释放后再继续下一张；
  - 每次释放后按原规则（first-fit、借宽 `W=n+1`、相邻区段合并、按提交顺序
    安置排队单）重新分区，排队单新拿到的区也计入占用；正在推理（RUNNING）
    的单按查询时占区固定保留，不参与试算；
  - 暂停单超过 8 张时不枚举（避免阶乘组合拖慢接单/出分），直接返回原因；
    找不到任何可行顺序、或目标单本身超限时同样返回明确原因；
  - 试算全程在内存副本上模拟，不推理、不改工作区与单据状态；响应带
    `state_version`，任何接单/分区/继续/清理都会推高版本号，页面 2 秒
    轮询发现版本变化即提示"试算后有变动，请重查"。

## 启动（Docker Compose）

```bash
docker compose up --build
# 浏览器打开 http://localhost:5000
```

工作区上限通过环境变量 `WS_TOTAL_BYTES` 调整（默认 1200 字节）。

## 本地开发 / 自测

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest
```

## HTTP API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 值班页面（各单状态、原宽/实算宽、占用、分配次数） |
| POST | `/api/jobs` | 提交灰度行，body：`{"row": [..]}` 或 `{"row": "1, 2 3"}`；返回 201 且单子停在 READY/QUEUED，超限 422 |
| POST | `/api/jobs/<id>/resume` | 继续单子，跑完返回 n 列分数并释放区段 |
| POST | `/api/jobs/<id>/trial` | 只读试算：让该单拿区的最少暂停单与继续顺序，返回分步明细、目标区段与 `state_version`；单号不存在 404 |
| GET | `/api/status` | 工作区与全部单据快照（含 `state_version`） |
| POST | `/api/clear` | 清理已结束（DONE/REJECTED）记录 |

## 目录

```
app/model.py       两层卷积与宽区屏蔽
app/workspace.py   字节工作区、first-fit 分配、状态机、状态版本号
app/trial.py       拿区试算：分配器内存副本 + 迭代加深 DFS 最少顺序搜索
app/server.py      Flask API
app/templates/     值班页面（含试算卡片与过期重查提示）
tests/             模型、分配器、试算、API 与端到端场景自测
```

## 试算实现要点

- `app/trial.py` 是不依赖 NumPy/Flask 的纯 Python 模拟器，分配（first-fit +
  借宽）、释放（相邻合并）、重新分区（按提交顺序、不做队头阻塞）逐条镜像
  `WorkspaceManager`；`tests/test_trial.py::test_trial_mirror_matches_real_manager`
  在 40 组随机布局上逐步对照两边的空闲区段与目标分区。
- 搜索采用"按使用暂停单张数迭代加深 + 状态指纹去重"的 DFS，第一张让目标
  拿区的路径即最少张数方案；`test_trial_minimality_across_random_layouts`
  穷举所有更短排列反证最少性。
- `WorkspaceManager.state_version` 在接单（含退回）、开始推理、出分释放、
  清理记录等所有写动作上自增，试算只读、不自增；页面保存试算响应里的
  版本号，轮询 `/api/status` 发现不一致就显示重查提示。

## 已知待补项

- 本环境无 Docker 守护进程，`docker compose up --build` 未实机验证；
  compose/Dockerfile 无需改动（试算代码在已 COPY 的 `app/` 内，无新依赖），
  已用 `flask run` 起真实 HTTP 服务完成等价验证。
- 试算枚举上限固定为 8 张暂停单（`app/trial.py::MAX_PAUSED_FOR_TRIAL`）；
  超过即返回原因而非降阶近似，后续可按值班节奏评估是否换成束搜索。
- 过期提示基于 2 秒轮询的版本号比对，非服务端推送；若后续接入 WebSocket
  可把重查提示改成实时推送。
- 试算只考虑"继续并算完"的暂停单，不模拟撤销提交、手动释放等当前系统
  尚不存在的动作。

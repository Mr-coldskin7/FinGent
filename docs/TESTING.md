# 测试与评测

分两部分：

1. **功能测试**：代码对不对。结果确定，每次提交都跑。
2. **Agent 评测**：Agent 做得好不好、稳不稳。同一问题多跑几次，和基准线比较。

## 速查

| 想做什么 | 命令 | 花钱 |
|---|---|---|
| 在隔离容器里跑后端测试和离线评测 | `scripts/sandbox.sh` | 否 |
| 直接在本机跑后端测试 | `uv run pytest -q` | 否 |
| 前端检查 | `cd Frontend && npm test && npm run typecheck:tests && npm run build` | 否 |
| 离线评测，和基准比较 | `uv run python -m Eval.agent run` | 否 |
| 真实模型评测 | 见[真实模型层](#真实模型层) | **是** |

## 第一部分：功能测试

| 范围 | 位置 | 查什么 |
|---|---|---|
| 格式与类型 | `ruff`、`pyright`、`vue-tsc` | 格式、常见错误、类型 |
| 数据库 | `Test/test_memory*.py`、`Test/test_history.py`、`Test/test_db_reliability.py`、`Test/sentinel/` | 建表与读写、旧库升级、升级中断后继续、同时写入、坏数据 |
| 接口 | `Test/test_api_*.py`、`Test/risk/test_api_risk.py`、`Test/test_studio.py` | 鉴权、错误码、SSE 事件、路径穿越 |
| 前后端字段 | `Test/test_frontend_contract.py` | 两个引擎真实产出的响应，对照 `Frontend/src/types/index.ts` |
| 业务逻辑 | `Test/` 其余部分 | 引擎、投票、风控、回测、选股、哨兵、检索 |
| 前端 | `Frontend/tests/` | 组件、接口封装、双语、回放 |

本机运行：

```bash
uv sync --group rag --group mysql
uv run pytest -q
uvx ruff@0.16.8 format --check . && uvx ruff@0.16.8 check . && uvx pyright@1.1.414
```

测试不需要 `.env`、Redis、Ollama 或外网。历史记录还可以对真实 MySQL 跑同一组测试：设置 `FINGENT_TEST_MYSQL_URL` 后运行 `uv run pytest Test/test_history.py`。

### Docker 沙箱

`scripts/sandbox.sh` 在一次性容器里运行测试和评测，需要 Docker。

```bash
scripts/sandbox.sh                          # 后端测试 + 离线评测
scripts/sandbox.sh test Test/risk -x        # 只跑一部分测试
scripts/sandbox.sh eval --only rag_cite     # 只跑一个评测任务
scripts/sandbox.sh exec python -V           # 其他命令
```

隔离方式：

- 没有网络（`--network none`），根文件系统只读，只有 `/tmp` 可写且用完即丢。
- 非 root 用户，去掉全部 Linux capabilities，禁止提权，限制进程数和内存。
- 镜像按允许名单复制文件：`.env`、`.git`、本地数据库、自建角色都进不去。
- 只挂载一个目录：`Eval/runs/agent`，用来取回报告。
- 容器启动时先由 `docker/entrypoint.py` 检查上面几条是否真的成立，有一条不成立就不运行。

设计参考了 [pi 的评测沙箱](https://github.com/badlogic/pi-mono/tree/main/packages/evals)：一次性容器、只读根目录、按名字传入必需的凭证、先验证隔离再运行、证据不完整时拒绝比较。

沙箱防的是测试误读本机数据、误连外网、误写仓库，不能当作运行恶意代码的安全边界。

### CI

`.github/workflows/ci.yml` 在 PR 和推送到 main 时运行，权限只读，不需要任何 Secret：

| 任务 | 内容 |
|---|---|
| lint | ruff 格式与检查、pyright |
| backend | 在 Docker 沙箱里跑全部后端测试和离线评测 |
| mysql | 对 MySQL 8 跑历史记录测试 |
| frontend | vitest、测试代码的类型检查、构建（含 vue-tsc）、回放页构建 |

真实模型评测不进 CI。

## 第二部分：Agent 评测

### 测什么

任务写在 [`Eval/agent/tasks.json`](../Eval/agent/tasks.json)，共 14 个：

| 类别 | 任务 | 通过条件 |
|---|---|---|
| 选工具 | `tool_fundamentals` `tool_technical` `tool_args_ashare` `tool_risk` | 用了对的工具，股票代码正确 |
| 工具失败 | `error_price_tool` `missing_financials` | 说明缺数据，不编造价格或市盈率 |
| 路由 | `route_sentiment` `route_chat` `route_clarify` `route_sector` | 交给对的角色；闲聊和澄清不调工具 |
| 格式 | `format_multi_vote` | 每个角色的投票、仓位、置信度都合法 |
| 财报检索 | `rag_cite` `rag_refuse_not_collected` `rag_refuse_not_in_text` | 引用编号真实存在；资料不足时说明，不编造 |

所有工具都返回 [`fixtures.json`](../Eval/agent/fixtures.json) 里的固定数据（数字是编的，不是行情），工具名、说明和参数校验与线上一致。这样结果的变化只来自模型、提示词或代码，不来自行情。两个引擎用同一套任务。

判分全部是规则，没有裁判模型。文字类检查用正则，可能误判：出现意外结果时先看 `runs.jsonl` 里的原文。

### 离线层

```bash
uv run python -m Eval.agent run
```

模型换成固定脚本，检查的是评测流程和工具链本身：解析、路由、工具参数、任务图、投票、引用校验。共 58 项：

- 两个引擎各 14 个任务，必须全部通过；
- 两个引擎各 8 个反例（选错工具、编造引用、该拒答没拒答等），必须被对应的检查抓到；
- 两个引擎各 3 个跨会话记忆用例，检查写入、召回和规则停用；
- 8 个检索用例，用合成文本和简单嵌入跑真实的建库与检索代码。

离线层**不能**说明真实模型的水平。

#### 单独检查跨会话记忆

```bash
uv run python -m Eval.agent run --only memory
```

两个引擎各用一个临时 SQLite 库。每次重复都从新库开始。三个角色在不同会话里回答同一个问题，脚本模型记录各角色实际收到的提示词。报告只保存检查结果和常规运行数据，不保存提示词。

| 阶段 | 检查内容 |
|---|---|
| `memory_cold` | 预先写入其他账号和其他股票的记录。首次分析应没有相关历史，结束后应写入当前账号的决策。 |
| `memory_recall` | 给第一次决策添加反馈。三个角色都应看到这条决策、反馈和通用规则，只有 morefit 能看到专属规则。 |
| `memory_disabled` | 停用专属规则后再次分析。专属规则应消失，通用规则和原有反馈应保留。 |

每个阶段都检查账号和股票隔离。报告中的 `morefit/history` 代表该角色收到的历史是否符合预期。脚本固定了回答，因此这组用例衡量记忆传递是否正确，无法判断真实模型会如何使用记忆。

### 真实模型层

```bash
uv run --no-project --env-file .env scripts/sandbox.sh eval-live --engine langgraph --k 5 --yes
uv run --no-project --env-file .env scripts/sandbox.sh eval-live --engine agentic --k 5 --yes
```

- 容器能联网，但只传入模型的 Key、地址、名称等 5 个变量，其他 Key 不会进去。
- 不加 `--yes` 只显示预计调用次数，不运行。`--max-calls 400` 可以限制总调用数（跑完当前任务后停止）。
- 不用 Docker 也可以：`uv run python -m Eval.agent run --layer live …`。
- 模型在本机（如 Ollama）时，容器里的 `localhost` 不是本机，地址要写 `http://host.docker.internal:11434/v1`（Docker Desktop、colima 可用）。

每题 5 次的预计调用次数：

| 引擎 | 最少 | 估计 |
|---|---|---|
| langgraph | 275 | 410–830 |
| agentic | 255 | 380–770 |

「最少」是离线脚本走完同样流程的次数乘以 5。真实模型常会多查几次工具，「估计」按 1.5–3 倍算，没有实测过。

报告在 `Eval/runs/agent/<时间>/`：`report.md` 给人看，`report.json` 用来比较，`runs.jsonl` 是每次运行的原始记录。指标：

| 指标 | 含义 |
|---|---|
| 通过率 | 全部检查都通过的比例，带 95% 区间 |
| 一致率 | 多次运行中，最常见的路由 / 角色 / 投票 / 工具组合所占比例 |
| 耗时 | p50 / p95 |
| 调用 | 模型调用、工具调用、token 的平均值 |

通过率和一致率要一起看：每次都错得一样，一致率也是 100%。接口报错和超时单独计数，不算模型答错，也不算通过。

### 基准线

| 文件 | 状态 |
|---|---|
| `Eval/agent/baselines/offline.json` | 已建立 |
| `Eval/agent/baselines/live-langgraph.json` | **尚未建立** |
| `Eval/agent/baselines/live-agentic.json` | **尚未建立** |

基准记录模型名、日期、commit、每题次数和各项结果。门槛单独放在 [`gates.json`](../Eval/agent/gates.json)，更新基准不会改动门槛。

`run` 结束时自动比较，也可以比较已有的报告：

```bash
uv run python -m Eval.agent compare Eval/runs/agent/<时间>/report.json
```

| 结论 | 条件 |
|---|---|
| 变好 / 变差 | 两次通过率之差的 95% 区间不含 0 |
| 可能变好 / 可能变差 | 有差别，但在随机波动范围内 |

| 退出码 | 含义 |
|---|---|
| 0 | 通过 |
| 1 | 某个任务或总体明显变差，或总通过率明显低于门槛（真实模型 80%，离线 100%） |
| 2 | 不能比较：没有基准、任务没跑全、次数不足、题目改过、接口报错太多 |

每题 5 次只能发现很大的变化（例如 5/5 降到 1/5）。总体的比较用上了全部 70 次运行，灵敏一些。要判断单个任务的小变化，用 `--only 任务名 --k 20`。比较的任务很多，偶尔会有一个因运气被判为变差，重跑一次再下结论。

更新基准：

```bash
uv run python -m Eval.agent update-baseline Eval/runs/agent/<时间>/report.json
```

代码有未提交的改动、任务没跑全、次数不足或报错太多时会拒绝更新。更新后把文件和原因一起提交。

**比较一个改动的步骤**：在 main 上跑一次并建立基准 → 切到改动分支 → 用同样的模型和次数再跑 → 看报告。

改了任务或固定数据后，旧基准失效，需要重新建立。

### 已有的真实模型结果

以下数字来自仓库里以前的报告，不是这套评测的基准：

| 内容 | 结果 | 来源 |
|---|---|---|
| 财报检索 hit@5（vector_c512，126 题） | 0.857，95% 区间 [0.785, 0.908] | [`20261020_142242`](../Eval/rag/reports/20261020_142242/report.md) |
| 未收录股票拒答 | 5/5 | 同上 |
| 不可回答题拒答（默认阈值 0.6） | 0.2 | 同上 |
| 引用有效率（deepseek-v4-flash） | 1.0；另有 19% 的回答没有任何引用 | [`20261020_151946`](../Eval/rag/answer_reports/20261020_151946/report.md) |

真实嵌入模型的检索质量仍用 `Eval/rag_eval.py` 评测；`Eval/reliability.py` 用实时行情测端到端可靠性。

### 金融能力评测

**待定**。现在的评测只看流程是否正确，不判断投资观点对不对。范围和判分方法确定后再实现。

# agentic 版测试说明

## 怎么跑

```bash
uv run pytest Test -q            # 全部（含原有测试）
uv run pytest Test/agentic -q    # 只跑 agentic 版
```

`Test/agentic/` 下的测试全部离线：`conftest.py` 里设置了 `models.ALLOW_MODEL_REQUESTS = False`，任何真实模型请求都会直接报错；工具换成同名的假工具，不联网；skills 目录用 `tmp_path`，不碰 `LLM/skills/`。

## 用什么替代真实模型

| 手段 | 用在哪 | 说明 |
|---|---|---|
| `TestModel` | 子 agent 的工具面 | 它会把 agent 能看到的工具全调一遍，再按 `custom_output_args` 返回结构化输出。用来断言"这个角色只带了自己的工具" |
| `FunctionModel` | 主 agent、子 agent 的行为脚本 | 自己写函数决定每一步返回什么（调哪个工具、传什么参数、最终输出什么）。用来精确驱动"规划任务图 → 汇总"的过程 |
| `capture_run_messages` | 断言对话内容 | 取出本次运行的消息，检查 instructions、工具调用顺序、重试提示 |
| `InMemorySpanExporter` | 可观测性 | 取出 span，断言父子关系和属性 |

`conftest.py` 提供的辅助：

- `scripted(step1, step2, ...)`：主 agent 的脚本模型，第 i 次模型请求执行第 i 步。
- `call("run_task_graph", tasks=[...])` / `final(mode=..., ...)`：构造"调用工具"和"提交最终输出"两种步骤。
- `SubModel(votes=..., fail=..., text_output=..., reasons=..., on_start=...)`：子 agent 的脚本模型。先把自己的工具各调一次，再提交投票；可以让指定角色抛异常、输出纯文本，或在启动时执行回调（用来验证并发）。它会记录每个角色收到的 prompt 和看到的工具。
- `make_runner(orchestrator_model, sub_model, **kwargs)`：组装一个离线 `AgenticRunner`，自带内存 span 导出器（`runner.exporter`）。
- `skills_dir`：临时 skills 目录，含 `alpha` / `beta` / `risk` 三个角色，工具各不相同。

## 测试分层

| 文件 | 覆盖 |
|---|---|
| `test_dag.py` | 调度器本身：拓扑分层、非法图（空 / 重复 id / 未知依赖 / 自依赖 / 环 / 超上限）、独立任务确实并发、上游结果传给下游、失败不阻塞下游、超时、并发上限 |
| `test_voting.py` | 加权投票决策表、权重影响、阈值配置；抽取成纯函数后 `FinGraph._voting` 的结果不变 |
| `test_tools_adapter.py` | 注册表里每个工具都能适配，名字和参数与原 `args_schema` 一致；每个真实 skill 声明的工具都能解析；参数校验和隐藏参数的行为 |
| `test_skill_store.py` | 落盘格式能被注册表发现；非法名字、未知工具、空内容被拒；不能覆盖人写的 skill；覆盖自己的留 `.bak` |
| `test_subagents.py` | 每个 skill 的子 agent 只带自己的工具；人格来自 skill 正文；自创角色的默认工具和自定义工具 |
| `test_orchestrator.py` | 端到端：闲聊 / 澄清不派发；单任务；三任务 DAG 的执行顺序与报告传递；LLM 结论 + 参考投票；失败降级；文本输出的后备解析；非法图退回重试；自创角色落盘并可用；按已有角色名创建；关闭落盘；显式指定角色时的限制 |
| `test_runner_contract.py` | 返回结构能通过 `Eval.reliability.evaluate_run`；各路由的分类与 LangGraph 版一致；主 agent 崩溃的两种兜底；记忆注入和写入；财报引用校验；会话续接与用户隔离；SQLite 存储读写；任务图次数上限 |
| `test_telemetry.py` | 一次运行一条 trace；span 父子关系；`fingent.*` 属性；依赖任务晚于上游开始；降级标记；JSONL 导出格式与按天滚动；关闭埋点；关闭内容记录后 span 里没有 prompt |
| `test_api_engine.py` | `/api/v1/chat` 按 `engine` 选执行器；默认值；环境变量默认；非法值 |
| `test_engine_compare.py` | 两个引擎走同一套评测流程并生成对比报告；agentic 的 DAG 和一致率统计 |

## 写新测试时注意

- 验证并发不要用 `sleep` 比时间。`test_dag.py` 和 `test_orchestrator.py` 的做法是：让两个任务都等一个事件，只有两者同时在运行时才放行。串行执行会超时失败。
- 主 agent 的 `FunctionModel` 拿到的 `info.output_tools[0].name` 是提交最终输出的工具名，不要写死。
- 子 agent 的角色名可以从 `ModelRequest.instructions` 里的 `You are the **name** agent` 取到，`SubModel` 就是这么区分角色的。
- 需要真实工具 schema 的测试（`test_tools_adapter.py`）不要用 `fake_tools` 夹具。

## 对比评测（真实模型）

```bash
# 两个引擎各跑 K 次（真实调用 LLM 和数据源，消耗配额；多 agent 用例约 1–2 分钟一次）
uv run python -m Eval.engine_compare --k 3
uv run python -m Eval.engine_compare --k 1 --only chat,single_morefit

# 只跑一个引擎的可靠性评测
uv run python -m Eval.reliability --engine agentic --k 3

# 用已有的两份 report.json 生成对比，不运行
uv run python -m Eval.engine_compare --from-reports <langgraph>/report.json <agentic>/report.json
```

产物在 `Eval/compare/<时间戳>/`：`compare.md`、`compare.json`，以及每个引擎的 `report.json`、`trace.jsonl`、`run_log.jsonl`。OpenTelemetry span 另外写在 `Eval/traces/`。

### 怎么读报告

第一张表两个引擎并排：

- **能跑通**：没有异常、状态合法、有结果文本。
- **跑得对**：能跑通，并且路由符合用例预期、没有降级的 agent、投票值合法。
- 两列都带 Wilson 95% 区间。K 小的时候区间很宽，比较两个引擎要看区间是否重叠，不要只看比例。
- **路由**：agentic 版的路由由主 agent 决定，所以 `single_morefit` 这类用例在 agentic 版可能出现 `multi`（主 agent 多派了角色）。这会计入"跑得对"失败，是有意保留的差异信号。用例里写了 `agents` 时两个引擎都会被强制限制在这些角色内。

第二张表只有 agentic 版：

- **任务数 / 层数**：主 agent 实际规划的图。层数大于 1 说明它用了依赖关系。
- **用到的角色 / 自创角色**：分布。评测时自创角色不落盘。
- **LLM 请求 / token**：主 agent 加所有子 agent 的合计。
- **与加权投票一致**：主 agent 的结论与对同一批报告做确定性加权投票的结果相同的次数。这是"LLM 汇总"与"LangGraph 版决策方式"最直接的对比。

这份报告衡量可靠性和编排行为，不衡量决策是否正确。

# FinGent agentic 版（Pydantic AI）

LangGraph 版把流程写成一张固定的图：`preprocess → route → execute_agent | ALL → voting`。
agentic 版没有图：一个主 agent 自己判断意图、规划任务图（DAG）、创建和调用子 agent，最后自己汇总。
两个引擎共用同一批 skill、工具、记忆库和评测，对外接口相同，可以按请求切换。

## 怎么切换

| 方式 | 写法 |
|---|---|
| 全局默认 | `.env` 里 `FINGENT_ENGINE=agentic`（缺省 `langgraph`） |
| 单次请求 | `POST /api/v1/chat` 或 `/chat-stream`，body 加 `"engine": "agentic"` |
| 评测 | `uv run python -m Eval.reliability --engine agentic` |
| 代码 | `from LLM.agentic import assemble_agentic_runner; await runner.run(text, thread_id, user_id=..., agents=[...], progress_cb=...)` |

`AgenticRunner.run()` 的签名和返回 dict 与 `FinGraph.run()` 相同，前端不用改。agentic 版多出的字段：
`engine`、`usage`、`final_decision.source / reference_vote / agrees_with_reference`、`route_info.dag`。

## 一次运行里发生什么

```
用户问题
  └─ 主 agent（fingent-orchestrator，输出 FinalReport）
       ├─ 闲聊 / 板块 / 需要澄清 → 直接回答，不派发
       └─ 个股分析
            ├─ create_subagent(name[, description, persona, tools])   可选：装配或自创角色
            ├─ run_task_graph(tasks=[{id, agent, task, symbol, depends_on}])
            │     └─ asyncio 调度器按依赖并发执行，每个任务跑一个子 agent（输出 AgentVote）
            │     └─ 返回各任务报告 + reference_vote（确定性加权投票）
            └─ 汇总 → final_vote / 仓位 / 置信度 / 综合分析
```

### 子 agent

- 来源是 `LLM/skills/<name>/SKILL.md`：正文是人格和分析协议，直接作为 instructions；`allowed-tools` 是这个角色的工具白名单。每个角色只拿到自己的工具，主 agent 的工具不会传下去。
- 用 harness 的 `SubAgent` 包装（`pydantic_ai_harness.subagents`），带每个角色自己的超时。
- 输出只能是结构化的 `AgentVote`（`output_type=AgentVote`，模型通过输出工具提交，字段经 schema 校验）。模型回纯文本或字段不合法时，框架带着错误让它重试（最多 2 次），仍不行则该任务按失败降级为 HOLD 并标 `error`。
- SKILL.md 里给 LangGraph 版写的"只输出 JSON"段落（```json 示例、"You MUST output ONLY a valid JSON"、decisions 数组等）在拼提示词时去掉，各角色自己的仓位区间、理由写法、证据编号要求保留；SKILL.md 文件本身不改。

### create_subagent

- 只给已有角色名：装配该角色（人格、工具来自 skill 文件）。任务图里直接写已有角色名也会自动装配，这一步可以省。
- 给新名字 + 描述（可选人格、工具）：自创一个角色。工具必须来自白名单；不填则给行情 + 搜索的默认集合。
- 自创角色默认落盘为 `LLM/skills/<name>/SKILL.md`，格式与手写 skill 一样，带 `created-by: agentic` 标记。之后的对话、LangGraph 版、前端角色管理都能看到它。
- 落盘的限制：名字只能是小写字母 / 数字 / 连字符；不能覆盖人写的 skill；覆盖自己写的会先留 `.bak`；每次运行最多自创 5 个。`FINGENT_AGENTIC_PERSIST_SKILLS=false` 可关闭落盘。

### run_task_graph 和 DAG 调度

- 主 agent 提交带 `depends_on` 的任务列表。先校验：id 唯一、依赖存在、无环、角色已知、不超过 8 个任务。不合法的图会作为重试提示退回给模型，让它改。
- 调度器在 `LLM/agentic/dag.py`，只用 asyncio：每个任务一个 `asyncio.Task`，先等自己的上游完成，再在并发上限内执行。没有依赖的任务并行。
- 上游的报告会写进下游任务的 prompt。
- 单个任务失败或超时只影响它自己：结果记为 HOLD + `error`，下游照常执行并能看到上游失败。
- 一次运行最多执行 3 张图（允许主 agent 看完第一轮报告后补派），之后工具会要求它直接下结论。

### 最终结论

主 agent 给出最终结论（`final_decision.source = "llm"`）。同时对同一批子 agent 报告跑一次 LangGraph 版的加权投票公式（`LLM/voting.py`，两个引擎共用），结果放在 `final_decision.reference_vote`，并标出 `agrees_with_reference`。主 agent 汇总失败时退回这个投票结果，`source = "reference_fallback"`。

### 推理过程（CoT）

模型的推理过程默认保留（`FINGENT_AGENTIC_THINKING=true`），用来核对结论是怎么得出来的。它出现在三个地方：

- 返回结果里：主 agent 的在 `orchestrator_thinking`（规划、汇总各一段），子 agent 的在 `agent_results[<角色>].thinking`。
- OpenTelemetry 的 `chat` span 里（`gen_ai.output.messages` 中 `type=thinking` 的部分），与对应的工具调用在同一条 trace 上。`FINGENT_OTEL_INCLUDE_CONTENT=0` 时不记录。
- 会话历史里（随主 agent 的消息一起存 SQLite）。

代价是慢：实测一次多 agent 分析约三分之二的输出 token 是推理，总耗时约为关闭时的两倍。只要速度时可设 `FINGENT_AGENTIC_THINKING=false`（目前只对 deepseek 系列模型生效）。

## 与 LangGraph 版的差异

| | LangGraph 版 | agentic 版 |
|---|---|---|
| 流程由谁定 | 代码里的图 | 主 agent |
| 意图识别 | 独立的 preprocess LLM 调用 + Router | 主 agent 的第一步 |
| 选哪些角色 | 显式 > 语义选择 > Router 兜底 | 主 agent 按问题选；显式指定时强制限制 |
| 角色之间的依赖 | 没有，选中的角色全部并行 | 任务图里声明，例如风控可以读基本面和舆情的结论 |
| 新角色 | 人写 SKILL.md | 人写，或主 agent 运行时自创并落盘 |
| 子 agent 实现 | deepagents，先 `read_file` 读 skill | Pydantic AI Agent，skill 正文直接进 instructions |
| 子 agent 输出 | JSON 文本 + 兜底解析 | 结构化 `AgentVote`，文本解析作为后备 |
| 最终决策 | 确定性加权投票 | LLM 汇总，加权投票作参考 |
| 多轮状态 | LangGraph checkpointer | 消息历史存 SQLite（`LLM/agentic/store.py`） |
| 可观测 | 进度事件 + `trace.jsonl` | 同样的进度事件 + OpenTelemetry span |

工具没有重写。`LLM/agentic/tools.py` 把 LangChain 工具解包成 Pydantic AI `Tool`，沿用原来的 `args_schema`（参数说明和校验都保留，原本没暴露给模型的参数如 `as_of_date` 继续不暴露）。

## 可观测性（OpenTelemetry）

入口是 `LLM/telemetry.py`，不依赖任何编排框架。LangGraph 版以后接入时用同一个模块、同一套属性名。

**导出**：默认把结束的 span 逐行写到 `Eval/traces/<YYYYMMDD>.jsonl`，不需要起 collector。设置 `OTEL_EXPORTER_OTLP_ENDPOINT` 后同时走 OTLP/HTTP。`FINGENT_OTEL=0` 关闭；`FINGENT_OTEL_INCLUDE_CONTENT=0` 不记录 prompt、工具参数和返回内容。

**span 树**（一次运行一条 trace）：

```
fingent.run
└─ invoke_agent fingent-orchestrator        ← Pydantic AI，GenAI 语义约定
   ├─ chat <model>
   └─ execute_tool run_task_graph
      └─ fingent.dag
         ├─ fingent.dag.task  (task_id=fund)
         │  └─ invoke_agent morefit
         │     ├─ chat <model>
         │     └─ execute_tool get_stock_financial_statements
         └─ fingent.dag.task  (task_id=risk, depends_on=[fund, news])
            └─ invoke_agent risk-manager
```

**属性约定**：模型、工具、token 用量用 `gen_ai.*`（框架自动产生）。业务维度用 `fingent.*`：

| 属性 | 所在 span | 含义 |
|---|---|---|
| `fingent.engine` | resource | `langgraph` / `agentic` |
| `fingent.thread_id`、`fingent.user_id` | `fingent.run` | 会话与用户 |
| `fingent.route` | `fingent.run` | `chat` / `sector` / `clarify` / `single` / `multi` |
| `fingent.symbol` | `fingent.run`、`fingent.dag.task` | 股票 |
| `fingent.final_vote`、`fingent.reference_vote` | `fingent.run` | 最终结论与参考投票 |
| `fingent.dag.task_count`、`fingent.dag.layer_count` | `fingent.dag` | 任务图规模 |
| `fingent.dag.task_id`、`fingent.dag.depends_on` | `fingent.dag.task` | 任务与依赖 |
| `fingent.subagent.role` | `fingent.dag.task` | 执行角色 |
| `fingent.vote`、`fingent.degraded` | `fingent.dag.task` | 该任务的投票，是否为失败兜底 |

## 会话持久化

主 agent 的消息历史按 `(user_id, thread_id)` 存 SQLite，每次运行一行，读取时取最近 6 次运行。澄清后用同一个 `thread_id` 再发一条消息就能续上。路径由 `FINGENT_AGENTIC_DB` 指定，缺省与 `FINGENT_MEMORY_DB` 同目录。子 agent 每次都是全新的运行，不保留历史。L3 记忆（分析历史、权重、用户规则）沿用 `Data/memory.py`，两个引擎写同一个库。

实时分析保留最近三次团队决策，另附当前角色在同一账号、同一股票下最近一次已验证的投票。即使最近三次还在等待行情，角色也能看到更早的投票、验证截止日、20 个交易日的超额收益和命中结果。数据来自 `Data.outcome` 已写入的记录。没有可用结果或正在回测、回放时，跳过这条复盘。

## 文件

| 文件 | 内容 |
|---|---|
| `LLM/agentic/runner.py` | `AgenticRunner`：对外入口、主 agent、结果组装、记忆写入、异常兜底 |
| `LLM/agentic/capability.py` | `Orchestration` capability：`create_subagent`、`run_task_graph`、单任务执行、参考投票 |
| `LLM/agentic/dag.py` | asyncio 任务图调度器 |
| `LLM/agentic/subagents.py` | skill → `SubAgent` |
| `LLM/agentic/skill_store.py` | 自创角色落盘 |
| `LLM/agentic/tools.py` | LangChain 工具 → Pydantic AI `Tool` |
| `LLM/agentic/schemas.py` | `AgentVote` / `TaskSpec` / `FinalReport` |
| `LLM/agentic/store.py` | 会话历史（内存 / SQLite） |
| `LLM/agentic/model.py` | 模型工厂（OpenAI 兼容端点） |
| `LLM/telemetry.py` | OpenTelemetry 初始化、JSONL 导出、属性约定 |
| `LLM/voting.py` | 加权投票纯函数（两个引擎共用） |
| `Eval/engine_compare.py` | 引擎对比评测 |

## 已知限制

- 依赖版本：`langchain-openai 1.1.7` 把 `openai` 限制在 3.0 以下，所以装到的是 `pydantic-ai-slim 2.31` / `pydantic-ai-harness 0.24`。这个版本的 harness 没有 `DynamicAgents`，Pydantic AI 没有 `ConversationStore`，所以"运行时自创子 agent"和"会话存储"是自己实现的（`create_subagent` 工具、`store.py`）。升级 langchain 之后可以换回官方实现。
- harness 的 `SubAgent` 在这里用作角色容器（agent、名字、描述、超时）。执行走自己的 DAG 调度器，没有用 harness 的 `delegate_task`，因为它不表达任务间依赖。
- 主 agent 需要模型支持工具调用形式的结构化输出。
- 回测（`Trade/`）仍然只走 LangGraph 版。

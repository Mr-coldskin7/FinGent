# 风险会诊（风控大脑）

输入**组合**、**事件**和可选的**关联关系**，多个角色会诊后，每个事件输出一条**风险提示**。基于 LangGraph 实现，字段以《统一数据格式契约 v1.0》为准，代码定义在 `Risk/schemas.py`。

```
事件 + 组合 + 关联关系
  → 派出会诊名单 → 并行分析 → 意见不一致时多空辩论 → 加权投票
  → 压力测试 → 风险分级（规则，不调用 LLM）→ RiskAlert
```

## 怎么调用

| 方式 | 写法 |
|---|---|
| 接口 | `POST /api/v1/risk/analyze`，body 为 `{"portfolios": [], "events": [], "relations": []}`，返回 `{"success", "alerts", "failed"}` |
| 命令行 | `uv run python -m Risk.consult Risk/examples/demo_macro_event.json` |
| 代码 | `await graph.run("", thread_id, event=..., portfolios=..., relations=...)` |

- `events` 里可以直接放一段纯文本。没有写明股票时由 LLM 识别；识别不到公司的，按市场整体事件处理。
- 每个事件约需 1～5 分钟，同时最多跑 2 个。事件多时请分批调用。
- 命令行会把每次会诊保存为 JSON 和 Markdown 报告，放在 `Reports/consultations/`。
- 普通对话 `/api/v1/chat` 的返回也带 `risk_alert`。

## 会诊名单

- 有具体股票：`.env` 的 `FINGENT_RISK_PANEL`
- 没有具体股票（CPI、利率决议等）：`FINGENT_MACRO_PANEL`
- 单次指定：请求里传 `agents`，或命令行 `--agents`
- 自定义角色：新建 `LLM/skills/<name>/SKILL.md`，把名字写进名单。写上 `default-vote: false` 的角色只在被点名时参加

### 风险指挥中心

左侧导航"风险指挥中心"默认是"现场会诊"：

- 打开时用哨兵的规则检查 `config/portfolios.yaml` 里全部持仓的最新日线，有异动的排在前面。结果缓存 5 分钟。
- 点一只股票，或粘贴一条新闻，就会真实运行一次会诊，取数和结论在发生时逐条显示，通常 2 到 4 分钟。可以选用保存过的工作流。
- 结论存入哨兵的预警库（`memory/sentinel.db`，不进 git），和定时巡检产生的预警在同一个列表里确认或忽略。重跑待确认的事件会更新原预警；已处理的预警不会被覆盖，新结论另存一条。
- 在页面上发起的会诊不会推送到飞书或企业微信，推送只由 `Sentinel.runner` 负责。

"可疑交易"用三条固定规则扫描模拟的香港银行流水，由人逐项复核后下结论，不含真实客户数据。

"信息源"可以添加自己的 RSS 或 Atom 链接：

- 三种条件：命中自己的关键词、命中内置风险词、所有新内容。可以关联股票，用来计算对持仓的影响。
- 哨兵用 `--enable-all` 或 `--enable-rss` 运行时，每轮检查全部未暂停的信息源；也可以在页面上点"立即检查"。
- 添加时已有的内容只列出，不预警。之后每个信息源每轮最多产生 10 条预警，其余留到下一轮。
- 信息源和它产生的预警只有添加的账号能看到。勾选推送后会发到服务器配置的群。
- 只能读取公开网站，单个最大 3 MB，每个账号最多 20 个。

"历史回放"播放导出的 `replay.json`，不调用模型。

接口：`GET /api/v1/risk/scan`、`POST /api/v1/risk/stream`（SSE，一次一个事件）；预警的列表、详情、确认和忽略见 `routers/alerts.py`。

### Agent 编排

左侧导航"Agent 编排"是一张画布：把角色拖进来，从右边的圆点拉线到下一个角色，保存后可以直接运行，也可以在聊天页选用。

- 连线 A → B 表示 B 等 A 完成，并能看到 A 的结论。只传给直接相连的角色；没有连线的角色并行。
- 不允许循环。最多 10 个角色，一条链最多 5 个。所有角色都参与最后的投票。
- 链越长，每个角色分到的时间越少，超时按观望处理。后面的角色会受前面影响，想要独立意见就不要连线。
- "新建"可以写自己的角色：名称、头像（小机器人或上传图片）、工作方式、可用工具。内置角色只能改名称、颜色和头像，可以复制成新角色再改。
- "新建"里也可以从本地导入 skill：选一个文件夹、SKILL.md 或 zip，内容填进表单，看过再保存。文件夹里有多个 skill 时列出来挑一个。
  - 附带的文字资料（md、txt、json、yaml、csv）一起保存，角色需要时用 `read_file` 打开，两个引擎都支持。脚本不导入，也不运行，依赖脚本的 skill 要自己改写工作方式。
  - skill 声明的工具如果这里没有会去掉。一个都不剩时，等于全部工具可用，保存前请检查。
  - 上限：每次 6 MB，工作方式 4 万字，资料 60 个文件、共 100 万字。
- 角色存为 `LLM/skills/custom-*/SKILL.md`，资料和工作流存在 `memory/studio/`，都不进 git。

接口里传 `workflow`，优先于 `agents`，仅 LangGraph 引擎支持：

```json
{"nodes": ["morefit", "technical-nerd", "risk-manager"],
 "edges": [["morefit", "risk-manager"], ["technical-nerd", "risk-manager"]]}
```

### 让 Agent 自己选股票

对话里说"你们自己看看市场，选一只最感兴趣的股票来分析"即可，可以限定美股、港股或行业，也可以同时指定角色或工作流：由其中的角色提名，再按连线顺序会诊。

1. 程序扫描固定股票池，列出波动异常、走势最强、回调、超卖、风险最突出、波动最低的股票。
2. 每个角色从中挑 1 到 3 只细看，再提名一只，说明理由和最想查清的问题。
3. 提名最多的进入会诊；票数相同时比较兴趣分。盘面数据会随事件传入，参与风险定级。

角色只能提名自己细看过的股票。模型不可用时只给扫描结果，不替 Agent 作选择。提名只依据价格和成交量，暂不支持 A 股。

## 契约之外新增的字段

只做新增，不用的话可以忽略。

| 位置 | 字段 | 说明 |
|---|---|---|
| `RiskAlert` | `risk_score`、`risk_drivers`、`rule_version` | 得分、逐条分级依据、规则版本 |
| `RiskAlert` | `causes` | 归因列表，`supported=false` 表示证据核对不上 |
| `RiskAlert` | `stress_tests`、`debate` | 压力测试、多空辩论 |
| `affected_holdings[]` | `source_url` | 所用关联关系的来源 |
| `human_confirm_items[]` | `code` | 具体触发规则，比 `reason_type` 更细 |
| `agent_votes[]` | `degraded` | 该角色失败或超时，投票只是占位 |
| `Event` | `text` | 公告或外部案例原文 |

## 分级规则（`risk-v2`）

| 条件 | 分数 |
|---|---|
| `sigma_multiple` 达到 2 / 3 / 4 | 1 / 2 / 3 |
| `daily_vol20_prev` 年化后达到 40% | 1 |
| `vol_ratio` 达到 2 | 1 |
| 有角色看空或减仓 / 占有效角色一半以上 | 1 / 2 |
| 单一组合直接敞口达到 5% / 20% | 1 / 2 |
| 直接敞口不足 5%，但有间接敞口达到 5% | 1 |

5 分以上为 `HIGH`，3～4 分为 `MEDIUM`，其余为 `LOW`。最终决策为 `STRONG_SELL` 时一律为 `HIGH`；没有任何有效分析时不低于 `MEDIUM`。

这些阈值还没有用标注样本校准。调整时要同时修改 `Risk/assess.py` 的 `RULE_VERSION`。

## 间接风险怎么找

从事件出发沿 `relations` 最多走 3 步：`supplier_of` 双向传导，`impacts` 只向前，`belongs_to` 只从行业传到成员（一家公司出事不会牵连整个行业）。

宏观事件的起点是 `event_id` 去掉前缀和日期后的部分，例如 `evt_20220913_US_CPI` 对应图谱节点 `US_CPI`，**两边名字要一致**。此外，`related_symbols` 里的持仓、市场整体事件中 beta 不低于 1 的持仓，也算间接敞口。

## 压力测试与辩论

- 压力测试：事件标的再跌 10% / 20%，市场基准跌 5% / 10%。按近一年日收益的 beta 线性估算，跨市场或历史不足的持仓列在 `not_counted`，不会当成零风险。
- 辩论：角色意见方向不同时才启动，多 5 次模型调用。它不改变投票，只把未解决的问题交给人确认。用 `FINGENT_RISK_DEBATE=false` 关闭。

## 自主选股

用户没有指定股票、只要求挑选时（如"帮我挑几只低波动的港股"），系统先把问题转成筛选条件，再用行情从固定股票池里筛选。名单和数字全部由代码计算。问题里带"分析""会诊"等字样时，会接着对排名第一的股票会诊。

- 股票池：`config/screener.yaml`，有美股和港股，没有 A 股
- 命令行：`uv run python -m Screener --preset momentum --market US --limit 5`
- 只按价格和成交量筛选，市盈率、市值等条件会标注"未纳入筛选"

## 已知局限

- 风险会诊只支持 LangGraph 引擎。
- 单只股票建议仓位统一不超过 30%，两个引擎和回测都受影响，旧的回测结果不能直接对比。
- 会诊历史事件时，系统通过 `bind_as_of` / `effective_as_of` 实施全链路时点截断：10-K 检索（`search_filings`）、宏观快照、压力测试、行情与风险量化工具（`get_stock_price`、`get_full_stock_analysis` 及全部 5 项 `RISK_TOOLS`）均强制截断并过滤晚于事件日的行情；美股财务报表（`get_stock_financial_statements`）切换为按 SEC XBRL 披露日期（`filed <= as_of`）过滤的历史口径；缺乏历史披露时点的 A 股/港股财报、无历史版本的公司简介（`get_stock_company_info`）、最新财报下载链接（`get_stock_financial_report_links`）及实时联网搜索（`bocha_search`）在绑定 `as_of` 时自动拦截禁用，`get_stock_basic_info` 仅返回静态市场路由字段；同时保留 `HISTORICAL_REPLAY` 确认项以提示日级粒度与模型参数记忆边界。
- 时点精确到天：盘前发生的事件，也会看到当天收盘数据。
- `consultation_steps` 的时间是系统真实运行时间，不是历史事件的时间。

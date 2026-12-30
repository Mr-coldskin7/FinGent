# 回测

两种模式共用一个引擎（`Trade/engine.py`），只有“谁来做决定”不同。

| | 代码策略 | Agent |
|---|---|---|
| 决策者 | 内置的固定规则（`Trade/strategies.py`） | 注册表里的角色，加权投票（`Trade/agent_mode.py`） |
| 可复现 | 是 | 靠缓存；重新调用模型会有波动 |
| 费用 | 无 | 按模型调用计费，先给预估，超上限就停 |
| 样本切分 | 样本内/外、滚动窗口选参 | 按模型知识截止日分段 |

## 每天的顺序

1. 开盘：执行昨天的决定，按当天开盘价加滑点成交。
2. 收盘：按收盘价计算净值。
3. 收盘后：用当天及以前的数据做新决定，下一个交易日执行。

停牌日不成交，订单顺延。区间最后一天不做决定，因为没有下一天可以成交。

费用是手续费、滑点，加上市场税费：港股买卖各 0.1% 印花税，A 股卖出 0.05%。A 股按 100 股一手；港股每手股数因公司而异，没有数据，按 1 股处理。

基准有两个：买入持有同一标的（含成本），以及市场指数（不含成本）。美股用标普500，港股用恒生指数，A 股用沪深300ETF（510300），因为 Yahoo 没有沪深300指数的历史行情。

## 能保证什么

- **价格不含未来。** 策略拿到的是截至当天的副本。以后才发生的拆股会还原：NVDA 在 2024-06-10 拆股之前显示的是当时真实的一千多美元，而不是复权后的一百多。
- **工具默认禁用。** 只有 `Trade/pit_guard.py` 白名单里的工具能返回数据。新加的工具在审查之前一律返回“回测中不可用”。
- **两道检查。** 数据层记录每次返回数据的最新日期；工具输出里的日期再独立扫描一遍。任何一处晚于模拟日期，整次回测报错，不出结果。
- **财报按申报日取。** 美股报表来自 SEC companyfacts，只用 `filed` 不晚于模拟日期的数字；后来的重述看不到。
- **实时数据不可用。** 新闻、网页搜索、情绪、公司现况都被禁用。完全依赖它们的角色（如舆情分析）不能参加回测。
- **失败不等于持有。** 角色报错或答案无法解析，会从投票中剔除并计数；全部失败则回测报错。

## 不能保证什么

- **模型可能记得历史。** 没有工具能挡住这一点。知识截止日之前的区间标为「模型可能已见过」，与「截止日之后」分开统计。没有配置截止日的模型，整段都按已见过处理。
- **匿名模式只能减轻。** 它隐藏代码、日期和价格水平，但走势形状仍可能被认出。匿名时财务与年报工具停用。
- **幸存者偏差。** 行情源没有退市股票。只挑今天还活着的公司，结果会偏乐观。
- **不含分红。** 策略和基准都是价格收益。
- **成交是理想化的。** 没有盘口冲击、涨跌停和融券，只做多。
- **选参仍可能靠运气。** 滚动窗口会给出训练段最优参数的 Deflated Sharpe，低于 0.95 时提示。它只算本次试过的参数组数，不知道你之前手动试过多少次。它也查不出数据泄露。

## 运行

网页：侧边栏「策略回测」，切换“代码策略 / Agent”。命令行：

```bash
# 代码策略
python backtest_cli.py --symbol NVDA --start 2021-01-01 --strategy ma_cross --param fast=20 --param slow=60
python backtest_cli.py --symbol 0700.HK --strategy momentum --split walk_forward

# Agent：每周决策一次，重复 3 次看波动
python backtest_cli.py --mode agent --symbol AAPL --start 2026-10-01 --interval weekly --repeats 3
```

接口：`POST /api/v1/backtest-stream`，`mode` 取 `strategy` 或 `agent`，不传时为 `agent`（兼容旧客户端）。选项见 `GET /api/v1/backtest-options`。接口只接受策略名和范围内的参数，不执行用户提交的代码。

### 新增自己的策略

在回测页点「新增策略」，用自己的话说什么时候买、什么时候卖。助手把它整理成规则数据，页面显示的说明由后端按这份数据写出，不是模型写的；确认后保存，就能像内置策略一样选择、调参数、做滚动窗口检验。

- 规则能用的指标：收盘价、均线、指数均线、前 N 日最高和最低收盘价、RSI、涨跌幅、波动率、回撤、量比、MACD，股票本身或大盘都可以。条件可以是高于、低于、上穿、下穿，另有仓位、止损和止盈。
- 不支持新闻、财报、盘中价格、做空、多只股票和分批买入。助手会直说，并给出最接近的写法。
- 全程没有代码执行。模型的回答要通过 `Trade/rules.py` 的检查，不合格时退回重写一次。
- 上穿和下穿只看相邻两个交易日。决策频率选每周或每月时，中间几天的交叉会被错过。
- 止损按收盘价判断、次日开盘成交，跳空时亏损会超过设定的比例。
- 滚动窗口检验只调前两个数字，各试 0.75、1、1.25 倍。
- 策略按账号保存。接口：`POST /api/v1/strategies/draft` 整理规则（会调用模型，不保存），`POST /api/v1/strategies` 保存，`PUT`、`DELETE /api/v1/strategies/{id}` 修改和删除。

环境变量：

| 变量 | 默认 | 含义 |
|---|---|---|
| `BACKTEST_MODEL_CUTOFFS` | 空 | 模型知识截止日，如 `{"模型名": "2025-06-30"}` |
| `BACKTEST_MAX_MODEL_CALLS` | 800 | 单次回测的模型调用上限 |
| `BACKTEST_MAX_MODEL_CALLS_LIMIT` | 5000 | 请求里能设的最大值 |
| `BACKTEST_CACHE_DIR` | `.cache/backtest` | 决策缓存目录 |

缓存键包含模型、温度、提示词与代码版本、角色、日期、当时可见的行情和重复序号。因此只改手续费、滑点再跑，不会重新调用模型；中途停下再跑会接着用已完成的决策。

## 加一个策略

在 `Trade/strategies.py` 写一个函数，从 `ctx.history`（截至当天的日线）算出目标仓位 0~1，返回 `None` 表示不动，然后登记到 `STRATEGIES`。`Test/backtest/test_engine.py` 会自动检查它不受未来价格影响。

## 参考过的项目

没有复制代码，只参考做法。

| 项目 | 成交时点 | 怎样防泄露 | 这里的取舍 |
|---|---|---|---|
| [backtrader](https://www.backtrader.com/docu/cerebro/cheat-on-open/cheat-on-open/) | 默认次日开盘 | 事件顺序 | 采用同样的时点 |
| [zipline-reloaded](https://zipline.ml4trading.io/beginner-tutorial.html) | 决策之后的行情 | 事件流 | 同上 |
| [vectorbt](https://vectorbt.dev/api/portfolio/base/) | 用户自己传价格 | 靠用户手动错位信号 | 没采用，容易写错 |
| [NautilusTrader](https://github.com/nautechsystems/nautilus_trader/blob/develop/docs/concepts/backtesting/bar-execution.md) | K 线收盘才可见 | 时间戳约定 | 当天的 K 线收盘后才可用 |
| [ai-hedge-fund](https://github.com/virattt/ai-hedge-fund) | T 日决定，T+1 收盘 | 路线图里仍在做 | 借鉴“每个决策一个缓存文件” |
| [TradingAgents](https://github.com/TauricResearch/TradingAgents) | – | v0.2.0 的部分基本面接口不使用传入的日期 | 所以不信任工具参数，在数据层拦截 |
| [FinMem](https://github.com/pipiku915/FinMem-LLM-StockTrading) | 按日价差 | 新闻、财报按日期归档 | 财报按申报日取；另加成本 |

论文：

- [Profit Mirage](https://arxiv.org/abs/2510.07920)：几个 LLM 交易系统过了知识截止日后，总收益衰减 50%~72%。所以分段统计。
- [StockBench](https://arxiv.org/abs/2510.02209)：只测截止日之后的区间，并用 3 个随机种子。所以提供重复运行。
- [Glasserman & Lin](https://arxiv.org/abs/2309.17322)：隐藏公司名来衡量模型记忆的影响。所以有匿名模式。
- [arXiv 2608.27734](https://arxiv.org/abs/2608.27734)：带泄露的策略能通过 Deflated Sharpe 等统计检验。所以泄露要在结构上挡住，不能靠事后统计。
- [Bailey & López de Prado](https://papers.ssrn.com/abstract=2460551)：Deflated Sharpe 的出处。

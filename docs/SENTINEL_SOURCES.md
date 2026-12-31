# 哨兵数据源、判断与时延

## 运行

在仓库根目录使用项目已有的 `uv` 环境。先在独立数据库和样例组合上试跑。以下命令仅记录模拟推送。

```bash
uv run python -m Sentinel.runner --once --enable-regulatory --enable-crypto --enable-cn --enable-intraday --dry-run-push
uv run python -m Sentinel.runner --watch --interval 300 --enable-all --dry-run-push
```

`--enable-all` 包含日线、宏观日历、SEC 8-K/6-K、Yahoo 新闻和下表的全部数据源。选择了 `--data-dir` 的离线回放只用本地数据，若有新闻和公告包需另传 `--news-file`、`--8k-file`。实时接口只返回近期数据，单传 `--date` 无法重建任意历史快照。

| 开关 | 来源和范围 |
| --- | --- |
| `--enable-regulatory` | [披露易](https://www1.hkexnews.hk/listedco/listconews/index/lci.html?lang=zh)主板和创业板、[金管局](https://apidocs.hkma.gov.hk/documentation/press-releases/)、[香港证监会](https://www.sfc.hk/TC/RSS-Feeds/Press-releases)、[美国 SEC 新闻稿](https://www.sec.gov/news/pressreleases.rss)。按香港日期筛选。披露易有港股监测标的时按代码过滤，每个板块最多查 10 页，无港股时保留两个板块合计最新 20 条。 |
| `--enable-cn` | [东财 7×24](https://kuaixun.eastmoney.com/) 最近 50 条中当天的快讯和[持仓公告](https://data.eastmoney.com/notices/)。公告按实际展示时间过滤，每个市场最多 10 页，每页 100 条。同时启用监管源时，港股公告由披露易提供。 |
| `--enable-financials` | SEC 财务报表：持仓、供应商和 `config/credit_watch.yaml` 里的演示名单，最新一期和去年同期对比。规则和局限见 [FINANCIALS.md](FINANCIALS.md)。 |
| `--enable-crypto` | Kraken 的 BTC、ETH、USDT、USDC 美元现货五分钟收盘价，以及 Binance 的 BTCUSDT、ETHUSDT 永续合约资金费率。组合中请使用 `BTC-USD`、`ETH-USD`、`USDT-USD`、`USDC-USD`。裸代码 BTC 和 ETH 沿用美股 ETF 语义。 |
| `--enable-intraday` | Yahoo Finance 的股票五分钟行情。使用已完成的 K 线。A 股可用 `600519.SS`、`000001.SZ`，港股可用 `0700.HK`。 |
| `--enable-rss` | 用户在“风险指挥中心 → 导入 → 订阅链接”里添加的 RSS 或 Atom 链接，每个账号最多 20 个。按关键词、内置风险词或全部新内容预警，每个源每轮最多 10 条。添加时已有的内容只列出，不预警。只访问公网地址。 |

资金费率按单个结算周期计，绝对值大于 0.1% 时告警，同一合约同一结算时点只报一次。非稳定币的五分钟开盘至收盘涨跌幅绝对值大于 2% 时告警。稳定币收盘价偏离 1 美元超过 0.5% 时告警，按 UTC 日和偏离方向去重。阈值在 `Sentinel/markets.py`，用于演示，未经收益或误报率验证。行情回看 20 分钟，建议每 5 分钟轮询。轮询间隔过长或任务积压可能漏掉窗口内的信号。

## 判断与重复巡检

只有显式传入 `--judge-news` 才调用模型筛选新闻和公告。该开关可以与 `--use-risk-brain` 分开使用，后者会额外调用完整会诊流程。以下命令可能产生模型费用，即使启用了 `--dry-run-push`。

```bash
uv run python -m Sentinel.runner --once --enable-regulatory --enable-news --judge-news --dry-run-push
```

命令行按 `FINGENT_ENV_FILE` 或项目默认路径读取本地配置，进程环境变量优先。模型沿用 `MODEL_BASE_URL`、`MODEL_NAME` 和 `QIANWEN_API_KEY`。SEC 可配置 `SEC_USER_AGENT`。启用筛选会向所选模型发送标的代码、标题、摘要和发布时间，筛选器不传账户和仓位权重。完整会诊使用原有的组合输入。勿将密钥、真实组合、运行数据库或含持仓的回放文件提交到仓库。

新闻按版本去重。同一文章链接去掉跟踪参数后，可在多只股票的新闻源之间复用，摘要或供货说法变化时另记版本。按文本匹配时，要求北京时间同日、标的集合、规范化标题及摘要一致。没有标的和独立摘要时，单靠标题不合并。不同来源记录的编号写入 `merged_ids`，数量写入 `merged_count`，同一轮采集到的其他原文链接会列入预警证据。轮询同一版本不会重复调用模型或覆盖人工结论。

去重键升级后不会沿用旧的纯标题映射，也不会拆改已归档的预警。仅有措辞差异的摘要可能被当作新版。独立评测规则和模型时，将 `FINGENT_SENTINEL_DB` 分别指向两个新库，避免命中旧判断。每个库使用一个巡检进程。

如需叠加香港银行可疑交易案例，单独传入 `--enable-aml-demo`。它直接读取内置合成交易，保留原有规则等级、人工核对项和建议。`--enable-all` 不启用该演练。演练事件单独模拟推送，不进入交易会诊，可在风险指挥中心里单独会诊。导出的历史回放不含模拟案例。指定 `--date` 时只载入匹配该日的案例。

## 监控与评测字段

- `Event.event_type` 支持 `price_volume_anomaly`、`macro_event`、`filing_event`、`news_event`、`crypto_event`、`suspicious_transaction`。模拟交易固定带 `raw_data.is_simulated=true`。实时事件的 `raw_data.region` 取 `US`、`HK`、`CN`、`CRYPTO`、`MACRO`。
- `Event.raw_data` 的模型输出包含 `relevant` 布尔值、`sentiment`（`bullish`、`bearish`、`neutral`）、`risk_level`（`HIGH`、`MEDIUM`、`LOW`）、`llm_reason` 和 `judgment_source=llm`。无关事件保留记录并跳过预警。规则筛选使用 `judgment_source=rules` 和 `rule_reason`，评测模型时单独统计。最终预警等级以 `RiskAlert.risk_level` 为准。
- `Event.occurred_at` 为发布时间或信号发生时间，`detected_at` 为首次发现时间。通过 `RiskAlert.event_id` 与 `PushLog.alert_id` 关联，实际推送时间取最早的 `status=sent` 的 `sent_at`，无成功记录时留空。按时区换算后再相减。金管局仅提供日期，已标记 `latency_eligible=false`。评测排除这类记录、模拟推送、历史回放及预告阶段。
- `SentinelCycleReport` 和 `sentinel_runs` 均有 `failed_sources` 和 `market_quotes`。前者包含 `source_id`、`status`、`error`，部分成功的源可带 `partial`。模型失败使用 `source_id=llm`。空列表只表示本次未报告失败。后者包含可用的价格、观测时间及相应资金费率，正常报价无需生成预警。
- `--dry-run-push` 或没有配置 webhook 时，推送状态为 `dry_run`。接入真实推送前请先确认数据库中的待处理预警和目标渠道。

## 离线验证

```bash
uv run --group dev --group backtest python -m pytest -q Test/sentinel Test/risk Test/test_accounts.py
```

测试使用模拟行情、监管响应、模型和推送器，覆盖多源合并、重启、失败隔离、日期精度、脱锚边界、模拟交易复核、旧数据库升级与历史回放兼容性。

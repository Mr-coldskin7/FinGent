# 实时运行（第 1 阶段：纯量化地基）

每个美股交易日后，在本机自动运行一次纯量化策略：把决策和输入快照写进只追加的决策日志，
模拟"纯量化"和"一直持有"两个袖子，到期打分，写每日 / 每周简报。**不下单，不调用 LLM。**

实现计划见 `docs/plans/2026-11-17-live-phase1.md`。

## 模块

| 目录 | 内容 |
|---|---|
| `Quant/` | 纯函数：参数与版本号、特征、基础信号、风控、模拟器、指标 |
| `Journal/` | SQLite 决策日志（`runs` / `decisions` / `outcomes`）、内容寻址快照 |
| `Live/` | 配置、行情采集、每日运行、到期打分、简报、launchd |

## 填写持仓（可选）

```bash
cp memory/profile.example.yaml memory/profile.yaml   # 填写 shares / cost（每股成本，美元）
```

`memory/profile.yaml` 不入库。持仓里的股票会自动并入股票池，并在简报里排在前面。
股票池、基准、路径在 `config/live.yaml`（不含个人信息）。

## 手动运行

```bash
uv run python -m Live.daily                               # 现在运行
uv run python -m Live.daily --now 2026-11-17T22:40:00Z    # 指定"现在"（调试 / 补跑）
```

同一天重复运行不会产生重复决策（`noop`）。美东 16:15 之前运行时，当天未完成的 bar 会被丢弃。
Mac 睡了几天后再运行，会对错过的交易日逐日补算（最多 `backfill_max_days` 天），只用当日及之前的价格，
补算决策标记 `backfilled`。

## 定时任务

```bash
uv run python -m Live.launchd print       # 查看 plist
uv run python -m Live.launchd install     # 每天本机时间 06:30 运行；日志在 logs/live.log
uv run python -m Live.launchd uninstall
```

Mac 在 06:30 睡眠时，launchd 会在唤醒后补触发一次；也可以用 `pmset repeat wake` 设定每日唤醒。

## 产物

- 决策日志：`memory/journal.db`；快照：`memory/snapshots/<前两位>/<sha256>.json.gz`
- 每日简报：`Reports/daily/<交易日>.md`；周报（北京时间周六的运行）：`Reports/weekly/<交易日>.md`

## 字段

- `decisions.strategy`：`quant`（纯量化）/ `buy_hold`（一直持有，基准袖子）
- `decisions.version`：`quant-v1-<参数哈希前 8 位>`，参数一改版本就变，新旧版本各自成序列
- `base_position`：趋势分 × 大盘折扣；`target_position`：风控之后的目标仓位
- `flags`：`unavailable:<条件>`（历史不足，按可用条件计分）
- `payload.risk.caps`：`vol_target` / `dd_soft` / `dd_hard` / `vol_unknown`；`rebalance=false` 表示差距小于调仓带
- `late`：比计划时刻（交易日次日北京时间 06:30）晚 `late_hours` 小时以上
- `outcomes`：5 / 20 日的个股、基准（^GSPC）、超额与按波动率标准化的超额收益；入场 = 下一交易日开盘

## 已知局限

- 只覆盖美股，数据只来自 Yahoo 直连；Yahoo 偶发失败的股票当天记为 `missing`，之后不会为那一天补决策。
- 模拟按日线开盘价成交，份额可为浮点，不考虑最小交易单位、盘中价格和税费。
- 独立样本少于 30 个（每股 20 日一组）时，周报标题注明"样本不足，仅供观察"。
- 第 1 阶段不接 LLM 分析；LLM 视角和"量化 + LLM"袖子在后续阶段加入。

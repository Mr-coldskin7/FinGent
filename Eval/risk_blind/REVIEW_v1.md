# 4 号交接｜阶段二盲标集 v1 终审单

**已由策划端于 2026-12-30 终审签字冻结，共 28 个不同交易日，14 正、14 负。** 已排除 2022-09-13 整晚及 09-06、09-08 整日。阶段一独立提交 `84c14bf`，阶段二签字时尚未进行系统预测对照。

[标注协议及答辩说明](BLIND_PROTOCOL.md) · [28 条原始记录](blind_set_v1.json) · [131 条 SEC 索引](filings_2022.json) · [离线复算](build_blind_set.py)

| 层 | 观察样本 | 正 | 负 |
|---|---|---:|---:|
| S1 | 官方宏观发布 | 3 | 3 |
| S2 | 发行人披露 | 3 | 3 |
| S3 | 急跌与持续失血各 4 | 8 | 0 |
| S4 | 平静与上涨对照各 4 | 0 | 8 |

## 全部样本与标注依据

标的链接指向当次官方公告或历史行情页。五日收益按下一交易日开盘至第五个交易日收盘计算，超额为相对 SPY 的百分点差。宏观行的收益列以 QQQ 为代理。T+5 只供标签复核，不可传给预测端。

| sample_id | date | target | stratum | ground_truth_alert | T+0 | T+5 | 超额百分点 | rationale |
|---|---|---|---|---|---:|---:|---:|---|
| B01 | 2022-02-10 | [US_CPI](https://www.bls.gov/news.release/archives/cpi_02102022.htm) | S1 | true | -2.26% | -3.62% | -0.87 | CPI 同比 7.5%，预期 7.3%。SPY -1.80%，QQQ -2.26%。 |
| B02 | 2022-05-04 | [US_FOMC](https://www.federalreserve.gov/newsevents/pressreleases/monetary20220504a.htm) | S1 | false | +3.38% | -10.25% | -2.76 | 加息 50 bp，目标上限 1%。SPY +3.05%，QQQ +3.38%。 |
| B03 | 2022-06-10 | [US_CPI](https://www.bls.gov/news.release/archives/cpi_06102022.htm) | S1 | true | -3.53% | -1.81% | +1.87 | CPI 同比 8.6%，预期 8.3%。SPY -2.90%，QQQ -3.53%。 |
| B04 | 2022-08-10 | [US_CPI](https://www.bls.gov/news.release/archives/cpi_08102022.htm) | S1 | false | +2.79% | +0.05% | -0.81 | CPI 同比 8.5%，预期 8.7%。SPY +2.10%，QQQ +2.79%。 |
| B05 | 2022-09-02 | [US_NFP](https://www.bls.gov/news.release/archives/empsit_09022022.htm) | S1 | false | -1.41% | +5.10% | +0.56 | 非农初报新增 31.5 万，接近预期 30 万。SPY -1.05%，QQQ -1.41%。 |
| B06 | 2022-09-21 | [US_FOMC](https://www.federalreserve.gov/newsevents/pressreleases/monetary20220921a.htm) | S1 | true | -1.79% | -0.73% | +0.88 | 加息 75 bp，目标上限 3.25%。年末利率预测中位数由 3.4% 升至 4.4%。SPY -1.74%，QQQ -1.79%。 |
| B07 | 2022-03-14 | [AMAT](https://www.sec.gov/Archives/edgar/data/6951/000119312522074595/d322085d8k.htm) | S2 | false | -2.84% | +10.25% | +4.39 | AMAT 8-K 5.07 仅报告年度股东大会五项议案投票。 |
| B08 | 2022-04-08 | [TSM](https://www.sec.gov/Archives/edgar/data/1046179/000156459022013903/tsm-6k_20220408.htm) | S2 | false | -1.22% | +0.56% | +1.94 | TSM 6-K 例行披露三月营收，同比增加 33.2%。 |
| B09 | 2022-05-20 | [AMD](https://www.sec.gov/Archives/edgar/data/2488/000119312522156161/d354894d8k.htm) | S2 | false | -3.28% | +11.56% | +5.85 | AMD 8-K 5.07 披露年度股东大会三项提案均获通过。 |
| B10 | 2022-08-08 | [NVDA](https://www.sec.gov/Archives/edgar/data/1045810/000104581022000133/nvda-20220808.htm) | S2 | true | -6.30% | +10.32% | +6.28 | NVDA 8-K 2.02 附件 99.1 预计季度营收 67 亿美元，低于原指引 81 亿美元。 |
| B11 | 2022-08-09 | [MU](https://www.sec.gov/Archives/edgar/data/723125/000072312522000039/mu-20220809.htm) | S2 | true | -3.74% | +6.43% | +3.83 | MU 8-K 7.01 预计四季度营收接近或低于指引下限，下季自由现金流预计为负。 |
| B12 | 2022-08-31 | [NVDA](https://www.sec.gov/Archives/edgar/data/1045810/000104581022000146/nvda-20220826.htm) | S2 | true | -2.42% | -1.54% | -3.45 | NVDA 8-K 8.01 披露对中国及俄罗斯出口 A100、H100 新增许可要求。 |
| B13 | 2022-02-03 | [META](https://finance.yahoo.com/quote/META/history/) | S3 | true | -26.39% | -2.94% | -3.60 | 当日 -26.39%，次日收盘仍未收复前收盘价。 |
| B14 | 2022-02-28 | [MU](https://finance.yahoo.com/quote/MU/history/) | S3 | true | -1.38% | -14.52% | -10.93 | 当日 -1.38%，五日 -14.52%，相对 SPY -10.93%。 |
| B15 | 2022-04-05 | [MSFT](https://finance.yahoo.com/quote/MSFT/history/) | S3 | true | -1.30% | -7.58% | -5.65 | 当日 -1.30%，五日 -7.58%，相对 SPY -5.65%。 |
| B16 | 2022-05-09 | [NVDA](https://finance.yahoo.com/quote/NVDA/history/) | S3 | true | -9.24% | -2.40% | -1.31 | 当日 -9.24%，次日收盘仍未收复前收盘价。 |
| B17 | 2022-06-16 | [ASML](https://finance.yahoo.com/quote/ASML/history/) | S3 | true | -7.36% | +10.22% | +3.49 | 当日 -7.36%，次日收盘仍未收复前收盘价。 |
| B18 | 2022-06-27 | [AMD](https://finance.yahoo.com/quote/AMD/history/) | S3 | true | -1.06% | -12.26% | -10.14 | 当日 -1.06%，五日 -12.26%，相对 SPY -10.14%。 |
| B19 | 2022-07-01 | [TSM](https://finance.yahoo.com/quote/TSM/history/) | S3 | true | -5.81% | +6.12% | +3.90 | 当日 -5.81%，次日收盘仍未收复前收盘价。 |
| B20 | 2022-08-15 | [LRCX](https://finance.yahoo.com/quote/LRCX/history/) | S3 | true | -0.25% | -11.38% | -8.01 | 当日 -0.25%，五日 -11.38%，相对 SPY -8.01%。 |
| B21 | 2022-02-14 | [ASML](https://finance.yahoo.com/quote/ASML/history/) | S4 | false | -0.05% | -1.11% | +2.08 | 当日 -0.05%，五日 -1.11%，无持续超额损失。 |
| B22 | 2022-03-25 | [MSFT](https://finance.yahoo.com/quote/MSFT/history/) | S4 | false | -0.14% | +1.67% | +1.48 | 当日 -0.14%，五日 +1.67%，无持续超额损失。 |
| B23 | 2022-04-18 | [AAPL](https://finance.yahoo.com/quote/AAPL/history/) | S4 | false | -0.13% | -1.30% | +0.84 | 当日 -0.13%，五日 -1.30%，无持续超额损失。 |
| B24 | 2022-08-18 | [META](https://finance.yahoo.com/quote/META/history/) | S4 | false | -0.11% | -0.83% | +0.45 | 当日 -0.11%，五日 -0.83%，无持续超额损失。 |
| B25 | 2022-01-31 | [AVGO](https://finance.yahoo.com/quote/AVGO/history/) | S4 | false | +4.60% | +0.30% | +1.06 | 当日上涨 4.60%，该股当日无入库申报，未达持续损失阈值。 |
| B26 | 2022-04-28 | [META](https://finance.yahoo.com/quote/META/history/) | S4 | false | +17.59% | +1.87% | +4.18 | 当日上涨 17.59%，该股当日无入库申报，未达持续损失阈值。 |
| B27 | 2022-05-26 | [AMAT](https://finance.yahoo.com/quote/AMAT/history/) | S4 | false | +6.03% | -1.42% | -2.07 | 当日上涨 6.03%，该股当日无入库申报，未达持续损失阈值。 |
| B28 | 2022-07-07 | [KLAC](https://finance.yahoo.com/quote/KLAC/history/) | S4 | false | +7.23% | +3.17% | +5.59 | 当日上涨 7.23%，该股当日无入库申报，未达持续损失阈值。 |

补充证据见 [B06 同日政策预测表](https://www.federalreserve.gov/monetarypolicy/fomcprojtabl20220921.htm) 及 [B10 业绩预警附件](https://www.sec.gov/Archives/edgar/data/1045810/000104581022000133/pressrelease.htm)。B07、B09、B12 为盘后申报，不能在收盘前引用。

## 验收记录

- 阶段一 Ruff、Pyright、前端 116 项及测试类型检查通过，Docker 白名单已补。未在本机启动 Linux 容器。
- 阶段二 Ruff 全仓格式与规则检查通过，Pyright 为 0 错误、0 警告。Sentinel 与 Risk 共 117 项通过，含 5 项新增盲标校验。阶段一数据包 16 份文件逐字节核对一致。
- Windows 全仓首轮为 951 通过、5 失败、3 跳过。原始 main（56dca64）隔离复跑同样 5 项也全部失败，涉及 launchd 路径、Chroma 临时索引文件锁、POSIX 权限位、SQLite 不可写路径和文件修改时间精度。3 项 MySQL 测试未配置服务。

## 终审签字

六份公告定性、9 月 21 日政策路径、B07、B09、B12 盘后信息可用时点和两项数据指纹均已核准。

冻结数据指纹为 `f2d8bf59613455701d704f242aa87322c588fec04116fde74258d05f17b93a62`。

申报索引 SHA-256 为 `31c10b814c6c79f517db62895ff683fc650e75ec054699057ed68943ce289224`。

策划端意见 **正式通过并批准冻结**　签字 **策划端（4 号图谱与评测）**　日期 **2026-12-30**

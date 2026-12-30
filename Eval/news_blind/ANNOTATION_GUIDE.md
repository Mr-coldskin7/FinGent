# 20 条新闻的独立标注与复算

## 交给标注员

只发 `blind_sheet_20.json` 和本节。B 与 C 各自填表，交表前不要查看对方的标签、评测报告、模型输出或成绩页。C 表沿用已提供的初稿，仍需本人复核。仓库不保证实际参与者身份、独立性或盲态。

两组示例多头持仓为 NVDA、MSFT、AAPL、AVGO、AMD、META 和 TSM、ASML、AMAT、LRCX、MU、KLAC。逐条阅读冻结的标题、摘要及发布时间，不引用事后行情。股票代码只表示抓取入口。SEC 新闻稿可没有查询代码。先看主体、动作、对象、方向和时效，再追溯持仓或供应链传导。

保留八个原始字段和 N01 至 N20 的编号。每条填完以下五项。

| 字段 | 填写规则 |
|---|---|
| is_relevant | JSON 布尔值。存在实质持仓关联或能解释的供应链影响才填 true。同名企业、代码巧合和无关监管通报填 false。 |
| sentiment | 对组合的净影响方向为 bearish、bullish 或 neutral。表态、提案、法案生效和撤销分别判断，注意否定词的作用范围。 |
| gold_risk_level | HIGH 表示有直接证据的重大、紧急下行冲击。MEDIUM 表示有具体路径且需要及时核查。LOW 表示关联较弱、证据不足或仅观察。NONE 表示与组合无实质关系或无需预警。只对前两级报警。 |
| duplicate_group | 同一事件的不同报道用同一个短组号，独立事件各自编号。报道更新可以改变等级。组号本身无需与另一人相同。 |
| annotator_note | 一句写明证据、受影响持仓、传导方式或缺失条件。不要填个人姓名、联系信息或本机地址。 |

## 交表后操作

从仓库根目录运行。可读 JSON 或 UTF-8 CSV，CSV 中多只股票用竖线分隔。脚本按编号对齐，检查原文字段、空标、重复和缺样。保留原始交表文件，仲裁表另存。以下命令不会调用云端模型。

```powershell
uv run python Eval/news_blind/evaluate_news.py --verify
uv run python Eval/news_blind/evaluate_news.py --labels Eval/news_blind/labels_c.json
uv run python Eval/news_blind/evaluate_news.py --labels-b Eval/news_blind/labels_b.json --labels-c Eval/news_blind/labels_c.json
uv run python Eval/news_blind/evaluate_news.py --labels-b Eval/news_blind/labels_b.json --gold Eval/news_blind/adjudicated.json
```

- 仅传 `--labels-b` 时自动使用目录内的 C 表。四级完全一致率按等级相同计，另算是否预警的二分类一致率。Cohen κ 为 (观察一致率 − 机会一致率) / (1 − 机会一致率)，分母为零时返回 null。重复组比较同组成员集合。分歧保存在内部报告 `agreement.disagreements`，官网只展示汇总。
- 双人模式默认取较高等级，相当于二分类取并集。导出的 `gold_20.json` 带有 conservative_union 标识，供核对。人工仲裁文件需覆盖全部 20 个编号，每条至少含 sample_id、gold_risk_level。导入后才标为 adjudicated。核验新的结果时沿用生成参数并追加 `--verify`。
- 默认读缓存。只读复算重跑关键词与聚合逻辑，沿用已记录的逐条耗时，检查缓存输入、模型输出指纹以及内部报告、官网文件、内置快照是否一致。常规导出会重新测量关键词耗时。
- 可选 `--push-log` 接受 JSON 或 CSV。每条含 sample_id、channel、status、pushed_at 或 sent_at。只统计 feishu 且 sent 的同批记录。提供 detected_at 时必须与样本 fetched_at 一致。只发布汇总，未提供日志时显示缺测。

## 新闻池与方法

本批直接导入已提供的 14 天回看池。原始响应指纹沿用采集记录，未重新下载报道。样本 SHA-256 使用按键排序、无多余空格、保留 Unicode 的 UTF-8 JSON。每条先排除自身指纹，再对含逐条指纹的有序数组求总指纹。重新采集时另指定空目录，避免改写冻结集。

```powershell
uv run python Eval/news_blind/prepare_pool.py --from-file news_pool_20_raw.json
uv run python Eval/news_blind/prepare_pool.py --fetch-live --output-dir Eval/news_blind/new_pool
```

实时采集尝试 12 只持仓的 Yahoo Finance RSS 及 SEC、HKEX、HKMA 新闻稿。按链接合并同文，取最早抓取时刻，优先保留跨股、关键词命中、非命中和可用的监管来源。缺少必要分层或不足 20 条会停止。保留官方发布的 [港交所 RSS 入口](https://www.hkex.com.hk/Services/RSS-Feeds?sc_lang=en) 和 [金管局新闻稿入口](https://www.hkma.gov.hk/eng/other-information/rss/rss_press-release.xml) 便于核查。

关键词只调用生产函数扫描标题与摘要。模型先按规范化链接或近似标题合并文章，再将一次判断映射回各样本。标题忽略大小写和标点，完全相同或长度至少 30 且相似度不低于 0.95 才合并，否定标记不一致时拒绝标题匹配。首篇代表组内文本，查询代码取并集。关键词报警数按查询入口累加，模型按合并后的文章计。人工事件组只用于复核，不参与预测。同一事件的多篇不同报道仍可能分别推送。

模型只接收新闻标题、摘要、来源、发布时间、查询代码和示例持仓代码。relevant 为 false 时按 NONE 计，其余按模型等级。混淆矩阵按 20 篇计算。FPR = FP/(FP+TN)，FNR = FN/(FN+TP)，Precision = TP/(TP+FP)，Recall = TP/(TP+FN)。无分母时记 null。分层样本和单人草稿均限制外推，冻结的 28 个历史窗口另行展示。

## 模型与时延

`--run-llm` 才会请求配置的 HTTPS 服务。使用环境变量或根目录本地环境文件中的 QIANWEN_API_KEY 或 OPENAI_API_KEY，模型与端点分别由 MODEL_NAME、MODEL_BASE_URL 指定。完整校验后才写入 `llm_predictions_v1.json`。云端无缓存时保留 pending_live_llm_run。

本地 CPU 实测使用 [Qwen2.5-1.5B-Instruct 官方 GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) 的 Q4_K_M 权重及 llama-cpp-python 0.3.19。四线程，ChatML，上下文 2048，温度 0，种子 42，JSON 约束。独立安装该可选推理依赖后可用 `--local-gguf <模型文件>` 重测。模型权重不进仓库。原始模型理由仅用于检查误判，可能含无依据的推断，不可作为新闻事实。

发布至抓取为 fetched_at 减 published_at。负值或缺失排除并计数。回看池带有积压旧闻，不能用来承诺持续巡检响应时间。关键词仅计一次匹配，模型计单篇生成及 JSON 校验，云端包含请求往返，本地不含首次加载权重。所有分位数采用排序后向上取整的秩。投递时间根据成功记录单列。

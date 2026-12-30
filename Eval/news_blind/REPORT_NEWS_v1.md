# 新闻风险预警评测 v1

20 条新闻，5 条达到 MEDIUM+。标签口径为 conservative_union。云端模型状态为 live_cached。
单人草稿待复核，双人并集待仲裁。只有 adjudicated 表示导入仲裁表。模型与规则评测均未发出通知。

新闻池 SHA-256 为 `15c7bdb6abfe80191237f57db9ad236dd79e2889592f2345aef8c041fb61f9b3`。

| 方法 | 原始报警 | 重复 | 合并后 | TP | FP | FN | TN | FPR | FNR | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| keyword_rule | 16 | 5 | 11 | 4 | 7 | 1 | 8 | 46.67% | 20.00% | 36.36% | 80.00% |
| llm_judge | 12 | 0 | 12 | 5 | 7 | 0 | 8 | 46.67% | 0.00% | 41.67% | 100.00% |
| local_llm | 19 | 0 | 19 | 5 | 14 | 0 | 1 | 93.33% | 0.00% | 26.32% | 100.00% |

跨股样本 4 条，按规范化 URL 或标题合并后保留 20 篇。关键词按查询股票计报警，机构新闻按一条计。混淆矩阵始终按原始 20 条计。

云端 qwen-max 命中 5 条、误报 7 条。与按篇关键词相比，误报数变化为 +0，漏报数变化为 -1。
Cloud qwen-max recorded 5 true positives and 7 false positives. Changes from per-article keywords were +0 false positives and -1 false negatives.

本地 Qwen2.5-1.5B-Instruct Q4_K_M 命中 5 条、误报 14 条。与按篇关键词相比，误报数变化为 +7，漏报数变化为 -1。
N06 从三只股票的订阅合为一篇。N08 的法律风险未命中关键词。N03 的 SEC 通报没有给出涉事机构与持仓的明确联系，本地模型却推断出科技股敞口。N09 拒签表态仍需要核查法案生效条件。模型理由未经事实核验。

四级完全一致率 85.00%，预警一致率 95.00%，二分类 Cohen κ 为 0.857143。分歧见 JSON 中的 agreement.disagreements。

## 耗时与观察窗口

分位数使用最近秩法。回看采集的发布至抓取间隔包含积压旧闻，无法据此推算常态在线响应。watch 等待 900 秒，Actions 每小时第 0、25、50 分钟触发。

- 发布至抓取（秒） n=20，p50 48999.0，p95 992620.0，范围 12412.0 至 1189555.0
- keyword_rule 判定（ms） n=20，p50 0.0186，p95 0.0404，范围 0.0065 至 0.1303
- llm_judge 判定（ms） n=20，p50 1877.5124，p95 2626.524，范围 1536.7301 至 3661.3875
- local_llm 判定（ms） n=20，p50 6418.6748，p95 9702.4674，范围 3912.2228 至 10448.8743
- 飞书投递（ms） 无实测数据

## 逐条核查

| 编号 | 参考等级 | keyword_rule | llm_judge | local_llm |
|---|---|---|---|---|
| N01 | LOW | NONE | LOW | HIGH |
| N02 | NONE | MEDIUM | NONE | HIGH |
| N03 | NONE | NONE | NONE | HIGH |
| N04 | MEDIUM | HIGH | MEDIUM | HIGH |
| N05 | LOW | NONE | MEDIUM | HIGH |
| N06 | HIGH | HIGH | MEDIUM | HIGH |
| N07 | LOW | MEDIUM | MEDIUM | HIGH |
| N08 | MEDIUM | NONE | MEDIUM | HIGH |
| N09 | MEDIUM | HIGH | MEDIUM | HIGH |
| N10 | NONE | NONE | NONE | LOW |
| N11 | LOW | HIGH | MEDIUM | HIGH |
| N12 | LOW | NONE | NONE | HIGH |
| N13 | NONE | MEDIUM | NONE | HIGH |
| N14 | LOW | HIGH | MEDIUM | HIGH |
| N15 | LOW | NONE | MEDIUM | HIGH |
| N16 | HIGH | HIGH | MEDIUM | HIGH |
| N17 | NONE | NONE | NONE | HIGH |
| N18 | LOW | MEDIUM | MEDIUM | HIGH |
| N19 | NONE | NONE | NONE | HIGH |
| N20 | LOW | HIGH | MEDIUM | HIGH |

模型版本与评测口径见 [机器可读报告](news_eval_report.json) 和 [标注指南](ANNOTATION_GUIDE.md)。历史窗口独立计分，见 [冻结报告](../risk_blind/REPORT_v1.md)。

# 4 号交付 · 图谱、历史数据、盲测与回放终检

从仓库根目录执行命令。复算和终检均离线运行，不需要 API Key。

| 资产 | 用途 |
|---|---|
| [config/relations.yaml](../config/relations.yaml) | 39 条静态关系及出处。1、2 号配合 config/portfolios.yaml 的两份公开样例组合使用 |
| [Data/cpi_20220913_pack/](../Data/cpi_20220913_pack/) | 14 份行情、7 份 SEC 申报和校验清单。9 月 13 日用于演示，已排除在盲测外 |
| [Eval/risk_blind/](../Eval/risk_blind/) | 冻结标签、离线评测器、逐样本结果和契约成绩单 |
| [scripts/audit_release_replay.py](../scripts/audit_release_replay.py) | 检查回放或注入图谱和成绩单。失败退出非零，不写目标文件 |

## 1、2 号复算并导出

```sh
uv run python scripts/build_cpi_pack.py --verify
uv run python Eval/risk_blind/evaluate.py --verify
uv run python scripts/build_cpi_pack.py --verify --replay-dir Frontend/tests/fixtures
```

第三条会重建两份规则基线测试夹具。正式会诊请使用真实运行导出的原始回放，保留投票、辩论、压力测试及证据时间。装配工具不会生成这些内容。

## 2、3 号装配与终检

先确认原始回放来自拟发布的真实运行，已移除个人数据。将下方 raw_replay.json 替换为原始文件路径。装配通过后会替换指定输出，请勿将测试夹具发布为正式会诊。

```sh
uv run python scripts/audit_release_replay.py --assemble raw_replay.json --output Frontend/src/replay/release.json --strict-eval
uv run python scripts/audit_release_replay.py --check --strict-eval Frontend/src/replay/release.json
```

默认装配 config/relations.yaml 和 Eval/risk_blind/evaluation_report.json，路径可用 `--relations`、`--evaluation` 指定。优先使用契约 v1.0，装配会更新评测时间轴和幕次。精简 ReplayData v1 按已有路径补充图谱来源。两种格式均保留事件、预警与会诊内容。

纯审计可一次检查多份文件，按输入序号报告。未加 `--strict-eval` 时允许暂缺成绩单，已有比例仍须可还原。严格模式要求契约成绩单与冻结文件一致，精简格式核对前端可保留的四格、错例与候选规则。

```sh
uv run python scripts/audit_release_replay.py --check --strict-eval Frontend/tests/fixtures/replay_20220913.json Frontend/tests/fixtures/replay_20220913_full.json
cd Frontend
npm test && npm run typecheck:tests && npm run build && node build-replay.mjs
```

终检包括凭证、联系方式、内网地址、样例持仓、历史标记、外链格式、证据引用时点、图谱出处和评测计数。发布前人工复核自由文本中的真实姓名、外部原文与摘要、授权及第 6 幕显示。离线扫描无法验证网页可访问性，也无法鉴定会诊是否由真实模型运行产生。

## 5 号取数

[PPT 第 13 页表格与错误分析](../Eval/risk_blind/REPORT_v1.md) 使用 MEDIUM+ 的 28 个样本，TP / FP / FN / TN 为 11 / 8 / 3 / 6。HIGH-only 仅作对照。离线处理耗时与线上发现时延分列。

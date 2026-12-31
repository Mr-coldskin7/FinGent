# 供应商风险监测

实盘巡检从持仓代码出发，按关系图中 `supplier_of` 的客户到供应商方向向上游查两层。行情、已启用的新闻和公告监测共用去重后的代码列表。供应商不占组合仓位，`scanned_symbols` 包含已纳入巡检的供应商。指定 `--data-dir` 的历史回放保留原持仓范围。

在仓库根目录试跑港股样例，推送仅记入模拟日志。

```bash
uv run python -m Sentinel.runner --once --portfolios config/portfolios_hk.yaml --relations config/relations_hk.yaml --enable-news --enable-8k --dry-run-push
```

新闻含多个标的时，主代码和关联代码均参与持仓匹配。可查看 `affected_holdings[].relation` 和 `transmission_path` 复核影响。例如供应商 ASML 的新闻可沿 `ASML → 0981.HK → pf_hk_crossborder` 关联至样例持仓。路径来自配置的关系图，实际影响仍需人工核实。

## 停产消息的后续跟踪

开启新闻巡检并加载关系图后，规则会区分“工厂停产”和“停产传闻不实”。单独的明确否认、澄清传闻和复产消息进入中风险复核，其他独立高风险信号仍然保留。例如，“工厂未停产，但债务违约”仍为高风险。Yahoo 巡检在常规名额之外最多保留一条后续消息，避免旧的高风险新闻挤掉最新澄清。启用模型时，相关性和分级以模型实际输出为准。

新闻主标的关联到间接持仓时，新预警在影响分析中展示传导路径、供货进展和待核实事项。最多引用同一账号、同一主标的近 7 日的 3 条较早供货消息，且不得晚于本次发现时间才被系统获知。旧预警和人工处理记录不变。按标的关联不代表涉及同一工厂或同一订单，需要核实原文与交付记录，系统不会自动解除预警。

这是基于中英文常见表达的规则，无法覆盖所有否定、转述和反讽。可运行 `uv run pytest -q Test/sentinel/test_news_followup.py` 用模拟数据复核。

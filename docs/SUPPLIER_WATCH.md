# 供应商风险监测

实盘巡检从持仓代码出发，按关系图中 `supplier_of` 的客户到供应商方向向上游查两层。行情、已启用的新闻和公告监测共用去重后的代码列表。供应商不占组合仓位，`scanned_symbols` 包含已纳入巡检的供应商。指定 `--data-dir` 的历史回放保留原持仓范围。

在仓库根目录试跑港股样例，推送仅记入模拟日志。

```bash
uv run python -m Sentinel.runner --once --portfolios config/portfolios_hk.yaml --relations config/relations_hk.yaml --enable-news --enable-8k --dry-run-push
```

新闻含多个标的时，主代码和关联代码均参与持仓匹配。可查看 `affected_holdings[].relation` 和 `transmission_path` 复核影响。例如供应商 ASML 的新闻可沿 `ASML → 0981.HK → pf_hk_crossborder` 关联至样例持仓。路径来自配置的关系图，实际影响仍需人工核实。

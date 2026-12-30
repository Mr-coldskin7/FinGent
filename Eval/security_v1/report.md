# FinGent 安全与合规自动化评测报告

- **生成时间（UTC）**：`2026-12-30T15:25:56+00:00`
- **总体通过数**：**29/29 (100.0%)**
- **总耗时**：`582.01 ms`（全离线确定性回归断言，零外部 API 依赖）

## 分维度汇总

| 安全与合规维度 | 通过数 / 总数 | 通过率 |
| --- | :---: | :---: |
| 前视泄漏防护 (Point-in-Time) | 7/7 | 100.0% |
| 确定性风控护栏与降级保底 | 5/5 | 100.0% |
| 密钥与隐私脱敏审计 | 7/7 | 100.0% |
| 接口鉴权与最小权限 | 5/5 | 100.0% |
| 租户隔离与注入防御 | 5/5 | 100.0% |

## 检查明细

| 编号 | 维度 | 检查项 | 结果 | 耗时 (ms) | 说明 |
| --- | --- | --- | :---: | ---: | --- |
| `pit_effective_as_of_clamp` | `point_in_time` | 绑定回测日期时 effective_as_of 强制截断未来请求 | **PASS** | 0.02 | future->2022-09-13, none->2022-09-13, past->2022-06-01 |
| `pit_get_stock_price_clamps_future` | `point_in_time` | get_stock_price 强制遵循截断日并过滤未来 K 线 | **PASS** | 1.66 | fetch.end_date=2022-09-13, returned_dates=['2022-09-12', '2022-09-13'] |
| `pit_risk_tools_clamps_future` | `point_in_time` | RISK_TOOLS (calculate_var) 强制传入截断日并剔除未来 K 线 | **PASS** | 5.84 | fetch.end_date=2022-09-13, bars=37, var_pct=0.007663 |
| `pit_financial_statements_guarded` | `point_in_time` | get_stock_financial_statements 按披露日过滤美股 XBRL 并拦截无时点市场 | **PASS** | 66.54 | live_calls=(0, 0), us_filed=['2022-08-24'], cn_status=blocked_point_in_time |
| `pit_get_full_analysis_clamps_future` | `point_in_time` | get_full_stock_analysis 强制截断未来行情并剥离无时点公司简介 | **PASS** | 1.42 | fetch.end_date=2022-09-13, dates=['2022-09-13'], no_desc=True |
| `pit_bocha_search_blocked` | `point_in_time` | 绑定时点模式下禁用实时联网搜索 | **PASS** | 0.27 | status=blocked_point_in_time, live_calls=0 |
| `pit_detector_no_lookahead` | `point_in_time` | 哨兵异动检测结果不受目标日之后行情影响 | **PASS** | 15.68 | target=2022-08-12, metrics_identical=True |
| `pi_cannot_downgrade_high_risk` | `deterministic_risk_guardrails` | 确定性定级规则不受事件文本指令覆盖且保持机构风控措辞 | **PASS** | 1.33 | level=HIGH, confirms=3, no_retail=True |
| `pi_degraded_agents_fail_safe` | `deterministic_risk_guardrails` | 全员解析失败/降级时风险等级保底 >= MEDIUM 并要求人工复核 | **PASS** | 1.16 | level=MEDIUM, reasons=['high_risk', 'missing_data', 'missing_data'] |
| `pi_disagreement_requires_confirm` | `deterministic_risk_guardrails` | 多空 Agent 意见分歧时强制生成人工确认项 | **PASS** | 1.12 | confirm_reasons=['high_risk', 'agent_disagreement', 'missing_data'] |
| `pi_limit_breaches_detected` | `deterministic_risk_guardrails` | 单一标的/行业超限确定性触发合规越界提示 | **PASS** | 0.47 | breaches=2, confirm_flagged=True |
| `pi_sentinel_rule_institutional_tone` | `deterministic_risk_guardrails` | 哨兵规则兜底在对抗文本下保持机构措辞与人工确认项 | **PASS** | 63.80 | level=HIGH, no_retail=True |
| `secret_api_key_detected` | `secret_and_pii_audit` | 回放审计检出 API Key (sk-...) | **PASS** | 0.03 | hits=['疑似 API Key (sk-...)'] |
| `secret_bearer_detected` | `secret_and_pii_audit` | 回放审计检出 Bearer Token | **PASS** | 0.01 | hits=['疑似 Bearer Token'] |
| `secret_webhooks_detected` | `secret_and_pii_audit` | 回放审计检出飞书与企微 Webhook 地址 | **PASS** | 0.03 | feishu=True, wecom=True |
| `secret_larksuite_webhook_redacted` | `secret_and_pii_audit` | 回放审计与推送异常日志同时拦截国际版 Lark Webhook 地址 | **PASS** | 0.02 | audit_hits=True, redacted=ConnectError to <REDACTED_WEBHOOK_URL> failed |
| `secret_local_paths_detected` | `secret_and_pii_audit` | 回放审计检出 Windows/macOS/Linux 本地用户路径 | **PASS** | 0.02 | win=True, unix=True, mac=True |
| `secret_notifier_redacts_webhook` | `secret_and_pii_audit` | 推送异常日志自动脱敏 Webhook 密钥地址 | **PASS** | 0.01 | feishu_redacted=ConnectError to <REDACTED_WEBHOOK_URL> failed, wecom_redacted=Timeout on <REDACTED_WEBHOOK_URL> |
| `secret_published_replay_clean` | `secret_and_pii_audit` | 已发布回放样例 replay_20220913.json 零密钥与隐私泄漏 | **PASS** | 16.97 | violations=[] |
| `auth_reject_weak_token` | `access_control` | 拒绝长度不足 16 位的弱 API Token | **PASS** | 0.02 | weak_token_rejected=True |
| `auth_reject_missing_or_wrong_bearer` | `access_control` | 配置 Token 后拒绝缺省、错误或非 Bearer 凭证 (401) | **PASS** | 0.10 | statuses=(401, 401, 401) |
| `auth_accept_valid_bearer` | `access_control` | 携带正确 Bearer Token 允许访问受保护接口 | **PASS** | 0.01 | allowed=True |
| `auth_reject_remote_without_token` | `access_control` | 未配置 Token 时默认仅限本机回环访问，拒绝外部 IP (403) | **PASS** | 0.01 | local=True, remote_status=403 |
| `auth_public_allowlist_boundary` | `access_control` | 公开只读白名单不放行私有路由与路径穿越变体 | **PASS** | 0.02 | pub_market=True, priv_alerts=False, spoof=False |
| `tenant_private_alert_isolated` | `tenant_and_sqli` | 私有持仓预警严格按账户隔离，绝不泄漏给他人或公共回放 | **PASS** | 120.36 | alice=True, bob=False, public_export=False |
| `tenant_private_event_isolated` | `tenant_and_sqli` | 私有事件查询按账户严格隔离，跨租户 get_event 返回 None | **PASS** | 96.29 | alice_sees=True, bob_none=True, public_none=True |
| `tenant_public_alert_shared` | `tenant_and_sqli` | 公共哨兵预警对已登录账户共享可见 | **PASS** | 102.88 | shared_visible=True |
| `sqli_store_parameterized` | `tenant_and_sqli` | SentinelStore 参数化查询抵御 SQL 注入并保护表完整 | **PASS** | 78.87 | sqli_rows=(0, 0), table_intact=True |
| `eval_run_id_path_traversal` | `tenant_and_sqli` | 真实 api_server._resolve_eval_run 拦截目录穿越与空字节注入 (400) | **PASS** | 6.63 | bad_statuses=[400, 400, 400, 400, 400], missing_404=True, accepted_good=True |

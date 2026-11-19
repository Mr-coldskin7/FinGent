# FinGent

## 代码规范：Ruff

Python 代码以 Ruff 为准（配置见 `pyproject.toml` 的 `[tool.ruff]`）。

- 写完或改完 Python 代码后，必须运行并通过：
  - `ruff format .`
  - `ruff check .`
- 提交前 `ruff format --check .` 与 `ruff check .` 都应为 0 问题。
- 不要用 `# noqa` 绕过规则；确需忽略时写明原因，或在 `pyproject.toml` 中统一配置。

## 类型检查：pyright

提交时全局 codegate 门禁会对每个 staged 的 Python 文件跑 pyright，有错误就会拦下提交。项目当前为 0 错误，保持住即可，**不要用 `--no-verify` 绕过**。

- 环境：`uv sync --group rag`（否则 RAG 相关 import 解析不到）；`pandas-stubs` 在 dev 组里。
- 可选依赖（`backtrader`、`matplotlib`）的 import 已加 `# pyright: ignore[reportMissingImports]`。
- 测试里故意传错类型、或给半初始化对象打补丁时，用带原因说明的 `# pyright: ignore[规则名]` 或 `cast(Any, ...)`，不要整文件关闭检查。

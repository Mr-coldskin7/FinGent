# FinGent

## 代码规范：Ruff

Python 代码以 Ruff 为准（配置见 `pyproject.toml` 的 `[tool.ruff]`）。

- 写完或改完 Python 代码后，必须运行并通过：
  - `ruff format .`
  - `ruff check .`
- 提交前 `ruff format --check .` 与 `ruff check .` 都应为 0 问题。
- 不要用 `# noqa` 绕过规则；确需忽略时写明原因，或在 `pyproject.toml` 中统一配置。

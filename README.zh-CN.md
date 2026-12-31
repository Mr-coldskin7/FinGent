# FinGent

[English](README.md) | **简体中文**

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-0.133-009688?logo=fastapi&logoColor=white)
![Vue 3](https://img.shields.io/badge/Vue-3-4FC08D?logo=vuedotjs&logoColor=white)

FinGent 是一个多 Agent 金融分析与风险监察系统。它自动检查组合持仓的行情、公告、宏观数据和新闻，发现异动后由多个分析角色会诊，给出带证据的风险提示，最后由人确认。

> **免责声明**：本项目用于学习和研究，输出不构成投资建议。

## 目录

- [功能](#功能)
- [工作流程](#工作流程)
- [快速开始](#快速开始)
- [使用方法](#使用方法)
- [配置](#配置)
- [分析角色](#分析角色)
- [API](#api)
- [目录结构](#目录结构)
- [开发](#开发)
- [已知限制](#已知限制)
- [文档](#文档)
- [贡献者](#贡献者)
- [许可](#许可)

## 功能

| 功能 | 说明 |
|---|---|
| 全天候哨兵 | 监察量价异动、SEC 公告、宏观日历和新闻，支持飞书、企业微信和邮箱推送，中断后自动恢复 |
| 风险会诊 | 多个角色并行分析，意见相反时辩论，再做压力测试；风险等级由固定规则计算，不由模型决定 |
| 风险指挥中心 | 在网页上实时查看会诊过程，确认或忽略预警，也可以回放历史事件 |
| Agent 编排 | 在画布上用连线决定角色的先后顺序，可以新建自己的角色 |
| 自主选股 | 让 Agent 扫描股票池，提名最感兴趣的一只再会诊（美股、港股） |
| 运行记录 | 逐步回看每次提问或会诊的过程，可以关闭保存 |
| 回测 | 代码策略与 Agent 两种模式，拦截未来数据，次日开盘成交 |
| 财报检索 | 检索 SEC 10-K 原文，结论附证据编号 |
| 记忆与反馈 | 根据用户反馈和后续行情调整角色权重 |

## 工作流程

```mermaid
flowchart LR
    A[行情 / 公告<br/>宏观 / 新闻] --> B[哨兵检测异动]
    U[用户提问<br/>或粘贴新闻] --> C
    B --> C[角色并行分析]
    C --> D{意见相反?}
    D -- 是 --> E[多空辩论]
    D -- 否 --> F[加权投票]
    E --> F
    F --> G[压力测试<br/>规则分级]
    G --> H[风险提示]
    H --> I[人工确认]
    H --> J[飞书 / 企业微信]
```

后端使用 FastAPI，会诊流程由 LangGraph 编排，前端使用 Vue 3。另有一个可选的 Pydantic AI 引擎，由主 Agent 自己规划任务，见 [docs/AGENTIC.md](docs/AGENTIC.md)。

## 快速开始

需要 Python 3.12、[uv](https://docs.astral.sh/uv/) 和 Node.js（20.19 以上的 20.x，或 22.12 以上）。

```bash
# 1. 获取代码并安装依赖
git clone https://github.com/Mr-coldskin7/FinGent.git
cd FinGent
uv sync
npm --prefix Frontend ci

# 2. 配置密钥：至少填写 QIANWEN_API_KEY
cp .env.example .env

# 3. 启动后端
uv run uvicorn api_server:app --port 8000

# 4. 另开一个终端，启动前端
npm --prefix Frontend run dev
```

打开 <http://localhost:5173>。接口文档在 <http://localhost:8000/docs>。

第一次打开要注册一个账号，数据只存在本机数据库里。

## 使用方法

### 网页

| 页面 | 用途 |
|---|---|
| 智能对话 | 用自然语言提问，如"分析一下贵州茅台" |
| 市场动态 | 财经新闻、行情和宏观数据放在一起，新闻可以推送 |
| 我的 | 股票、关注的主题和收藏；每只股票单独选择是否让 Agent 知道、是否由风险指挥中心检查 |
| 风险指挥中心 | 导入表格、订阅或内部系统的消息，发起会诊并处理预警 |
| Agent 编排 | 设计角色和工作流，也可以把本地的 skill 导入成角色 |
| 回测 | 运行回测，用自己的话或表单新增策略 |
| 评测、规则 | 查看可靠性评测，管理反馈产生的规则 |

### 命令行

```bash
# 对话
uv run python main.py "分析AAPL值得买吗"

# 哨兵：巡检一次，只记录、不真正推送
uv run python -m Sentinel.runner --once --enable-all --dry-run-push

# 哨兵：持续巡检，并用大模型会诊（会消耗模型额度）
uv run python -m Sentinel.runner --watch --enable-all --use-risk-brain

# 对示例事件做一次风险会诊
uv run python -m Risk.consult Risk/examples/demo_event.json

# 选股
uv run python -m Screener --preset momentum --market US --limit 5

# 回测
uv run python backtest_cli.py --symbol NVDA --start 2021-01-01 --strategy ma_cross
```

哨兵默认用规则生成预警，加上 `--use-risk-brain` 才调用大模型。监察的持仓在 [`config/portfolios.yaml`](config/portfolios.yaml)，仓库里的是示例组合。

### 财报检索（可选）

需要先安装并启动 [Ollama](https://ollama.com/)。

```bash
uv sync --group rag
ollama pull bge-m3                  # 约 1.2 GB
uv run python -m RAG.sec_corpus     # 下载 10-K
uv run python -m RAG.build_index    # 建立索引
```

## 配置

在网页的「设置」页修改，或直接编辑 `.env`。设置页会写回 `.env`，密钥只能写入、不能读出。下面是常用项，完整列表见 [`.env.example`](.env.example)。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `QIANWEN_API_KEY` | 无，必填 | 大模型密钥 |
| `MODEL_BASE_URL` | 阿里云百炼 | 任意兼容 OpenAI 的接口地址 |
| `MODEL_NAME` | `qwen-max` | 模型名称 |
| `BOCHA_API_KEY` | 无 | 新闻搜索；不填时会诊缺少新闻依据 |
| `SEC_USER_AGENT` | 见示例文件 | 访问 SEC 时的联系方式，请改成自己的 |
| `FEISHU_WEBHOOK_URL`、`WECOM_WEBHOOK_URL` | 无 | 预警推送；一个渠道都没有时只记录 |
| `SMTP_USER`、`SMTP_PASSWORD`、`PUSH_EMAIL_TO` | 无 | 邮箱推送：发件邮箱、授权码、收件邮箱 |
| `FINGENT_RISK_PANEL` | 见示例文件 | 个股会诊的角色名单 |
| `FINGENT_ENGINE` | `langgraph` | 对话引擎，可选 `agentic` |
| `FINGENT_CHECKPOINTER` | `memory` | 对话进度：`memory` 重启后丢失，`sqlite` 存进本机文件，`redis` 需要另外运行 |
| `FINGENT_DATABASE_URL` | 本机 SQLite，`memory/history.db` | 对话和回测的历史记录。接 MySQL 先运行 `uv sync --group mysql`，地址写成 `mysql+pymysql://user@host:3306/fingent?charset=utf8mb4`，密码写在用户名后面、用冒号隔开 |
| `FINGENT_API_TOKEN` | 无 | 访问令牌；不设置时，受保护的接口只允许本机访问 |

## 分析角色

| 名称 | 职责 |
|---|---|
| `technical-nerd` | 技术面：价格与成交量 |
| `morefit` | 基本面：财报与估值 |
| `risk-manager` | 风控：波动、回撤与仓位 |
| `sentiment-analyzer` | 舆情：新闻与市场情绪 |
| `anomaly-attribution` | 异动归因：为什么涨跌 |
| `macro-analyst` | 宏观：CPI、利率等事件 |
| `tiktok-auntie` | 散户视角，自定义角色示例 |

每个角色由 `LLM/skills/<名称>/SKILL.md` 定义，可以在"Agent 编排"页面新建。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/chat`、`/api/v1/chat-stream` | 对话分析，后者实时返回进度 |
| POST | `/api/v1/risk/analyze` | 批量风险会诊 |
| GET | `/api/v1/risk/scan` | 检查组合持仓 |
| POST | `/api/v1/risk/stream` | 会诊一个事件，实时返回过程 |
| GET | `/api/v1/alerts`、`/api/v1/alerts/{id}` | 预警列表与详情 |
| POST | `/api/v1/alerts/{id}/confirm`、`/ignore` | 确认或忽略预警 |
| GET | `/api/v1/sentinel/status` | 哨兵运行状态 |
| 多种 | `/api/v1/studio/*` | 角色与工作流 |
| GET | `/api/v1/market` | 行情 |
| POST | `/api/v1/backtest-stream` | 回测，实时返回结果 |

除行情、评测结果和回测图表外，`/api/v1` 下的接口都受保护，规则见 [docs/AUTH.md](docs/AUTH.md)。

## 目录结构

```
FinGent/
├── api_server.py      后端入口
├── main.py            命令行对话
├── backtest_cli.py    命令行回测
├── config.py          读取 .env
├── config/            示例组合、股票池、宏观日历
├── LLM/               会诊流程、角色、工具、编排
├── Risk/              风险分级、辩论、压力测试、报告
├── Sentinel/          异动检测、公告与新闻监察、推送、回放导出
├── Screener/          选股
├── Trade/             回测引擎
├── Quant/             特征、信号与风控计算
├── Live/、Journal/    每日量化运行与决策日志
├── Data/              行情与财务数据、缓存、记忆
├── RAG/               财报检索
├── Eval/              可靠性与检索评测
├── routers/           预警接口
├── devtools/          离线检查工具
├── Frontend/          网页
├── Test/              后端测试
└── docs/              详细文档
```

## 开发

```bash
uv sync --group rag                     # 测试和类型检查需要
uv run pytest -q                        # 后端测试
uv run python -m devtools.cli check     # 离线检查，不调用模型
uvx ruff format . && uvx ruff check .   # 格式与代码检查

cd Frontend
npm test                                # 前端测试
npm run build                           # 类型检查与构建
```

提交前请确认以上检查全部通过。不要提交 `.env`、真实持仓或任何密钥。

### 测试与 Agent 评测

```bash
scripts/sandbox.sh                      # 在 Docker 沙箱里跑后端测试和离线评测
uv run python -m Eval.agent run         # 离线 Agent 评测，和基准比较
```

Agent 评测让两个引擎做同样的 14 个任务，工具返回固定数据，检查工具选择、工具失败处理、路由、输出格式和财报引用。CI 用脚本模型跑离线层；真实模型层会产生费用，需要手动运行，基准尚未建立。详见 [docs/TESTING.md](docs/TESTING.md)。

## 已知限制

- 风险分级的阈值还没有用标注样本校准。
- 自主选股不支持 A 股；港股没有财报数据。
- 回测历史区间时，模型可能在训练中见过当时的行情，见 [docs/BACKTEST.md](docs/BACKTEST.md)。
- 访问令牌只有一个，没有用户账号和限流，不适合直接放到公网。

## 文档

| 文档 | 内容 |
|---|---|
| [RISK.md](docs/RISK.md) | 风险会诊、指挥中心、编排与选股 |
| [BACKTEST.md](docs/BACKTEST.md) | 回测方法与限制 |
| [AGENTIC.md](docs/AGENTIC.md) | Pydantic AI 引擎 |
| [TESTING.md](docs/TESTING.md) | 测试、CI 与 Agent 评测 |
| [AGENTIC_TESTING.md](docs/AGENTIC_TESTING.md) | 离线测试工具 |
| [LIVE.md](docs/LIVE.md) | 每日量化运行 |
| [RAG_TODO.md](docs/RAG_TODO.md) | 财报检索的方案与评测 |
| [AUTH.md](docs/AUTH.md) | 接口鉴权 |
| [DEMO.md](DEMO.md) | 演示手册 |
| [Agent.md](Agent.md) | 开发记录 |

## 贡献者

感谢以下成员的贡献（[图标说明](https://allcontributors.org/docs/en/emoji-key)）：

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="20%"><a href="https://github.com/Mr-coldskin7"><img src="https://avatars.githubusercontent.com/u/111859200?v=4&s=80" width="80px;" alt="LEE_SAN_YEE"/><br /><sub><b>LEE_SAN_YEE</b></sub></a><br /><a href="https://github.com/Mr-coldskin7/FinGent/commits?author=Mr-coldskin7" title="Code">💻</a> <a href="https://github.com/Mr-coldskin7/FinGent/commits?author=Mr-coldskin7" title="Documentation">📖</a> <a href="#ideas-Mr-coldskin7" title="Ideas, Planning, & Feedback">🤔</a> <a href="https://github.com/Mr-coldskin7/FinGent/commits?author=Mr-coldskin7" title="Tests">⚠️</a> <a href="#projectManagement-Mr-coldskin7" title="Project Management">📆</a></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/XOganesson"><img src="https://avatars.githubusercontent.com/u/145896302?v=4&s=80" width="80px;" alt="XOganesson"/><br /><sub><b>XOganesson</b></sub></a><br /><a href="https://github.com/Mr-coldskin7/FinGent/commits?author=XOganesson" title="Code">💻</a> <a href="https://github.com/Mr-coldskin7/FinGent/commits?author=XOganesson" title="Tests">⚠️</a></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/FuNKXx"><img src="https://avatars.githubusercontent.com/u/270288828?v=4&s=80" width="80px;" alt="FuNKXx"/><br /><sub><b>FuNKXx</b></sub></a><br /><a href="https://github.com/Mr-coldskin7/FinGent/commits?author=FuNKXx" title="Code">💻</a> <a href="#design-FuNKXx" title="Design">🎨</a> <a href="https://github.com/Mr-coldskin7/FinGent/commits?author=FuNKXx" title="Tests">⚠️</a></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/Quitzera77"><img src="https://avatars.githubusercontent.com/u/86177439?v=4&s=80" width="80px;" alt="Tequila Kk"/><br /><sub><b>Tequila Kk</b></sub></a><br /><a href="https://github.com/Mr-coldskin7/FinGent/commits?author=Quitzera77" title="Documentation">📖</a> <a href="#content-Quitzera77" title="Content">🖋</a></td>
      <td align="center" valign="top" width="20%"><a href="https://github.com/adnalung-del"><img src="https://avatars.githubusercontent.com/u/330254839?v=4&s=80" width="80px;" alt="adnalung-del"/><br /><sub><b>adnalung-del</b></sub></a><br /><a href="https://github.com/Mr-coldskin7/FinGent/commits?author=adnalung-del" title="Code">💻</a> <a href="#data-adnalung-del" title="Data">🔣</a> <a href="https://github.com/Mr-coldskin7/FinGent/commits?author=adnalung-del" title="Tests">⚠️</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

本项目遵循 [All Contributors](https://github.com/all-contributors/all-contributors) 规范，欢迎任何形式的贡献。

## 许可

仓库目前没有附带开源许可证，使用或分发代码前请先联系作者。

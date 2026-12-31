# FinGent

**English** | [简体中文](README.zh-CN.md)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.0-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-0.133-009688?logo=fastapi&logoColor=white)
![Vue 3](https://img.shields.io/badge/Vue-3-4FC08D?logo=vuedotjs&logoColor=white)

FinGent is a multi-agent system for financial analysis and risk monitoring. It checks portfolio holdings against prices, filings, macro data and news. When something looks unusual, several analyst agents review it and produce a risk alert with evidence, which a person then confirms.

> **Disclaimer**: This project is for study and research. Its output is not investment advice.

The web interface and most of the detailed documentation are in Chinese.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Configuration](#configuration)
- [Agents](#agents)
- [API](#api)
- [Project structure](#project-structure)
- [Development](#development)
- [Known limitations](#known-limitations)
- [Documentation](#documentation)
- [Contributors](#contributors)
- [License](#license)

## Features

| Feature | Description |
|---|---|
| Sentinel | Monitors price and volume anomalies, SEC filings, the macro calendar and news. Sends alerts to Feishu and WeCom, and resumes after an interruption |
| Risk consultation | Agents analyse in parallel, debate when they disagree, and run stress tests. Fixed rules set the risk level, not the model |
| Risk command centre | Watch a consultation live in the browser, confirm or ignore alerts, and replay past events |
| Agent studio | Connect agents on a canvas to set their order, and create your own |
| Stock picking | Agents scan a stock universe, nominate the most interesting one and analyse it (US and Hong Kong) |
| Backtesting | Code strategies or agents, with look-ahead data blocked and trades filled at the next open |
| Filing search | Searches original SEC 10-K text and cites numbered evidence |
| Memory and feedback | Adjusts agent weights using user feedback and later market moves |

## How it works

```mermaid
flowchart LR
    A[Prices / filings<br/>macro / news] --> B[Sentinel detects anomalies]
    U[User question<br/>or pasted news] --> C
    B --> C[Agents analyse in parallel]
    C --> D{Opposing views?}
    D -- Yes --> E[Bull vs bear debate]
    D -- No --> F[Weighted vote]
    E --> F
    F --> G[Stress tests<br/>rule-based rating]
    G --> H[Risk alert]
    H --> I[Human confirmation]
    H --> J[Feishu / WeCom]
```

The backend uses FastAPI, LangGraph runs the consultation workflow, and the frontend uses Vue 3. An optional Pydantic AI engine lets a lead agent plan the tasks itself; see [docs/AGENTIC.md](docs/AGENTIC.md).

## Quick start

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and Node.js (20.x from 20.19, or 22.12 and later).

```bash
# 1. Get the code and install dependencies
git clone https://github.com/Mr-coldskin7/FinGent.git
cd FinGent
uv sync
npm --prefix Frontend ci

# 2. Configure: QIANWEN_API_KEY is the only required value
cp .env.example .env

# 3. Start the backend
uv run uvicorn api_server:app --port 8000

# 4. In another terminal, start the frontend
npm --prefix Frontend run dev
```

Open <http://localhost:5173>. The API reference is at <http://localhost:8000/docs>.

Create an account on first use. Its data stays in the local database.

## Usage

### Web

| Page | Purpose |
|---|---|
| 智能对话 (Chat) | Ask questions in natural language, such as "Analyse AAPL" |
| 市场动态 (Markets) | Financial news, quotes and macro data in one place; news can be pushed |
| 我的 (Mine) | Your stocks, topics you follow and starred items; choose per stock what the agents may know and what the risk centre checks |
| 风险指挥中心 (Risk command centre) | Import tables, feeds or messages from internal systems, start a consultation, then handle the alert |
| Agent 编排 (Agent studio) | Design agents and workflows, or import a local skill as an agent |
| 运行记录 (Runs) | Replay every step of a past question or consultation; saving can be switched off |
| 回测 (Backtest) | Run backtests, and add your own strategies, in plain words or in a form |
| 评测, 规则 (Evaluation, Rules) | View reliability reports and manage rules learned from feedback |

### Command line

```bash
# Chat
uv run python main.py "Is AAPL worth buying?"

# Sentinel: check once, log alerts without sending them
uv run python -m Sentinel.runner --once --enable-all --dry-run-push

# Sentinel: keep checking, with LLM consultations (uses model credits)
uv run python -m Sentinel.runner --watch --enable-all --use-risk-brain

# Run a risk consultation on a sample event
uv run python -m Risk.consult Risk/examples/demo_event.json

# Screen stocks
uv run python -m Screener --preset momentum --market US --limit 5

# Backtest
uv run python backtest_cli.py --symbol NVDA --start 2021-01-01 --strategy ma_cross
```

By default the Sentinel writes alerts from rules; it calls the LLM only with `--use-risk-brain`. The monitored holdings are in [`config/portfolios.yaml`](config/portfolios.yaml). The portfolios in this repository are examples.

### Filing search (optional)

Install and start [Ollama](https://ollama.com/) first.

```bash
uv sync --group rag
ollama pull bge-m3                  # about 1.2 GB
uv run python -m RAG.sec_corpus     # download 10-K filings
uv run python -m RAG.build_index    # build the index
```

## Configuration

Set these on the Settings page or in `.env`. The page writes to `.env`; keys can be written there but not read back. The table covers the common ones; see [`.env.example`](.env.example) for the full list.

| Variable | Default | Description |
|---|---|---|
| `QIANWEN_API_KEY` | None, required | LLM API key |
| `MODEL_BASE_URL` | Alibaba Cloud Model Studio | Any OpenAI-compatible endpoint |
| `MODEL_NAME` | `qwen-max` | Model name |
| `BOCHA_API_KEY` | None | News search. Without it, consultations have no news evidence |
| `SEC_USER_AGENT` | See the example file | Contact details sent to the SEC. Replace with your own |
| `FEISHU_WEBHOOK_URL`, `WECOM_WEBHOOK_URL` | None | Alert channels. Without any channel, alerts are only logged |
| `SMTP_USER`, `SMTP_PASSWORD`, `PUSH_EMAIL_TO` | None | Email channel: sender, authorisation code, recipients |
| `FINGENT_RISK_PANEL` | See the example file | Agents used for single-stock consultations |
| `FINGENT_ENGINE` | `langgraph` | Chat engine; `agentic` is the alternative |
| `FINGENT_CHECKPOINTER` | `memory` | Conversation state: `memory` is lost on restart, `sqlite` is a local file, `redis` needs a server |
| `FINGENT_DATABASE_URL` | Local SQLite, `memory/history.db` | Where chats and backtests are kept. For MySQL, run `uv sync --group mysql` and use `mysql+pymysql://user@host:3306/fingent?charset=utf8mb4`. A password goes after the user name, separated by a colon |
| `FINGENT_API_TOKEN` | None | Access token. Without it, protected endpoints accept local requests only |

## Agents

| Name | Role |
|---|---|
| `technical-nerd` | Technicals: price and volume |
| `morefit` | Fundamentals: financial statements and valuation |
| `risk-manager` | Risk: volatility, drawdown and position size |
| `sentiment-analyzer` | Sentiment: news and market mood |
| `anomaly-attribution` | Attribution: why the price moved |
| `macro-analyst` | Macro: CPI, interest rates and similar events |
| `tiktok-auntie` | Retail investor view, an example of a custom agent |

Each agent is defined in `LLM/skills/<name>/SKILL.md`. You can create new ones on the Agent studio page.

## API

| Method | Path | Description |
|---|---|---|
| POST | `/api/v1/chat`, `/api/v1/chat-stream` | Chat analysis; the second streams progress |
| POST | `/api/v1/risk/analyze` | Risk consultation for a batch of events |
| GET | `/api/v1/risk/scan` | Check portfolio holdings |
| POST | `/api/v1/risk/stream` | Consult on one event and stream the process |
| GET | `/api/v1/alerts`, `/api/v1/alerts/{id}` | Alert list and details |
| POST | `/api/v1/alerts/{id}/confirm`, `/ignore` | Confirm or ignore an alert |
| GET | `/api/v1/sentinel/status` | Sentinel status |
| Various | `/api/v1/studio/*` | Agents and workflows |
| GET | `/api/v1/market` | Market quotes |
| POST | `/api/v1/backtest-stream` | Run a backtest and stream results |

All `/api/v1` endpoints are protected except market quotes, evaluation results and backtest charts. See [docs/AUTH.md](docs/AUTH.md).

## Project structure

```
FinGent/
├── api_server.py      Backend entry point
├── main.py            Command-line chat
├── backtest_cli.py    Command-line backtests
├── config.py          Reads .env
├── config/            Sample portfolios, stock universe, macro calendar
├── LLM/               Consultation workflow, agents, tools, studio
├── Risk/              Risk rating, debate, stress tests, reports
├── Sentinel/          Anomaly, filing and news monitoring, alerts, replay export
├── Screener/          Stock screening
├── Trade/             Backtest engine
├── Quant/             Features, signals and risk calculations
├── Live/, Journal/    Daily quant run and decision log
├── Data/              Market and financial data, cache, memory
├── RAG/               Filing search
├── Eval/              Reliability and retrieval evaluation
├── routers/           Alert endpoints
├── devtools/          Offline checks
├── Frontend/          Web interface
├── Test/              Backend tests
└── docs/              Detailed documentation
```

## Development

```bash
uv sync --group rag                     # needed for tests and type checks
uv run pytest -q                        # backend tests
uv run python -m devtools.cli check     # offline checks, no model calls
uvx ruff format . && uvx ruff check .   # formatting and linting

cd Frontend
npm test                                # frontend tests
npm run build                           # type check and build
```

Make sure all of these pass before you commit. Never commit `.env`, real holdings or keys.

### Tests and agent evaluation

```bash
scripts/sandbox.sh                      # backend tests and offline evaluation in a Docker sandbox
uv run python -m Eval.agent run         # offline agent evaluation, compared with the baseline
```

The agent evaluation gives both engines the same 14 tasks with fixed tool results: tool choice, tool failures, routing, output format and filing citations. CI runs the offline layer with a scripted model. The real-model layer costs money and is started by hand; its baseline has not been recorded yet. See [docs/TESTING.md](docs/TESTING.md) (Chinese).

## Known limitations

- The risk rating thresholds have not been calibrated against labelled samples.
- Stock picking does not cover mainland China A-shares, and Hong Kong stocks have no financial statements.
- In historical backtests, the model may have seen the period during training. See [docs/BACKTEST.md](docs/BACKTEST.md).
- There is one shared access token, with no user accounts or rate limiting. Do not expose the service directly to the internet.

## Documentation

These documents are in Chinese.

| Document | Contents |
|---|---|
| [RISK.md](docs/RISK.md) | Risk consultation, command centre, agent studio and stock picking |
| [BACKTEST.md](docs/BACKTEST.md) | Backtest method and limits |
| [AGENTIC.md](docs/AGENTIC.md) | Pydantic AI engine |
| [TESTING.md](docs/TESTING.md) | Tests, CI and agent evaluation |
| [AGENTIC_TESTING.md](docs/AGENTIC_TESTING.md) | Offline test tools |
| [LIVE.md](docs/LIVE.md) | Daily quant run |
| [RAG_TODO.md](docs/RAG_TODO.md) | Filing search design and evaluation |
| [AUTH.md](docs/AUTH.md) | API authentication |
| [DEMO.md](DEMO.md) | Demo guide |
| [Agent.md](Agent.md) | Development log |

## Contributors

Thanks to these people ([emoji key](https://allcontributors.org/docs/en/emoji-key)):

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

This project follows the [All Contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind are welcome.

## License

This repository does not include an open-source license yet. Contact the author before using or distributing the code.

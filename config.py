"""
FinGent 统一配置管理
所有环境变量集中在这里，通过 Settings 单例访问。
支持运行时动态切换模型配置（ModelConfig）。
"""

import os
from datetime import date
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, asdict
from pydantic_settings import BaseSettings
from pydantic import Field


# Tests and the offline demo point this somewhere else, so they never touch the real file.
ENV_FILE = os.getenv("FINGENT_ENV_FILE") or str(
    Path(__file__).resolve().parent / ".env"
)
DEFAULT_RISK_PANEL = (
    "anomaly-attribution,technical-nerd,morefit,sentiment-analyzer,risk-manager"
)
DEFAULT_MACRO_PANEL = (
    "macro-analyst,anomaly-attribution,sentiment-analyzer,risk-manager"
)


@dataclass
class ModelConfig:
    """LLM 模型配置 — 运行时可动态修改"""

    api_key: str = ""
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model_name: str = "qwen-max"
    temperature: float = 0.5

    def masked_api_key(self) -> str:
        """返回脱敏的 API Key（如 sk-***1234）"""
        if not self.api_key or len(self.api_key) < 8:
            return "***"
        return f"{self.api_key[:3]}***{self.api_key[-4:]}"

    def to_dict(self, mask_key: bool = True) -> dict:
        """转为字典，可选脱敏 api_key"""
        d = asdict(self)
        if mask_key:
            d["api_key"] = self.masked_api_key()
        return d


# ── 预设提供商 ────────────────────────────────────────────────────────
MODEL_PRESETS: dict[str, dict] = {
    "DashScope (通义千问)": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model_name": "qwen-max",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model_name": "gpt-4o",
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "model_name": "deepseek-chat",
    },
    "Ollama (本地)": {
        "base_url": "http://localhost:11434/v1",
        "model_name": "qwen2.5:7b",
    },
    "Moonshot (月之暗面)": {
        "base_url": "https://api.moonshot.cn/v1",
        "model_name": "moonshot-v1-128k",
    },
}


class Settings(BaseSettings):
    """FinGent 全局配置 — 从 .env 文件和环境变量自动加载"""

    # ── LLM ──────────────────────────────────────────────────────────
    qianwen_api_key: str = Field(default="", alias="QIANWEN_API_KEY")
    model_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="MODEL_BASE_URL",
    )
    model_name: str = Field(default="qwen-max", alias="MODEL_NAME")
    model_temperature: float = Field(default=0.5, alias="MODEL_TEMPERATURE")

    # ── 数据源 API Keys ──────────────────────────────────────────────
    fmp_api_key: str = Field(default="", alias="FMP_API_KEY")
    tiingo_api_key: str = Field(default="", alias="TIINGO_API_KEY")
    bocha_api_key: str = Field(default="", alias="BOCHA_API_KEY")

    # ── 存储 ─────────────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")

    # ── 缓存 ─────────────────────────────────────────────────────────
    # memory: 仅 L1 进程内缓存（默认）；redis: 额外连接 REDIS_URL 作 L2。
    # REDIS_URL 仍服务 checkpointer 等其它组件，与本开关无关。
    cache_backend: str = Field(default="memory", alias="CACHE_BACKEND")
    cache_default_ttl: int = Field(default=300, alias="CACHE_DEFAULT_TTL")
    cache_redis_ttl: int = Field(default=600, alias="CACHE_REDIS_TTL")

    # ── 投票阈值 ─────────────────────────────────────────────────────
    vote_strong_threshold: float = Field(default=0.75, alias="VOTE_STRONG_THRESHOLD")
    vote_majority_threshold: float = Field(default=0.4, alias="VOTE_MAJORITY_THRESHOLD")
    vote_reduce_threshold: float = Field(default=0.4, alias="VOTE_REDUCE_THRESHOLD")

    # ── 风险会诊 ─────────────────────────────────────────────────────
    # Default roles for an event consultation, comma separated. Any registered role works,
    # including custom ones (LLM/skills/<name>/SKILL.md); a request's `agents` overrides it.
    risk_panel: str = Field(
        default=DEFAULT_RISK_PANEL,
        alias="FINGENT_RISK_PANEL",
    )
    # Roles for an event that names no stock (CPI, rate decision ...).
    macro_panel: str = Field(
        default=DEFAULT_MACRO_PANEL,
        alias="FINGENT_MACRO_PANEL",
    )
    # Bull / bear debate when the roles of an event consultation disagree (5 model calls).
    risk_debate: bool = Field(default=True, alias="FINGENT_RISK_DEBATE")
    # LangGraph: per-role timeout. Below the callers' 300s limit, so one slow role degrades
    # to HOLD instead of losing the whole run.
    agent_timeout_s: float = Field(default=180.0, alias="FINGENT_AGENT_TIMEOUT_S")

    # ── 编排引擎 ─────────────────────────────────────────────────────
    # langgraph: 固定拓扑的 LangGraph 版（默认）；agentic: Pydantic AI 主 agent 自主规划任务图。
    # 单次请求可用 ChatRequest.engine 覆盖。
    fingent_engine: str = Field(default="langgraph", alias="FINGENT_ENGINE")
    # agentic 版：主 agent 自创的角色是否落盘为 LLM/skills/<name>/SKILL.md
    agentic_persist_skills: bool = Field(
        default=True, alias="FINGENT_AGENTIC_PERSIST_SKILLS"
    )
    # agentic 版：任务图里同时运行的子 agent 上限
    agentic_max_concurrency: int = Field(
        default=4, alias="FINGENT_AGENTIC_MAX_CONCURRENCY"
    )
    # agentic 版：是否保留模型的推理过程（thinking / CoT）。默认开：推理过程是判断结论是否
    # 靠谱的重要依据。代价是慢——实测一次多 agent 分析约 2/3 的输出 token 是推理，耗时约翻倍；
    # 只想要速度（如演示）时可设为 false。关闭目前只对 deepseek 系列模型生效。
    agentic_thinking: bool = Field(default=True, alias="FINGENT_AGENTIC_THINKING")
    # agentic: run-level time budget in seconds. Sub-agent timeouts are clamped to what is left
    # and no re-dispatch happens when it runs low. Keep it below the callers' hard timeout
    # (api_server / Eval use 300s) so the run can still return a partial conclusion.
    agentic_time_budget_s: float = Field(
        default=270.0, alias="FINGENT_AGENTIC_TIME_BUDGET_S"
    )

    # ── 服务器 ───────────────────────────────────────────────────────
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173", alias="CORS_ORIGINS"
    )
    # 访问令牌：非空时所有受保护 /api/v1 接口必须携带 Authorization: Bearer <token>。
    # 为空时仅允许本机回环地址访问受保护接口（见 api_auth.py）。
    api_token: str = Field(default="", alias="FINGENT_API_TOKEN")
    # 每个人用自己的账号登录；关掉后所有请求共用一份数据（脚本与 fake 后端使用）。
    require_login: bool = Field(default=True, alias="FINGENT_REQUIRE_LOGIN")

    # ── RAG（财报检索）──────────────────────────────────────────────
    # 嵌入走本地 Ollama；选型依据见 docs/RAG_TODO.md（bge-m3 中英文均可命中）
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="OLLAMA_BASE_URL"
    )
    rag_embed_model: str = Field(default="bge-m3", alias="RAG_EMBED_MODEL")
    # SEC 要求 User-Agent 带联系方式
    sec_user_agent: str = Field(
        default="FinGent Research contact@example.com", alias="SEC_USER_AGENT"
    )

    # ── 回测 ─────────────────────────────────────────────────────────
    backtest_max_concurrent: int = Field(default=5, alias="BACKTEST_MAX_CONCURRENT")
    backtest_timeout: int = Field(default=7200, alias="BACKTEST_TIMEOUT")

    model_config = {
        "env_file": ENV_FILE,
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "populate_by_name": True,
    }

    @property
    def cors_origins_list(self) -> list[str]:
        """将逗号分隔的 CORS origins 字符串转为列表"""
        if self.cors_origins == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",")]


# 全局单例
_settings: Optional[Settings] = None
_runtime_model_config: Optional[ModelConfig] = None


def get_settings() -> Settings:
    """获取全局配置单例"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload_settings() -> Settings:
    """Re-read the environment into the shared object: modules hold references to it."""
    current, fresh = get_settings(), Settings()
    for name in Settings.model_fields:
        setattr(current, name, getattr(fresh, name))
    return current


def get_model_config() -> ModelConfig:
    """获取当前模型配置（运行时 > Settings 默认值）"""
    global _runtime_model_config
    if _runtime_model_config is not None:
        return _runtime_model_config
    s = get_settings()
    return ModelConfig(
        api_key=s.qianwen_api_key,
        base_url=s.model_base_url,
        model_name=s.model_name,
        temperature=s.model_temperature,
    )


def update_model_config(config: ModelConfig) -> ModelConfig:
    """更新运行时模型配置"""
    global _runtime_model_config
    _runtime_model_config = config
    return _runtime_model_config


def reset_model_config() -> ModelConfig:
    """重置为 .env 默认配置"""
    global _runtime_model_config
    _runtime_model_config = None
    return get_model_config()


# ── 回测 v2 ───────────────────────────────────────────────────────────
class BacktestSettings(BaseSettings):
    """Settings of Trade/ that the global Settings above does not cover."""

    # Model name -> last day its training data may cover (YYYY-MM-DD), as JSON, e.g.
    # {"some-model": "2025-06-30"}. A model that is not listed counts as contaminated everywhere.
    model_cutoffs: dict[str, date] = Field(
        default_factory=dict, alias="BACKTEST_MODEL_CUTOFFS"
    )
    # One JSON file per agent decision; .cache/ is git-ignored.
    cache_dir: str = Field(default=".cache/backtest", alias="BACKTEST_CACHE_DIR")
    # Hard cap on model calls per agent backtest: default, and the most a request may ask for.
    max_model_calls: int = Field(default=800, alias="BACKTEST_MAX_MODEL_CALLS")
    max_model_calls_limit: int = Field(
        default=5000, alias="BACKTEST_MAX_MODEL_CALLS_LIMIT"
    )

    model_config = {
        "env_file": ENV_FILE,
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "populate_by_name": True,
    }


def get_backtest_settings() -> BacktestSettings:
    return BacktestSettings()

"""FinGent agentic 版（Pydantic AI）：主 agent 自主规划任务图并派发子 agent，不依赖 LangGraph 编排。"""

from LLM.agentic.runner import AgenticRunner, assemble_agentic_runner

__all__ = ["AgenticRunner", "assemble_agentic_runner"]

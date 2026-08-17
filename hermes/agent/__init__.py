"""Model-driven narrative layer over the deterministic analysis.

The backend is pluggable: NousResearch Hermes (default) or Anthropic Claude.
Neither the tools nor the analysis layer know which one is running.
"""

from .backends import BACKENDS, BackendError, LLMBackend, build_backend
from .runner import Agent, AgentError, ask_once
from .tools import TOOLS, dispatch, tool_schemas

__all__ = [
    "BACKENDS",
    "Agent",
    "AgentError",
    "BackendError",
    "LLMBackend",
    "TOOLS",
    "ask_once",
    "build_backend",
    "dispatch",
    "tool_schemas",
]

"""Backend registry.

`build_backend` is the only thing the rest of the codebase needs — it reads the
config, picks a provider, and returns something satisfying `LLMBackend`.
"""

from __future__ import annotations

import os

from ...config import AgentConfig, Config
from .base import (
    BackendError,
    Completion,
    LLMBackend,
    Message,
    ToolCall,
    ToolResult,
)

BACKENDS = ("hermes", "claude")


def build_backend(config: Config) -> LLMBackend:
    """Construct the configured backend, or raise BackendError with a fix."""
    agent: AgentConfig = config.agent
    choice = (agent.backend or "hermes").lower()

    if choice == "hermes":
        from .nous import NousHermesBackend

        settings = agent.hermes
        api_key = os.getenv(settings.api_key_env) if settings.api_key_env else None
        return NousHermesBackend(
            base_url=settings.base_url,
            model=settings.model,
            api_key=api_key,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            native_tools=settings.native_tools,
            request_timeout=settings.request_timeout,
            reasoning=settings.reasoning,
        )

    if choice == "claude":
        from .claude import ClaudeBackend

        settings = agent.claude
        if not config.anthropic_api_key:
            raise BackendError(
                "agent.backend is 'claude' but ANTHROPIC_API_KEY is not set. "
                "Either set it in .env, or set agent.backend to 'hermes'."
            )
        return ClaudeBackend(
            api_key=config.anthropic_api_key,
            model=settings.model,
            effort=settings.effort,
            max_tokens=settings.max_tokens,
            show_thinking=agent.show_thinking,
        )

    raise BackendError(
        f"unknown agent.backend {choice!r} — expected one of {', '.join(BACKENDS)}"
    )


__all__ = [
    "BACKENDS",
    "BackendError",
    "Completion",
    "LLMBackend",
    "Message",
    "ToolCall",
    "ToolResult",
    "build_backend",
]

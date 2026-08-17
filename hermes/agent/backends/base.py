"""Backend-neutral conversation types.

The agent loop is written against these, so swapping the model provider does not
touch the loop, the tools, or the analysis layer. Each backend renders this
neutral history into its own wire format.

Why a neutral history rather than passing provider objects around: Anthropic
returns structured `tool_use` blocks, Hermes writes `<tool_call>` JSON inside
ChatML text. Those have no common representation on the wire, but they carry the
same information — a name and an argument dict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    """A request from the model to run one tool."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class Message:
    """One turn of neutral history.

    `raw` holds the provider's native representation when there is one. Anthropic
    requires thinking blocks to be echoed back byte-identical, so a backend that
    has them keeps them here rather than losing them in translation.
    """

    role: str  # "user" | "assistant" | "tool"
    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    raw: Any = None


@dataclass
class Completion:
    """What a backend returns for one request."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None
    stop_reason: str = "end_turn"
    raw: Any = None

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


class BackendError(RuntimeError):
    """Backend could not be constructed or the provider rejected the request."""


class LLMBackend(Protocol):
    """What the agent loop needs from a model provider."""

    name: str

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None = None,
    ) -> Completion:
        """One request. Tools are JSON-schema dicts as defined in agent/tools.py."""
        ...

    async def aclose(self) -> None:
        ...

    def describe(self) -> str:
        """Human-readable identity for `hermes doctor`."""
        ...

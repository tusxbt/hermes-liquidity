"""Anthropic Claude backend.

Kept alongside the Hermes backend so the same evidence can be run through either
model — useful when a tool-selection or judgement failure needs to be attributed
to the model rather than to the data.
"""

from __future__ import annotations

import logging
from typing import Any

from .base import BackendError, Completion, Message, ToolCall, ToolResult

log = logging.getLogger("hermes.backend.claude")


class ClaudeBackend:
    name = "claude"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-opus-5",
        effort: str = "high",
        max_tokens: int = 32_000,
        show_thinking: bool = False,
    ):
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise BackendError("the `anthropic` package is not installed") from exc

        if not api_key:
            raise BackendError("ANTHROPIC_API_KEY is not set")

        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.show_thinking = show_thinking
        self._client = AsyncAnthropic(api_key=api_key)

    async def aclose(self) -> None:
        await self._client.close()

    def describe(self) -> str:
        return f"{self.model} (Anthropic, effort {self.effort})"

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None = None,
    ) -> Completion:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            # Tools render before system, so one breakpoint on the last system
            # block caches the whole stable prefix.
            "system": [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": self._render(messages),
            "output_config": {"effort": self.effort},
            "thinking": {
                "type": "adaptive",
                "display": "summarized" if self.show_thinking else "omitted",
            },
        }
        if tools:
            kwargs["tools"] = tools

        # Streaming: with max_tokens in the tens of thousands a non-streaming
        # request risks an HTTP timeout.
        async with self._client.messages.stream(**kwargs) as stream:
            response = await stream.get_final_message()

        return self._parse(response)

    def _render(self, messages: list[Message]) -> list[dict[str, Any]]:
        rendered: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "user":
                rendered.append({"role": "user", "content": message.text or ""})

            elif message.role == "assistant":
                # Thinking blocks must be echoed back byte-identical, so replay
                # the provider's own content blocks rather than rebuilding them.
                if message.raw is not None:
                    rendered.append({"role": "assistant", "content": message.raw})
                else:
                    rendered.append({"role": "assistant", "content": message.text or ""})

            elif message.role == "tool":
                blocks: list[dict[str, Any]] = []
                for result in message.tool_results:
                    block: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": result.call_id,
                        "content": result.content,
                    }
                    if result.is_error:
                        block["is_error"] = True
                    blocks.append(block)
                # All results for one assistant turn go back in a single user
                # message — splitting them trains the model out of parallel calls.
                rendered.append({"role": "user", "content": blocks})
        return rendered

    def _parse(self, response: Any) -> Completion:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        for block in response.content:
            block_type = getattr(block, "type", None)
            if block_type == "text":
                text_parts.append(block.text)
            elif block_type == "thinking":
                thinking = getattr(block, "thinking", "") or ""
                if thinking:
                    reasoning_parts.append(thinking)
            elif block_type == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, arguments=dict(block.input or {}))
                )

        stop_reason = response.stop_reason or "end_turn"
        if stop_reason == "refusal":
            category = getattr(getattr(response, "stop_details", None), "category", None)
            text_parts.append(
                "The request was declined by a safety classifier"
                + (f" (category: {category})" if category else "")
                + ". Rephrasing around the specific onchain question usually helps."
            )

        return Completion(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            reasoning="\n".join(reasoning_parts) or None,
            stop_reason=stop_reason,
            raw=response.content,
        )


__all__ = ["ClaudeBackend", "Message", "ToolResult"]

"""The agent loop.

A manual loop rather than the SDK tool runner, for two reasons: the tools are
async and share one Hermes context, and the CLI renders each tool call live as
it happens. Both are easier to own directly than to hook.

Streaming is used throughout — with max_tokens in the tens of thousands, a
non-streaming request risks an HTTP timeout.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

from anthropic import AsyncAnthropic

from ..config import AgentConfig, Config
from ..context import Hermes
from .prompts import ALERT_SYSTEM, SYSTEM
from .tools import dispatch, tool_schemas

log = logging.getLogger("hermes.agent")

# Called as (tool_name, arguments) before each tool runs, and (tool_name, None)
# after it finishes — the CLI uses this to show progress.
ProgressHook = Callable[[str, dict[str, Any] | None], None]


class AgentError(RuntimeError):
    pass


class Agent:
    def __init__(self, hermes: Hermes, *, on_tool: ProgressHook | None = None):
        config: Config = hermes.config
        if not config.anthropic_api_key:
            raise AgentError("ANTHROPIC_API_KEY is not set — the agent cannot run.")
        self.hermes = hermes
        self.settings: AgentConfig = config.agent
        self.client = AsyncAnthropic(api_key=config.anthropic_api_key)
        self.on_tool = on_tool
        self.messages: list[dict[str, Any]] = []

    # --- public API ---------------------------------------------------------

    async def ask(self, question: str) -> str:
        """Run one question to completion, keeping conversation history."""
        self.messages.append({"role": "user", "content": question})
        return await self._run(system=SYSTEM, tools=tool_schemas())

    async def write_alert(self, evidence: dict[str, Any]) -> str:
        """One-shot, no tools: turn gathered evidence into alert prose."""
        response = await self._create(
            system=ALERT_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": "Evidence:\n" + json.dumps(evidence, indent=2, default=str),
                }
            ],
            tools=None,
            max_tokens=1_024,
        )
        return _text_of(response).strip()

    def reset(self) -> None:
        self.messages = []

    # --- loop --------------------------------------------------------------

    async def _run(self, *, system: str, tools: list[dict[str, Any]]) -> str:
        for _ in range(self.settings.max_iterations):
            response = await self._create(
                system=system, messages=self.messages, tools=tools
            )

            self.messages.append({"role": "assistant", "content": _blocks_of(response)})

            if response.stop_reason == "refusal":
                category = getattr(response.stop_details, "category", None)
                return (
                    "The request was declined by a safety classifier"
                    + (f" (category: {category})" if category else "")
                    + ". Rephrasing around the specific onchain question usually helps."
                )

            # Server-side tool loop paused; re-send to let it continue.
            if response.stop_reason == "pause_turn":
                continue

            tool_uses = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            if not tool_uses:
                return _text_of(response).strip()

            results = await self._run_tools(tool_uses)
            # All results for one assistant turn go back in a single user
            # message — splitting them trains the model out of parallel calls.
            self.messages.append({"role": "user", "content": results})

        return (
            "Stopped after "
            f"{self.settings.max_iterations} tool rounds without reaching a conclusion. "
            "Try narrowing the question to one token or wallet."
        )

    async def _run_tools(self, tool_uses: list[Any]) -> list[dict[str, Any]]:
        async def run_one(block: Any) -> dict[str, Any]:
            args = dict(block.input or {})
            if self.on_tool:
                self.on_tool(block.name, args)
            result, is_error = await dispatch(self.hermes, block.name, args)
            if self.on_tool:
                self.on_tool(block.name, None)
            payload: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result, default=str),
            }
            if is_error:
                payload["is_error"] = True
            return payload

        # Claude may request several tools at once; honour that by running them
        # concurrently. Order is preserved so ids line up with the request.
        return await asyncio.gather(*(run_one(b) for b in tool_uses))

    async def _create(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.settings.model,
            "max_tokens": max_tokens or self.settings.max_tokens,
            # Tools render before system, so one breakpoint on the last system
            # block caches the whole stable prefix.
            "system": [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ],
            "messages": messages,
            "output_config": {"effort": self.settings.effort},
            "thinking": {
                "type": "adaptive",
                "display": "summarized" if self.settings.show_thinking else "omitted",
            },
        }
        if tools:
            kwargs["tools"] = tools

        async with self.client.messages.stream(**kwargs) as stream:
            return await stream.get_final_message()


def _blocks_of(response: Any) -> list[Any]:
    """Echo the assistant turn back verbatim.

    Thinking blocks must be passed through unmodified when continuing on the
    same model, so this returns the raw content rather than reconstructing it.
    """
    return response.content


def _text_of(response: Any) -> str:
    return "\n".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )


async def ask_once(hermes: Hermes, question: str, *, on_tool: ProgressHook | None = None) -> str:
    agent = Agent(hermes, on_tool=on_tool)
    return await agent.ask(question)

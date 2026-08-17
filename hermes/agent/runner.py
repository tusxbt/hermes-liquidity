"""The agent loop — backend-agnostic.

Nothing here knows which model is answering. The loop asks the backend for a
completion, runs whatever tools it asked for, feeds the results back, and repeats
until the model stops calling tools. Provider differences live entirely in
`backends/`.

A manual loop rather than an SDK helper: the tools are async and share one Hermes
context, the CLI renders each call live, and one of the two backends is a raw
HTTP endpoint with no SDK at all.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

from ..config import Config
from ..context import Hermes
from .backends import BackendError, LLMBackend, Message, ToolResult, build_backend
from .prompts import ALERT_SYSTEM, HERMES_SYSTEM, SYSTEM
from .tools import TOOLS, dispatch, tool_schemas

log = logging.getLogger("hermes.agent")

# Called as (tool_name, arguments) before each tool runs, and (tool_name, None)
# after it finishes — the CLI uses this to show progress.
ProgressHook = Callable[[str, dict[str, Any] | None], None]

# An open-weight model sometimes emits a plausible-looking name for a tool that
# does not exist. Telling it the real names recovers the turn.
UNKNOWN_TOOL_HINT = "Available tools: " + ", ".join(sorted(TOOLS))


class AgentError(RuntimeError):
    pass


class Agent:
    def __init__(
        self,
        hermes: Hermes,
        *,
        on_tool: ProgressHook | None = None,
        backend: LLMBackend | None = None,
    ):
        config: Config = hermes.config
        self.hermes = hermes
        self.settings = config.agent
        self.on_tool = on_tool
        try:
            self.backend = backend or build_backend(config)
        except BackendError as exc:
            raise AgentError(str(exc)) from exc
        self.messages: list[Message] = []

    # --- public API ---------------------------------------------------------

    @property
    def system_prompt(self) -> str:
        """Each backend gets the prompt written for it — see prompts.py."""
        return HERMES_SYSTEM if self.backend.name == "hermes" else SYSTEM

    async def ask(self, question: str) -> str:
        """Run one question to completion, keeping conversation history."""
        self.messages.append(Message(role="user", text=question))
        return await self._run()

    async def write_alert(self, evidence: dict[str, Any]) -> str:
        """One-shot, no tools: turn gathered evidence into alert prose."""
        completion = await self.backend.complete(
            system=ALERT_SYSTEM,
            messages=[
                Message(
                    role="user",
                    text="Evidence:\n" + json.dumps(evidence, indent=2, default=str),
                )
            ],
            tools=None,
            max_tokens=1_024,
        )
        return completion.text.strip()

    def reset(self) -> None:
        self.messages = []

    async def aclose(self) -> None:
        await self.backend.aclose()

    # --- loop --------------------------------------------------------------

    async def _run(self) -> str:
        schemas = tool_schemas()
        last_text = ""

        for _ in range(self.settings.max_iterations):
            try:
                completion = await self.backend.complete(
                    system=self.system_prompt, messages=self.messages, tools=schemas
                )
            except BackendError as exc:
                raise AgentError(str(exc)) from exc

            self.messages.append(
                Message(
                    role="assistant",
                    text=completion.text,
                    tool_calls=completion.tool_calls,
                    raw=completion.raw,
                )
            )
            if completion.reasoning and self.settings.show_thinking:
                log.info("reasoning: %s", completion.reasoning)
            if completion.text:
                last_text = completion.text

            # Server-side tool loop paused; re-send to let it continue.
            if completion.stop_reason == "pause_turn":
                continue

            if not completion.wants_tools:
                return completion.text.strip() or last_text.strip() or (
                    "The model returned an empty response. If this persists on a "
                    "local endpoint, raise agent.hermes.max_tokens."
                )

            results = await self._run_tools(completion.tool_calls)
            self.messages.append(Message(role="tool", tool_results=results))

        return (
            f"Stopped after {self.settings.max_iterations} tool rounds without reaching a "
            "conclusion. Try narrowing the question to one token or wallet."
            + (f"\n\nLast partial answer:\n{last_text.strip()}" if last_text.strip() else "")
        )

    async def _run_tools(self, tool_calls: list[Any]) -> list[ToolResult]:
        async def run_one(call: Any) -> ToolResult:
            if call.name not in TOOLS:
                log.warning("model asked for unknown tool %r", call.name)
                return ToolResult(
                    call_id=call.id,
                    name=call.name,
                    content=json.dumps(
                        {"error": f"no tool named {call.name!r}", "hint": UNKNOWN_TOOL_HINT}
                    ),
                    is_error=True,
                )

            if self.on_tool:
                self.on_tool(call.name, call.arguments)
            result, is_error = await dispatch(self.hermes, call.name, call.arguments)
            if self.on_tool:
                self.on_tool(call.name, None)

            return ToolResult(
                call_id=call.id,
                name=call.name,
                content=json.dumps(result, default=str),
                is_error=is_error,
            )

        # A model may request several tools at once; honour that by running them
        # concurrently. Order is preserved so ids line up with the request.
        return list(await asyncio.gather(*(run_one(call) for call in tool_calls)))


async def ask_once(hermes: Hermes, question: str, *, on_tool: ProgressHook | None = None) -> str:
    agent = Agent(hermes, on_tool=on_tool)
    try:
        return await agent.ask(question)
    finally:
        await agent.aclose()

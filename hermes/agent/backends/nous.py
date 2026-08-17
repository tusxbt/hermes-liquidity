"""NousResearch Hermes backend, over any OpenAI-compatible endpoint.

Works with vLLM, Ollama, llama.cpp's server, OpenRouter, or Nous's own hosted
API — they all speak `POST /v1/chat/completions`, so the only difference is
`base_url` and the model string.

The awkward part, and the reason this file exists at all: Hermes emits tool calls
as **text**, not as a structured field. A response looks like

    <tool_call>
    {"name": "get_token_report", "arguments": {"token": "BONK"}}
    </tool_call>

Some serving stacks (vLLM with `--tool-call-parser hermes`) parse that for you
and return OpenAI-style `tool_calls`; others hand back the raw text. This backend
handles both, because which one you get depends on how the model is served rather
than on anything the caller controls.

Tolerance is deliberate throughout: an open-weight model will occasionally emit
unbalanced tags, `parameters` instead of `arguments`, or trailing prose after the
JSON. Every one of those is recoverable, and recovering is much better than
failing a turn that was otherwise correct.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

import httpx

from ..prompts import hermes_tool_system_prompt
from .base import BackendError, Completion, Message, ToolCall

log = logging.getLogger("hermes.backend.nous")

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
THINK_RE = re.compile(r"<think>\s*(.*?)\s*(?:</think>|$)", re.DOTALL)

# Hermes 4 opens reasoning with <think>. Strip these from the user-facing answer
# but keep them available, since they are useful for debugging tool choice.
STRIP_TAGS = ("<tool_call>", "</tool_call>", "<think>", "</think>", "<tool_response>",
              "</tool_response>")


class NousHermesBackend:
    """Hermes via an OpenAI-compatible chat completions endpoint."""

    name = "hermes"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        max_tokens: int = 4_096,
        temperature: float = 0.3,
        native_tools: str = "auto",
        request_timeout: float = 600.0,
        reasoning: bool = False,
    ):
        if native_tools not in {"auto", "on", "off"}:
            raise BackendError(
                f"native_tools must be auto, on or off (got {native_tools!r})"
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.native_tools = native_tools
        self.reasoning = reasoning

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        # Local inference on a large model is slow; a generous timeout beats
        # streaming complexity here.
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(request_timeout, connect=15.0), headers=headers
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def describe(self) -> str:
        return f"{self.model} via {self.base_url} (Nous Hermes)"

    # --- request ------------------------------------------------------------

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[dict[str, Any]] | None,
        max_tokens: int | None = None,
    ) -> Completion:
        send_native = tools is not None and self.native_tools in {"auto", "on"}

        # When the server has no tool parser, the schemas have to reach the model
        # some other way — the Hermes prompt format embeds them in the system
        # message. Sending both is harmless and covers either serving setup.
        system_text = system
        if tools and self.native_tools != "on":
            system_text = hermes_tool_system_prompt(system, tools)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_text}]
            + self._render(messages),
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
        }
        if send_native:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["input_schema"],
                    },
                }
                for tool in (tools or [])
            ]
            payload["tool_choice"] = "auto"

        data = await self._post(payload)
        return self._parse(data)

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        try:
            response = await self._client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise BackendError(
                f"could not reach the Hermes endpoint at {url}: {exc}. "
                "Is the server running, and is agent.hermes.base_url correct?"
            ) from exc

        if response.status_code == 404:
            raise BackendError(
                f"{url} returned 404. base_url should include the API prefix, "
                "e.g. http://localhost:8000/v1 — not the bare host."
            )
        if response.status_code >= 400:
            raise BackendError(f"HTTP {response.status_code} from {url}: {response.text[:300]}")

        try:
            return response.json()
        except ValueError as exc:
            raise BackendError(f"non-JSON response from {url}: {response.text[:200]}") from exc

    # --- history rendering --------------------------------------------------

    def _render(self, messages: list[Message]) -> list[dict[str, Any]]:
        rendered: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "user":
                rendered.append({"role": "user", "content": message.text or ""})

            elif message.role == "assistant":
                # Replay the model's own text verbatim when we have it — that is
                # what it was trained to see, tool-call tags included.
                if isinstance(message.raw, str) and message.raw.strip():
                    rendered.append({"role": "assistant", "content": message.raw})
                elif message.tool_calls:
                    rendered.append(
                        {"role": "assistant", "content": _render_tool_calls(message.tool_calls)}
                    )
                else:
                    rendered.append({"role": "assistant", "content": message.text or ""})

            elif message.role == "tool":
                for result in message.tool_results:
                    rendered.append(
                        {
                            "role": "tool",
                            "tool_call_id": result.call_id,
                            "name": result.name,
                            "content": (
                                "<tool_response>\n"
                                + json.dumps({"name": result.name, "content": result.content})
                                + "\n</tool_response>"
                            ),
                        }
                    )
        return rendered

    # --- response parsing ---------------------------------------------------

    def _parse(self, data: dict[str, Any]) -> Completion:
        choices = data.get("choices") or []
        if not choices:
            raise BackendError(f"response contained no choices: {json.dumps(data)[:300]}")

        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        finish_reason = choice.get("finish_reason") or "stop"

        reasoning, content = _split_reasoning(content, message)
        tool_calls = _native_tool_calls(message)
        if not tool_calls:
            tool_calls, content = _text_tool_calls(content)

        if finish_reason == "length":
            log.warning(
                "Hermes hit the token limit mid-response; raise agent.hermes.max_tokens"
            )

        return Completion(
            text=_clean(content),
            tool_calls=tool_calls,
            reasoning=reasoning,
            stop_reason="tool_use" if tool_calls else _map_finish(finish_reason),
            raw=content if content else _render_tool_calls(tool_calls),
        )


def _map_finish(finish_reason: str) -> str:
    return {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}.get(
        finish_reason, finish_reason
    )


def _native_tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    """Read OpenAI-style tool_calls, present when the server has a tool parser."""
    calls: list[ToolCall] = []
    for entry in message.get("tool_calls") or []:
        function = entry.get("function") or {}
        name = function.get("name")
        if not name:
            continue
        raw_args = function.get("arguments")
        calls.append(
            ToolCall(
                id=entry.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                name=name,
                arguments=_coerce_args(raw_args),
            )
        )
    return calls


def _text_tool_calls(content: str) -> tuple[list[ToolCall], str]:
    """Extract `<tool_call>` blocks from the response text.

    Returns the calls plus the content with those blocks removed, so prose the
    model wrote alongside them survives into the answer.
    """
    calls: list[ToolCall] = []
    for match in TOOL_CALL_RE.finditer(content):
        payload = _loads_lenient(match.group(1))
        if not isinstance(payload, dict):
            log.warning("unparseable tool_call block: %s", match.group(1)[:160])
            continue
        name = payload.get("name") or payload.get("function")
        if not isinstance(name, str) or not name:
            log.warning("tool_call block had no name: %s", match.group(1)[:160])
            continue
        # Hermes usually writes "arguments"; some fine-tunes write "parameters".
        raw_args = payload.get("arguments")
        if raw_args is None:
            raw_args = payload.get("parameters")
        calls.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:12]}",
                name=name,
                arguments=_coerce_args(raw_args),
            )
        )

    stripped = TOOL_CALL_RE.sub("", content) if calls else content
    return calls, stripped


def _coerce_args(raw: Any) -> dict[str, Any]:
    """Arguments arrive as a dict, a JSON string, or occasionally nothing."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        parsed = _loads_lenient(raw)
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _loads_lenient(text: str) -> Any:
    """Parse JSON, tolerating the ways a small model gets it slightly wrong."""
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Trailing prose after a complete object: decode just the first value.
    try:
        return json.JSONDecoder().raw_decode(text)[0]
    except json.JSONDecodeError:
        pass

    # Single quotes instead of double, or a truncated closing brace.
    for candidate in (text.replace("'", '"'), text + "}", text + '"}'):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _split_reasoning(content: str, message: dict[str, Any]) -> tuple[str | None, str]:
    """Separate Hermes 4 `<think>` reasoning from the answer.

    Some servers expose it as a `reasoning_content` field instead; prefer that.
    """
    field = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(field, str) and field.strip():
        return field.strip(), content

    blocks = THINK_RE.findall(content)
    if not blocks:
        return None, content
    return "\n".join(b.strip() for b in blocks), THINK_RE.sub("", content)


def _render_tool_calls(calls: list[ToolCall]) -> str:
    return "\n".join(
        "<tool_call>\n"
        + json.dumps({"name": call.name, "arguments": call.arguments})
        + "\n</tool_call>"
        for call in calls
    )


def _clean(content: str) -> str:
    for tag in STRIP_TAGS:
        content = content.replace(tag, "")
    return content.strip()

"""Tests for the model backends, mostly the Hermes tool-call parser.

This parser reads tool calls out of free-form model text rather than a structured
API field, so it is the most failure-prone code in the project. An open-weight
model will emit malformed variants, and each one that isn't handled is a silently
dropped tool call — the model asks for data, gets nothing, and answers from
memory instead.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from hermes.agent.backends import BackendError, build_backend
from hermes.agent.backends.base import Completion, Message, ToolCall, ToolResult
from hermes.agent.backends.nous import (
    NousHermesBackend,
    _coerce_args,
    _loads_lenient,
    _split_reasoning,
    _text_tool_calls,
)
from hermes.agent.prompts import HERMES_SYSTEM, SYSTEM, hermes_tool_system_prompt
from hermes.agent.tools import tool_schemas
from hermes.config import AgentConfig, ClaudeModelConfig, Config, HermesModelConfig


def backend(**kwargs: Any) -> NousHermesBackend:
    defaults = dict(base_url="http://localhost:8000/v1", model="NousResearch/Hermes-4-70B")
    defaults.update(kwargs)
    return NousHermesBackend(**defaults)  # type: ignore[arg-type]


# --- tool-call extraction from text -----------------------------------------


def test_parses_canonical_tool_call():
    text = (
        "<tool_call>\n"
        '{"name": "get_token_report", "arguments": {"token": "BONK"}}\n'
        "</tool_call>"
    )
    calls, remaining = _text_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "get_token_report"
    assert calls[0].arguments == {"token": "BONK"}
    assert calls[0].id.startswith("call_")
    assert remaining.strip() == ""


def test_parses_multiple_tool_calls():
    text = (
        '<tool_call>{"name": "get_token_report", "arguments": {"token": "A"}}</tool_call>\n'
        '<tool_call>{"name": "get_pool_metrics", "arguments": {"token_or_pair": "A"}}</tool_call>'
    )
    calls, _ = _text_tool_calls(text)
    assert [c.name for c in calls] == ["get_token_report", "get_pool_metrics"]


def test_prose_alongside_tool_call_is_preserved():
    """A model that explains itself before calling shouldn't lose the explanation."""
    text = (
        "Let me check that token first.\n"
        '<tool_call>{"name": "get_token_report", "arguments": {"token": "WIF"}}</tool_call>'
    )
    calls, remaining = _text_tool_calls(text)
    assert len(calls) == 1
    assert "Let me check that token first." in remaining


def test_reversed_key_order_is_fine():
    text = '<tool_call>{"arguments": {"token": "BONK"}, "name": "get_token_report"}</tool_call>'
    calls, _ = _text_tool_calls(text)
    assert calls[0].name == "get_token_report"
    assert calls[0].arguments == {"token": "BONK"}


def test_parameters_key_is_accepted_instead_of_arguments():
    """Some fine-tunes emit `parameters`; dropping the call would be worse."""
    text = '<tool_call>{"name": "read_lore", "parameters": {"token": "BONK"}}</tool_call>'
    calls, _ = _text_tool_calls(text)
    assert calls[0].arguments == {"token": "BONK"}


def test_unclosed_tool_call_tag_still_parses():
    """Hitting the token limit truncates the closing tag."""
    text = '<tool_call>\n{"name": "get_token_report", "arguments": {"token": "BONK"}}'
    calls, _ = _text_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "get_token_report"


def test_arguments_as_json_string_are_decoded():
    text = '<tool_call>{"name": "read_lore", "arguments": "{\\"token\\": \\"BONK\\"}"}</tool_call>'
    calls, _ = _text_tool_calls(text)
    assert calls[0].arguments == {"token": "BONK"}


def test_missing_arguments_becomes_empty_dict():
    """get_watchlist and get_capabilities take no arguments."""
    text = '<tool_call>{"name": "get_watchlist"}</tool_call>'
    calls, _ = _text_tool_calls(text)
    assert calls[0].arguments == {}


def test_malformed_json_is_skipped_not_raised():
    text = "<tool_call>this is not json at all</tool_call>"
    calls, _ = _text_tool_calls(text)
    assert calls == []


def test_tool_call_without_a_name_is_skipped():
    text = '<tool_call>{"arguments": {"token": "BONK"}}</tool_call>'
    calls, _ = _text_tool_calls(text)
    assert calls == []


def test_plain_text_answer_yields_no_calls():
    text = "Liquidity is $120,000 and the top holder owns 35% of supply."
    calls, remaining = _text_tool_calls(text)
    assert calls == []
    assert remaining == text  # untouched when there was nothing to strip


def test_one_bad_call_does_not_lose_the_good_one():
    text = (
        "<tool_call>garbage</tool_call>\n"
        '<tool_call>{"name": "get_watchlist", "arguments": {}}</tool_call>'
    )
    calls, _ = _text_tool_calls(text)
    assert [c.name for c in calls] == ["get_watchlist"]


# --- lenient JSON -----------------------------------------------------------


def test_lenient_json_handles_trailing_prose():
    assert _loads_lenient('{"a": 1} and then some words') == {"a": 1}


def test_lenient_json_handles_single_quotes():
    assert _loads_lenient("{'token': 'BONK'}") == {"token": "BONK"}


def test_lenient_json_handles_truncated_closing_brace():
    assert _loads_lenient('{"token": "BONK"') == {"token": "BONK"}


def test_lenient_json_gives_up_cleanly():
    assert _loads_lenient("") is None
    assert _loads_lenient("!!!") is None


def test_coerce_args_never_returns_non_dict():
    for value in (None, 42, [], "not json", '"a string"'):
        assert _coerce_args(value) == {}


# --- reasoning splitting ----------------------------------------------------


def test_think_block_is_split_out_of_the_answer():
    content = "<think>The user wants holder data.</think>Top holder owns 35%."
    reasoning, remaining = _split_reasoning(content, {})
    assert reasoning == "The user wants holder data."
    assert "35%" in remaining
    assert "<think>" not in remaining


def test_reasoning_content_field_is_preferred():
    """Some servers expose reasoning as a separate field rather than inline."""
    reasoning, remaining = _split_reasoning("answer", {"reasoning_content": "my reasoning"})
    assert reasoning == "my reasoning"
    assert remaining == "answer"


def test_unclosed_think_block_is_handled():
    reasoning, _ = _split_reasoning("<think>truncated mid thought", {})
    assert reasoning == "truncated mid thought"


def test_no_reasoning_returns_none():
    reasoning, remaining = _split_reasoning("plain answer", {})
    assert reasoning is None
    assert remaining == "plain answer"


# --- response parsing -------------------------------------------------------


def openai_response(content: str, *, tool_calls: list[dict] | None = None,
                    finish_reason: str = "stop") -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"choices": [{"message": message, "finish_reason": finish_reason}]}


def test_parse_native_tool_calls():
    """vLLM with --tool-call-parser hermes returns structured tool_calls."""
    response = openai_response(
        "",
        tool_calls=[
            {
                "id": "call_abc",
                "type": "function",
                "function": {
                    "name": "get_token_report",
                    "arguments": '{"token": "BONK"}',
                },
            }
        ],
        finish_reason="tool_calls",
    )
    completion = backend()._parse(response)
    assert completion.wants_tools
    assert completion.tool_calls[0].id == "call_abc"
    assert completion.tool_calls[0].arguments == {"token": "BONK"}
    assert completion.stop_reason == "tool_use"


def test_parse_text_tool_calls_when_server_has_no_parser():
    """Ollama and llama.cpp return the raw text; we parse it ourselves."""
    response = openai_response(
        '<tool_call>{"name": "get_watchlist", "arguments": {}}</tool_call>'
    )
    completion = backend()._parse(response)
    assert completion.wants_tools
    assert completion.tool_calls[0].name == "get_watchlist"
    assert completion.stop_reason == "tool_use"


def test_native_tool_calls_win_over_text():
    """If both are present, trust the server's structured parse."""
    response = openai_response(
        '<tool_call>{"name": "read_lore", "arguments": {}}</tool_call>',
        tool_calls=[
            {"id": "c1", "type": "function",
             "function": {"name": "get_token_report", "arguments": "{}"}}
        ],
    )
    completion = backend()._parse(response)
    assert [c.name for c in completion.tool_calls] == ["get_token_report"]


def test_parse_final_answer():
    completion = backend()._parse(openai_response("Liquidity is $120k."))
    assert completion.text == "Liquidity is $120k."
    assert not completion.wants_tools
    assert completion.stop_reason == "end_turn"


def test_parse_strips_stray_tags_from_the_answer():
    completion = backend()._parse(openai_response("Answer here</tool_response>"))
    assert "</tool_response>" not in completion.text
    assert completion.text == "Answer here"


def test_parse_maps_length_finish_reason():
    completion = backend()._parse(openai_response("truncated", finish_reason="length"))
    assert completion.stop_reason == "max_tokens"


def test_parse_raises_on_empty_choices():
    with pytest.raises(BackendError, match="no choices"):
        backend()._parse({"choices": []})


# --- history rendering ------------------------------------------------------


def test_render_replays_assistant_text_verbatim():
    """The model was trained on its own output format, tool tags included."""
    raw = '<tool_call>{"name": "get_watchlist", "arguments": {}}</tool_call>'
    rendered = backend()._render(
        [
            Message(role="user", text="what am I tracking?"),
            Message(role="assistant", text="", tool_calls=[
                ToolCall(id="c1", name="get_watchlist", arguments={})
            ], raw=raw),
            Message(role="tool", tool_results=[
                ToolResult(call_id="c1", name="get_watchlist", content='{"watchlist": []}')
            ]),
        ]
    )
    assert [m["role"] for m in rendered] == ["user", "assistant", "tool"]
    assert rendered[1]["content"] == raw
    assert "<tool_response>" in rendered[2]["content"]
    # tool_call_id is always sent so servers that require it are satisfied.
    assert rendered[2]["tool_call_id"] == "c1"


def test_render_reconstructs_tool_calls_without_raw_text():
    rendered = backend()._render(
        [Message(role="assistant", tool_calls=[
            ToolCall(id="c1", name="read_lore", arguments={"token": "BONK"})
        ])]
    )
    assert "<tool_call>" in rendered[0]["content"]
    assert "read_lore" in rendered[0]["content"]


def test_render_round_trips_through_the_parser():
    """What we render for history must parse back to the same calls."""
    original = [ToolCall(id="c1", name="get_token_report", arguments={"token": "BONK"})]
    rendered = backend()._render([Message(role="assistant", tool_calls=original)])
    reparsed, _ = _text_tool_calls(rendered[0]["content"])
    assert [(c.name, c.arguments) for c in reparsed] == [
        (original[0].name, original[0].arguments)
    ]


# --- prompt scaffold --------------------------------------------------------


def test_tool_schemas_are_embedded_for_servers_without_a_parser():
    prompt = hermes_tool_system_prompt(HERMES_SYSTEM, tool_schemas())
    assert "<tools>" in prompt and "</tools>" in prompt
    assert "<tool_call>" in prompt
    # Every tool must reach the model, or it cannot call it.
    for schema in tool_schemas():
        assert schema["name"] in prompt
    # The base prompt survives.
    assert "onchain intelligence analyst" in prompt


def test_embedded_schemas_are_valid_json_lines():
    prompt = hermes_tool_system_prompt("base", tool_schemas())
    body = prompt.split("<tools>")[1].split("</tools>")[0].strip()
    for line in body.splitlines():
        entry = json.loads(line)
        assert entry["type"] == "function"
        assert "parameters" in entry["function"]


def test_hermes_prompt_is_more_prescriptive_than_the_claude_one():
    """A smaller model needs explicit tool routing; Claude does not. If these
    ever converge, one of them has been edited by mistake."""
    assert "Which tool to call" in HERMES_SYSTEM
    assert "Which tool to call" not in SYSTEM
    assert "get_token_report" in HERMES_SYSTEM
    assert "get_token_report" not in SYSTEM


# --- backend construction ---------------------------------------------------


def config_with(agent: AgentConfig, **kwargs: Any) -> Config:
    return Config(agent=agent, **kwargs)


def test_build_hermes_backend_by_default():
    built = build_backend(Config())
    assert built.name == "hermes"
    assert "Hermes" in built.describe()


def test_build_hermes_reads_api_key_from_named_env_var(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MY_CUSTOM_KEY", "secret-value")
    agent = AgentConfig(
        backend="hermes",
        hermes=HermesModelConfig(
            base_url="https://openrouter.ai/api/v1",
            model="nousresearch/hermes-4-70b",
            api_key_env="MY_CUSTOM_KEY",
        ),
    )
    built = build_backend(config_with(agent))
    assert "openrouter" in built.describe()


def test_build_claude_backend_requires_a_key():
    agent = AgentConfig(backend="claude", claude=ClaudeModelConfig())
    with pytest.raises(BackendError, match="ANTHROPIC_API_KEY"):
        build_backend(config_with(agent))


def test_build_claude_backend_with_a_key():
    agent = AgentConfig(backend="claude")
    built = build_backend(config_with(agent, anthropic_api_key="test-key"))
    assert built.name == "claude"
    assert "Anthropic" in built.describe()


def test_unknown_backend_is_rejected_with_the_valid_options():
    with pytest.raises(BackendError, match="hermes, claude"):
        build_backend(config_with(AgentConfig(backend="gpt5")))


def test_invalid_native_tools_setting_is_rejected():
    with pytest.raises(BackendError, match="native_tools"):
        backend(native_tools="sometimes")


def test_completion_wants_tools_flag():
    assert not Completion(text="done").wants_tools
    assert Completion(text="", tool_calls=[ToolCall("c", "n", {})]).wants_tools


# --- agent loop over the Hermes wire format ---------------------------------


class ScriptedTransport:
    """Stands in for the HTTP endpoint, returning scripted completions.

    Patched at the httpx layer so the real payload construction, history
    rendering and response parsing all run.
    """

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    async def post(self, url: str, *, json: dict[str, Any]) -> Any:  # noqa: A002
        self.requests.append(json)
        content = self.replies.pop(0) if self.replies else "Done."

        class Response:
            status_code = 200

            @staticmethod
            def json() -> dict[str, Any]:
                return {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ]
                }

        return Response()


async def test_agent_loop_dispatches_a_tool_and_feeds_the_result_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """The full Hermes path: text tool call -> real tool -> result in history."""
    from hermes.agent.runner import Agent
    from hermes.context import Hermes

    config = Config(db_path=str(tmp_path / "loop.db"))
    hermes_ctx = Hermes(config)
    hermes_ctx.db.add_watch("token", "MintUnderTest", "TEST")

    llm = backend()
    transport = ScriptedTransport(
        [
            '<tool_call>{"name": "get_watchlist", "arguments": {}}</tool_call>',
            "You are tracking 1 token: TEST.",
        ]
    )
    monkeypatch.setattr(llm, "_client", transport)

    called: list[str] = []
    agent = Agent(hermes_ctx, backend=llm, on_tool=lambda name, args: (
        called.append(name) if args is not None else None
    ))

    try:
        answer = await agent.ask("what am I tracking?")
    finally:
        await hermes_ctx.aclose()

    assert answer == "You are tracking 1 token: TEST."
    assert called == ["get_watchlist"]

    # Two requests: the tool call, then the answer with the result in history.
    assert len(transport.requests) == 2
    second = transport.requests[1]["messages"]
    tool_messages = [m for m in second if m["role"] == "tool"]
    assert len(tool_messages) == 1
    assert "MintUnderTest" in tool_messages[0]["content"]
    # Schemas must be embedded in the system prompt for parserless servers.
    assert "<tools>" in second[0]["content"]


async def test_agent_loop_recovers_from_a_hallucinated_tool_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """A smaller model sometimes invents a tool. It should be told the real
    names rather than having the turn fail."""
    from hermes.agent.runner import Agent
    from hermes.context import Hermes

    hermes_ctx = Hermes(Config(db_path=str(tmp_path / "loop2.db")))
    llm = backend()
    transport = ScriptedTransport(
        [
            '<tool_call>{"name": "get_moon_probability", "arguments": {}}</tool_call>',
            '<tool_call>{"name": "get_watchlist", "arguments": {}}</tool_call>',
            "Your watchlist is empty.",
        ]
    )
    monkeypatch.setattr(llm, "_client", transport)
    agent = Agent(hermes_ctx, backend=llm)

    try:
        answer = await agent.ask("what am I tracking?")
    finally:
        await hermes_ctx.aclose()

    assert answer == "Your watchlist is empty."
    # The error result must name the tools that do exist.
    error_message = [
        m for m in transport.requests[1]["messages"] if m["role"] == "tool"
    ][0]["content"]
    assert "no tool named" in error_message
    assert "get_watchlist" in error_message


async def test_agent_loop_stops_at_max_iterations(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """A model stuck in a tool loop must terminate, not spin forever."""

    from hermes.agent.runner import Agent
    from hermes.context import Hermes

    config = Config(
        db_path=str(tmp_path / "loop3.db"),
        agent=AgentConfig(max_iterations=3),
    )
    hermes_ctx = Hermes(config)
    llm = backend()
    # Always asks for another tool, never answers.
    transport = ScriptedTransport(
        ['<tool_call>{"name": "get_watchlist", "arguments": {}}</tool_call>'] * 10
    )
    monkeypatch.setattr(llm, "_client", transport)
    agent = Agent(hermes_ctx, backend=llm)

    try:
        answer = await agent.ask("loop forever")
    finally:
        await hermes_ctx.aclose()

    assert "Stopped after 3 tool rounds" in answer
    assert len(transport.requests) == 3


async def test_unreachable_endpoint_gives_an_actionable_error(tmp_path):
    """The most likely first-run failure is the server not being up. The message
    has to say what to check."""
    from hermes.agent.runner import Agent, AgentError
    from hermes.context import Hermes

    hermes_ctx = Hermes(Config(db_path=str(tmp_path / "loop4.db")))
    llm = backend(base_url="http://127.0.0.1:9/v1", request_timeout=1.0)
    agent = Agent(hermes_ctx, backend=llm)

    try:
        with pytest.raises(AgentError) as caught:
            await agent.ask("hello")
    finally:
        await agent.aclose()
        await hermes_ctx.aclose()

    message = str(caught.value)
    assert "could not reach the Hermes endpoint" in message
    assert "base_url" in message


async def test_cli_reports_an_unreachable_endpoint_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture[str]
):
    """A model backend that's down is the most likely first-run failure. It must
    print the actionable message, not a stack trace."""
    from hermes import cli

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "db_path: " + str(tmp_path / "cli.db") + "\n"
        "agent:\n"
        "  backend: hermes\n"
        "  hermes:\n"
        "    base_url: http://127.0.0.1:9/v1\n"
        "    request_timeout: 1\n"
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")

    exit_code = await cli.run(["-c", str(config_file), "ask", "hello"])
    output = capsys.readouterr()

    assert exit_code == 1
    combined = output.out + output.err
    assert "could not reach the Hermes endpoint" in combined
    assert "Traceback" not in combined

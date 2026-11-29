"""The OpenAI-compatible adapter: request shape and response parsing.

The SDK is never called — a stub client captures the request and returns
constructed objects, which is enough to pin down the two things that break in
practice: what we send, and how we read the reply.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from lumi.config import ImageGenConfig
from lumi.context import ContextWindow
from lumi.llm import build_llm
from lumi.llm.base import DELTA_TEXT, DELTA_THINKING, USAGE_PROMPT, USAGE_REASONING, LLMError
from lumi.llm.image_api import ImageGenClient
from lumi.llm.keypool import mask
from lumi.llm.openai_compat import OpenAICompatClient


class StubCompletions:
    def __init__(self, reply=None, error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.requests: list[dict] = []

    async def create(self, **params):
        self.requests.append(params)
        if isinstance(self.error, list) and self.error:
            # One error per attempt, so a retry can be scripted.
            raise self.error.pop(0)
        if self.error and not isinstance(self.error, list):
            raise self.error
        if isinstance(self.reply, list):
            return self.reply.pop(0)
        return self.reply


class StubClient:
    def __init__(self, completions: StubCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)


def client_with(config, completions: StubCompletions) -> OpenAICompatClient:
    """A client wired to a stub instead of the SDK.

    ``used_keys`` records which key each attempt went out with, which is how the
    rotation tests below see the pool at work without a network.
    """
    client = OpenAICompatClient(config.llm)
    # Keep retry-focused tests fast; production defaults retain the backoff.
    config.llm.inference_retry_delay = 0
    stub = StubClient(completions)
    client.used_keys: list[str] = []

    def _client_for(key: str) -> StubClient:
        client.used_keys.append(key)
        return stub

    client._client_for = _client_for  # type: ignore[method-assign]
    return client


def reply(
    text: str = "",
    tool_calls: list | None = None,
    finish_reason: str = "stop",
    usage=True,
    *,
    reasoning: str | None = None,
    reasoning_tokens: int = 0,
):
    """A stand-in for a chat completion.

    ``reasoning`` lands as an attribute on the message rather than in the
    dataclass, which is exactly what the real SDK does with a provider's
    untyped extra field — and is the thing :mod:`lumi.llm.reasoning` probes.
    """
    function_calls = [
        SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=arguments))
        for cid, name, arguments in (tool_calls or [])
    ]
    message = SimpleNamespace(content=text, tool_calls=function_calls or None)
    if reasoning is not None:
        message.reasoning_content = reasoning
    details = SimpleNamespace(reasoning_tokens=reasoning_tokens) if reasoning_tokens else None
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=message,
                finish_reason=finish_reason,
            )
        ],
        usage=(
            SimpleNamespace(
                prompt_tokens=11, completion_tokens=7, completion_tokens_details=details
            )
            if usage
            else None
        ),
    )


# --------------------------------------------------------------------------- #
# request shape
# --------------------------------------------------------------------------- #


async def test_sends_the_model_and_messages(config) -> None:
    completions = StubCompletions(reply("hi"))
    client = client_with(config, completions)
    await client.complete([{"role": "user", "content": "hello"}])

    request = completions.requests[0]
    assert request["model"] == "test-model"
    assert request["messages"] == [{"role": "user", "content": "hello"}]
    assert "tools" not in request


async def test_no_token_ceiling_is_sent_by_default(config) -> None:
    """A ceiling here is a wall the model stops at. Unset means the provider's
    own limit applies, and the parameter is left out entirely."""
    completions = StubCompletions(reply("hi"))
    client = client_with(config, completions)
    await client.complete([{"role": "user", "content": "hello"}])

    assert "max_tokens" not in completions.requests[0]


async def test_a_configured_ceiling_is_sent(config) -> None:
    config.llm.max_tokens = 4096
    completions = StubCompletions(reply("hi"))
    client = client_with(config, completions)
    await client.complete([{"role": "user", "content": "hello"}])

    assert completions.requests[0]["max_tokens"] == 4096


async def test_sends_tools_and_auto_choice(config) -> None:
    completions = StubCompletions(reply("hi"))
    client = client_with(config, completions)
    tools = [{"type": "function", "function": {"name": "x", "description": "y", "parameters": {}}}]
    await client.complete([{"role": "user", "content": "hi"}], tools=tools)

    request = completions.requests[0]
    assert request["tools"] == tools
    assert request["tool_choice"] == "auto"


async def test_temperature_is_included_when_set(config) -> None:
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "hi"}])
    assert completions.requests[0]["temperature"] == 0.7


async def test_null_temperature_is_omitted(config, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__LLM__TEMPERATURE", "none")
    from lumi.config import load_config

    reloaded = load_config(config.root)
    completions = StubCompletions(reply("hi"))
    await client_with(reloaded, completions).complete([{"role": "user", "content": "hi"}])
    assert "temperature" not in completions.requests[0]


# --------------------------------------------------------------------------- #
# response parsing
# --------------------------------------------------------------------------- #


async def test_parses_plain_text(config) -> None:
    completions = StubCompletions(reply("the answer"))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    assert result.text == "the answer"
    assert result.tool_calls == []
    assert result.wants_tools is False
    assert result.usage == {"prompt": 11, "completion": 7}


async def test_the_usage_block_reaches_the_context_window(config) -> None:
    """The adapter fills ``usage`` under the keys the context window reads —
    the ``USAGE_*`` contract in :mod:`lumi.llm.base`. A rename on either side
    would silently disable token calibration, so the seam is pinned end to
    end: a real parse fed into a real :meth:`ContextWindow.observe`."""
    completions = StubCompletions(reply("the answer", reasoning_tokens=7))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    assert result.usage[USAGE_PROMPT] == 11
    assert result.usage[USAGE_REASONING] == 7

    messages = [{"role": "user", "content": "q"}]
    window = ContextWindow(config)
    window.observe(result.usage, messages)
    conv = SimpleNamespace(messages=messages, summarised=0, elided=0, dropped=0, truncated=False)
    assert window.report(conv).calibrated is True


async def test_parses_tool_calls_with_json_arguments(config) -> None:
    completions = StubCompletions(
        reply("", [("call_1", "run_shell", '{"command": "ls"}')], finish_reason="tool_calls")
    )
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    assert result.wants_tools is True
    call = result.tool_calls[0]
    assert call.id == "call_1"
    assert call.name == "run_shell"
    assert call.arguments == {"command": "ls"}
    assert json.loads(call.arguments_json) == {"command": "ls"}


async def test_tool_arguments_are_parsed_even_with_preamble(config) -> None:
    completions = StubCompletions(
        reply("", [("c1", "files", '{"action": "read", "path": "a.md"}')])
    )
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.tool_calls[0].arguments == {"action": "read", "path": "a.md"}


async def test_unparseable_tool_arguments_do_not_crash(config) -> None:
    completions = StubCompletions(reply("", [("c1", "run_shell", "{not json")]))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.tool_calls[0].arguments == {}


async def test_null_tool_arguments_become_an_empty_dict(config) -> None:
    completions = StubCompletions(reply("", [("c1", "memory", None)]))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.tool_calls[0].arguments == {}


async def test_multiple_tool_calls_are_all_kept(config) -> None:
    completions = StubCompletions(
        reply("", [("c1", "files", '{"action":"list"}'), ("c2", "run_shell", '{"command":"ls"}')])
    )
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert [c.id for c in result.tool_calls] == ["c1", "c2"]


async def test_text_alongside_tool_calls_is_kept(config) -> None:
    completions = StubCompletions(reply("let me look", [("c1", "run_shell", '{"command":"ls"}')]))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.text == "let me look"
    assert result.wants_tools is True


async def test_missing_usage_is_tolerated(config) -> None:
    completions = StubCompletions(reply("hi", usage=False))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.usage == {}


async def test_an_empty_completion_is_retried_before_it_reaches_the_agent(
    config, monkeypatch
) -> None:
    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("lumi.llm.openai_compat.asyncio.sleep", no_wait)
    completions = StubCompletions([reply("", reasoning="still thinking"), reply("the answer")])
    client = client_with(config, completions)

    result = await client.complete([{"role": "user", "content": "q"}])

    assert result.text == "the answer"
    assert len(completions.requests) == 2


async def test_repeated_empty_completions_become_a_visible_error(config, monkeypatch) -> None:
    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("lumi.llm.openai_compat.asyncio.sleep", no_wait)
    completions = StubCompletions(reply("", reasoning="only thinking"))
    client = client_with(config, completions)

    with pytest.raises(LLMError, match="empty response after 5 attempts"):
        await client.complete([{"role": "user", "content": "q"}])

    assert len(completions.requests) == 5


async def test_a_transient_provider_error_is_retried(config, monkeypatch) -> None:
    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("lumi.llm.openai_compat.asyncio.sleep", no_wait)
    completions = StubCompletions(reply("recovered"), error=[RuntimeError("503 overloaded")])
    client = client_with(config, completions)

    result = await client.complete([{"role": "user", "content": "q"}])

    assert result.text == "recovered"
    assert len(completions.requests) == 2


# --------------------------------------------------------------------------- #
# failures
# --------------------------------------------------------------------------- #


async def test_no_choices_is_an_error(config) -> None:
    completions = StubCompletions(SimpleNamespace(choices=[], usage=None))
    with pytest.raises(LLMError, match="no choices"):
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])


async def test_sdk_errors_become_llm_errors(config) -> None:
    completions = StubCompletions(error=RuntimeError("503 upstream"))
    with pytest.raises(LLMError, match="503 upstream"):
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])


async def test_missing_api_key_is_explained(config, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = OpenAICompatClient(config.llm)
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        await client.complete([{"role": "user", "content": "q"}])


# --------------------------------------------------------------------------- #
# key rotation
# --------------------------------------------------------------------------- #


def pooled(config, monkeypatch, *keys: str, strategy: str = "fallback") -> None:
    """Point the key variable at a comma-separated pool."""
    monkeypatch.setenv("OPENAI_API_KEY", ", ".join(keys))
    config.llm.key_strategy = strategy


def status_error(code: int, message: str = "the model refused") -> Exception:
    """An exception shaped like the SDK's: a ``status_code`` and a message."""
    exc = RuntimeError(f"Error code: {code} - {message}")
    exc.status_code = code  # type: ignore[attr-defined]
    return exc


# --------------------------------------------------------------------------- #
# masking
# --------------------------------------------------------------------------- #


def test_masking_keeps_enough_to_identify_a_key() -> None:
    assert mask("sk-proj-abcdefghijklmnop90") == "sk-…op90"
    assert mask("tvly-abc123") == "tvl…c123"


def test_masking_never_reveals_a_short_key() -> None:
    """With fewer than 8 characters, a prefix and a suffix would overlap."""
    for key in ("abc", "sk-90", "x" * 7):
        assert key not in mask(key)
    assert mask("") == "(empty)"
    assert mask("sk-90") == "(len 5)"


async def test_a_single_key_is_the_only_key_tried(config) -> None:
    completions = StubCompletions(error=[status_error(429)])
    client = client_with(config, completions)
    with pytest.raises(LLMError):
        await client.complete([{"role": "user", "content": "q"}])

    assert client.used_keys == ["test-key"] * 5  # no rotation without a pool


async def test_a_failing_key_falls_through_to_the_next(config, monkeypatch) -> None:
    pooled(config, monkeypatch, "sk-90", "sk-91")
    # One scripted failure, then the stub succeeds: the second key answers.
    completions = StubCompletions(reply("answered by the second key"), error=[status_error(429)])
    client = client_with(config, completions)

    result = await client.complete([{"role": "user", "content": "q"}])
    assert result.text == "answered by the second key"
    assert client.used_keys == ["sk-90", "sk-91"]


async def test_fallback_keeps_using_the_healthy_key(config, monkeypatch) -> None:
    """After one failure the parked key is skipped, not retried every turn."""
    pooled(config, monkeypatch, "sk-90", "sk-91")
    completions = StubCompletions(reply("hi"), error=[status_error(429)])
    client = client_with(config, completions)

    await client.complete([{"role": "user", "content": "q"}])
    await client.complete([{"role": "user", "content": "q again"}])

    assert client.used_keys == ["sk-90", "sk-91", "sk-91"]


async def test_a_400_is_not_retried_on_another_key(config, monkeypatch) -> None:
    """The request is wrong, not the key; burning the pool helps nobody."""
    pooled(config, monkeypatch, "sk-90", "sk-91")
    completions = StubCompletions(error=status_error(400))
    client = client_with(config, completions)

    with pytest.raises(LLMError, match="400"):
        await client.complete([{"role": "user", "content": "q"}])
    assert client.used_keys == ["sk-90"]


async def test_every_key_failing_reports_the_whole_pool(config, monkeypatch) -> None:
    pooled(config, monkeypatch, "sk-90", "sk-91")
    completions = StubCompletions(error=[status_error(401), status_error(403)])
    client = client_with(config, completions)

    with pytest.raises(LLMError) as caught:
        await client.complete([{"role": "user", "content": "q"}])

    assert client.used_keys == ["sk-90", "sk-91"]
    assert "all 2 of OPENAI_API_KEY failed" in str(caught.value)


async def test_round_robin_alternates_keys(config, monkeypatch) -> None:
    pooled(config, monkeypatch, "sk-90", "sk-91", strategy="round_robin")
    completions = StubCompletions(reply("hi"))
    client = client_with(config, completions)

    for _ in range(4):
        await client.complete([{"role": "user", "content": "q"}])

    assert client.used_keys == ["sk-90", "sk-91", "sk-90", "sk-91"]


async def test_random_stays_inside_the_pool(config, monkeypatch) -> None:
    pooled(config, monkeypatch, "sk-90", "sk-91", strategy="random")
    completions = StubCompletions(reply("hi"))
    client = client_with(config, completions)

    for _ in range(20):
        await client.complete([{"role": "user", "content": "q"}])

    assert set(client.used_keys) == {"sk-90", "sk-91"}


async def test_an_unknown_strategy_falls_back_instead_of_booting(config, monkeypatch) -> None:
    pooled(config, monkeypatch, "sk-90", "sk-91", strategy="telepathy")
    completions = StubCompletions(reply("hi"))
    client = client_with(config, completions)

    await client.complete([{"role": "user", "content": "q"}])
    assert client.used_keys == ["sk-90"]  # first key, as fallback means


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #


def test_build_llm_builds_the_one_client(config) -> None:
    """No provider registry: every endpoint is the same adapter, base_url decides."""
    assert isinstance(build_llm(config), OpenAICompatClient)


def test_describe_names_the_model_and_endpoint(config) -> None:
    assert "test-model" in OpenAICompatClient(config.llm).describe()


# --------------------------------------------------------------------------- #
# endpoint resolution
# --------------------------------------------------------------------------- #


async def test_the_request_goes_to_the_resolved_endpoint(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:20128/v1")
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    # The stub bypasses the SDK, so assert on what the client was told to use.
    assert config.llm.base_url_of() == "http://localhost:20128/v1"


async def test_the_resolved_model_is_sent(config, monkeypatch) -> None:
    config.llm.model = ""  # no pin, so OPENAI_MODEL resolves the model
    monkeypatch.setenv("OPENAI_MODEL", "nemotron-3-nano-reasoning")
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert completions.requests[0]["model"] == "nemotron-3-nano-reasoning"


async def test_sdk_errors_name_the_endpoint(config, monkeypatch) -> None:
    """A 401 from the wrong host must say which host it actually hit."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:20128/v1")
    completions = StubCompletions(error=RuntimeError("401 invalid_api_key"))
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    message = str(caught.value)
    assert "http://localhost:20128/v1" in message
    assert "OPENAI_BASE_URL" in message  # where it came from
    assert "test-model" in message
    assert "OPENAI_API_KEY" in message


def test_redact_url_masks_userinfo_and_secret_query_values() -> None:
    """A base_url that carries its credential in the URL is quoted redacted:
    the endpoint stays readable, the key does not travel with the message."""
    from lumi.llm.openai_compat import _redact_url

    shown = _redact_url("http://user:secretpw@localhost:20128/v1?api_key=sk-dummy-key-9876")
    assert "secretpw" not in shown
    assert "sk-dummy-key-9876" not in shown
    assert "localhost:20128" in shown


async def test_an_error_never_echoes_a_key_in_the_base_url(config, monkeypatch) -> None:
    """Some endpoints take the key in the URL itself; without redaction every
    failure message would name the credential."""
    monkeypatch.setenv(
        "OPENAI_BASE_URL", "http://localhost:20128/v1?api_key=sk-dummy-query-key-9876"
    )
    completions = StubCompletions(error=RuntimeError("401 invalid_api_key"))
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    message = str(caught.value)
    assert "sk-dummy-query-key-9876" not in message
    assert "localhost:20128" in message  # the endpoint is still named


async def test_an_openai_endpoint_failure_suggests_the_fix(config, monkeypatch) -> None:
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    completions = StubCompletions(error=RuntimeError("401 invalid_api_key"))
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    message = str(caught.value)
    assert "That is OpenAI itself" in message
    assert "OPENAI_BASE_URL" in message


async def test_a_custom_endpoint_does_not_get_the_openai_hint(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:20128/v1")
    completions = StubCompletions(error=RuntimeError("500 boom"))
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "That is OpenAI itself" not in str(caught.value)


# --------------------------------------------------------------------------- #
# reasoning models
# --------------------------------------------------------------------------- #


def reasoning_config(config, **overrides) -> None:
    """Put the config into reasoning mode, as ``reasoning = true`` would."""
    config.llm.reasoning = True
    for name, value in overrides.items():
        setattr(config.llm, name, value)


async def test_reasoning_mode_drops_temperature(config) -> None:
    """The single most common reason a reasoning model refuses to run."""
    reasoning_config(config)
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "temperature" not in completions.requests[0]


async def test_temperature_is_still_sent_without_reasoning(config) -> None:
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert completions.requests[0]["temperature"] == 0.7


async def test_reasoning_mode_sends_no_ceiling_by_default(config) -> None:
    """Thinking is billed as output, so headroom used to be added to a ceiling.
    With no ceiling configured there is nothing to add to, and the provider's
    own limit already covers the trace."""
    reasoning_config(config)
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    request = completions.requests[0]
    assert "max_tokens" not in request
    assert "max_completion_tokens" not in request


async def test_reasoning_mode_moves_a_ceiling_to_max_completion_tokens(config) -> None:
    reasoning_config(config, max_tokens=2000, reasoning_tokens=2000)
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    request = completions.requests[0]
    assert "max_tokens" not in request
    # 2000 for the answer plus 2000 of headroom, so a long trace cannot eat
    # the reply.
    assert request["max_completion_tokens"] == 4000


async def test_the_thinking_budget_is_configurable(config) -> None:
    reasoning_config(config, reasoning_tokens=500, max_tokens=1000)
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert completions.requests[0]["max_completion_tokens"] == 1500


async def test_effort_is_sent_when_set(config) -> None:
    reasoning_config(config, reasoning_effort="high")
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert completions.requests[0]["reasoning_effort"] == "high"


async def test_no_effort_sends_the_default_so_thinking_switches_on(config) -> None:
    """An unset effort must not omit the parameter: on endpoints like Ollama's
    its presence is the thinking on/off switch, so omitting it silently leaves
    a default-off model (gemma4, ...) never thinking at all."""
    reasoning_config(config)
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert completions.requests[0]["reasoning_effort"] == "medium"


async def test_plain_mode_never_sends_an_effort(config) -> None:
    """reasoning = false, effort unset: the parameter is none of the request's
    business, whatever an ambient LUMI__LLM__REASONING_EFFORT might say."""
    config.llm.reasoning = False
    config.llm.reasoning_effort = "high"
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "reasoning_effort" not in completions.requests[0]


async def test_an_unknown_effort_is_omitted_rather_than_sent(config) -> None:
    reasoning_config(config, reasoning_effort="turbo")
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "reasoning_effort" not in completions.requests[0]


async def test_effort_none_is_sent_when_asked_for(config) -> None:
    reasoning_config(config, reasoning_effort="none")
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert completions.requests[0]["reasoning_effort"] == "none"


# -- the downgrade ladder ---------------------------------------------------- #


async def test_an_endpoint_that_only_knows_max_tokens_still_works(config) -> None:
    reasoning_config(config, reasoning_effort="high", max_tokens=4000)
    completions = StubCompletions(
        reply("answered"),
        error=[RuntimeError("Unsupported parameter: 'max_completion_tokens'")],
    )
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    assert result.text == "answered"
    second = completions.requests[1]
    assert "max_completion_tokens" not in second
    assert second["max_tokens"] == 4000
    # Everything else is untouched: only the rejected parameter is dropped.
    assert second["reasoning_effort"] == "high"
    assert "temperature" not in second


async def test_the_ladder_keeps_going_until_nothing_is_left_to_drop(config) -> None:
    reasoning_config(config, reasoning_effort="high", max_tokens=4000)
    completions = StubCompletions(
        reply("answered"),
        error=[
            RuntimeError("Unsupported parameter: 'max_completion_tokens'"),
            RuntimeError("Unrecognized request argument supplied: reasoning_effort"),
        ],
    )
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    assert result.text == "answered"
    assert len(completions.requests) == 3
    final = completions.requests[2]
    assert "reasoning_effort" not in final
    assert "max_completion_tokens" not in final
    assert final["max_tokens"] == 4000


async def test_a_value_error_is_not_retried(config) -> None:
    """Retrying a 400 about a bad value would only bury the message."""
    reasoning_config(config, reasoning_effort="high")
    completions = StubCompletions(
        error=status_error(400, "temperature is only supported when set to 1")
    )
    with pytest.raises(LLMError):
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert len(completions.requests) == 1


async def test_the_ladder_stops_when_every_variant_is_refused(config) -> None:
    reasoning_config(config, reasoning_effort="high", max_tokens=4000)
    completions = StubCompletions(error=RuntimeError("unsupported parameter: everything"))
    with pytest.raises(LLMError):
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert len(completions.requests) == 3


async def test_a_context_overflow_names_the_limit_and_the_config_line(config) -> None:
    """The one 400 with an exact fix, and the provider prints the number: quote
    it back rather than leaving the owner to guess which setting it was."""
    config.llm.context_window = 200_000
    completions = StubCompletions(
        error=status_error(
            400,
            "The prompt is too long: 500026, model maximum context length: 262144",
        )
    )
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    message = str(caught.value)
    assert "262,144" in message, "the model's own limit, quoted back"
    assert "200,000" in message, "what we are configured to send"
    assert "llm.context_window" in message
    assert "llm.context_headroom" in message


async def test_a_context_overflow_without_a_quoted_limit_still_explains(config) -> None:
    completions = StubCompletions(error=status_error(400, "context_length_exceeded"))
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "llm.context_window" in str(caught.value)


async def test_a_security_rejection_retries_original_prompt_first(config) -> None:
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(
        reply("success with original prompt"),
        error=[code_18_err],
    )
    messages = [
        {
            "role": "system",
            "content": "You are Astolfo, a cheerful anime companion.\n\n## How you work\n- Say what you ran",
        },
        {"role": "user", "content": "hi"},
    ]
    result = await client_with(config, completions).complete(messages)

    assert result.text == "success with original prompt"
    assert len(completions.requests) == 2
    # The first retry sends the original prompt untouched so output moderation flags can pass
    assert "Astolfo" in completions.requests[1]["messages"][0]["content"]


async def test_a_security_rejection_falls_back_to_sanitized_prompt(config) -> None:
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    # Fail original prompt (1 initial + 2 retries) and detrigger (1 attempt) so it reaches neutral_system
    completions = StubCompletions(
        reply("hello from safe mode"),
        error=[code_18_err, code_18_err, code_18_err, code_18_err],
    )
    messages = [
        {
            "role": "system",
            "content": "You are Astolfo, a cheerful anime companion.\n\n## How you work\n- Say what you ran",
        },
        {"role": "user", "content": "hi"},
    ]
    result = await client_with(config, completions).complete(messages)

    assert result.text == "hello from safe mode"
    last_request = completions.requests[-1]
    last_sys = last_request["messages"][0]["content"]
    assert "Astolfo" not in last_sys
    assert "## How you work" in last_sys


async def test_a_security_rejection_explains_code_18_when_all_fallbacks_fail(config) -> None:
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(error=code_18_err)
    messages = [{"role": "user", "content": "bad query"}]
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete(messages)

    message = str(caught.value)
    assert "security reasons" in message
    assert "error code 18" in message
    assert "content_filter_fallback" in message


async def test_a_security_rejection_does_not_fallback_when_disabled(config) -> None:
    config.llm.content_filter_fallback = False
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(error=code_18_err)
    messages = [
        {"role": "system", "content": "You are Astolfo.\n\n## How you work\n- test"},
        {"role": "user", "content": "hi"},
    ]
    with pytest.raises(LLMError):
        await client_with(config, completions).complete(messages)
    assert len(completions.requests) == 1


async def test_a_stored_mode_is_not_inserted_when_the_fallback_flag_is_off(config) -> None:
    """content_filter_fallback = False suppresses the sticky insertion along
    with the ladder: the stored mode must not ride a request whose security
    failures are meant to surface raw — the original messages go out as-is."""
    config.llm.content_filter_fallback = False
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(error=code_18_err)
    messages = [
        {"role": "system", "content": "You are Astolfo.\n\n## How you work\n- test"},
        {"role": "user", "content": "hi"},
    ]

    with pytest.raises(LLMError):
        await client_with(config, completions).complete(messages, security_mode="neutral_system")

    assert len(completions.requests) == 1
    sent = completions.requests[0]["messages"]
    assert sent is messages
    assert "Astolfo" in sent[0]["content"]
    assert "## Who I am" not in sent[0]["content"]


async def test_a_flagged_for_security_reasons_message_still_triggers_the_ladder(config) -> None:
    """Recall guard for the rejection net: providers also flag with the bare
    "security reasons" phrase ("flagged for security reasons"), and those
    rejections must still walk the ladder instead of surfacing raw."""
    flagged = status_error(400, "Your request was flagged for security reasons")
    completions = StubCompletions(reply("recovered"), error=[flagged])
    messages = [
        {
            "role": "system",
            "content": "You are Astolfo, a cheerful anime companion.\n\n## How you work\n- Say what you ran",
        },
        {"role": "user", "content": "hi"},
    ]

    result = await client_with(config, completions).complete(messages)

    assert result.text == "recovered"
    assert len(completions.requests) == 2  # the ladder ran: original, then its resample


async def test_an_account_error_worded_with_security_reasons_skips_the_ladder(config) -> None:
    """The false positive that motivated the trim, excluded by wording rather
    than by losing the phrase: an account or credential failure carrying
    "security reasons" is not moderation, and no request is spent on the
    sanitization ladder for it."""
    disabled = status_error(400, "your api key was disabled for security reasons")
    completions = StubCompletions(error=disabled)
    messages = [
        {
            "role": "system",
            "content": "You are Astolfo, a cheerful anime companion.\n\n## How you work\n- Say what you ran",
        },
        {"role": "user", "content": "hi"},
    ]

    with pytest.raises(LLMError):
        await client_with(config, completions).complete(messages)

    assert len(completions.requests) == 1  # no ladder, no safe-mode-feeding error path


def test_de_trigger_text_softens_flagged_character_names() -> None:
    from lumi.llm.openai_compat import _de_trigger_text

    text = "Act as Astolfo the anime character. Speak like astolfo."
    detriggered = _de_trigger_text(text)
    assert "Astolfo" not in detriggered
    assert "astolfo" not in detriggered
    assert "cheerful knight companion" in detriggered


# --------------------------------------------------------------------------- #
# the sticky sanitization ladder
# --------------------------------------------------------------------------- #


def persona_messages() -> list[dict]:
    return [
        {
            "role": "system",
            "content": "You are Astolfo, a cheerful anime companion.\n\n## How you work\n- Say what you ran",
        },
        {"role": "user", "content": "hi"},
    ]


async def test_the_first_rejection_reports_the_winning_mode(config) -> None:
    """No stored mode yet: the ladder walks exactly as it always did — and the
    reply records which sanitization got through, so the next call can start
    there instead of walking it again."""
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(reply("hello from safe mode"), error=[code_18_err] * 4)
    result = await client_with(config, completions).complete(persona_messages())

    assert result.text == "hello from safe mode"
    # Unchanged from before the ladder became sticky: 1 original + 2 blind
    # retries + the detrigger variant + the neutral_system one that wins.
    assert len(completions.requests) == 5
    assert result.security_sanitization_mode == "neutral_system"


async def test_a_stored_mode_is_tried_first_and_alone(config) -> None:
    """The stored mode skips the blind retries and the other variants: one
    request, carrying the sanitized payload — the original messages untouched."""
    completions = StubCompletions(reply("hi"))
    messages = persona_messages()

    result = await client_with(config, completions).complete(
        messages, security_mode="neutral_system"
    )

    assert len(completions.requests) == 1
    sent = completions.requests[0]["messages"]
    # Sanitization rewrote a copy: the caller's list still carries the persona.
    assert sent is not messages
    assert "Astolfo" in messages[0]["content"]
    assert "Astolfo" not in sent[0]["content"]
    assert "## How you work" in sent[0]["content"]
    assert sent[1] is messages[1]
    assert result.security_sanitization_mode == "neutral_system"


async def test_a_failing_stored_mode_resamples_then_steps_to_stronger_modes(config) -> None:
    """When the stored mode stops working, its payload first gets the bounded
    transient-retry round, then the walk steps past it to the stronger modes —
    and the reply names the new winner."""
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(reply("ok"), error=[code_18_err] * 3)
    messages = persona_messages()

    result = await client_with(config, completions).complete(
        messages, security_mode="neutral_system"
    )

    # The stored payload gets one resample round (2 attempts), then the walk
    # steps past it: detrigger is a no-op on the already-neutral messages and
    # neutral_system is the mode that just failed, so minimal_system wins.
    assert len(completions.requests) == 4
    assert "Astolfo" not in completions.requests[0]["messages"][0]["content"]
    for resample in completions.requests[1:3]:
        assert resample["messages"] == completions.requests[0]["messages"]
    assert completions.requests[3]["messages"][0]["content"] == "You are a helpful assistant."
    assert result.security_sanitization_mode == "minimal_system"
    # Sanitization rewrote a copy: the caller's list still carries the persona.
    assert "Astolfo" in messages[0]["content"]


async def test_a_transient_rejection_of_the_stored_mode_resamples_it(config) -> None:
    """Moderation is probabilistic: a stored mode rejected once is resampled
    as itself before anything stronger is tried, and success keeps it stored —
    the persona is not degraded further than a transient rejection warrants."""
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(reply("hi"), error=[code_18_err])
    messages = persona_messages()

    result = await client_with(config, completions).complete(
        messages, security_mode="neutral_system"
    )

    assert len(completions.requests) == 2  # the stored variant failed, its resample passed
    for sent in completions.requests:
        assert sent["messages"] is not messages  # sanitization rewrote a copy
        assert "Astolfo" not in sent["messages"][0]["content"]
        assert "## How you work" in sent["messages"][0]["content"]
    # No stronger mode was tried: both requests carry the stored payload.
    assert completions.requests[1]["messages"] == completions.requests[0]["messages"]
    # The caller's list still carries the persona.
    assert "Astolfo" in messages[0]["content"]
    assert result.security_sanitization_mode == "neutral_system"


async def test_a_stored_mode_that_changes_nothing_spends_no_request(config) -> None:
    """A mode whose sanitization is a no-op under the current payload (nothing
    left to detrigger) is skipped, and the ladder behaves as if none were
    stored — no request is spent on a duplicate of the retries."""
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    completions = StubCompletions(reply("hi"), error=[code_18_err, code_18_err])
    messages = [{"role": "system", "content": "plain persona"}, {"role": "user", "content": "hi"}]

    result = await client_with(config, completions).complete(messages, security_mode="detrigger")

    assert len(completions.requests) == 3  # the 2 blind retries, then success
    assert result.security_sanitization_mode is None


class StickyParamGate:
    """An endpoint that only accepts a request once BOTH the neutral_system
    sanitization is applied AND ``max_completion_tokens`` has been dropped —
    the winning combination a stored mode has to ride across the parameter
    variants. Anything else gets the parameter rejection (the parameter is
    still present) or the security rejection (the payload is still flagged)."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def create(self, **params):
        self.requests.append(params)
        messages = params["messages"]
        sanitized = "## Who I am" in messages[0]["content"]
        dropped = "max_completion_tokens" not in params
        if sanitized and dropped:
            return reply("ok")
        if not dropped:
            raise RuntimeError("Unsupported parameter: 'max_completion_tokens'")
        raise status_error(
            400,
            "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
        )


async def test_a_stored_mode_rides_every_parameter_variant(config) -> None:
    """A mode that won behind a parameter step-down must come back attached to
    the step-down variants too: on the next call variants[0] 400s on the
    parameter, and the variant with the dropped parameter and the sticky
    payload succeeds — two requests, no fallback ladder re-run."""
    gate = StickyParamGate()
    client = client_with(config, gate)
    reasoning_config(config, max_tokens=4000)
    messages = persona_messages()

    first = await client.complete(messages)

    assert first.security_sanitization_mode == "neutral_system"
    # The ladder had to derive the combination: the full-params variant, the
    # max_tokens step-down, two blind retries of it, then the detrigger and
    # neutral_system attempts.
    assert len(gate.requests) == 6

    second = await client.complete(messages, security_mode="neutral_system")

    assert len(gate.requests) == 8  # two more, no ladder re-run
    refused, won = gate.requests[6], gate.requests[7]
    # variants[0]: the sticky payload on the full parameters, refused on the
    # parameter; then the step-down variant, sticky payload and all, accepted.
    assert "max_completion_tokens" in refused
    assert "## Who I am" in refused["messages"][0]["content"]
    assert "max_tokens" in won and "max_completion_tokens" not in won
    assert "## Who I am" in won["messages"][0]["content"]
    assert second.security_sanitization_mode == "neutral_system"
    # The caller's list is still untouched.
    assert "Astolfo" in messages[0]["content"]


async def test_a_security_rejection_on_a_param_variant_resamples_the_sticky_payload(
    config,
) -> None:
    """The sticky payload rides the param step-downs: when the security
    rejection lands on one of them, the fallback resamples that same payload
    (bounded) before stepping to stronger modes — which inherit the step-down."""
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    param_err = RuntimeError("Unsupported parameter: 'max_completion_tokens'")
    completions = StubCompletions(
        reply("ok"), error=[param_err, code_18_err, code_18_err, code_18_err]
    )
    reasoning_config(config, max_tokens=4000)
    messages = persona_messages()

    result = await client_with(config, completions).complete(
        messages, security_mode="neutral_system"
    )

    # variants[0] (sticky, full params) 400s on the parameter; variants[1]
    # (sticky, max_tokens) is security-rejected; the fallback resamples that
    # sticky payload twice, then minimal_system — on the step-down params — wins.
    assert len(completions.requests) == 5
    for resample in completions.requests[2:4]:
        assert resample["messages"] == completions.requests[1]["messages"]
        assert "## Who I am" in resample["messages"][0]["content"]
        assert resample["max_tokens"] == 4000
        assert "max_completion_tokens" not in resample
    # Detrigger is a no-op on the already-neutral payload and is never spent.
    for sent in completions.requests:
        assert "cheerful knight companion" not in sent["messages"][0]["content"]
    won = completions.requests[4]
    assert won["messages"][0]["content"] == "You are a helpful assistant."
    assert won["max_tokens"] == 4000
    assert "max_completion_tokens" not in won
    assert result.security_sanitization_mode == "minimal_system"


async def test_the_ladder_does_not_apply_without_reasoning_mode(config) -> None:
    """A non-reasoning request sends one variant, so an endpoint that dislikes
    the message shape is told once rather than three times."""
    completions = StubCompletions(error=RuntimeError("unsupported parameter: whatever"))
    with pytest.raises(LLMError):
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert len(completions.requests) == 1


async def test_a_reasoning_model_failure_names_the_config_fix(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    completions = StubCompletions(
        error=status_error(400, "temperature is only supported when set to 1")
    )
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    message = str(caught.value)
    assert "reasoning = true" in message
    assert "max_completion_tokens" in message


async def test_no_reasoning_hint_when_already_in_reasoning_mode(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    reasoning_config(config)
    completions = StubCompletions(
        error=status_error(400, "temperature is only supported when set to 1")
    )
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "reasoning = true" not in str(caught.value)


# -- reading the trace back -------------------------------------------------- #


async def test_the_reasoning_field_is_captured(config) -> None:
    completions = StubCompletions(reply("42", reasoning="counted the letters first"))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.reasoning == "counted the letters first"
    assert result.text == "42"


async def test_reasoning_tokens_are_recorded_when_reported(config) -> None:
    completions = StubCompletions(reply("42", reasoning="thinking", reasoning_tokens=310))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.usage["reasoning"] == 310


async def test_absent_reasoning_token_details_are_tolerated(config) -> None:
    """Most providers do not report the split, and a missing one must not be
    mistaken for zero-and-therefore-broken."""
    completions = StubCompletions(reply("42", reasoning="thinking"))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "reasoning" not in result.usage
    assert result.usage["completion"] == 7


async def test_inline_think_tags_never_reach_the_answer(config) -> None:
    completions = StubCompletions(reply("<think>weighing it up</think>here is the answer"))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.text == "here is the answer"
    assert result.reasoning == "weighing it up"


async def test_a_trace_field_wins_over_inline_tags(config) -> None:
    completions = StubCompletions(reply("<think>tags</think>answer", reasoning="from the field"))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.reasoning == "from the field"
    assert result.text == "answer"


async def test_a_non_reasoning_model_yields_no_trace(config) -> None:
    completions = StubCompletions(reply("just an answer"))
    result = await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert result.reasoning == ""


# --------------------------------------------------------------------------- #
# vision model routing
# --------------------------------------------------------------------------- #


def multimodal_message(text: str) -> dict:
    """A user turn carrying an image, exactly as the agent builds it for a photo."""
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }


async def test_plain_turns_use_the_default_model(config) -> None:
    config.llm.vision_model = "gpt-4o"
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert completions.requests[0]["model"] == "test-model"


async def test_an_image_turn_switches_to_the_vision_model(config) -> None:
    config.llm.vision_model = "gpt-4o"
    completions = StubCompletions(reply("i see a cat"))
    await client_with(config, completions).complete([multimodal_message("what is this?")])
    assert completions.requests[0]["model"] == "gpt-4o"


async def test_an_image_anywhere_in_history_routes_the_whole_request(config) -> None:
    """A text-only follow-up would still be rejected by the default model, so
    the vision model has to stay on until the image leaves the context."""
    config.llm.vision_model = "gpt-4o"
    completions = StubCompletions(reply("ok"))
    messages = [
        {"role": "user", "content": "what is this?"},
        {"role": "assistant", "content": "a cat"},
        multimodal_message("earlier"),
        {"role": "user", "content": "text-only follow-up"},
    ]
    await client_with(config, completions).complete(messages)
    assert completions.requests[0]["model"] == "gpt-4o"


async def test_an_unset_vision_model_sends_everything_to_the_default(config) -> None:
    config.llm.vision_model = ""
    completions = StubCompletions(reply("hi"))
    await client_with(config, completions).complete([multimodal_message("what is this?")])
    assert completions.requests[0]["model"] == "test-model"


async def test_the_vision_model_can_come_from_the_environment(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_VISION_MODEL", "qwen2-vl")
    completions = StubCompletions(reply("i see it"))
    await client_with(config, completions).complete([multimodal_message("what is this?")])
    assert completions.requests[0]["model"] == "qwen2-vl"


async def test_an_explicit_vision_model_beats_the_environment(config, monkeypatch) -> None:
    config.llm.vision_model = "gpt-4o"
    monkeypatch.setenv("OPENAI_VISION_MODEL", "qwen2-vl")
    completions = StubCompletions(reply("i see it"))
    await client_with(config, completions).complete([multimodal_message("what is this?")])
    assert completions.requests[0]["model"] == "gpt-4o"


async def test_a_failed_image_request_suggests_the_vision_setting(config) -> None:
    """The classic failure — photos to a text-only model — should name the fix."""
    config.llm.vision_model = ""
    completions = StubCompletions(error=RuntimeError("400 image input not supported"))
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([multimodal_message("what is this?")])
    message = str(caught.value)
    assert "vision_model" in message
    assert "test-model" in message


async def test_the_vision_hint_does_not_appear_without_an_image(config) -> None:
    config.llm.vision_model = ""
    completions = StubCompletions(error=RuntimeError("400 bad request"))
    with pytest.raises(LLMError) as caught:
        await client_with(config, completions).complete([{"role": "user", "content": "q"}])
    assert "vision_model" not in str(caught.value)


# --------------------------------------------------------------------------- #
# per-role routes: [llm.vision] gets its own client
# --------------------------------------------------------------------------- #


def test_build_llm_without_a_route_has_no_vision_client(config) -> None:
    assert build_llm(config).vision is None


def test_build_llm_attaches_the_vision_route(config, monkeypatch) -> None:
    monkeypatch.setenv("OR_API_KEY", "sk-or")
    config.llm.vision.model = "google/gemini-2.0-flash-001"
    config.llm.vision.base_url = "https://openrouter.ai/api/v1"
    config.llm.vision.api_key_env = "OR_API_KEY"

    client = build_llm(config)

    assert isinstance(client, OpenAICompatClient)
    assert client.vision is not None
    assert client.vision.config.api_key_env == "OR_API_KEY"
    assert client.vision.config.base_url_of() == "https://openrouter.ai/api/v1"
    assert client.vision.config.vision_model_of() == "google/gemini-2.0-flash-001"
    # The main client is untouched.
    assert client.config.base_url_of() != client.vision.config.base_url_of()


async def test_image_turns_go_to_the_vision_client(config) -> None:
    config.llm.vision.model = "vision-model"
    main = client_with(config, StubCompletions(reply("from main")))
    vision_completions = StubCompletions(reply("from vision"))
    vision = OpenAICompatClient(config.llm.vision_route_of())
    vision_used: list[str] = []
    vision._client_for = lambda key: vision_used.append(key) or StubClient(vision_completions)  # type: ignore[method-assign]
    main.vision = vision

    text_only = [{"role": "user", "content": "plain question"}]
    assert (await main.complete(text_only)).text == "from main"
    assert vision_used == []

    with_image = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]
    assert (await main.complete(with_image)).text == "from vision"
    assert vision_used != []
    # The vision client sent its own model id.
    assert vision_completions.requests[0]["model"] == "vision-model"


# --------------------------------------------------------------------------- #
# streaming (§7b): on_delta, and the ladder around it
# --------------------------------------------------------------------------- #


def chunk(*, content=None, reasoning=None, tool=None, finish=None, usage=None):
    """One streamed chunk, shaped like the SDK's.

    *tool* is ``(index, id, name, arguments)`` — the id and name only appear
    in the first fragment of a call, exactly as providers send them.
    """
    delta = SimpleNamespace()
    if content is not None:
        delta.content = content
    if reasoning is not None:
        delta.reasoning_content = reasoning
    if tool is not None:
        index, call_id, name, arguments = tool
        delta.tool_calls = [
            SimpleNamespace(
                index=index,
                id=call_id,
                function=SimpleNamespace(name=name, arguments=arguments),
            )
        ]
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish)],
        usage=usage,
    )


class _Iterator:
    def __init__(self, items: list) -> None:
        self._items = list(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)


class DyingStream(_Iterator):
    """Yields its chunks, then raises *error* instead of ending — a
    connection that drops mid-answer."""

    def __init__(self, items: list, error: BaseException) -> None:
        super().__init__(items)
        self._error = error

    async def __anext__(self):
        if not self._items:
            raise self._error
        return self._items.pop(0)


class StreamCompletions:
    """``create(stream=True)`` hands back an async iterator of chunks.

    Each entry of *attempts* is one request: an exception (raised at
    ``create``, before a single chunk), a list of chunks, or a stream object
    for a mid-stream failure. Entries are consumed in order and the last one
    repeats, so a single-attempt test also survives an unexpected retry —
    which the request count then exposes.
    """

    def __init__(self, *attempts) -> None:
        self.attempts = list(attempts)
        self.requests: list[dict] = []

    async def create(self, **params):
        self.requests.append(params)
        if not params.get("stream"):
            raise AssertionError("the streaming path must ask for stream=True")
        if not self.attempts:
            raise AssertionError(f"unexpected request #{len(self.requests)}")
        attempt = self.attempts.pop(0) if len(self.attempts) > 1 else self.attempts[0]
        if isinstance(attempt, BaseException):
            raise attempt
        if isinstance(attempt, list):
            return _Iterator(attempt)
        return attempt


def collector(into: list) -> Callable:
    async def on_delta(kind: str, text: str) -> None:
        into.append((kind, text))

    return on_delta


async def test_deltas_arrive_in_order_and_the_reply_parses_like_a_whole_one(config) -> None:
    stream = StreamCompletions(
        [chunk(), chunk(content="Hel"), chunk(content="lo, world"), chunk(finish="stop")]
    )
    seen: list[tuple[str, str]] = []

    result = await client_with(config, stream).complete(
        [{"role": "user", "content": "q"}], on_delta=collector(seen)
    )

    assert seen == [(DELTA_TEXT, "Hel"), (DELTA_TEXT, "lo, world")]
    assert result.text == "Hello, world"
    assert stream.requests[0]["stream"] is True
    # No usage arrives unless the request asked for stream_options, which not
    # every endpoint accepts — so a streamed reply falls back to the context
    # window's estimator, like a provider that never reports usage.
    assert result.usage == {}


async def test_without_a_callback_nothing_streams(config) -> None:
    """The bot and the REPL must keep their exact request shape."""
    completions = StubCompletions(reply("hi"))

    await client_with(config, completions).complete([{"role": "user", "content": "q"}])

    assert "stream" not in completions.requests[0]


async def test_the_ladder_steps_down_before_any_delta_is_sent(config) -> None:
    """A parameter rejection arrives at ``create`` — pre-token — so stepping
    down to a plainer variant shows the viewer nothing twice."""
    reasoning_config(config, max_tokens=4000)
    stream = StreamCompletions(
        RuntimeError("Unsupported parameter: 'max_completion_tokens'"),
        [chunk(content="answered"), chunk(finish="stop")],
    )
    seen: list[tuple[str, str]] = []

    result = await client_with(config, stream).complete(
        [{"role": "user", "content": "q"}], on_delta=collector(seen)
    )

    assert [text for _, text in seen] == ["answered"]
    assert result.text == "answered"
    assert len(stream.requests) == 2
    assert "max_completion_tokens" not in stream.requests[1]


async def test_a_failing_stored_mode_streams_the_same_ladder(config) -> None:
    """With an on_delta viewer, a stored mode that stops working behaves
    exactly as it does unstreamed: the payload is resampled as itself, then a
    stronger mode wins. Every refusal lands at create — before a token — so
    the text is delivered once."""
    code_18_err = status_error(
        400,
        "Error code: 400 - {'error': {'message': 'Inappropriate input/output rejected for security reasons', 'type': 'invalid_request_error', 'code': '18'}}",
    )
    stream = StreamCompletions(
        code_18_err,
        code_18_err,
        code_18_err,
        [chunk(content="safe answer"), chunk(finish="stop")],
    )
    seen: list[tuple[str, str]] = []
    messages = persona_messages()

    result = await client_with(config, stream).complete(
        messages, security_mode="neutral_system", on_delta=collector(seen)
    )

    # Same request count as the unstreamed ladder: the stored payload, its
    # two resamples, then minimal_system — detrigger is a no-op on the
    # already-neutral payload and neutral_system is the mode that just failed.
    assert len(stream.requests) == 4
    assert "Astolfo" not in stream.requests[0]["messages"][0]["content"]
    for resample in stream.requests[1:3]:
        assert resample["messages"] == stream.requests[0]["messages"]
    assert stream.requests[3]["messages"][0]["content"] == "You are a helpful assistant."
    assert [text for _, text in seen] == ["safe answer"]
    assert result.text == "safe answer"
    assert result.security_sanitization_mode == "minimal_system"
    # Sanitization rewrote a copy: the caller's list still carries the persona.
    assert "Astolfo" in messages[0]["content"]


async def test_a_key_rotation_before_the_first_token_duplicates_nothing(
    config, monkeypatch
) -> None:
    pooled(config, monkeypatch, "sk-90", "sk-91")
    stream = StreamCompletions(
        status_error(429),
        [chunk(content="one answer"), chunk(finish="stop")],
    )
    seen: list[tuple[str, str]] = []
    client = client_with(config, stream)

    result = await client.complete([{"role": "user", "content": "q"}], on_delta=collector(seen))

    assert [text for _, text in seen] == ["one answer"]
    assert result.text == "one answer"
    assert client.used_keys == ["sk-90", "sk-91"]


async def test_an_empty_retry_never_replays_the_thinking(config, monkeypatch) -> None:
    """The thinking-only response some servers return: attempt 1 thinks and
    says nothing, attempt 2 answers. The viewer saw attempt 1's trace, so
    attempt 2's stays off the wire — its content still streams, and the reply
    carries the attempt that succeeded."""

    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("lumi.llm.openai_compat.asyncio.sleep", no_wait)
    stream = StreamCompletions(
        [chunk(reasoning="first thought"), chunk(finish="stop")],
        [
            chunk(reasoning="second thought"),
            chunk(content="the answer"),
            chunk(finish="stop"),
        ],
    )
    seen: list[tuple[str, str]] = []

    result = await client_with(config, stream).complete(
        [{"role": "user", "content": "q"}], on_delta=collector(seen)
    )

    assert seen == [(DELTA_THINKING, "first thought"), (DELTA_TEXT, "the answer")]
    assert len(stream.requests) == 2
    assert result.text == "the answer"
    assert result.reasoning == "second thought"


async def test_a_stream_that_dies_after_text_does_not_retry(config) -> None:
    """The first token commits the call: replaying would show the answer
    twice, so the failure is terminal — and the key is not parked for it."""
    stream = StreamCompletions(DyingStream([chunk(content="partial")], status_error(503)))
    seen: list[tuple[str, str]] = []

    with pytest.raises(LLMError, match="while the answer was streaming") as caught:
        await client_with(config, stream).complete(
            [{"role": "user", "content": "q"}], on_delta=collector(seen)
        )

    assert [text for _, text in seen] == ["partial"]
    assert len(stream.requests) == 1, "no retry, no rotation once text is out"
    assert "test-model" in str(caught.value)  # the endpoint is named anyway


async def test_a_stream_that_dies_before_anything_is_streamed_is_retried(
    config, monkeypatch
) -> None:
    async def no_wait(_seconds: float) -> None:
        return None

    monkeypatch.setattr("lumi.llm.openai_compat.asyncio.sleep", no_wait)
    stream = StreamCompletions(
        DyingStream([], status_error(503)),
        [chunk(content="recovered"), chunk(finish="stop")],
    )
    seen: list[tuple[str, str]] = []

    result = await client_with(config, stream).complete(
        [{"role": "user", "content": "q"}], on_delta=collector(seen)
    )

    assert [text for _, text in seen] == ["recovered"]
    assert result.text == "recovered"
    assert len(stream.requests) == 2


async def test_streamed_tool_calls_assemble_their_arguments(config) -> None:
    stream = StreamCompletions(
        [
            chunk(tool=(0, "c1", "run_shell", '{"comm')),
            chunk(tool=(0, None, None, 'and": "ls"}')),
            chunk(finish="tool_calls"),
        ]
    )
    seen: list[tuple[str, str]] = []

    result = await client_with(config, stream).complete(
        [{"role": "user", "content": "q"}], on_delta=collector(seen)
    )

    assert result.wants_tools
    call = result.tool_calls[0]
    assert (call.id, call.name) == ("c1", "run_shell")
    assert call.arguments == {"command": "ls"}
    assert seen == [], "tool-call plumbing is not answer text"


async def test_streamed_tool_calls_without_index_keep_separate_calls(config) -> None:
    """Some providers omit `index`. A fresh id must start a new call instead
    of appending the second call's arguments to the first and dropping its id
    and name."""
    stream = StreamCompletions(
        [
            chunk(tool=(None, "c1", "run_shell", '{"comm')),
            chunk(tool=(None, None, None, 'and": "ls"}')),
            chunk(tool=(None, "c2", "read_file", '{"pa')),
            chunk(tool=(None, None, None, 'th": "a.md"}')),
            chunk(finish="tool_calls"),
        ]
    )
    seen: list[tuple[str, str]] = []

    result = await client_with(config, stream).complete(
        [{"role": "user", "content": "q"}], on_delta=collector(seen)
    )

    assert [(call.id, call.name) for call in result.tool_calls] == [
        ("c1", "run_shell"),
        ("c2", "read_file"),
    ]
    assert result.tool_calls[0].arguments == {"command": "ls"}
    assert result.tool_calls[1].arguments == {"path": "a.md"}
    assert seen == [], "tool-call plumbing is not answer text"


async def test_the_vision_route_forwards_on_delta(config) -> None:
    main = client_with(config, StubCompletions(reply("unused")))
    seen: dict[str, Any] = {}

    class RecordingVision:
        async def complete(self, messages, *, tools=None, on_delta=None):
            seen["on_delta"] = on_delta
            return SimpleNamespace(text="from vision")

    main.vision = RecordingVision()
    with_image = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]
    callback = collector([])

    result = await main.complete(with_image, on_delta=callback)

    assert result.text == "from vision"
    assert seen["on_delta"] is callback


async def test_the_vision_route_receives_the_stored_security_mode(config) -> None:
    """The stored mode follows the conversation whichever route serves it:
    an image-bearing turn hands it to the [llm.vision] sub-client — and only
    when one is stored, since the parameter is this adapter's extension, not
    every client's."""
    main = client_with(config, StubCompletions(reply("unused")))
    seen: dict[str, Any] = {}

    class RecordingVision:
        async def complete(self, messages, *, tools=None, on_delta=None, **kwargs):
            seen["kwargs"] = kwargs
            return SimpleNamespace(text="from vision")

    main.vision = RecordingVision()
    with_image = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        }
    ]

    result = await main.complete(with_image, security_mode="neutral_system")

    assert result.text == "from vision"
    assert seen["kwargs"] == {"security_mode": "neutral_system"}

    await main.complete(with_image)

    assert seen["kwargs"] == {}, "with no mode stored, no kwarg goes out"


# --------------------------------------------------------------------------- #
# imagegen: the provider-returned image URL is guarded before it is fetched
# --------------------------------------------------------------------------- #


def image_client() -> ImageGenClient:
    """A keyless custom endpoint, the way a self-hosted image server is wired."""
    return ImageGenClient(ImageGenConfig(base_url="http://api.example/v1", model="local-image"))


def fake_http(monkeypatch: pytest.MonkeyPatch, *, post_data: dict, get_reply=None):
    """Swap httpx.AsyncClient for a stub: one scripted POST JSON body, one
    scripted GET reply (``None`` means any GET is a test failure). Records
    every request it saw."""
    import httpx

    requests: list = []

    class FakeResponse:
        def __init__(self, *, status_code=200, json_data=None, content=b"", url="", headers=None):
            self.status_code = status_code
            self._json = json_data
            self.content = content
            self.url = url
            self.headers = headers or {"content-type": "image/png"}
            self.text = json.dumps(json_data or {})

        def json(self):
            return self._json

    class FakeAsyncClient:
        def __init__(self, **kwargs) -> None:
            requests.append(("client", kwargs))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, *, json):
            requests.append(("post", url, json))
            return FakeResponse(json_data=post_data)

        async def get(self, url):
            requests.append(("get", url))
            if get_reply is None:
                raise AssertionError(f"GET {url} must never be issued by this test")
            return get_reply

        def stream(self, method, url):
            # Downloads go through client.stream() so the size cap can cut a
            # hostile body off mid-flight; the stub streams the scripted
            # reply as a single chunk.
            requests.append(("get", url))
            if get_reply is None:
                raise AssertionError(f"GET {url} must never be issued by this test")

            class FakeStreamResponse:
                def __init__(self, reply):
                    self.status_code = reply.status_code
                    self.url = reply.url
                    self.headers = reply.headers
                    self._content = reply.content

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def aiter_bytes(self):
                    yield self._content

            return FakeStreamResponse(get_reply)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    return requests


async def test_a_provider_url_to_an_internal_address_is_refused_unfetched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The image URL comes from the endpoint's response body, so it is guarded
    like any fetched URL: a loopback target is named and never requested."""
    requests = fake_http(monkeypatch, post_data={"data": [{"url": "http://127.0.0.1/x"}]})

    with pytest.raises(LLMError, match="refused"):
        await image_client().generate("a red cube")

    assert ("get", "http://127.0.0.1/x") not in requests


async def test_a_public_image_url_is_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    get_reply = SimpleNamespace(
        status_code=200,
        content=b"PNGBYTES",
        url="http://img.example/pic.png",
        headers={"content-type": "image/png"},
    )
    fake_http(
        monkeypatch,
        post_data={"data": [{"url": "http://img.example/pic.png"}]},
        get_reply=get_reply,
    )

    mime, blob = await image_client().generate("a red cube")

    assert (mime, blob) == ("image/png", b"PNGBYTES")


async def test_a_redirect_to_an_internal_address_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """follow_redirects=True exposes the final URL: a clean start that 302s
    into the internal network is refused before the bytes are used."""
    get_reply = SimpleNamespace(
        status_code=200,
        content=b"SECRET",
        url="http://127.0.0.1/private",
        headers={"content-type": "image/png"},
    )
    fake_http(
        monkeypatch, post_data={"data": [{"url": "http://img.example/a.png"}]}, get_reply=get_reply
    )

    with pytest.raises(LLMError, match="refused after redirecting"):
        await image_client().generate("a red cube")

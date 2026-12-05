"""The image_gen tool: endpoint dispatch, project save, artifact delivery."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest

from lumi.config import ImageGenConfig, load_config
from lumi.llm.base import LLMError
from lumi.llm.image_api import ImageGenClient
from lumi.tools import build_registry
from lumi.tools.base import ToolContext, ToolError
from lumi.tools.imagegen import ImageGenTool, _stem

#: A valid 1x1 transparent PNG.
PNG_1PX = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
    "hKmMIQAAAABJRU5ErkJggg=="
)


class StubClient:
    """Stands in for the HTTP client; records calls, replays results."""

    def __init__(self, *results: tuple[str, bytes] | LLMError) -> None:
        self.results = list(results)
        self.calls: list[tuple[str, str]] = []

    async def generate(self, prompt: str, size: str = "") -> tuple[str, bytes]:
        self.calls.append((prompt, size))
        result = self.results.pop(0)
        if isinstance(result, LLMError):
            raise result
        return result


def make_tool(tmp_path: Path, toml: str = "") -> ImageGenTool:
    (tmp_path / "PERSONALITY.md").write_text("x\n", encoding="utf-8")
    (tmp_path / "config.toml").write_text(
        "[bot]\nrequire_owner = false\n[llm]\nmodel = 'test-model'\n" + toml,
        encoding="utf-8",
    )
    (tmp_path / "workspace").mkdir(exist_ok=True)
    return ImageGenTool(load_config(tmp_path))


@pytest.fixture
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


#: The OpenAI endpoint with its model named — the minimal working config,
#: which availability requires (an unset model keeps the tool off).
OPENAI_TOML = '[tools.image_gen]\nmodel = "gpt-image-2"\n'


def test_an_unset_model_keeps_the_tool_off(key: None, tmp_path: Path) -> None:
    """model_of() would quietly fall back to OpenAI's default; the
    availability gate reads the raw field instead, so an unconfigured tool
    says what is missing rather than posing as configured."""
    assert make_tool(tmp_path).available() == (
        False,
        'tools.image_gen.model is not set (e.g. model = "gpt-image-2")',
    )


def test_unavailable_without_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ok, reason = make_tool(tmp_path, toml=OPENAI_TOML).available()
    assert not ok
    assert "OPENAI_API_KEY" in reason


def test_available_with_key(key: None, tmp_path: Path) -> None:
    assert make_tool(tmp_path, toml=OPENAI_TOML).available() == (True, "")


def test_unavailable_without_httpx(
    key: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The client imports httpx per request; say so instead of failing on every prompt."""
    import builtins

    real_import = builtins.__import__

    def no_httpx(name, *args, **kwargs):
        if name == "httpx":
            raise ImportError("No module named 'httpx'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_httpx)

    ok, reason = make_tool(tmp_path, toml=OPENAI_TOML).available()

    assert not ok
    assert "httpx" in reason


async def test_a_keyless_endpoint_sends_no_auth_header(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import httpx

    captured: dict = {}

    class FakeResponse:
        status_code = 200
        text = "{}"

        def json(self):
            return {"data": [{"b64_json": PNG_1PX}]}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured["headers"] = kwargs.get("headers")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, *, json):
            captured["url"] = url
            return FakeResponse()

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    tool = make_tool(
        tmp_path,
        toml='[tools.image_gen]\nbase_url = "http://localhost:8787/v1"\nmodel = "local-image"\n',
    )
    tool._api = ImageGenClient(tool._settings)

    result = await tool.invoke({"prompt": "a red cube"}, ToolContext())

    assert result.ok
    assert "Authorization" not in (captured["headers"] or {})
    assert captured["url"] == "http://localhost:8787/v1/images/generations"


async def test_a_hosted_endpoint_without_key_is_named_before_any_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tool = make_tool(tmp_path)
    tool._api = ImageGenClient(tool._settings)

    with pytest.raises(ToolError, match="OPENAI_API_KEY is not set"):
        await tool.invoke({"prompt": "x"}, ToolContext())


async def test_generate_saves_png_and_registers_artifact(key: None, tmp_path: Path) -> None:
    tool = make_tool(tmp_path)
    tool._api = StubClient(("image/png", base64.b64decode(PNG_1PX)))

    result = await tool.invoke({"prompt": "a red cube on white"}, ToolContext())

    assert result.ok
    image = tmp_path / result.data["path"]
    assert image.read_bytes() == base64.b64decode(PNG_1PX)
    assert image.suffix == ".png"
    assert image.parent == (tmp_path / "workspace" / "images").resolve()
    (artifact,) = result.artifacts
    assert artifact.path == result.data["path"]
    assert artifact.absolute.is_file()
    # No chat in the context: the CLI stages under its literal scope.
    assert artifact.absolute.is_relative_to(tmp_path / "data" / "outbox" / "cli")


async def test_the_artifact_is_staged_under_the_requesting_chat(key: None, tmp_path: Path) -> None:
    """Outbox copies are per chat, like the files tool stages them."""
    tool = make_tool(tmp_path)
    tool._api = StubClient(("image/png", base64.b64decode(PNG_1PX)))

    result = await tool.invoke({"prompt": "chat bound"}, ToolContext(chat_id=42))

    assert result.ok
    (artifact,) = result.artifacts
    assert artifact.absolute.is_relative_to(tmp_path / "data" / "outbox" / "42")


async def test_size_reaches_the_client(key: None, tmp_path: Path) -> None:
    tool = make_tool(tmp_path)
    stub = StubClient(("image/png", base64.b64decode(PNG_1PX)))
    tool._api = stub

    await tool.invoke({"prompt": "wide", "size": "1536x1024"}, ToolContext())

    assert stub.calls == [("wide", "1536x1024")]


async def test_http_error_becomes_tool_error(key: None, tmp_path: Path) -> None:
    tool = make_tool(tmp_path)
    tool._api = StubClient(LLMError("HTTP 400: unknown size"))

    with pytest.raises(ToolError, match="unknown size"):
        await tool.invoke({"prompt": "x"}, ToolContext())


async def test_unknown_mime_is_refused(key: None, tmp_path: Path) -> None:
    tool = make_tool(tmp_path)
    tool._api = StubClient(("image/x-weird", b"bits"))

    with pytest.raises(ToolError, match="image/x-weird"):
        await tool.invoke({"prompt": "x"}, ToolContext())


async def test_empty_prompt_fails(key: None, tmp_path: Path) -> None:
    tool = make_tool(tmp_path)
    tool._api = StubClient()

    result = await tool.invoke({"prompt": "  "}, ToolContext())

    assert not result.ok


def test_an_overridden_endpoint_without_key_is_available(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A base_url away from OpenAI's default is the owner's endpoint: keyless."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tool = make_tool(
        tmp_path,
        toml='[tools.image_gen]\nbase_url = "http://localhost:8787/v1"\nmodel = "local-image"\n',
    )
    assert tool.available() == (True, "")


def test_a_custom_endpoint_without_a_model_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No image model id is portable: another host must name its own."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tool = make_tool(tmp_path, toml='[tools.image_gen]\nbase_url = "http://localhost:8787/v1"\n')
    ok, reason = tool.available()
    assert not ok
    assert "tools.image_gen" in reason and "model" in reason


def test_the_model_default_belongs_to_openai() -> None:
    assert ImageGenConfig().model_of() == "gpt-image-2"
    assert ImageGenConfig(base_url="https://api.openai.com/v1/").model_of() == "gpt-image-2"
    custom = ImageGenConfig(base_url="https://img.example/v1")
    assert custom.model_of() == ""
    assert custom.model_problem() == custom.config_problem()
    assert "model" in custom.model_problem()


def test_an_empty_base_url_means_openai() -> None:
    config = ImageGenConfig()
    assert config.base_url_of() == "https://api.openai.com/v1"
    assert config.needs_key()
    assert ImageGenConfig(base_url="http://host/v1/").base_url_of() == "http://host/v1"


def test_openai_by_another_name_still_needs_its_key() -> None:
    """The endpoint decides, not a provider label: OpenAI's URL is OpenAI."""
    config = ImageGenConfig(base_url="https://api.openai.com/v1/")
    assert config.needs_key()


def test_an_invalid_base_url_is_rejected() -> None:
    assert "base_url" in ImageGenConfig(base_url="not-a-url").endpoint_problem()


def test_stem_is_safe_and_bounded() -> None:
    stem = _stem("A very long prompt: with punctuation!! and Ünïcödé " * 5)
    assert len(stem) <= 80
    assert "/" not in stem and "!" not in stem
    assert _stem("???").endswith("image")  # timestamp-prefixed fallback


def test_registry_builds_image_gen(key: None, tmp_path: Path) -> None:
    config = load_config(tmp_path)
    registry = build_registry(config, memory=None)  # type: ignore[arg-type]
    assert "image_gen" in registry


def test_registry_respects_enabled_list(key: None, tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        "[bot]\nrequire_owner = false\n[llm]\nmodel = 'test-model'\n"
        '[tools]\nenabled = ["image_gen"]\n',
        encoding="utf-8",
    )
    registry = build_registry(load_config(tmp_path), memory=None)  # type: ignore[arg-type]
    assert registry.names() == ["image_gen"]


def fake_http(monkeypatch: pytest.MonkeyPatch, *statuses: int) -> list[dict]:
    """Patch ``httpx.AsyncClient`` with a recorder; returns each request.

    Statuses are answered in order, the last one repeating. Every request
    records the URL, headers and JSON body it was given, so a test can assert
    which key was sent to which host.
    """
    import httpx

    remaining = list(statuses)
    seen: list[dict] = []
    ok_body = '{"data": [{"b64_json": "' + PNG_1PX + '"}]}'

    class FakeResponse:
        def __init__(self, status: int) -> None:
            self.status_code = status
            self.text = (
                '{"error": {"message": "Authorization Not Found"}}' if status >= 400 else ok_body
            )

        def json(self) -> dict:
            return {"data": [{"b64_json": PNG_1PX}]} if self.status_code < 400 else {}

    class FakeAsyncClient:
        def __init__(self, **kwargs) -> None:
            self.headers = kwargs.get("headers") or {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, *, json):
            status = remaining.pop(0) if remaining else 200
            seen.append({"url": url, "headers": self.headers, "body": json})
            return FakeResponse(status)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    return seen


SENSENOVA_TOML = (
    '[tools.image_gen]\nbase_url = "https://token.sensenova.cn/v1"\nmodel = "sensenova-u1.5-lite"\n'
)


async def test_a_custom_endpoints_key_comes_from_the_named_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SenseNova keeps its key in SENSENOVA_API_KEY, not OPENAI_API_KEY."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("SENSENOVA_API_KEY", "sk-sensenova")
    seen = fake_http(monkeypatch)
    tool = make_tool(tmp_path, toml=SENSENOVA_TOML + 'api_key_env = "SENSENOVA_API_KEY"\n')
    tool._api = ImageGenClient(tool._settings)

    result = await tool.invoke({"prompt": "a red cube"}, ToolContext())

    assert result.ok
    (request,) = seen
    assert request["url"] == "https://token.sensenova.cn/v1/images/generations"
    assert request["headers"]["Authorization"] == "Bearer sk-sensenova"


async def test_a_keyless_401_says_no_header_was_sent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The provider's "Authorization Not Found" is about a missing header: say
    so and name the knob, instead of leaving the owner to guess at the key."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("SENSENOVA_API_KEY", raising=False)
    fake_http(monkeypatch, 401)
    tool = make_tool(tmp_path, toml=SENSENOVA_TOML)
    tool._api = ImageGenClient(tool._settings)

    with pytest.raises(ToolError) as failure:
        await tool.invoke({"prompt": "x"}, ToolContext())

    message = str(failure.value)
    assert "HTTP 401" in message
    assert "No Authorization header was sent" in message
    assert "api_key_env" in message and "SENSENOVA_API_KEY" in message
    # The owner configures through .env, so the line to add is spelled out.
    assert "LUMI__TOOLS__IMAGE_GEN__API_KEY_ENV=SENSENOVA_API_KEY" in message


async def test_a_rejected_key_falls_through_to_the_next(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A dead first key must not kill every generation while chat rotates."""
    monkeypatch.setenv("SENSENOVA_API_KEY", "sk-dead, sk-live")
    seen = fake_http(monkeypatch, 401)
    tool = make_tool(tmp_path, toml=SENSENOVA_TOML + 'api_key_env = "SENSENOVA_API_KEY"\n')
    tool._api = ImageGenClient(tool._settings)

    result = await tool.invoke({"prompt": "a red cube"}, ToolContext())

    assert result.ok
    assert [request["headers"]["Authorization"] for request in seen] == [
        "Bearer sk-dead",
        "Bearer sk-live",
    ]


async def test_a_single_rejected_key_is_named_in_the_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One key that is refused says which variable holds it — "the key",
    not a count — so the owner knows what to replace."""
    monkeypatch.setenv("SENSENOVA_API_KEY", "sk-dead")
    seen = fake_http(monkeypatch, 401)
    tool = make_tool(tmp_path, toml=SENSENOVA_TOML + 'api_key_env = "SENSENOVA_API_KEY"\n')
    tool._api = ImageGenClient(tool._settings)

    with pytest.raises(ToolError) as failure:
        await tool.invoke({"prompt": "x"}, ToolContext())

    assert len(seen) == 1
    message = str(failure.value)
    assert "The endpoint rejected the key in SENSENOVA_API_KEY" in message
    assert "revoked" in message
    assert "No Authorization header was sent" not in message


async def test_every_rejected_key_is_named_in_the_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("SENSENOVA_API_KEY", "sk-a, sk-b")
    seen = fake_http(monkeypatch, 401, 403)
    tool = make_tool(tmp_path, toml=SENSENOVA_TOML + 'api_key_env = "SENSENOVA_API_KEY"\n')
    tool._api = ImageGenClient(tool._settings)

    with pytest.raises(ToolError) as failure:
        await tool.invoke({"prompt": "x"}, ToolContext())

    assert len(seen) == 2
    assert "all 2 keys in SENSENOVA_API_KEY" in str(failure.value)

"""Config loading: defaults, TOML, env overrides, and coercion."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from lumi.config import (
    BotConfig,
    Config,
    ConfigError,
    LLMConfig,
    ToolsConfig,
    load_config,
    validate,
)
from lumi.paths import user_config_dir


def test_loads_the_committed_config(project) -> None:
    config = load_config(project)
    assert config.root == project
    assert config.llm.model == "test-model"
    assert config.tools.shell.cwd == "workspace"
    assert config.owner_id == 42
    assert config.telegram_token == "test-token"


def test_paths_are_derived_from_the_project_root(project) -> None:
    config = load_config(project)
    assert config.personality_file == project / "PERSONALITY.md"
    assert config.memory_file == project / "MEMORY.md"
    assert config.data_dir == project / "data"
    assert config.history_dir == project / "data" / "history"
    assert config.shell_cwd == project / "workspace"
    assert config.log_file == project / "data" / "logs" / "lumi.log"


def test_memory_is_scoped_per_chat_under_data_memory(project) -> None:
    config = load_config(project)
    assert config.memory_dir == project / "data" / "memory"
    assert config.default_memory_scope == "42"  # the owner's Telegram id
    assert config.memory_scope_of(42) == "42"  # private chat = the user
    assert config.memory_scope_of(-100123) == "-100123"  # group = the group
    assert config.memory_scope_of("cli") == "42"  # the terminal shares the owner's memory
    assert config.memory_scope_of(None) == "42"


def test_without_an_owner_id_the_cli_gets_its_own_scope(project, monkeypatch) -> None:
    env = project / ".env"
    env.write_text(
        "\n".join(
            line
            for line in env.read_text(encoding="utf-8").splitlines()
            if not line.startswith("TELEGRAM_OWNER_ID")
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TELEGRAM_OWNER_ID", raising=False)
    config = load_config(project)
    assert config.default_memory_scope == "cli"
    assert config.memory_scope_of("cli") == "cli"


def test_build_memory_store_wires_the_scoped_paths(project) -> None:
    config = load_config(project)
    store = config.build_memory_store()
    assert store.directory == project / "data" / "memory"
    assert store.default_scope == "42"
    assert store.seed_file == project / "MEMORY.md"
    assert store.path_for(-100) == project / "data" / "memory" / "-100" / "MEMORY.md"


def test_env_overrides_toml(project, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__LLM__MODEL", "override-model")
    monkeypatch.setenv("LUMI__TOOLS__SHELL__TIMEOUT_SECONDS", "7")
    monkeypatch.setenv("LUMI__BOT__REQUIRE_OWNER", "false")
    config = load_config(project)

    assert config.llm.model == "override-model"
    assert config.tools.shell.timeout_seconds == 7
    assert config.bot.require_owner is False


def test_env_override_of_a_list(project, monkeypatch, caplog) -> None:
    """A legacy ``mcp`` entry still parses, but is dropped with a migration hint."""
    monkeypatch.setenv("LUMI__TOOLS__WEB__PROVIDER_ORDER", "mcp, tavily ,firecrawl")
    with caplog.at_level(logging.WARNING, logger="lumi.config"):
        config = load_config(project)

    assert config.tools.web.provider_order == ["tavily", "firecrawl"]
    assert any(
        "provider_order" in r.getMessage() and "mcp" in r.getMessage() for r in caplog.records
    )
    assert not [p for p in validate(config) if "provider_order" in p]


def test_permission_mode_comes_from_the_environment(project, monkeypatch) -> None:
    """``LUMI__TOOLS__MODE`` in .env or the shell sets the startup mode —
    the generic override machinery carries it like any other tools key."""
    monkeypatch.setenv("LUMI__TOOLS__MODE", "accept-edits")
    assert load_config(project).tools.mode == "accept-edits"

    # The raw value keeps the caller's case and whitespace; parse_mode folds
    # that to the canonical form at use time.
    monkeypatch.setenv("LUMI__TOOLS__MODE", "  BYPASS-SUDO  ")
    config = load_config(project)
    assert config.tools.mode == "  BYPASS-SUDO  "
    from lumi.tools.safety import parse_mode

    assert parse_mode(config.tools.mode).value == "bypass-sudo"

    # A typo is reported by validate() and answered with the default at use
    # time, never a crash.
    monkeypatch.setenv("LUMI__TOOLS__MODE", "sudo-everything")
    config = load_config(project)
    assert any("tools.mode" in p for p in validate(config))
    assert parse_mode(config.tools.mode).value == "default"


# --------------------------------------------------------------------------- #
# [tools.web.providers.*] maps onto the flat web fields
# --------------------------------------------------------------------------- #


def test_providers_sections_map_to_the_flat_web_fields(project) -> None:
    (project / "config.toml").write_text(
        "[tools.web.providers.tavily]\n"
        "search_depth = 'advanced'\n"
        "topic = 'news'\n\n"
        "[tools.web.providers.mcp]\n"
        "config_file = 'custom.json'\n"
        "[tools.web.providers.exa]\n"
        "search_type = 'neural'\n",
        encoding="utf-8",
    )
    config = load_config(project)

    assert config.tools.web.tavily.search_depth == "advanced"
    assert config.tools.web.tavily.topic == "news"
    assert config.tools.web.mcp.config_file == "custom.json"
    assert config.tools.web.exa.search_type == "neural"
    # Fields the section did not mention keep their defaults.
    assert config.tools.web.tavily.include_answer is True


def test_a_nested_env_override_beats_the_toml_section(project, monkeypatch) -> None:
    (project / "config.toml").write_text(
        "[tools.web.providers.tavily]\nsearch_depth = 'basic'\n", encoding="utf-8"
    )
    monkeypatch.setenv("LUMI__TOOLS__WEB__PROVIDERS__TAVILY__SEARCH_DEPTH", "advanced")
    assert load_config(project).tools.web.tavily.search_depth == "advanced"


def test_a_flat_env_override_beats_the_toml_section(project, monkeypatch) -> None:
    (project / "config.toml").write_text(
        "[tools.web.providers.tavily]\nsearch_depth = 'basic'\n", encoding="utf-8"
    )
    monkeypatch.setenv("LUMI__TOOLS__WEB__TAVILY__SEARCH_DEPTH", "advanced")
    assert load_config(project).tools.web.tavily.search_depth == "advanced"


def test_an_unknown_provider_table_is_warned_about(project, caplog) -> None:
    (project / "config.toml").write_text(
        "[tools.web.providers.askjeeves]\napi_key_env = 'ASKJEEVES_KEY'\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="lumi.config"):
        config = load_config(project)

    assert config.tools.web.tavily.search_depth == "basic"  # the tree still builds
    assert any("askjeeves" in record.getMessage() for record in caplog.records)


def test_optional_float_can_be_nulled(project, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__LLM__TEMPERATURE", "none")
    assert load_config(project).llm.temperature is None


def test_optional_float_still_parses_numbers(project, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__LLM__TEMPERATURE", "0.15")
    assert load_config(project).llm.temperature == pytest.approx(0.15)


def test_unparseable_int_keeps_the_default(project, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__TOOLS__SHELL__TIMEOUT_SECONDS", "not-a-number")
    assert load_config(project).tools.shell.timeout_seconds == 60


def test_local_config_overrides_the_committed_one(project) -> None:
    (project / "config.local.toml").write_text("[llm]\nmodel = 'local-model'\n", encoding="utf-8")
    assert load_config(project).llm.model == "local-model"


def test_unknown_keys_are_ignored(project) -> None:
    (project / "config.toml").write_text(
        "[llm]\nmodel = 'x'\nfuture_option = 1\n\n[unknown_section]\nfoo = 'bar'\n",
        encoding="utf-8",
    )
    config = load_config(project)
    assert config.llm.model == "x"


def test_malformed_toml_is_reported_clearly(project) -> None:
    (project / "config.toml").write_text("this is not = = toml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid TOML"):
        load_config(project)


def test_defaults_apply_with_no_config_file(project) -> None:
    (project / "config.toml").unlink()
    config = load_config(project)
    assert isinstance(config, Config)
    assert config.llm.api_key_env == "OPENAI_API_KEY"
    assert config.tools.enabled == [
        "run_shell",
        "files",
        "read_file",
        "list_files",
        "grep",
        "memory",
        "more_context",
        "web",
        "mcp",
        "context7",
        "ocr",
        "image_gen",
        "send",
        "skills",
        "subagent",
        "spawn_agents",
    ]


def test_dotenv_is_read_from_the_project_root(project) -> None:
    config = load_config(project)
    assert config.llm.api_key() == "test-key"
    assert config.llm.api_key_env == "OPENAI_API_KEY"


def test_real_env_beats_dotenv(project, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "from-the-environment")
    assert load_config(project).llm.api_key() == "from-the-environment"


# --------------------------------------------------------------------------- #
# validate
# --------------------------------------------------------------------------- #


def test_validate_passes_on_a_complete_setup(config) -> None:
    assert validate(config) == []


def test_validate_flags_a_missing_token(config, monkeypatch) -> None:
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    assert any("TELEGRAM_BOT_TOKEN" in p for p in validate(config))


def test_validate_flags_a_missing_owner(project, monkeypatch) -> None:
    # The fixture's .env supplies the owner id, so remove it to simulate a
    # fresh clone where the owner has not been filled in yet.
    (project / ".env").unlink()
    monkeypatch.delenv("TELEGRAM_OWNER_ID", raising=False)
    config = load_config(project)
    config.bot.require_owner = True  # the fixture turns this off
    assert config.owner_id is None
    assert any("OWNER" in p for p in validate(config))


def test_validate_flags_a_missing_api_key(config, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY")
    assert any("OPENAI_API_KEY" in p for p in validate(config))


def test_validate_flags_an_unknown_permission_mode(config) -> None:
    config.tools.mode = "sudo-everything"
    assert any("tools.mode" in p for p in validate(config))
    config.tools.mode = "bypass-sudo"
    assert validate(config) == []


def test_validate_flags_a_missing_personality_file(config) -> None:
    config.personality_file.unlink()
    assert any("PERSONALITY.md" in p for p in validate(config))


def test_validate_flags_a_bad_owner_id(config, monkeypatch) -> None:
    monkeypatch.setenv("TELEGRAM_OWNER_ID", "not-a-number")
    assert config.owner_id is None


def test_validate_flags_unknown_tools(config) -> None:
    config.tools.enabled = ["shell", "telepathy"]
    assert any("telepathy" in p for p in validate(config))


def test_validate_flags_unknown_providers(config) -> None:
    config.tools.web.provider_order = ["tavily", "askjeeves"]
    assert any("askjeeves" in p for p in validate(config))


def test_validate_accepts_the_retired_mcp_provider(config, caplog) -> None:
    """A programmatic config with the old web provider warns but still validates."""
    config.tools.web.provider_order = ["mcp", "tavily"]
    with caplog.at_level(logging.WARNING, logger="lumi.config"):
        problems = validate(config)

    assert not [p for p in problems if "provider_order" in p]
    assert any(
        "provider_order" in r.getMessage() and "mcp" in r.getMessage() for r in caplog.records
    )


def test_validate_accepts_the_old_shell_name(config) -> None:
    """`shell` predates the `run_shell` tool; a config using it still validates."""
    config.tools.enabled = ["shell", "run_shell", "telepathy"]
    problems = validate(config)
    assert config.tools.is_enabled("run_shell")
    assert not [p for p in problems if "'shell'" in p]
    assert any("telepathy" in p for p in problems)


def test_validate_accepts_context7_in_tools_enabled(config) -> None:
    """The context7 tool joins the known list without a validator complaint."""
    config.tools.enabled = ["shell", "files", "memory", "web", "context7"]
    assert not [p for p in validate(config) if "context7" in p and "unknown" in p]


def test_validate_flags_an_unknown_context7_strategy(config, monkeypatch) -> None:
    monkeypatch.setenv("CONTEXT7_API_KEY", "ctx7sk-91")
    config.tools.context7.key_strategy = "telepathy"
    assert any("key_strategy" in p and "context7" in p for p in validate(config))


def test_validate_flags_an_unknown_tavily_strategy(config) -> None:
    config.tools.web.tavily.key_strategy = "telepathy"
    assert any("tavily" in p and "key_strategy" in p for p in validate(config))


def test_validate_flags_an_unknown_firecrawl_strategy(config) -> None:
    config.tools.web.firecrawl.key_strategy = "telepathy"
    assert any("firecrawl" in p and "key_strategy" in p for p in validate(config))


@pytest.mark.parametrize("strategy", ["fallback", "round_robin", "random"])
def test_validate_accepts_every_documented_strategy(config, strategy: str) -> None:
    config.tools.web.tavily.key_strategy = strategy
    config.tools.web.firecrawl.key_strategy = strategy
    config.tools.web.keenable.key_strategy = strategy
    config.tools.web.jina.key_strategy = strategy
    assert not [p for p in validate(config) if "key_strategy" in p]


def test_validate_flags_an_unknown_keenable_or_jina_strategy(config) -> None:
    config.tools.web.keenable.key_strategy = "telepathy"
    config.tools.web.jina.key_strategy = "telepathy"
    problems = validate(config)
    assert any("tools.web.keenable.key_strategy" in p for p in problems)
    assert any("tools.web.jina.key_strategy" in p for p in problems)


@pytest.mark.parametrize("mode", ["mention", "always", "off"])
def test_validate_accepts_every_documented_group_reply_mode(config, mode: str) -> None:
    config.bot.group_reply_mode = mode
    assert not [p for p in validate(config) if "group_reply_mode" in p]


def test_validate_flags_an_unknown_group_reply_mode(config) -> None:
    config.bot.group_reply_mode = "loud"  # not a real value
    assert any("group_reply_mode" in p for p in validate(config))


def test_validate_flags_an_out_of_range_context_target(config) -> None:
    config.llm.context_target = 0.0  # below the (0.0, 1.0] range
    assert any("context_target" in p for p in validate(config))
    config.llm.context_target = 1.5  # above the range
    assert any("context_target" in p for p in validate(config))


def test_validate_accepts_a_documented_context_target(config) -> None:
    config.llm.context_target = 0.7
    assert not [p for p in validate(config) if "context_target" in p]


def test_validate_flags_an_out_of_range_auto_compact_percent(config) -> None:
    config.llm.auto_compact_percent = 101  # above 100
    assert any("auto_compact_percent" in p for p in validate(config))
    config.llm.auto_compact_percent = -1  # below 0
    assert any("auto_compact_percent" in p for p in validate(config))


@pytest.mark.parametrize("percent", [0, 70, 100])
def test_validate_accepts_a_documented_auto_compact_percent(config, percent: int) -> None:
    config.llm.auto_compact_percent = percent
    assert not [p for p in validate(config) if "auto_compact_percent" in p]


def test_the_env_sets_the_auto_compact_percent(project, monkeypatch) -> None:
    """The knob is an ordinary ``LUMI__LLM__`` override, like every other one."""
    monkeypatch.setenv("LUMI__LLM__AUTO_COMPACT_PERCENT", "70")
    assert load_config(project).llm.auto_compact_percent == 70


def test_validate_names_the_tool_budgets_zero_semantics(config) -> None:
    """A negative tool budget is the same mistake as any other negative limit,
    but 0 means something different for it: one tool-less wrap-up call per
    message. The message has to say so — copying the loop's "(0 means: no
    limit)" invites the owner to set 0 expecting a free-for-all."""
    config.llm.max_tool_iterations = -1
    assert (
        "llm.max_tool_iterations cannot be negative (0 means: one tool-less wrap-up call)"
        in validate(config)
    )

    config.llm.max_tool_iterations = 0
    assert not [p for p in validate(config) if "max_tool_iterations" in p]

    # The other limits in the loop keep the generic message.
    config.llm.max_tokens = -1
    assert "llm.max_tokens cannot be negative (0 means: no limit)" in validate(config)


# --------------------------------------------------------------------------- #
# coercion internals
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "raw,expected",
    [("true", True), ("False", False), ("1", True), ("0", False), ("yes", True), ("no", False)],
)
def test_bool_coercion(raw: str, expected: bool) -> None:
    from lumi.config import _build

    assert _build(BotConfig, {"require_owner": raw}).require_owner is expected


def test_nested_dataclasses_are_rebuilt() -> None:
    from lumi.config import _build

    tools = _build(ToolsConfig, {"shell": {"timeout_seconds": 3}})
    assert tools.shell.timeout_seconds == 3
    assert tools.files.max_read_chars == 200_000  # untouched default


def test_type_hints_resolve_under_postponed_annotations() -> None:
    """The future-annotations import must not leak strings into the coercer."""
    from lumi.config import _build

    assert _build(LLMConfig, {"temperature": None}).temperature is None


# --------------------------------------------------------------------------- #
# endpoint resolution
# --------------------------------------------------------------------------- #


def test_base_url_falls_back_to_the_openai_default(config, monkeypatch) -> None:
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    assert config.llm.base_url_of() == "https://api.openai.com/v1"
    assert config.llm.where_from() == "default"


def test_openai_base_url_env_is_honoured(config, monkeypatch) -> None:
    """The bug this guards: OPENAI_BASE_URL documented but never read."""
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    assert config.llm.base_url_of() == "http://localhost:11434/v1"
    assert config.llm.where_from() == "OPENAI_BASE_URL"


def test_openai_api_base_alias_is_honoured(config, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.groq.com/openai/v1")
    assert config.llm.base_url_of() == "https://api.groq.com/openai/v1"


def test_empty_env_var_is_treated_as_unset(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "   ")
    assert config.llm.base_url_of() == "https://api.openai.com/v1"


def test_explicit_config_beats_the_env(config, monkeypatch) -> None:
    """A project-level setting must win over a machine-wide one."""
    config.llm.base_url = "http://localhost:1234/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    assert config.llm.base_url_of() == "http://localhost:1234/v1"
    assert config.llm.where_from() == "config"


def test_lum_env_override_beats_openai_base_url(project, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LUMI__LLM__BASE_URL", "http://localhost:9999/v1")
    assert load_config(project).llm.base_url_of() == "http://localhost:9999/v1"


def test_config_toml_base_url_wins_over_env(project, monkeypatch) -> None:
    (project / "config.toml").write_text(
        "[llm]\nmodel = 'm'\nbase_url = 'http://127.0.0.1:8000/v1'\n", encoding="utf-8"
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    assert load_config(project).llm.base_url_of() == "http://127.0.0.1:8000/v1"


def test_model_falls_back_to_openai_model(config, monkeypatch) -> None:
    """Unset in config.toml, the environment still decides the model."""
    config.llm.model = ""  # what an absent `model =` line leaves behind
    monkeypatch.setenv("OPENAI_MODEL", "nemotron-3-nano-reasoning")
    assert config.llm.model_of() == "nemotron-3-nano-reasoning"


def test_explicit_model_beats_openai_model(config, monkeypatch) -> None:
    config.llm.model = "qwen3:8b"
    monkeypatch.setenv("OPENAI_MODEL", "nemotron-3-nano-reasoning")
    assert config.llm.model_of() == "qwen3:8b"


def test_pinning_the_default_model_still_beats_openai_model(config, monkeypatch) -> None:
    """A pin equal to the built-in default is a pin, not "unset"."""
    config.llm.model = "gpt-4.1-mini"
    monkeypatch.setenv("OPENAI_MODEL", "nemotron-3-nano-reasoning")
    assert config.llm.model_of() == "gpt-4.1-mini"


def test_a_toml_pin_equal_to_the_default_beats_the_env(project, monkeypatch) -> None:
    """The same through load_config — the precedence quirk as an owner hits it."""
    (project / "config.toml").write_text('[llm]\nmodel = "gpt-4.1-mini"\n', encoding="utf-8")
    monkeypatch.setenv("OPENAI_MODEL", "nemotron-3-nano-reasoning")
    assert load_config(project).llm.model_of() == "gpt-4.1-mini"


def test_model_falls_back_to_the_builtin_default(config, monkeypatch) -> None:
    config.llm.model = ""
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    assert config.llm.model_of() == "gpt-4.1-mini"


# --------------------------------------------------------------------------- #
# vision model
# --------------------------------------------------------------------------- #


def test_vision_model_is_unset_by_default(config) -> None:
    assert config.llm.vision_model_of() == ""


def test_vision_model_resolves_from_config(config) -> None:
    config.llm.vision_model = "gpt-4o"
    assert config.llm.vision_model_of() == "gpt-4o"


def test_vision_model_falls_back_to_its_env_var(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_VISION_MODEL", "qwen2-vl")
    assert config.llm.vision_model_of() == "qwen2-vl"


def test_explicit_vision_model_beats_the_env(config, monkeypatch) -> None:
    config.llm.vision_model = "gpt-4o"
    monkeypatch.setenv("OPENAI_VISION_MODEL", "qwen2-vl")
    assert config.llm.vision_model_of() == "gpt-4o"


def test_blank_vision_model_counts_as_unset(config, monkeypatch) -> None:
    config.llm.vision_model = "   "
    monkeypatch.delenv("OPENAI_VISION_MODEL", raising=False)
    assert config.llm.vision_model_of() == ""


def test_vision_model_survives_a_toml_load(project) -> None:
    (project / "config.toml").write_text(
        "[llm]\nmodel = 'm'\nvision_model = 'gpt-4o'\n", encoding="utf-8"
    )
    assert load_config(project).llm.vision_model == "gpt-4o"


def test_api_key_env_is_configurable(config, monkeypatch) -> None:
    """A provider with its own key name should need no code change."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk-123")
    config.llm.api_key_env = "GROQ_API_KEY"
    assert config.llm.api_key() == "gsk-123"

    config.llm.api_key_env = "DEFINITELY_NOT_SET"
    assert config.llm.api_key() is None
    assert any("DEFINITELY_NOT_SET" in p for p in validate(config))


# --------------------------------------------------------------------------- #
# key pools
# --------------------------------------------------------------------------- #


def test_a_single_key_is_still_a_single_key(config) -> None:
    assert config.llm.api_keys() == ["test-key"]


def test_a_comma_separated_list_is_a_pool(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-...90, sk-...91 ,sk-...92")
    assert config.llm.api_keys() == ["sk-...90", "sk-...91", "sk-...92"]
    # api_key() stays the primary key, so every existing caller keeps working.
    assert config.llm.api_key() == "sk-...90"


@pytest.mark.parametrize("separator", [",", ";", "\n"])
def test_several_separators_are_accepted(config, monkeypatch, separator: str) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", f"sk-90{separator}sk-91")
    assert config.llm.api_keys() == ["sk-90", "sk-91"]


def test_a_trailing_separator_is_not_a_broken_key(config, monkeypatch) -> None:
    """Stray punctuation in a hand-edited .env must not become a key."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-90, sk-91,")
    assert config.llm.api_keys() == ["sk-90", "sk-91"]


def test_duplicate_keys_collapse(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-90,sk-90,sk-91")
    assert config.llm.api_keys() == ["sk-90", "sk-91"]


def test_quotes_around_a_key_are_stripped(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "\"sk-90\", 'sk-91'")
    assert config.llm.api_keys() == ["sk-90", "sk-91"]


def test_an_empty_variable_has_no_keys(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert config.llm.api_keys() == []
    assert config.llm.api_key() is None


def test_the_key_strategy_defaults_to_fallback(config) -> None:
    assert config.llm.strategy_of() == "fallback"


def test_inference_retries_default_to_four_extra_attempts(config) -> None:
    assert config.llm.inference_retries == 4
    assert config.llm.inference_retry_delay == 0.5
    assert not [p for p in validate(config) if "inference_retry" in p]


@pytest.mark.parametrize("field", ["inference_retries", "inference_retry_delay"])
def test_negative_inference_retry_settings_are_reported(config, field: str) -> None:
    setattr(config.llm, field, -1)
    assert any(field in problem for problem in validate(config))


@pytest.mark.parametrize("strategy", ["fallback", "round_robin", "random"])
def test_every_documented_strategy_is_accepted(config, strategy: str) -> None:
    config.llm.key_strategy = strategy
    assert config.llm.strategy_of() == strategy
    assert not [p for p in validate(config) if "key_strategy" in p]


def test_an_unknown_strategy_is_reported(config) -> None:
    config.llm.key_strategy = "roundrobin"
    assert config.llm.strategy_of() == "fallback"
    assert any("key_strategy" in p for p in validate(config))


def test_the_strategy_can_come_from_the_environment(config, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__LLM__KEY_STRATEGY", "round_robin")
    assert load_config(config.root).llm.strategy_of() == "round_robin"


# --------------------------------------------------------------------------- #
# reasoning
# --------------------------------------------------------------------------- #


def test_reasoning_is_off_by_default(config) -> None:
    """Off by default, so a model that does not reason behaves exactly as it did
    before this existed."""
    assert config.llm.reasoning is False
    assert config.llm.reasoning_effort == ""
    assert not [p for p in validate(config) if "reasoning" in p]


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_every_documented_effort_is_accepted(config, effort: str) -> None:
    config.llm.reasoning_effort = effort
    assert config.llm.effort_of() == effort
    assert not [p for p in validate(config) if "reasoning_effort" in p]


def test_effort_is_normalised(config) -> None:
    config.llm.reasoning_effort = "  HIGH "
    assert config.llm.effort_of() == "high"


def test_an_empty_effort_sends_nothing_in_plain_mode(config) -> None:
    """reasoning off, effort unset: the parameter stays out of the request."""
    assert config.llm.reasoning is False
    assert config.llm.effort_of() == ""


def test_an_empty_effort_sends_the_default_in_reasoning_mode(config) -> None:
    """On endpoints like Ollama's, reasoning_effort's presence is the thinking
    on/off switch — omitting it would leave a default-off model silent."""
    config.llm.reasoning = True
    assert config.llm.effort_of() == "medium"


def test_effort_none_still_means_none(config) -> None:
    """``"none"`` actively asks a model that thinks to skip thinking; it must
    not be collapsed into the default."""
    config.llm.reasoning = True
    config.llm.reasoning_effort = "none"
    assert config.llm.effort_of() == "none"


def test_an_unknown_effort_is_reported_and_omitted(config) -> None:
    """Reported so a typo is visible, but omitted rather than fatal — the
    provider's default is a perfectly good answer."""
    config.llm.reasoning_effort = "turbo"
    assert config.llm.effort_of() == ""
    assert any("reasoning_effort" in p for p in validate(config))


def test_a_negative_thinking_budget_is_reported(config) -> None:
    config.llm.reasoning = True
    config.llm.reasoning_tokens = -1
    assert any("reasoning_tokens" in p for p in validate(config))


def test_the_reasoning_settings_can_come_from_the_environment(config, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__LLM__REASONING", "true")
    monkeypatch.setenv("LUMI__LLM__REASONING_EFFORT", "high")
    monkeypatch.setenv("LUMI__LLM__REASONING_TOKENS", "8000")
    llm = load_config(config.root).llm
    assert llm.reasoning is True
    assert llm.effort_of() == "high"
    assert llm.reasoning_tokens == 8000


def test_the_trace_is_shown_by_default(config) -> None:
    assert config.llm.show_reasoning is True


# --------------------------------------------------------------------------- #
# bot network settings
# --------------------------------------------------------------------------- #


def test_network_defaults(config) -> None:
    """Direct connection, generous connect timeout, unlimited startup retries."""
    assert config.bot.proxy_url == ""
    assert config.bot.connect_timeout == 15.0
    assert config.bot.bootstrap_retries == -1


def test_network_settings_can_come_from_toml(project) -> None:
    (project / "config.toml").write_text(
        "[bot]\n"
        "require_owner = false\n"
        "proxy_url = 'socks5://127.0.0.1:9050'\n"
        "connect_timeout = 30.5\n"
        "bootstrap_retries = 7\n",
        encoding="utf-8",
    )
    bot = load_config(project).bot
    assert bot.proxy_url == "socks5://127.0.0.1:9050"
    assert bot.connect_timeout == 30.5
    assert bot.bootstrap_retries == 7


def test_network_settings_can_come_from_the_environment(project, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__BOT__PROXY_URL", "http://127.0.0.1:7890")
    monkeypatch.setenv("LUMI__BOT__CONNECT_TIMEOUT", "20")
    monkeypatch.setenv("LUMI__BOT__BOOTSTRAP_RETRIES", "5")
    bot = load_config(project).bot
    assert bot.proxy_url == "http://127.0.0.1:7890"
    assert bot.connect_timeout == 20.0
    assert bot.bootstrap_retries == 5


def test_a_non_positive_connect_timeout_is_reported(config) -> None:
    config.bot.connect_timeout = 0
    assert any("connect_timeout" in p for p in validate(config))


def test_a_non_positive_mcp_timeout_is_reported(config) -> None:
    config.tools.web.mcp.timeout_seconds = 0
    assert any("mcp.timeout_seconds" in p for p in validate(config))


def test_below_minus_one_bootstrap_retries_are_reported(config) -> None:
    """-1 is the documented 'retry forever' value; anything lower is a typo."""
    config.bot.bootstrap_retries = -2
    assert any("bootstrap_retries" in p for p in validate(config))


def test_minus_one_bootstrap_retries_validate(config) -> None:
    """-1 means retry startup forever and is accepted."""
    config.bot.bootstrap_retries = -1
    assert not any("bootstrap_retries" in p for p in validate(config))


# --------------------------------------------------------------------------- #
# per-role routes ([llm.vision], [llm.file])
# --------------------------------------------------------------------------- #


def test_unset_routes_stay_unset(config) -> None:
    assert config.llm.vision_route_of() is None
    assert not config.llm.vision.is_set()
    assert not config.llm.file.is_set()
    # The file route degrades to the default endpoint rather than disappearing.
    assert config.llm.file_route_of().model_of() == config.llm.model_of()


def test_a_vision_route_merges_only_what_it_states(config, monkeypatch) -> None:
    monkeypatch.setenv("OR_API_KEY", "sk-or")
    config.llm.vision.model = "google/gemini-2.0-flash-001"
    config.llm.vision.base_url = "https://openrouter.ai/api/v1"
    config.llm.vision.api_key_env = "OR_API_KEY"

    route = config.llm.vision_route_of()
    assert route is not None
    assert route.base_url_of() == "https://openrouter.ai/api/v1"  # from the route
    assert route.api_key() == "sk-or"  # its own key
    assert route.vision_model_of() == "google/gemini-2.0-flash-001"
    assert route.model_of() == config.llm.model_of()  # text model inherited
    assert route.strategy_of() == "fallback"


def test_the_file_route_stays_on_the_default_even_with_a_vision_route(config) -> None:
    """A vision route is for photos; a document stays on the default endpoint."""
    config.llm.vision.model = "google/gemini-2.0-flash-001"
    config.llm.vision.base_url = "https://openrouter.ai/api/v1"
    file = config.llm.file_route_of()
    assert file.base_url_of() == config.llm.base_url_of()  # default, not vision's
    assert config.llm.file_model_of() == ""  # nothing explicit: unset, not the chat model

    # [llm.file] overrides, exactly like any other route.
    config.llm.file.model = "qwen2.5-vl"
    assert config.llm.file_route_of().vision_model_of() == "qwen2.5-vl"
    assert config.llm.file_model_of() == "qwen2.5-vl"


def test_the_file_model_never_falls_back_to_the_chat_model(config) -> None:
    """Vision may fall back to the chat model; the file model may not —
    most endpoints answer text with a model that cannot see images."""
    config.llm.vision_model = "gpt-4o"
    assert config.llm.vision_model_of() == "gpt-4o"
    assert config.llm.file_model_of() == ""


def test_the_file_model_resolves_from_the_flat_field(config) -> None:
    config.llm.file_model = "qwen2.5-vl"
    assert config.llm.file_model_of() == "qwen2.5-vl"


def test_the_file_route_model_beats_the_flat_field(config) -> None:
    config.llm.file_model = "from-flat"
    config.llm.file.model = "from-route"
    assert config.llm.file_model_of() == "from-route"


def test_the_file_model_can_come_from_the_environment(project, monkeypatch) -> None:
    monkeypatch.setenv("LUMI__LLM__FILE_MODEL", "qwen2.5-vl")
    assert load_config(project).llm.file_model_of() == "qwen2.5-vl"


def test_routes_can_come_from_toml(project, monkeypatch) -> None:
    monkeypatch.setenv("OR_API_KEY", "sk-or")
    monkeypatch.setenv("MISTRAL_API_KEY", "mk-1")
    (project / "config.toml").write_text(
        "[llm]\n"
        "model = 'gpt-4.1-mini'\n"
        "[llm.vision]\n"
        "model = 'google/gemini-2.0-flash-001'\n"
        "base_url = 'https://openrouter.ai/api/v1'\n"
        "api_key_env = 'OR_API_KEY'\n"
        "[llm.file]\n"
        "model = 'qwen2.5-vl'\n"
        "[tools.ocr]\n"
        "base_url = 'https://api.mistral.ai/v1'\n"
        "api_key_env = 'MISTRAL_API_KEY'\n",
        encoding="utf-8",
    )
    loaded = load_config(project)
    route = loaded.llm.vision_route_of()
    assert route is not None
    assert route.base_url_of() == "https://openrouter.ai/api/v1"
    assert route.api_key() == "sk-or"
    assert loaded.llm.file_model_of() == "qwen2.5-vl"
    assert loaded.tools.ocr.base_url_of() == "https://api.mistral.ai/v1"
    assert loaded.tools.ocr.api_key() == "mk-1"
    assert not any("tools.ocr" in p for p in validate(loaded))


def test_a_route_provider_key_is_ignored_not_an_error(project) -> None:
    """``provider`` used to be a route field; old configs must still boot."""
    (project / "config.toml").write_text(
        "[llm]\nprovider = 'openai'\n[llm.vision]\nprovider = 'openrouter'\nmodel = 'm'\n",
        encoding="utf-8",
    )
    loaded = load_config(project)
    assert loaded.llm.vision_route_of() is not None


def test_an_unknown_route_key_strategy_is_reported(config) -> None:
    config.llm.vision.key_strategy = "telepathy"
    assert any("llm.vision.key_strategy" in p for p in validate(config))


def test_an_invalid_ocr_endpoint_is_reported(config) -> None:
    config.tools.ocr.base_url = "not-a-url"
    assert any("tools.ocr.base_url" in p for p in validate(config))


def test_an_unknown_ocr_table_format_is_reported(config) -> None:
    config.tools.ocr.table_format = "latex"
    assert any("tools.ocr.table_format" in p for p in validate(config))
    config.tools.ocr.table_format = "html"
    assert not any("tools.ocr.table_format" in p for p in validate(config))
    config.tools.ocr.table_format = ""
    assert not any("tools.ocr.table_format" in p for p in validate(config))


def test_an_empty_ocr_base_url_is_the_local_path(config) -> None:
    config.tools.ocr.base_url = ""
    assert not config.tools.ocr.uses_api()
    assert not any("tools.ocr.base_url" in p for p in validate(config))

    config.tools.ocr.base_url = "https://ocr.internal/v1"
    assert not any("tools.ocr.base_url" in p for p in validate(config))


@pytest.mark.parametrize("base_url", ["relative/path", "file:///tmp/ocr", "https://"])
def test_a_dedicated_ocr_endpoint_requires_an_http_url(config, base_url) -> None:
    config.tools.ocr.base_url = base_url
    assert any("tools.ocr.base_url" in p for p in validate(config))


def test_the_ocr_tool_is_enabled_by_default(config) -> None:
    assert "ocr" in config.tools.enabled
    assert not any("unknown tool" in p for p in validate(config))


def test_the_shipped_config_enables_ocr(project) -> None:
    shipped = Path(__file__).resolve().parents[1] / "config.toml"
    (project / "config.toml").write_text(shipped.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_config(project)
    assert loaded.tools.is_enabled("ocr")
    assert loaded.tools.ocr.enabled


def test_the_subagent_settings_have_safe_defaults(config) -> None:
    assert "subagent" in config.tools.enabled
    assert config.tools.subagent.enabled is True
    assert config.tools.subagent.max_iterations == 12
    assert config.tools.subagent.max_parallel == 4


def test_the_subagent_settings_can_come_from_toml_or_env(project, monkeypatch) -> None:
    (project / "config.toml").write_text(
        "[tools.subagent]\nenabled = false\nmax_iterations = 4\n", encoding="utf-8"
    )
    loaded = load_config(project)
    assert loaded.tools.subagent.enabled is False
    assert loaded.tools.subagent.max_iterations == 4

    monkeypatch.setenv("LUMI__TOOLS__SUBAGENT__ENABLED", "true")
    monkeypatch.setenv("LUMI__TOOLS__SUBAGENT__MAX_ITERATIONS", "7")
    overridden = load_config(project)
    assert overridden.tools.subagent.enabled is True
    assert overridden.tools.subagent.max_iterations == 7


def test_a_negative_subagent_max_iterations_is_reported(config) -> None:
    config.tools.subagent.max_iterations = -1
    assert (
        "tools.subagent.max_iterations cannot be negative "
        "(0 means: one tool-less wrap-up call)" in validate(config)
    )


def test_a_zero_subagent_max_iterations_is_valid(config) -> None:
    config.tools.subagent.max_iterations = 0
    assert not any("subagent.max_iterations" in problem for problem in validate(config))


def test_subagent_max_parallel_must_be_at_least_one(config) -> None:
    config.tools.subagent.max_parallel = 0
    assert "tools.subagent.max_parallel must be at least 1" in validate(config)


def test_the_shipped_config_enables_spawn_agents(project) -> None:
    shipped = Path(__file__).resolve().parents[1] / "config.toml"
    (project / "config.toml").write_text(shipped.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_config(project)
    assert loaded.tools.is_enabled("spawn_agents")
    assert loaded.tools.subagent.max_parallel == 4


def test_the_shipped_config_enables_subagent(project) -> None:
    shipped = Path(__file__).resolve().parents[1] / "config.toml"
    (project / "config.toml").write_text(shipped.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = load_config(project)
    assert loaded.tools.is_enabled("subagent")
    assert loaded.tools.subagent.enabled
    assert loaded.tools.subagent.max_iterations == 12


# --------------------------------------------------------------------------- #
# the user config layer (~/.config/lumi) and its .env
# --------------------------------------------------------------------------- #


def test_lumi_user_config_beats_the_xdg_spelling(project, monkeypatch) -> None:
    monkeypatch.setenv("LUMI_USER_CONFIG", str(project / "explicit"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(project / "xdg"))
    assert user_config_dir() == (project / "explicit").resolve()


def test_user_config_dir_follows_xdg_config_home(project, monkeypatch) -> None:
    """Without $LUMI_USER_CONFIG the XDG spelling stands — that redirect is
    also how tests isolate the real user layer."""
    monkeypatch.delenv("LUMI_USER_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(project / "xdg"))
    assert user_config_dir() == (project / "xdg" / "lumi").resolve()


def test_the_user_layer_loads_under_the_project(project, monkeypatch) -> None:
    """The user home fills in what the project does not set, and user_dir
    records where the layer was found so the frontends can point at it."""
    user = project / "user-config"
    user.mkdir()
    (user / "config.toml").write_text("[llm]\ntemperature = 0.3\n", encoding="utf-8")
    monkeypatch.setenv("LUMI_USER_CONFIG", str(user))

    config = load_config(project)
    assert config.llm.temperature == pytest.approx(0.3)  # the project never sets it
    assert config.user_dir == user


def test_the_project_layer_beats_the_user_layer(project, monkeypatch) -> None:
    """The repo carries the behaviour, the user home carries the person —
    a personal default must not silently redefine a checked-in project."""
    user = project / "user-config"
    user.mkdir()
    (user / "config.toml").write_text('[llm]\nmodel = "user-model"\n', encoding="utf-8")
    monkeypatch.setenv("LUMI_USER_CONFIG", str(user))

    assert load_config(project).llm.model == "test-model"


def test_env_beats_both_layers(project, monkeypatch) -> None:
    """The shell is the most explicit statement of intent there is."""
    user = project / "user-config"
    user.mkdir()
    (user / "config.toml").write_text("[llm]\ntemperature = 0.3\n", encoding="utf-8")
    monkeypatch.setenv("LUMI_USER_CONFIG", str(user))
    monkeypatch.setenv("LUMI__LLM__TEMPERATURE", "0.9")

    assert load_config(project).llm.temperature == pytest.approx(0.9)


def test_the_user_env_file_is_loaded(project, monkeypatch) -> None:
    """Secrets may live in the user home's .env; on a conflict the project's
    .env wins (the same project-over-user rule the toml layers follow), and
    neither clobbers a variable the shell already set."""
    user = project / "user-config"
    user.mkdir()
    (user / ".env").write_text("LUMI__LLM__MAX_TOKENS=777\n", encoding="utf-8")
    monkeypatch.setenv("LUMI_USER_CONFIG", str(user))
    os.environ.pop(
        "LUMI__LLM__MAX_TOKENS", None
    )  # a leak from an earlier load must not stand in for the file
    try:
        assert load_config(project).llm.max_tokens == 777
    finally:
        # load_dotenv writes straight into os.environ, outside monkeypatch's
        # ledger — pop the override so it cannot leak into later tests.
        os.environ.pop("LUMI__LLM__MAX_TOKENS", None)


def test_user_dir_is_none_without_a_user_layer(project) -> None:
    assert load_config(project).user_dir is None


def test_unknown_top_level_keys_in_the_user_layer_are_dropped(project, monkeypatch) -> None:
    """A user config written for a newer version must not keep the bot from
    booting — the same tolerance the project layer gets."""
    user = project / "user-config"
    user.mkdir()
    (user / "config.toml").write_text(
        "[llm]\ntemperature = 0.3\n\n[alien]\nfoo = 'bar'\n", encoding="utf-8"
    )
    monkeypatch.setenv("LUMI_USER_CONFIG", str(user))

    config = load_config(project)
    assert config.llm.temperature == pytest.approx(0.3)
    assert not hasattr(config, "alien")


def test_the_project_env_file_wins_a_conflict(project, monkeypatch) -> None:
    """Project-over-user, matching the toml layers: a project-specific secret
    must not lose to a machine-wide one. load_dotenv loads the project's file
    first, and with override=False the first loader wins the conflict."""
    user = project / "user-config"
    user.mkdir()
    (project / ".env").write_text("LUMI__LLM__MAX_TOKENS=111\n", encoding="utf-8")
    (user / ".env").write_text("LUMI__LLM__MAX_TOKENS=777\n", encoding="utf-8")
    monkeypatch.setenv("LUMI_USER_CONFIG", str(user))
    os.environ.pop("LUMI__LLM__MAX_TOKENS", None)
    try:
        assert load_config(project).llm.max_tokens == 111
    finally:
        os.environ.pop("LUMI__LLM__MAX_TOKENS", None)


def test_the_user_env_file_fills_the_gaps_the_project_leaves(project, monkeypatch) -> None:
    """No conflict, no winner: a key only the user layer carries still lands."""
    user = project / "user-config"
    user.mkdir()
    (user / ".env").write_text("LUMI__LLM__MAX_TOKENS=777\n", encoding="utf-8")
    monkeypatch.setenv("LUMI_USER_CONFIG", str(user))
    os.environ.pop("LUMI__LLM__MAX_TOKENS", None)
    try:
        assert load_config(project).llm.max_tokens == 777
    finally:
        os.environ.pop("LUMI__LLM__MAX_TOKENS", None)

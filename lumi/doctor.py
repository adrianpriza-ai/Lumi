"""Environment diagnostics.

Answers "why isn't this working?" without guesswork. Runs from the Telegram
``/doctor`` command and from ``lumi doctor`` in a terminal, and never raises:
every check records its own failure.
"""

from __future__ import annotations

import importlib
import platform
import sys
from dataclasses import dataclass

from . import __version__
from .config import IMAGEGEN_DEFAULT_MODEL, Config
from .paths import relative_to_root, ui_binary, user_config_dir
from .tools import safety
from .tools.registry import ToolRegistry
from .tools.shell import shell_binary
from .util.log import get_logger
from .util.text import format_error

log = get_logger(__name__)

OK = "ok"
WARN = "warn"
FAIL = "fail"


def _reasoning_note(config: Config) -> str:
    """How the model is being driven, appended to the llm check.

    Worth stating even when it is off: the most common report of a reasoning
    model that "just does not work" is a turn that 400s on temperature, and
    this line is where the answer is.
    """
    if not config.llm.reasoning:
        return ", reasoning off"
    effort = config.llm.effort_of() or "provider default"
    return (
        f", reasoning on at {effort} "
        f"(temperature omitted, {config.llm.reasoning_tokens:,} thinking tokens)"
    )


@dataclass(slots=True)
class Check:
    name: str
    status: str
    detail: str = ""

    @property
    def icon(self) -> str:
        return {OK: "✓", WARN: "!", FAIL: "✗"}.get(self.status, "?")

    def render(self) -> str:
        line = f"{self.icon} {self.name}"
        return f"{line} — {self.detail}" if self.detail else line


def _check_import(module: str, label: str, extra: str = "") -> Check:
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        return Check(label, FAIL, f"not installed ({exc})")
    version = getattr(mod, "__version__", None)
    detail = f"{version}" if version else "installed"
    if extra:
        detail += f", {extra}"
    return Check(label, OK, detail)


def run_checks(config: Config, registry: ToolRegistry | None = None) -> list[Check]:
    checks: list[Check] = []

    # -- python and packages ---------------------------------------------- #
    checks.append(Check("lumi", OK, __version__))
    version = ".".join(str(part) for part in sys.version_info[:3])
    too_old = sys.version_info < (3, 11)
    checks.append(Check("python", FAIL if too_old else OK, f"{version} at {sys.executable}"))
    if too_old:
        checks.append(Check("python version", FAIL, "3.11+ is required (tomllib, StrEnum)"))

    for module, label, extra in (
        ("telegram", "python-telegram-bot", ""),
        ("openai", "openai", ""),
        ("tavily", "tavily-python", ""),
        ("firecrawl", "firecrawl", ""),
        ("mcp", "mcp", ""),
        ("dotenv", "python-dotenv", ""),
    ):
        checks.append(_check_import(module, label, extra))

    # -- layout ------------------------------------------------------------ #
    checks.append(Check("project root", OK, str(config.root)))
    checks.append(
        Check(
            "config",
            OK if config.config_path else WARN,
            str(config.config_path)
            if config.config_path
            else "no config.toml; using built-in defaults",
        )
    )
    checks.append(
        Check(
            "user config",
            OK,
            f"{config.user_dir / 'config.toml'} (layered under the project's)"
            if config.user_dir
            else f"none at {user_config_dir() / 'config.toml'} — the project layer only",
        )
    )
    checks.append(
        Check(
            "PERSONALITY.md",
            OK if config.personality_file.is_file() else FAIL,
            relative_to_root(config.personality_file),
        )
    )

    for label, path in (
        ("data dir", config.data_dir),
        ("history dir", config.history_dir),
        ("memory dir", config.memory_dir),
        ("shell cwd", config.shell_cwd),
    ):
        exists = path.is_dir()
        status = OK if exists else WARN
        detail = (
            relative_to_root(path)
            if exists
            else f"{relative_to_root(path)} (will be created on demand)"
        )
        checks.append(Check(label, status, detail))

    # -- terminal UI ------------------------------------------------------- #
    # A wheel bundles the Rust binary (`lumi/_bin`, see hatch_build.py); a
    # checkout builds it under `lumi-tui/target`. Missing is a warning, not a
    # failure: the bot and `lumi chat` never need it.
    ui = ui_binary()
    if ui is None:
        checks.append(
            Check(
                "rust ui",
                WARN,
                "not built — `lumi` needs `cargo build --release --manifest-path "
                "lumi-tui/Cargo.toml` or a wheel from `pip install .`",
            )
        )
    else:
        where = "bundled" if ui.parent.name == "_bin" else "built"
        checks.append(Check("rust ui", OK, f"{where}: {ui}"))

    # -- credentials ------------------------------------------------------- #
    token = config.telegram_token
    checks.append(
        Check(
            "TELEGRAM_BOT_TOKEN",
            OK if token else FAIL,
            f"set (…{token[-6:]})" if token else "missing — add it to .env",
        )
    )
    owner = config.owner_id
    checks.append(
        Check(
            "TELEGRAM_OWNER_ID",
            OK if owner else FAIL,
            f"{owner} (only this id gets the shell and file tools)"
            if owner
            else "missing — see .env.example",
        )
    )
    if config.bot.proxy_url:
        checks.append(
            Check(
                "telegram proxy",
                OK,
                f"{config.bot.proxy_url} (Bot API via bot.proxy_url)",
            )
        )
    retries = config.bot.bootstrap_retries
    checks.append(
        Check(
            "telegram network",
            OK,
            f"connect timeout {config.bot.connect_timeout:g}s, "
            f"{'unlimited' if retries < 0 else f'{retries + 1}'} bootstrap attempt(s)",
        )
    )
    keys = config.llm.api_keys()
    if keys:
        detail = (
            f"{len(keys)} key(s), {config.llm.strategy_of()} strategy" if len(keys) > 1 else "set"
        )
    else:
        detail = "missing — the bot cannot answer anything"
    checks.append(Check(f"{config.llm.api_key_env}", OK if keys else FAIL, detail))
    vision = config.llm.vision_model_of()
    route = config.llm.vision_route_of()
    checks.append(
        Check(
            "llm",
            OK,
            f"{config.llm.model_of()} via {config.llm.base_url_of()} "
            f"(from {config.llm.where_from()}), keys: {config.llm.strategy_of()}"
            + (f", vision: {vision}" if vision else "")
            + (f" | vision via {route.base_url_of()} ({route.api_key_env})" if route else "")
            + _reasoning_note(config),
        )
    )
    # -- model catalog ------------------------------------------------------- #
    # /model switching runs on this; a broken file is a warning, not a
    # failure — the [llm] model answers regardless.
    try:
        from .llm.catalog import ModelCatalog

        catalog = ModelCatalog.load(config)
        chat = catalog.list_models(kind="chat")
        if catalog.sources:
            detail = f"{len(chat)} chat model(s) from " + ", ".join(
                str(path) for path in catalog.sources
            )
            status = OK
            if catalog.default:
                detail += f", default {catalog.default}"
            if catalog.problems:
                detail += " — " + "; ".join(catalog.problems)
                status = WARN
            checks.append(Check("model catalog", status, detail))
        elif catalog.problems:
            checks.append(Check("model catalog", WARN, "; ".join(catalog.problems)))
        else:
            checks.append(
                Check(
                    "model catalog",
                    OK,
                    f"none ({user_config_dir() / 'models.json'} or the project's "
                    ".models.json) — /model switching off, [llm] config stands",
                )
            )
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("model catalog", WARN, format_error(exc)))
    ocr_cfg = config.tools.ocr
    if not config.tools.is_enabled("ocr") or not ocr_cfg.enabled:
        checks.append(Check("ocr", WARN, "disabled in config"))
    elif problem := ocr_cfg.endpoint_problem():
        checks.append(Check("ocr", FAIL, problem))
    elif problem := ocr_cfg.model_problem():
        # Not an error: the tool simply stays out of the model's tool list,
        # the same way it does without a key.
        checks.append(Check("ocr", WARN, f"{problem}; the ocr tool is unavailable"))
    elif ocr_cfg.uses_api():
        ocr_key = ocr_cfg.api_key()
        if ocr_key:
            detail = f"{ocr_cfg.model_of()} via {ocr_cfg.base_url_of()} ({ocr_cfg.api_key_env})"
            checks.append(Check("ocr", OK, detail))
        elif ocr_cfg.needs_key():
            checks.append(
                Check(
                    "ocr",
                    WARN,
                    f"{ocr_cfg.api_key_env} unset; the ocr tool is unavailable (no automatic fallback)",
                )
            )
        else:
            # A keyless custom endpoint is a real configuration: self-hosted,
            # on the LAN, no auth. Running, not misconfigured.
            checks.append(
                Check(
                    "ocr",
                    OK,
                    f"{ocr_cfg.model_of()} via {ocr_cfg.base_url_of()} (keyless; set "
                    f"{ocr_cfg.api_key_env} if the endpoint needs a key)",
                )
            )
    elif config.tools.is_enabled("ocr"):
        # Same check the tool's available() applies: without these the local
        # path cannot open a PDF, so doctor must not report it as running.
        from .tools.ocr import _missing_local_library

        if missing := _missing_local_library():
            package, install = missing
            checks.append(
                Check(
                    "ocr",
                    FAIL,
                    f"{package} is not installed; the local PDF path needs it "
                    f"(pip install {install}), or set [tools.ocr] base_url",
                )
            )
        else:
            # Scanned pages are refused without an explicitly configured file
            # model — a warning, not a failure: embedded-text PDFs and images
            # still read fine on the local path.
            checks.append(
                Check(
                    "ocr",
                    OK if config.llm.file_model_of() else WARN,
                    (
                        f"local path (embedded text + {config.llm.file_model_of()} for scans); "
                        "set [tools.ocr] base_url for a dedicated OCR API"
                    )
                    if config.llm.file_model_of()
                    else "local path (embedded text only — scanned pages are refused; "
                    "set llm.file_model to a model that accepts image input, or "
                    "[tools.ocr] base_url for a dedicated OCR API)",
                )
            )

    img_cfg = config.tools.image_gen
    if not config.tools.is_enabled("image_gen") or not img_cfg.enabled:
        checks.append(Check("image_gen", WARN, "disabled in config"))
    elif problem := img_cfg.endpoint_problem():
        checks.append(Check("image_gen", FAIL, problem))
    elif problem := img_cfg.model_problem():
        checks.append(Check("image_gen", WARN, f"{problem}; the image_gen tool is unavailable"))
    elif not img_cfg.model.strip():
        # The same gate ImageGenTool.available() applies: model_of() falls back
        # to OpenAI's default, so model_problem() is happy while the tool is
        # still off — doctor must not call that healthy.
        checks.append(
            Check(
                "image_gen",
                WARN,
                f'tools.image_gen.model is not set (e.g. model = "{IMAGEGEN_DEFAULT_MODEL}"); '
                "the image_gen tool is unavailable",
            )
        )
    elif img_cfg.api_key():
        checks.append(
            Check(
                "image_gen",
                OK,
                f"{img_cfg.model_of()} via {img_cfg.base_url_of()} ({img_cfg.api_key_env})",
            )
        )
    elif img_cfg.needs_key():
        checks.append(
            Check(
                "image_gen",
                WARN,
                f"{img_cfg.api_key_env} unset; the image_gen tool is unavailable",
            )
        )
    else:
        checks.append(
            Check(
                "image_gen",
                OK,
                f"{img_cfg.model_of()} via {img_cfg.base_url_of()} (keyless; set "
                f"{img_cfg.api_key_env} if the endpoint needs a key)",
            )
        )

    # -- shell ------------------------------------------------------------- #
    # The same value the run_shell tool gates on: when this is missing, the
    # tool is deactivated rather than offered and failing per call.
    shell_ok = shell_binary()
    checks.append(
        Check(
            "shell",
            OK if shell_ok else WARN,
            shell_ok or "no bash/sh on PATH; the run_shell tool is unavailable",
        )
    )
    checks.append(Check("shell policy", OK, safety.describe_policy()))
    checks.append(
        Check(
            "shell cwd",
            OK,
            f"{relative_to_root(config.shell_cwd)} (HOME pinned to the project: "
            f"{config.tools.shell.home == 'project'})",
        )
    )

    # -- web providers ----------------------------------------------------- #
    # Every provider config answers needs_key(): False for the keyless tiers
    # (Tavily free, You.com free) and for a base_url overridden away from the
    # hosted default (self-hosted Firecrawl, an Exa or Context.dev proxy) —
    # those run fine without a key. The hosted endpoints bill per call, so an
    # unset key means that provider is skipped. Each provider also takes a
    # key pool, so the doctor reports the strategy when more than one key is
    # configured.
    for provider_name, cfg in (
        ("tavily", config.tools.web.tavily),
        ("firecrawl", config.tools.web.firecrawl),
        ("exa", config.tools.web.exa),
        ("contextdev", config.tools.web.contextdev),
        ("keenable", config.tools.web.keenable),
        ("jina", config.tools.web.jina),
        ("you", config.tools.web.you),
    ):
        if not cfg.enabled:
            checks.append(Check(cfg.api_key_env, WARN, "provider disabled in config"))
            continue

        keys = cfg.api_keys()
        if not keys:
            if not cfg.needs_key():
                checks.append(
                    Check(
                        cfg.api_key_env,
                        OK,
                        f"unset — {provider_name} runs keyless",
                    )
                )
            else:
                checks.append(
                    Check(
                        cfg.api_key_env,
                        WARN,
                        "unset — that provider will be skipped",
                    )
                )
        elif len(keys) == 1:
            checks.append(Check(cfg.api_key_env, OK, "set"))
        else:
            checks.append(
                Check(
                    cfg.api_key_env,
                    OK,
                    f"{len(keys)} key(s), {cfg.key_strategy_of()} strategy",
                )
            )

    # -- context7 (a tool, not a web provider, but the env var is the same shape) #
    ctx7 = config.tools.context7
    if not ctx7.enabled:
        checks.append(Check(ctx7.api_key_env, WARN, "tool disabled in config"))
    elif ctx7.api_keys():
        detail = (
            f"{len(ctx7.api_keys())} key(s), {ctx7.key_strategy_of()} strategy"
            if len(ctx7.api_keys()) > 1
            else "set"
        )
        checks.append(Check(ctx7.api_key_env, OK, detail))
    else:
        checks.append(
            Check(
                ctx7.api_key_env,
                WARN,
                "unset — the context7 tool is hidden from the model until it is set",
            )
        )

    # Both files are read (the project's .mcp.json and ~/.agents/mcp.json), so
    # the check runs when either exists.
    try:
        from .tools.mcp.servers import MCPServers

        mcp = MCPServers(config.tools.web.mcp, config.root)
        if any(path.is_file() for path in mcp.config_paths):
            servers = mcp.servers()
            unresolved = [f"{s.name} (needs {s.unresolved()})" for s in servers if s.unresolved()]
            detail = f"{len(servers)} server(s): {', '.join(s.name for s in servers) or 'none'}"
            if unresolved:
                checks.append(
                    Check("mcp servers", WARN, f"{detail}; unset: {', '.join(unresolved)}")
                )
            else:
                checks.append(Check("mcp servers", OK, detail))
        else:
            checks.append(Check("mcp servers", WARN, f"no {' or '.join(mcp.sources)} found"))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("mcp servers", FAIL, format_error(exc)))

    # -- tools ------------------------------------------------------------- #
    if registry is not None:
        for tool in registry.all():
            ok, reason = registry.availability(tool)
            checks.append(
                Check(f"tool {tool.name}", OK if ok else WARN, reason or tool.summary_line())
            )
        checks.append(Check("tools registered", OK, ", ".join(registry.names()) or "none"))
    else:
        try:
            from .tools import build_registry

            built = build_registry(config, config.build_memory_store())
            for tool in built.all():
                ok, reason = built.availability(tool)
                checks.append(
                    Check(f"tool {tool.name}", OK if ok else WARN, reason or tool.summary_line())
                )
        except Exception as exc:  # noqa: BLE001
            checks.append(Check("tools", FAIL, format_error(exc)))

    # -- memory ------------------------------------------------------------ #
    try:
        from .context import ContextWindow

        store = config.build_memory_store()
        memory = store.get(config.default_memory_scope)
        size = memory.prompt_size(ContextWindow(config).memory_limit())
        scopes = store.scopes()
        detail = (
            f"{size['chars']:,} chars, {memory.stats()['managed_count']} remembered fact(s) "
            f"in scope {config.default_memory_scope} · {len(scopes)} chat scope(s) on disk"
        )
        if size["over"]:
            detail += (
                f" — over the {size['budget']:,}-char budget, so {size['withheld']} "
                f"not sent (raise llm.max_memory_chars)"
            )
        checks.append(Check("memory", WARN if size["over"] else OK, detail))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("memory", WARN, format_error(exc)))

    # -- history ----------------------------------------------------------- #
    try:
        history_dir = config.history_dir
        files = list(history_dir.glob("*.jsonl")) if history_dir.is_dir() else []
        # read_text per file, not an unclosed handle per file.
        total = sum(len(f.read_text(encoding="utf-8").splitlines()) for f in files)
        checks.append(Check("history", OK, f"{len(files)} chat(s), {total} turns"))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check("history", WARN, format_error(exc)))

    return checks


def platform_line() -> str:
    return f"{platform.system()} {platform.release()} ({platform.machine()})"


__all__ = ["Check", "run_checks", "platform_line", "OK", "WARN", "FAIL"]

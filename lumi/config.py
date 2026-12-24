"""Configuration loading.

Order of precedence, lowest to highest:

1. the dataclass defaults in this module
2. ``config.toml`` in the user config home (``~/.config/lumi/``; the owner's
   personal base layer — see :func:`lumi.paths.user_config_dir`)
3. ``config.toml`` in the project root (committed; behaviour only)
4. ``config.local.toml`` in the project root (gitignored; personal overrides)
5. environment variables named ``LUMI__<SECTION>__<KEY>``
6. ``.env`` — the user config home's first, then the project root's — loaded
   for interpolation of the above

The project wins over the user home on purpose: a repo stays
self-contained, and the user directory supplies what a machine-wide install
needs. ``config.toml`` is parsed with :mod:`tomllib` from the standard
library, so there is no YAML/TOML dependency to install.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints
from urllib.parse import urlsplit

from .memory import MemoryStore
from .paths import project_root, resolve, user_config_dir
from .util.keys import parse_env_var
from .util.log import get_logger

log = get_logger(__name__)

ENV_PREFIX = "LUMI__"
CONFIG_FILENAME = "config.toml"
LOCAL_CONFIG_FILENAME = "config.local.toml"
ENV_FILENAME = ".env"


class ConfigError(RuntimeError):
    """Raised when the configuration is missing something the bot cannot start without."""


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class BotConfig:
    startup_chat_id: str = ""
    require_owner: bool = True
    #: Ceiling on a file the bot will send to Telegram as a document, in MB.
    #: Telegram's own Bot API document limit is 50 MB; the lower default keeps
    #: the outbox from filling with one runaway export. The artifact harness
    #: refuses anything larger with a model-readable reason.
    max_upload_mb: int = 20
    #: How many dropped messages the in-memory room log keeps per chat — the
    #: window ``more_context`` can read back. 10 is enough for "as they said
    #: above"; a busy room that often points further back can raise it. The
    #: log lives in memory only, so this costs nothing but RAM while the bot
    #: runs, and the tool's own ``offset``/``limit`` caps follow this value.
    chatlog_max_messages: int = 10
    #: Retention for uploaded files in group and channel chats, in days.
    #: Files under ``workspace/uploads/<chat>/`` for groups and channels older
    #: than this are automatically deleted. 0 or negative disables cleanup.
    group_upload_retention_days: int = 7
    #: Retention for uploaded files in personal (direct) chats, in days.
    #: Files under ``workspace/uploads/<chat>/`` for personal chats older
    #: than this are automatically deleted. 0 or negative disables cleanup.
    personal_upload_retention_days: int = 30
    #: How the bot behaves in group chats. ``"mention"`` (default) only replies
    #: when the bot is mentioned, replied to, or sent a slash command targeting
    #: it specifically (e.g. ``/start@Lumi_a_bot``). ``"always"`` replies to every
    #: owner message regardless of chat type. ``"off"`` ignores group chats
    #: entirely (commands still work in private chats).
    group_reply_mode: str = "mention"
    #: Chat ids where the bot always replies, regardless of ``group_reply_mode``.
    #: This is the "no mention ritual in this room" switch — it changes *when*
    #: the bot answers, not *who* it answers.
    #: Strings to accommodate the negative supergroup ids Telegram hands out.
    always_reply_chats: list[str] = field(default_factory=list)
    #: Group chat ids allowed to use the bot. Every member of a whitelisted
    #: group may talk to the bot there (they do not have to be on
    #: ``whitelisted_users``), but they still have to address it: the mention
    #: rule of ``group_reply_mode`` applies to whitelisted groups too.
    #: Note that a whitelisted group hands the bot's tools — including the
    #: shell — to every member of that room.
    #: Strings to accommodate the negative supergroup ids Telegram hands out.
    whitelisted_groups: list[str] = field(default_factory=list)
    #: User ids allowed to use the bot alongside the owner. These users can
    #: use the agent and its tools like the owner can; what stays owner-only is
    #: the approval decision, whitelist management, and the commands that
    #: change what the bot remembers (\`/forget\`, \`/reset\`, \`/reload\`).
    whitelisted_users: list[str] = field(default_factory=list)
    #: SOCKS5 or HTTP proxy for the Bot API, e.g. "socks5://127.0.0.1:9050".
    #: Empty connects directly. Use this where api.telegram.org is slow or
    #: blocked; a local router or system proxy is not picked up automatically.
    proxy_url: str = ""
    #: TCP connect timeout for Bot API requests, in seconds. PTB's own default
    #: of 5s aborts bootstrap on a slow or lossy network before the bot has
    #: even answered get_me.
    connect_timeout: float = 15.0
    #: Extra attempts PTB makes to bootstrap (initialize, delete/set webhook)
    #: after a network failure. 0 means exactly one attempt — PTB's default,
    #: and the reason one wifi hiccup at startup used to kill the bot. -1
    #: retries forever, so the bot waits out an outage instead of exiting
    #: once the counter runs dry (the polling loop already retries forever
    #: once the bot is up; this makes startup behave the same). One counter,
    #: not per-outage: bootstrap aborts on the first success, so the count
    #: only ever accumulates while the network is continuously down.
    bootstrap_retries: int = -1


@dataclass(slots=True)
class ModelRouteConfig:
    """A per-role endpoint override — ``[llm.vision]`` and ``[llm.file]``.

    One model is rarely right for every request: a cheap text model answers
    most turns, while images and scanned documents want a vision-capable one —
    possibly on a different endpoint, with its own API key. A route states
    only what differs; every empty field inherits the ``[llm]`` table. Every
    endpoint speaks the OpenAI chat-completions wire format, so ``base_url``
    is the whole routing decision — there is no provider preset to pick.

    .. code-block:: toml

        [llm]
        model = "gpt-4.1-mini"          # endpoint A, key A

        [llm.vision]
        model = "google/gemini-2.0-flash-001"
        base_url = "https://openrouter.ai/api/v1"
        api_key_env = "OPENROUTER_API_KEY"   # endpoint B, key B

        [llm.file]
        model = "qwen2.5-vl"            # the model that reads file contents
    """

    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    key_strategy: str = ""

    def is_set(self) -> bool:
        """Whether the route says anything at all — an empty table is unset."""
        return any(
            value.strip()
            for value in (self.model, self.base_url, self.api_key_env, self.key_strategy)
        )


OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
OPENAI_DEFAULT_MODEL = "gpt-4.1-mini"

#: Environment variables honoured as a fallback for the endpoint, in order.
#: These are the names every OpenAI-compatible client already understands, so
#: an existing .env or shell profile keeps working.
BASE_URL_ENV_VARS = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_API_BASE_URL")
MODEL_ENV_VARS = ("OPENAI_MODEL",)
#: Environment variable honoured as a fallback for the vision model, matching
#: the way :data:`MODEL_ENV_VARS` backs up ``llm.model``.
VISION_MODEL_ENV_VARS = ("OPENAI_VISION_MODEL",)

#: How several keys in one env var are spent. See :mod:`lumi.llm.keypool`.
KEY_STRATEGIES = ("fallback", "round_robin", "random")

#: Accepted values for ``llm.reasoning_effort``. See :meth:`LLMConfig.effort_of`
#: for what an unset value means.
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

#: What ``reasoning = true`` sends when no effort is configured. Deliberately
#: not "omit the parameter": on some OpenAI-compatible endpoints (Ollama's
#: among them) the presence of ``reasoning_effort`` is itself the thinking
#: on/off switch, so an omitted parameter leaves a default-off model never
#: thinking at all. ``medium`` is the closest thing to a cross-provider
#: default — it is also OpenAI's own default for its reasoning models.
DEFAULT_REASONING_EFFORT = "medium"


@dataclass(slots=True)
class LLMConfig:
    #: Model id to send. Empty means "unset" — see :meth:`model_of` for the
    #: precedence that fills it in: this value (whatever it is, including the
    #: default id itself), then ``OPENAI_MODEL``, then
    #: :data:`OPENAI_DEFAULT_MODEL`. :meth:`model_of` always returns a model;
    #: this field is only the configured part of it.
    model: str = ""
    #: Model for turns whose context carries an image (a photo in the chat).
    #: Empty means "use ``model`` for everything". Set it when the default is
    #: text-only: a multimodal request to a text-only model is a 400. Any turn
    #: routes to this model once an image is anywhere in the replayed context,
    #: because a text-only default could not read the history back either.
    vision_model: str = ""
    #: Model that reads file contents needing a model call — scanned PDF
    #: pages the ``ocr`` tool transcribes. Must accept image input, and it
    #: needs an explicit id: empty means scanned pages are refused, never
    #: "use ``model``" — vision is the only route that falls back to the
    #: chat model. Env spelling: ``LUMI__LLM__FILE_MODEL``.
    file_model: str = ""
    #: Per-role endpoint overrides; see :class:`ModelRouteConfig`. ``[llm.vision]``
    #: sends image-bearing turns to their own endpoint/key; ``[llm.file]`` does
    #: the same for file contents (scans). Empty tables inherit ``[llm]``.
    vision: ModelRouteConfig = field(default_factory=ModelRouteConfig)
    file: ModelRouteConfig = field(default_factory=ModelRouteConfig)
    #: Empty means "ask the environment". See :meth:`base_url_of`.
    base_url: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    #: How to spend the keys in ``api_key_env``. See :meth:`api_keys`.
    key_strategy: str = "fallback"
    #: Extra headers sent with every request to this endpoint. Catalog
    #: providers use them for tenant/auth headers the Bearer default misses.
    extra_headers: dict[str, str] = field(default_factory=dict)
    #: Request timeout in seconds. 0 = the adapter's default (120s). A catalog
    #: provider's ``timeoutSecs`` lands here; media endpoints want more room.
    timeout: float = 0.0
    #: Extra attempts after the first inference request when the provider
    #: reports a transient failure or returns no final answer. 4 means at most
    #: five requests for one key; 0 disables the outer retry loop.
    inference_retries: int = 4
    #: Initial delay for the inference retry backoff, in seconds. The delay
    #: doubles after each retry, so 0.5 means 0.5, 1, 2 and 4 seconds.
    inference_retry_delay: float = 0.5
    temperature: float | None = 0.7
    #: Ceiling on output tokens. 0 (the default) sends no ceiling at all, so
    #: the provider's own limit stands. A number here is a wall the model stops
    #: at: a 2000-token answer is not "a long answer", it is an answer cut off
    #: mid-sentence, and the fix is a bigger number the provider will ignore
    #: anyway. Raise it, or leave it at 0 to let the model decide.
    max_tokens: int = 0
    #: Guard against a runaway tool loop, not a budget. One *iteration* is one
    #: model round trip, and a round trip may carry several tool calls, so the
    #: number that matters is how many times the model looks at the results so
    #: far and decides to go on. As the count approaches this limit the model is
    #: told what is left (see :data:`~lumi.agent.BUDGET_WARNINGS`), and once it
    #: is reached the loop gets one last, tool-less call to wrap up rather than
    #: cutting the answer off — see :data:`~lumi.agent.WRAP_UP_NOTE`. Anything
    #: past that is a model looping, and the loop stops and says so rather than
    #: spending more.
    max_tool_iterations: int = 40
    #: Prior turns replayed from data/history/<chat_id>.jsonl on a fresh
    #: conversation. 0 means "as many as the context window holds" — which is
    #: the point of budgeting history by tokens instead of by turn count.
    history_turns: int = 0
    #: Cap on the per-chat memory file block injected into the system prompt.
    #: 0 (the default) means "no explicit cap" — which is not the same as
    #: unbounded: the block is still held to an eighth of the context window,
    #: because this is the one part of the prompt that nothing downstream can
    #: reclaim. A file that grows into the window is a file that quietly crowds
    #: out the conversation, and it does it silently. Set a number to cap it
    #: harder. The cap applies to each chat's memory independently.
    max_memory_chars: int = 0
    #: Size of the model's context window, in tokens. This is the one number
    #: conversation history is managed against — see :mod:`lumi.context`.
    context_window: int = 200_000
    #: Tokens held back from the window for the reply (and its tool call) that
    #: comes out of the request the history was assembled for.
    context_headroom: int = 16_000
    #: Messages at the tail of a conversation that are never compacted away,
    #: however full the window gets. Losing the newest turns is how a model
    #: starts contradicting the message it was replying to.
    context_keep_recent: int = 12
    #: Fill target for the conversation, as a fraction of the usable budget
    #: (0.0-1.0). Above this share the older messages are trimmed — oldest
    #: first, and only ever messages: the system prompt (personality,
    #: instructions, long-term memory) is never touched. 1.0 (the default)
    #: means "no opinion of your own": with ``auto_compact_percent`` off the
    #: fill line stays on the hard ``window - headroom`` floor, and with it on
    #: the landing point is half the usable budget (capped by the trigger) —
    #: see that setting. An explicit value below 1.0 always wins: ``0.7`` trims
    #: older turns back to 70% of the usable budget. Anything below the hard
    #: floor wins; the target never raises it.
    context_target: float = 1.0
    #: Auto-compact trigger, as a percentage of the usable budget
    #: (``context_window - context_headroom``) — the same fill ``/status`` and
    #: ``/context`` report, so a 70 here is the 70% seen in chat. 0 (the
    #: default) turns it off and the conversation is condensed only when it
    #: reaches the hard budget, exactly as before. Set 70 and the oldest turns
    #: are condensed as soon as a chat reaches 70% of that budget, which keeps
    #: the rest free for the turn being answered instead of spending the whole
    #: window first and condensing under pressure. A bare number: ``70``, not
    #: ``70%``.
    #:
    #: This is the *trigger* only. Where the conversation is trimmed back to —
    #: the landing point — is ``context_target``, and when that is left at its
    #: default the landing is half the usable budget (capped by this trigger),
    #: so 70 condenses at 70% and lands at 50%: the hysteresis that stops a
    #: long chat from re-summarising at every crossing. To pin the landing to
    #: the trigger instead, set ``context_target`` to the same fraction.
    auto_compact_percent: int = 0
    #: When the window fills up, ask the model to summarise the oldest part of
    #: the conversation before it is dropped. Off means the old part is dropped
    #: with a marker instead — cheaper, and the past is then simply gone.
    compaction: bool = True
    #: Model that does the condensing call, as a catalog id (``provider/model``,
    #: an alias, or ``default``) or a bare model name on the configured
    #: endpoint. Empty — the default — summarises with the chat's own model:
    #: the same one that has to live with the record, and the only one a
    #: ``/model``-switched chat can always reach. Set a small cheap model here
    #: to keep condensing off the conversation's bill. A name nothing resolves
    #: to warns once and falls back to the chat's model rather than failing a
    #: turn.
    summary_model: str = ""
    #: Conversations held in memory at once. Each one is bounded by
    #: ``context_window``, so this is the ceiling on the process's memory use;
    #: an evicted chat replays itself from its transcript, so nothing is lost.
    max_conversations: int = 32
    #: Chars per token in the context estimator, before the provider has
    #: reported a real prompt size to calibrate against. 3.5 is deliberately
    #: pessimistic: over-estimating costs a little headroom, under-estimating
    #: costs a rejected request.
    chars_per_token: float = 3.5
    #: Drive the model in reasoning mode: omit ``temperature`` and reserve room
    #: for the thinking trace. Safe to leave on for a model that does not
    #: reason — the extra parameters are simply unused, and a non-reasoning
    #: endpoint never sees ``reasoning_effort`` unless it is set below.
    reasoning: bool = False
    #: How hard to think. See :meth:`effort_of` for what empty means; in short,
    #: reasoning mode sends :data:`DEFAULT_REASONING_EFFORT` and plain mode sends
    #: nothing.
    reasoning_effort: str = ""
    #: Token headroom for the thinking trace, on top of ``max_tokens``. The
    #: trace is billed as output, so without this a long think eats the answer.
    #: 0 means "no separate headroom", which is also what an unset
    #: ``max_tokens`` implies: with no ceiling sent, the provider's own output
    #: limit applies and there is nothing to add to.
    reasoning_tokens: int = 0
    #: Show the live step list in chat (🧠 Thinking / 💻 Run Bash …) while a
    #: turn runs. The thinking trace itself is never shown — only the steps.
    show_reasoning: bool = True
    #: Automatically retry with sanitized/neutralized prompt when the model
    #: provider rejects the request for security or content moderation reasons
    #: (such as SenseNova / MiniMax code 18 "Inappropriate input/output rejected
    #: for security reasons").
    content_filter_fallback: bool = True

    def effort_of(self) -> str:
        """The reasoning effort to send, normalised.

        Three cases:

        - A recognised value goes out as written; ``"none"`` included, which
          actively tells a model that thinks to skip thinking.
        - Empty falls back to :data:`DEFAULT_REASONING_EFFORT` when ``reasoning``
          is on, and to "send nothing" when it is off. The asymmetry is the
          point: in reasoning mode an omitted ``reasoning_effort`` is not
          neutral — on Ollama's OpenAI-compatible endpoint the parameter's
          presence is the think switch, so omitting it silently disables the
          thinking that ``reasoning = true`` promised. In plain mode the
          parameter is never sent anyway.
        - An unrecognised value is a typo rather than a reason to refuse to
          boot, so it warns and omits the parameter instead of raising, leaving
          the provider's default in charge. :func:`validate` also reports it.
        """
        chosen = self.reasoning_effort.strip().lower()
        if chosen in REASONING_EFFORTS:
            return chosen
        if not chosen:
            return DEFAULT_REASONING_EFFORT if self.reasoning else ""
        log.warning(
            "unknown llm.reasoning_effort %r; omitting the parameter instead. Known: %s",
            self.reasoning_effort,
            ", ".join(REASONING_EFFORTS),
        )
        return ""

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written.

        One key is the normal case and stays the only one. A comma-separated
        list is a rotation pool, which is what makes a single ``OPENAI_API_KEY``
        survive a rate limit or a dead credential:

        .. code-block:: bash

            OPENAI_API_KEY=sk-...90, sk-...91, sk-...92

        Commas, semicolons and newlines all separate, so a long list can be
        written one per line. Whitespace around a key is stripped, blanks are
        dropped, and duplicates are collapsed — a trailing comma in ``.env`` is
        not a broken key. The rules live in :mod:`lumi.util.keys` so every
        key-bearing variable parses identically.
        """
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def strategy_of(self) -> str:
        """The rotation strategy, normalised.

        An unknown value is a typo, not a reason to refuse to boot, so it warns
        and falls back to the safest option rather than raising.
        """
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown llm.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(KEY_STRATEGIES),
        )
        return "fallback"

    def base_url_of(self) -> str:
        """The endpoint to actually call.

        Precedence: an explicit ``llm.base_url`` (from config.toml or
        ``LUMI__LLM__BASE_URL``) wins, then ``OPENAI_BASE_URL`` and its aliases,
        then the OpenAI default. That ordering means a project-level setting can
        override a machine-wide one, which is the direction you want.
        """
        if self.base_url.strip():
            return self.base_url.strip()
        for name in BASE_URL_ENV_VARS:
            value = (os.environ.get(name) or "").strip()
            if value:
                return value
        return OPENAI_DEFAULT_BASE_URL

    def model_of(self) -> str:
        """The model id to send, with the same precedence as :meth:`base_url_of`.

        An explicit ``llm.model`` wins — even when it happens to equal
        :data:`OPENAI_DEFAULT_MODEL`, because a deliberate pin is a pin, not
        "unset" — then ``OPENAI_MODEL``, then the built-in default. The empty
        string is the only "unset" state, so a config that says nothing about
        the model still defers to the environment exactly as before.
        """
        if self.model.strip():
            return self.model.strip()
        for name in MODEL_ENV_VARS:
            value = (os.environ.get(name) or "").strip()
            if value:
                return value
        return OPENAI_DEFAULT_MODEL

    def vision_model_of(self) -> str:
        """The model for image-bearing requests, or empty to always use :meth:`model_of`.

        Same precedence as :meth:`model_of`: an explicit ``llm.vision_model``
        wins, then ``OPENAI_VISION_MODEL``, then unset — which routes every
        turn, images included, to the default model.
        """
        chosen = self.vision_model.strip()
        if chosen:
            return chosen
        for name in VISION_MODEL_ENV_VARS:
            value = (os.environ.get(name) or "").strip()
            if value:
                return value
        return ""

    def _with_route(self, route: ModelRouteConfig, base: LLMConfig, model: str) -> LLMConfig:
        """*base* with the route's non-empty fields on top; *model* as the vision model."""
        return replace(
            base,
            base_url=route.base_url.strip() or base.base_url,
            api_key_env=route.api_key_env.strip() or base.api_key_env,
            key_strategy=route.key_strategy.strip() or base.key_strategy,
            vision_model=model,
        )

    def vision_route_of(self) -> LLMConfig | None:
        """The endpoint image-bearing turns use when ``[llm.vision]`` is set.

        None when the route is unset — everything then goes to the default
        endpoint, exactly as before. A set route is a full :class:`LLMConfig`
        merged over ``[llm]``, so the vision client is built by the same code
        as the main one: same client, same key-pool machinery.
        """
        if not self.vision.is_set():
            return None
        return self._with_route(self.vision, self, self.vision.model.strip() or self.vision_model)

    def file_model_of(self) -> str:
        """The model that reads file contents needing a model call, or ``""``.

        ``[llm.file].model`` wins, then the flat ``llm.file_model`` (env
        spelling ``LUMI__LLM__FILE_MODEL``). Unlike the vision model there is
        *no* fallback to ``llm.model``: most endpoints answer text with a
        model that cannot see images at all, so an unset file model means
        unset — readers refuse scanned pages rather than shipping pixels
        that come back as a 400 or a guess. Vision is the only route that
        may fall back to the chat model.
        """
        if self.file.model.strip():
            return self.file.model.strip()
        return self.file_model.strip()

    def file_route_of(self) -> LLMConfig:
        """The endpoint file contents go to: ``[llm.file]`` merged over
        ``[llm]``. Never None — reading degrades to the default endpoint
        rather than disappearing.

        Usable only when :meth:`file_model_of` names a model; with none set,
        readers refuse before ever building a request. It merges over the
        *default* route, not the vision one: a document goes to the default
        endpoint unless ``[llm.file]`` says otherwise, even when a vision
        model is configured for photos.
        """
        return self._with_route(self.file, self, self.file_model_of())

    def where_from(self) -> str:
        """Where the endpoint came from, for /status, /doctor and error messages."""
        if self.base_url.strip():
            return "config"
        for name in BASE_URL_ENV_VARS:
            if (os.environ.get(name) or "").strip():
                return name
        return "default"


@dataclass(slots=True)
class ShellConfig:
    enabled: bool = True
    cwd: str = "workspace"
    timeout_seconds: int = 60
    #: Characters of a command's output handed back to the model. 0 (the
    #: default) sends all of it: the context window is what decides what fits,
    #: and it drops the oldest output when the conversation outgrows the model
    #: rather than mangling every command in real time.
    max_output_chars: int = 0
    ask_before_risky: bool = True
    home: str = "project"  # "project" | "inherit"
    #: Where a command is allowed to write. Empty means the whole project, which
    #: is the default because a coding bot has to be able to edit the code it
    #: works on. Set it to ["workspace"] to confine writes to the scratch folder
    #: and make every other write in the project ask first.
    writable: list[str] = field(default_factory=list)
    extra_deny: list[str] = field(default_factory=list)
    extra_confirm: list[str] = field(default_factory=list)

    def writable_roots(self) -> list[Path]:
        return [resolve(p) for p in self.writable]


@dataclass(slots=True)
class FilesConfig:
    enabled: bool = True
    #: Where the model may write with the files tool, relative to the project
    #: root. The default is the whole project — the same boundary run_shell's
    #: writes default to — so changing the code it runs on goes through the
    #: surgical ``edit`` action instead of shell redirection. Protected files
    #: (config.toml, .env, the catalogs) are refused underneath this list
    #: either way, PERSONALITY.md and data/skills keep their first-write tap
    #: because their text lands in every chat's system prompt, and a narrower
    #: install can pin this to ``["workspace"]``.
    writable: list[str] = field(default_factory=lambda: ["."])
    #: Characters of a file handed to the model on read. Generous by default
    #: because a read is usually done to look at the whole thing; 0 means no
    #: cap, and the model's own ``max_bytes`` argument is there for the files
    #: that need one.
    max_read_chars: int = 200_000
    max_write_chars: int = 200_000
    #: When true, the ``files`` tool accepts an ``upload`` flag: files written
    #: under the writable roots are staged into the artifact outbox and delivered
    #: to the chat as documents. Also enables the dedicated ``upload`` action,
    #: which registers a file that already exists.
    uploads: bool = True

    def writable_roots(self) -> list[Path]:
        return [resolve(p) for p in self.writable]


OCR_DEFAULT_BASE_URL = "https://api.mistral.ai/v1"
OCR_DEFAULT_MODEL = "mistral-ocr-latest"


@dataclass(slots=True)
class OCRConfig:
    """The ``ocr`` tool: PDFs and scanned images, two ways to read them.

    With ``base_url`` set, the whole document goes to a dedicated OCR API —
    the Mistral OCR shape: ``POST <base_url>/ocr`` with ``document`` (a public
    URL or base64) and a model, per-page markdown back. No local rendering, no
    per-page model tokens. Any compatible service works by pointing
    ``base_url`` at it; there is no provider preset to pick.

    .. code-block:: toml

        [tools.ocr]
        base_url = "https://api.mistral.ai/v1"   # empty = the local path
        model = "mistral-ocr-latest"
        api_key_env = "MISTRAL_API_KEY"

    With ``base_url`` empty (the default), the tool works locally: text
    embedded in the PDF is extracted for free, and only pages that come back
    empty (scans) are rendered and transcribed — by ``[llm.file]``'s model,
    which must be explicitly set: scanned pages are never sent to the chat
    model, so with no file model configured the read is refused. Image files
    follow the photo rule instead: vision model if set, else the default.
    """

    enabled: bool = True
    #: Dedicated OCR endpoint to use, or empty for the local path (embedded
    #: text + a model call only for scans). Any host serving the Mistral
    #: ``POST /ocr`` shape is valid here.
    base_url: str = ""
    #: OCR model id, sent verbatim. Only meaningful with ``base_url`` set:
    #: the default applies to Mistral's own endpoint, any other endpoint must
    #: name one, because no model id is portable between OCR services.
    model: str = ""
    #: Env var holding the OCR API key. Only meaningful with ``base_url`` set.
    api_key_env: str = "MISTRAL_API_KEY"
    timeout_seconds: float = 120.0
    #: Ceiling on pages of one PDF processed per call in the local path.
    #: Pages with embedded text are free; this bounds the ones that fall
    #: through to the file model, which are the ones that cost. 0 means
    #: every page. Unused by the dedicated API — the server pages itself.
    max_pages: int = 20
    #: Render scale for pages that need scanning. pypdfium2 scales by 72 DPI
    #: per 1.0, so 3.0 is ~216 DPI — crisp small print without quadrupling
    #: the image tokens.
    render_scale: float = 3.0
    #: Table output format the dedicated endpoint should return. Empty (the
    #: default) sends nothing and the endpoint decides — Mistral's own
    #: default is markdown. ``"html"`` keeps merged cells and spans that
    #: markdown flattens. Only sent on the dedicated API path.
    table_format: str = ""
    #: Pull the page's repeating header (letterhead, page number) out of the
    #: markdown into its own response field, per Mistral's OCR API — the
    #: header stops being duplicated at the top of every page's text. Off by
    #: default, matching the endpoint default; only sent when true.
    extract_header: bool = False
    #: Same as :attr:`extract_header`, for the page footer.
    extract_footer: bool = False

    def api_key(self) -> str | None:
        """The OCR API key, or None when the variable is unset or empty."""
        keys = parse_env_var(self.api_key_env)
        return keys[0] if keys else None

    def uses_api(self) -> bool:
        """Whether a dedicated OCR endpoint is configured; empty means local."""
        return bool(self.base_url.strip())

    def base_url_of(self) -> str:
        """The endpoint to call: ``base_url``, or Mistral's when it is unset.

        Only meaningful with :meth:`uses_api`; the local path never sends a
        document anywhere, so the default is just what an empty ``base_url``
        would have meant as a hosted endpoint.
        """
        return self.base_url.strip().rstrip("/") or OCR_DEFAULT_BASE_URL

    def model_of(self) -> str:
        """The OCR model to send, or empty when the configuration names none.

        ``model`` wins when set. An empty one means the default model only on
        Mistral's own endpoint; on any other host the model is required and
        this returns ``""`` so the caller can say so instead of sending an id
        that endpoint has never heard of. The local path sends no model at all.
        """
        if self.model.strip():
            return self.model.strip()
        if self.uses_api() and self.base_url_of() == OCR_DEFAULT_BASE_URL:
            return OCR_DEFAULT_MODEL
        return ""

    def needs_key(self) -> bool:
        """Whether the endpoint cannot work without a key.

        Only the hosted Mistral API bills per call. A ``base_url`` pointed
        anywhere else is the owner's endpoint — self-hosted, a proxy, a
        compatible re-implementation — and is taken at its word, the same
        rule the web providers follow. The key is optional there: when it is
        unset the request goes out with no ``Authorization`` header, and an
        endpoint that does want auth answers 401 itself.
        """
        return self.uses_api() and self.base_url_of() == OCR_DEFAULT_BASE_URL

    def endpoint_problem(self) -> str:
        """Reject unusable OCR endpoints before a document can be uploaded."""
        if not self.uses_api():
            return ""
        url = self.base_url_of()
        try:
            parsed = urlsplit(url)
            valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
        except ValueError:
            valid = False
        if not valid:
            return "tools.ocr.base_url must be an absolute http(s) URL"
        return ""

    def model_problem(self) -> str:
        """Reject a dedicated endpoint that names no model."""
        if not self.uses_api() or self.model_of():
            return ""
        return (
            "[tools.ocr] model is unset; a custom base_url needs the OCR model "
            "id that endpoint serves"
        )

    def config_problem(self) -> str:
        """The first reason this configuration cannot call an OCR API, or ``""``."""
        return self.endpoint_problem() or self.model_problem()


#: The image-generation endpoint: the OpenAI Images API, ``POST
#: /images/generations`` — a prompt in, ``data[0].b64_json`` or
#: ``data[0].url`` out. Any compatible service serves the same shape, so
#: ``base_url`` is the whole configuration: empty means OpenAI, anything else
#: is that host's endpoint. There is no provider preset to choose.
IMAGEGEN_DEFAULT_BASE_URL = "https://api.openai.com/v1"
#: OpenAI's general-purpose image model. It has to be a live id: ``gpt-image-1``
#: was shut down on 2026-10-23, and naming a retired model fails every call.
IMAGEGEN_DEFAULT_MODEL = "gpt-image-2"


@dataclass(slots=True)
class ImageGenConfig:
    """The ``image_gen`` tool: text-to-image via the OpenAI Images wire format.

    .. code-block:: toml

        [tools.image_gen]
        base_url = "https://api.openai.com/v1"   # empty = this default
        model = "gpt-image-2"
        api_key_env = "OPENAI_API_KEY"
        # size = "1024x1024"

    The tool saves what comes back under ``output_dir`` (inside the project)
    and hands it to the chat as an artifact — the same file-delivery path the
    ``files`` tool's uploads use. Any endpoint speaking the wire format works
    by pointing ``base_url`` at it; the model id is sent verbatim. The model
    must be named for the tool to activate at all: an empty ``model`` keeps
    image_gen hidden, with that reason in ``/status``, whatever the endpoint.
    """

    enabled: bool = True
    #: Root of the Images API. Empty means OpenAI's default; any other value
    #: is the endpoint to call, whichever host it belongs to.
    base_url: str = ""
    #: Image model id, sent verbatim. Required — while it is unset the tool
    #: stays off, because no model id is portable between image services and
    #: a quiet fallback would make the tool look configured when it is not.
    model: str = ""
    #: Env var holding the image API key. Comma-separated values are accepted
    #: by :meth:`api_keys` like everywhere else; the first is the primary and
    #: the rest are walked when a key is rejected.
    api_key_env: str = "OPENAI_API_KEY"
    #: Default image size sent with every request, e.g. ``"1024x1024"``.
    #: Empty or ``"auto"`` lets the provider pick.
    size: str = "1024x1024"
    #: Directory (relative to the project root) generated images land in.
    output_dir: str = "workspace/images"
    #: Image generation is slow — minutes on some providers — so the default
    #: is generous. A timeout here kills the request, not the bot.
    timeout_seconds: float = 300.0

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written.

        A comma-separated list is a rotation pool like everywhere else in Lumi,
        so a revoked first key does not fail every generation while chat, which
        already rotates, keeps answering.
        """
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary image API key, or None when the variable is unset."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def base_url_of(self) -> str:
        """The endpoint to call: ``base_url``, or OpenAI's when it is unset."""
        return self.base_url.strip().rstrip("/") or IMAGEGEN_DEFAULT_BASE_URL

    def model_of(self) -> str:
        """The image model to send, or empty when the configuration names none.

        ``model`` wins when set. An empty one falls back to the default model
        on OpenAI's endpoint only; on any other host the model is required and
        this returns ``""`` so the caller can say so instead of sending an id
        that endpoint has never heard of. Sending-time fallback only — the
        availability gate is stricter and refuses to run with an unset model,
        so this default is never reached from an unconfigured tool.
        """
        if self.model.strip():
            return self.model.strip()
        if self.base_url_of() == IMAGEGEN_DEFAULT_BASE_URL:
            return IMAGEGEN_DEFAULT_MODEL
        return ""

    def needs_key(self) -> bool:
        """Whether the endpoint cannot work without a key.

        OpenAI bills per call, so it does. A ``base_url`` pointed anywhere
        else is the owner's endpoint — a LAN server, a proxy, a local queue —
        and is taken at its word, the same rule the web providers follow. The
        key is optional there: when it is unset the tool runs keyless and no
        ``Authorization`` header is sent.
        """
        return self.base_url_of() == IMAGEGEN_DEFAULT_BASE_URL

    def endpoint_problem(self) -> str:
        """Reject unusable image endpoints before a prompt is sent."""
        url = self.base_url_of()
        try:
            parsed = urlsplit(url)
            valid = parsed.scheme in {"http", "https"} and bool(parsed.hostname)
        except ValueError:
            valid = False
        if not valid:
            return "tools.image_gen.base_url must be an absolute http(s) URL"
        return ""

    def model_problem(self) -> str:
        """Reject a custom endpoint that names no model."""
        if self.model_of():
            return ""
        return (
            "[tools.image_gen] model is unset; a custom base_url needs the "
            "image model id that endpoint serves"
        )

    def config_problem(self) -> str:
        """The first reason this configuration cannot generate, or ``""``."""
        return self.endpoint_problem() or self.model_problem()


@dataclass(slots=True)
class MemoryConfig:
    enabled: bool = True
    auto_remember: bool = True


@dataclass(slots=True)
class TavilyConfig:
    enabled: bool = True
    api_key_env: str = "TAVILY_API_KEY"
    search_depth: str = "basic"
    topic: str = "general"
    include_answer: bool = True
    include_raw_content: bool = True
    base_url: str = "https://api.tavily.com"
    #: How to spend several keys in ``api_key_env``. ``fallback`` (default)
    #: walks to the next key on 401/403/429/5xx; ``round_robin`` and ``random``
    #: spread the load. See :data:`WEB_KEY_STRATEGIES`.
    key_strategy: str = "fallback"

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written.

        An empty list means "run keyless" — Tavily supports a free tier with a
        low rate limit when no key is configured. See ``provider.available``
        for the rules.
        """
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def needs_key(self) -> bool:
        """False: Tavily's hosted API has a keyless free tier (low rate limit)."""
        return False

    def key_strategy_of(self) -> str:
        """The rotation strategy, normalised. Unknown values fall back to ``fallback``."""
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in WEB_KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown tools.web.tavily.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(WEB_KEY_STRATEGIES),
        )
        return "fallback"


@dataclass(slots=True)
class FirecrawlConfig:
    enabled: bool = True
    api_key_env: str = "FIRECRAWL_API_KEY"
    base_url: str = "https://api.firecrawl.dev"
    only_main_content: bool = True
    auto_scrape_top_n: int = 3
    #: How to spend several keys. See :data:`WEB_KEY_STRATEGIES`.
    key_strategy: str = "fallback"

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written."""
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def needs_key(self) -> bool:
        """Whether the endpoint cannot work without a key.

        Firecrawl's hosted API bills per call. The service is also open
        source and self-hostable, so a ``base_url`` pointed anywhere else is
        taken at its word: the owner's own endpoint, which may take no auth.
        The key is optional there.
        """
        return self.base_url.strip().rstrip("/") == "https://api.firecrawl.dev"

    def key_strategy_of(self) -> str:
        """The rotation strategy, normalised. Unknown values fall back to ``fallback``."""
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in WEB_KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown tools.web.firecrawl.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(WEB_KEY_STRATEGIES),
        )
        return "fallback"


@dataclass(slots=True)
class ExaConfig:
    enabled: bool = True
    api_key_env: str = "EXA_API_KEY"
    base_url: str = "https://api.exa.ai"
    #: "auto" (default) lets Exa choose between neural and keyword search per
    #: query; "neural" forces embeddings-ranked results, "keyword" forces
    #: traditional matching. See https://docs.exa.ai for the trade-offs.
    search_type: str = "auto"
    #: Optional Exa category, e.g. "news", "github", "paper", "pdf". Empty
    #: means no category filter.
    category: str = ""
    #: How to spend several keys. See :data:`WEB_KEY_STRATEGIES`.
    key_strategy: str = "fallback"

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written."""
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def needs_key(self) -> bool:
        """Whether the endpoint cannot work without a key.

        Exa's own API bills per call. A ``base_url`` pointed anywhere else is
        the owner's endpoint — a proxy, a compatible re-implementation — and
        is taken at its word: the key is optional there.
        """
        return self.base_url.strip().rstrip("/") == "https://api.exa.ai"

    def key_strategy_of(self) -> str:
        """The rotation strategy, normalised. Unknown values fall back to ``fallback``."""
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in WEB_KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown tools.web.exa.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(WEB_KEY_STRATEGIES),
        )
        return "fallback"


@dataclass(slots=True)
class ContextDevConfig:
    """Context.dev (https://context.dev) — web search built for AI agents.

    The wire format is its own REST API, not an SDK:

    .. code-block:: bash

        curl https://api.context.dev/v1/web/search \\
          -H "Authorization: Bearer $CONTEXT_DEV_API_KEY" \\
          -d '{"query": "how does hybrid search improve RAG retrieval?",
               "numResults": 10}'

    The hosted API has a free tier (1,000 credits a month, one credit per ten
    results), so an unset key means the provider is skipped, not broken. An
    overridden ``base_url`` is taken at its word: the owner's endpoint, which
    may take no auth — the key is optional there.
    """

    enabled: bool = True
    api_key_env: str = "CONTEXT_DEV_API_KEY"
    base_url: str = "https://api.context.dev/v1"
    #: Query-relevant passages per hit. They cost +1 credit per ten results
    #: and are what turns a teaser snippet into something worth reading, so
    #: they are on by default.
    highlights: bool = True
    #: Full-page markdown per hit costs one credit *per page*. Off by default:
    #: the firecrawl top-up covers thin hits more cheaply, and the ``fetch``
    #: action scrapes a page when the model really wants all of it.
    include_markdown: bool = False
    timeout_seconds: int = 90
    #: How to spend several keys. See :data:`WEB_KEY_STRATEGIES`.
    key_strategy: str = "fallback"

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written."""
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def needs_key(self) -> bool:
        """Whether the endpoint cannot work without a key.

        The hosted API bills per call. A ``base_url`` pointed anywhere else
        is taken at its word: the owner's endpoint, which may take no auth.
        """
        return self.base_url.strip().rstrip("/") == "https://api.context.dev/v1"

    def key_strategy_of(self) -> str:
        """The rotation strategy, normalised. Unknown values fall back to ``fallback``."""
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in WEB_KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown tools.web.contextdev.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(WEB_KEY_STRATEGIES),
        )
        return "fallback"


@dataclass(slots=True)
class KeenableConfig:
    """Keenable (https://keenable.ai) — web search and page fetch for agents.

    Keenable runs its own index and returns ranked pages with their text
    already extracted, plus clean markdown for a fetched URL.

    Keyless is a supported tier: ``/search/public`` and ``/fetch/public``
    need no account or key, only an ``X-Keenable-Title`` header naming the
    calling app. A ``KEENABLE_API_KEY`` lifts the per-IP hourly cap and puts
    the calls on the account's free monthly allowance. The key is therefore
    optional, and the provider stays available without one.
    """

    enabled: bool = True
    api_key_env: str = "KEENABLE_API_KEY"
    base_url: str = "https://api.keenable.ai/v1"
    #: Name sent as ``X-Keenable-Title`` on keyless calls. The public
    #: endpoints reject a request without one (400 "Missing app identifier").
    app_title: str = "Lumi"
    #: ``pro`` (deeper retrieval) or ``realtime`` (fastest). Empty uses the
    #: server default, which is ``pro``.
    mode: str = "pro"
    #: Characters of page text kept per hit. 0 leaves the server default,
    #: which is generous: the snippet is the evidence the model reads, and
    #: cutting it produces a search that has to be repeated.
    snippet_max_length: int = 0
    timeout_seconds: int = 90
    #: How to spend several keys. See :data:`WEB_KEY_STRATEGIES`.
    key_strategy: str = "fallback"

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written."""
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def needs_key(self) -> bool:
        """False: the public endpoints work with no key."""
        return False

    def key_strategy_of(self) -> str:
        """The rotation strategy, normalised. Unknown values fall back to ``fallback``."""
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in WEB_KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown tools.web.keenable.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(WEB_KEY_STRATEGIES),
        )
        return "fallback"


@dataclass(slots=True)
class JinaConfig:
    """Jina Reader (https://r.jina.ai) and Search (https://s.jina.ai).

    Reader turns a URL into clean markdown (``https://r.jina.ai/<url>``) and
    needs no account, so fetch works keyless. Search (``https://s.jina.ai/
    <query>``) requires a key, so it is only offered while ``JINA_API_KEY`` is
    set — a fallback that is skipped, not failed, on a fresh clone.
    ``JINA_API_KEY`` goes out as a bearer token for both and lifts the keyless
    fetch rate limit.
    """

    enabled: bool = True
    api_key_env: str = "JINA_API_KEY"
    base_url: str = "https://r.jina.ai"
    search_base_url: str = "https://s.jina.ai"
    timeout_seconds: int = 60
    #: How to spend several keys. See :data:`WEB_KEY_STRATEGIES`.
    key_strategy: str = "fallback"

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written."""
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def needs_key(self) -> bool:
        """False: Reader works with no key."""
        return False

    def key_strategy_of(self) -> str:
        """The rotation strategy, normalised. Unknown values fall back to ``fallback``."""
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in WEB_KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown tools.web.jina.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(WEB_KEY_STRATEGIES),
        )
        return "fallback"


@dataclass(slots=True)
class YouConfig:
    """You.com search over its hosted MCP endpoint.

    ``profile=free`` is You.com's keyless tier: no account, no API key, a low
    rate limit. The provider is therefore *available* without a key, so the
    web tool can fall through to it on a fresh clone and try something before
    giving up. A ``YOU_API_KEY``, when set, is sent as an ``X-API-Key``
    header on the same endpoint.
    """

    enabled: bool = True
    #: The hosted MCP endpoint (streamable HTTP). ``profile=free`` selects the
    #: keyless tier; point it elsewhere to use another profile.
    url: str = "https://api.you.com/mcp?profile=free"
    api_key_env: str = "YOU_API_KEY"

    def api_key(self) -> str | None:
        """The key, or None when the variable is unset or empty."""
        keys = parse_env_var(self.api_key_env)
        return keys[0] if keys else None

    def needs_key(self) -> bool:
        """False: ``profile=free`` is You.com's keyless tier."""
        return False

    def api_keys(self) -> list[str]:
        """The single key as a list, for the doctor's uniform reporting.

        One key per endpoint: extra comma-separated values in ``api_key_env``
        are ignored rather than rotated.
        """
        key = self.api_key()
        return [key] if key else []


@dataclass(slots=True)
class MCPConfig:
    #: The standalone tool's own gate. False leaves the tool registered but
    #: ``available()`` reports it disabled; removing ``mcp`` from
    #: ``tools.enabled`` unregisters it altogether, including ``/mcp``.
    enabled: bool = True
    #: The project's own file. A relative path resolves against the project root.
    config_file: str = ".mcp.json"
    #: A user-level file read *as well*, so servers can be configured once for
    #: every project (``~`` expands to the home directory). Both files are
    #: merged; the project file wins on a duplicate server name. Empty string
    #: turns the user-level file off.
    user_config_file: str = "~/.agents/mcp.json"
    timeout_seconds: int = 60
    #: Every ``execute`` through the ``mcp`` tool asks the owner first: a
    #: Code Mode script runs on this machine and calls external services the
    #: owner configured, and no tool name tells a read from a write. The owner
    #: sees the script before it runs. Set false for a hands-off agent. The
    #: ``search`` action never asks — it only reads what the servers advertise.
    ask_before_call: bool = True
    #: Wall-clock budget for one Code Mode script, seconds. The sandbox is
    #: killed when it runs over, so a loop cannot hold the turn forever.
    code_timeout_seconds: float = 30.0
    #: Most MCP calls one script may make. A guard against a runaway loop that
    #: would otherwise hammer an external service for the whole budget.
    max_code_calls: int = 40


#: Documented ways of spending several keys in one env var. Mirrors the LLM
#: section so a config can mix-and-match the same strategy names without
#: learning a second vocabulary.
CONTEXT7_KEY_STRATEGIES = ("fallback", "round_robin", "random")
WEB_KEY_STRATEGIES = ("fallback", "round_robin", "random")


@dataclass(slots=True)
class Context7Config:
    """Up-to-date library documentation via the Context7 HTTP API.

    The tool is enabled if and only if ``api_keys()`` returns at least one key;
    ``available()`` on the tool mirrors that check, which is how the system
    prompt automatically drops the tool when the variable is empty.

    A comma-separated value (``CONTEXT7_API_KEY=ctx7sk-...91, ctx7sk-...92``)
    is a rotation pool, identical in shape to ``OPENAI_API_KEY``. Same three
    strategies too: ``fallback`` (the default) walks to the next key on
    401/403/429/5xx; ``round_robin`` shares the quota evenly; ``random`` is
    round-robin without the cursor.
    """

    enabled: bool = True
    #: Env var holding the key, comma-separated allowed. Default ``CONTEXT7_API_KEY``.
    api_key_env: str = "CONTEXT7_API_KEY"
    #: Root of the Context7 API. v2 is the public version at time of writing.
    base_url: str = "https://context7.com/api/v2"
    #: Per-call HTTP timeout. ``ctx7sk-…92`` accounts have higher limits, so this
    #: can be tuned down for personal use.
    timeout_seconds: float = 30.0
    #: How to spend several keys. See :data:`CONTEXT7_KEY_STRATEGIES`.
    key_strategy: str = "fallback"

    def api_keys(self) -> list[str]:
        """Every key in ``api_key_env``, in the order they were written.

        One key is the normal case and stays the only one. A comma-separated
        list is a rotation pool — see :mod:`lumi.util.keys` for the parsing
        rules (separators ``,``/``;``/newline, whitespace and quotes stripped,
        blanks and duplicates dropped).
        """
        return parse_env_var(self.api_key_env)

    def api_key(self) -> str | None:
        """The primary key, or None when the variable is unset or empty."""
        keys = self.api_keys()
        return keys[0] if keys else None

    def key_strategy_of(self) -> str:
        """The rotation strategy, normalised.

        An unknown value is a typo, not a reason to refuse to boot, so it warns
        and falls back rather than raising.
        """
        chosen = self.key_strategy.strip().lower() or "fallback"
        if chosen in CONTEXT7_KEY_STRATEGIES:
            return chosen
        log.warning(
            "unknown tools.context7.key_strategy %r; falling back to %r. Known: %s",
            self.key_strategy,
            "fallback",
            ", ".join(CONTEXT7_KEY_STRATEGIES),
        )
        return "fallback"


@dataclass(slots=True)
class WebConfig:
    enabled: bool = True
    provider_order: list[str] = field(
        default_factory=lambda: [
            "firecrawl",
            "exa",
            "tavily",
            "contextdev",
            "keenable",
            "jina",
            "you",
        ]
    )
    #: How many hits a search returns. The ceiling is the provider's, not ours:
    #: 10 covers a hard question with room for the angles that do not pan out,
    #: and every hit is content the model can read rather than a title it has
    #: to take on trust. 0 means "whatever the model asks for".
    max_results: int = 10
    #: Floor for an acceptable search: when the first provider returns fewer
    #: hits than this, the next providers top the result up (deduplicated by
    #: URL) instead of the sparse answer going back to the model as-is.
    min_results: int = 2
    #: Characters of body text per search or fetched page. 0 (the default) does
    #: not cut: a teaser snippet is what makes a model search again, and again,
    #: paying for the same page each time.
    max_content_chars: int = 0
    timeout_seconds: int = 90
    tavily: TavilyConfig = field(default_factory=TavilyConfig)
    firecrawl: FirecrawlConfig = field(default_factory=FirecrawlConfig)
    exa: ExaConfig = field(default_factory=ExaConfig)
    contextdev: ContextDevConfig = field(default_factory=ContextDevConfig)
    keenable: KeenableConfig = field(default_factory=KeenableConfig)
    jina: JinaConfig = field(default_factory=JinaConfig)
    you: YouConfig = field(default_factory=YouConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)


#: ``tools.enabled`` spellings that still mean a registered tool. ``shell``
#: was the key before the tool was reachable as ``run_shell``; a config written
#: against either name keeps working.
TOOL_ALIASES = {"shell": "run_shell"}

#: ``mcp`` used to be a web provider before MCP became a standalone tool. An
#: old ``provider_order`` still boots, but the name is dropped from the
#: effective order rather than becoming a provider that can never answer.
LEGACY_WEB_PROVIDERS = {
    "mcp": "servers are now reached with the standalone mcp tool (tools.enabled)",
}


def _without_legacy_web_providers(order: list[str]) -> list[str]:
    """Strip retired names from a provider order, warning about the migration."""
    kept: list[str] = []
    for name in order:
        if name in LEGACY_WEB_PROVIDERS:
            log.warning(
                "tools.web.provider_order: %r is no longer a web provider (%s); "
                "ignoring it — please remove it from provider_order",
                name,
                LEGACY_WEB_PROVIDERS[name],
            )
            continue
        kept.append(name)
    return kept


def canonical_tool_name(name: str) -> str:
    """The registered tool a ``tools.enabled`` entry refers to."""
    return TOOL_ALIASES.get(name, name)


@dataclass(slots=True)
class SubagentConfig:
    #: Gate for the ``subagent`` tool. False leaves the tool registered but
    #: ``available()`` says no; removing ``subagent`` from ``tools.enabled``
    #: takes it away from the model entirely.
    enabled: bool = True
    #: Tool-call round trips one subagent run may take before it must report.
    max_iterations: int = 12
    #: Most subagents one `spawn_agents` swarm call may run at the same time.
    max_parallel: int = 4


@dataclass(slots=True)
class ToolsConfig:
    #: The permission mode — how much asks before it runs. One of
    #: ``default``, ``accept-edits``, ``bypass`` or ``bypass-sudo``
    #: (lumi.tools.safety.Mode). Set it here, or as ``LUMI__TOOLS__MODE`` in
    #: .env / the environment. ``/mode`` in the bot or the TUI flips it for
    #: this process; a restart returns to whatever config.toml and the
    #: environment say, which is the right time to make a choice stick.
    mode: str = "default"
    enabled: list[str] = field(
        default_factory=lambda: [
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
    )
    shell: ShellConfig = field(default_factory=ShellConfig)
    files: FilesConfig = field(default_factory=FilesConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    web: WebConfig = field(default_factory=WebConfig)
    context7: Context7Config = field(default_factory=Context7Config)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    image_gen: ImageGenConfig = field(default_factory=ImageGenConfig)
    subagent: SubagentConfig = field(default_factory=SubagentConfig)

    def is_enabled(self, name: str) -> bool:
        wanted = canonical_tool_name(name)
        return any(canonical_tool_name(entry) == wanted for entry in self.enabled)


@dataclass(slots=True)
class LoggingConfig:
    level: str = "INFO"
    file: str = "data/logs/lumi.log"


@dataclass(slots=True)
class Config:
    """The whole tree. ``lumi.config.load_config()`` builds one of these."""

    bot: BotConfig = field(default_factory=BotConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    # Runtime-only, filled in by load_config().
    root: Path = field(default_factory=project_root)
    #: The user config home (``~/.config/lumi``), when one was found on disk.
    #: None means no user layer exists — every setting came from this project.
    user_dir: Path | None = None
    personality_file: Path = field(default_factory=lambda: project_root() / "PERSONALITY.md")
    #: Legacy single-file memory at the project root. Since memory became
    #: per-chat, its content is copied once into the default scope's file
    #: (see :class:`lumi.memory.MemoryStore`); the file itself is no longer
    #: read after that.
    memory_file: Path = field(default_factory=lambda: project_root() / "MEMORY.md")
    data_dir: Path = field(default_factory=lambda: project_root() / "data")
    config_path: Path | None = None

    # -- derived paths ----------------------------------------------------- #

    @property
    def history_dir(self) -> Path:
        return self.data_dir / "history"

    @property
    def memory_dir(self) -> Path:
        """One subdirectory per memory scope: ``data/memory/<chat_id>/MEMORY.md``."""
        return self.data_dir / "memory"

    @property
    def default_memory_scope(self) -> str:
        """Memory scope when there is no chat to scope by.

        The owner's Telegram id when configured — the same id as their private
        chat with the bot, so the terminal (``lumi chat`` / ``lumi ask`` /
        ``lumi memory``) and that chat share one memory. ``"cli"`` otherwise.
        """
        return str(self.owner_id) if self.owner_id else "cli"

    def build_memory_store(self) -> MemoryStore:
        """The per-chat memory store, wired identically everywhere.

        One factory so the bot, the CLI and ``lumi doctor`` cannot disagree
        about where scope files live or which scope is the default.
        """
        return MemoryStore(
            self.memory_dir,
            self.llm.max_memory_chars,
            seed_file=self.memory_file,
            default_scope=self.default_memory_scope,
        )

    def memory_scope_of(self, chat_id: int | str | None) -> str:
        """The memory scope for *chat_id*.

        Every Telegram chat scopes by its own id — a private chat's id is the
        user's, a group's is the group's, so memories are isolated per chat.
        ``None`` and the CLI's stand-in id ``"cli"`` fall back to
        :attr:`default_memory_scope`.
        """
        if chat_id is None or chat_id == "cli":
            return self.default_memory_scope
        return str(chat_id)

    @property
    def log_file(self) -> Path:
        return resolve(self.logging.file, base=self.root)

    @property
    def shell_cwd(self) -> Path:
        return resolve(self.tools.shell.cwd, base=self.root)

    def env(self, name: str) -> str | None:
        return os.environ.get(name) or None

    @property
    def telegram_token(self) -> str | None:
        return self.env("TELEGRAM_BOT_TOKEN")

    @property
    def owner_id(self) -> int | None:
        raw = self.env("TELEGRAM_OWNER_ID")
        if not raw:
            return None
        try:
            return int(raw.strip())
        except ValueError:
            log.error("TELEGRAM_OWNER_ID=%r is not an integer; owner gating disabled", raw)
            return None


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_dotenv(root: Path) -> None:
    """Load ``.env`` from *root* — the user config home or the project —
    without clobbering real environment variables."""
    path = root / ENV_FILENAME
    if not path.is_file():
        return
    try:
        from dotenv import load_dotenv as _load
    except ImportError:  # pragma: no cover - dependency always present in practice
        log.warning("python-dotenv is not installed; skipping %s", path)
        return
    _load(path, override=False)


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc
    except OSError as exc:
        log.warning("could not read %s: %s", path, exc)
        return {}


def _env_overrides() -> dict[str, Any]:
    """Collect ``LUMI__SECTION__KEY=value`` pairs into a nested dict."""
    out: dict[str, Any] = {}
    for raw_key, value in os.environ.items():
        if not raw_key.startswith(ENV_PREFIX):
            continue
        parts = [p.lower() for p in raw_key[len(ENV_PREFIX) :].split("__") if p]
        if len(parts) < 2:
            continue
        cursor = out
        for part in parts[:-1]:
            nxt = cursor.setdefault(part, {})
            if not isinstance(nxt, dict):  # pragma: no cover - conflicting override
                nxt = cursor[part] = {}
            cursor = nxt
        cursor[parts[-1]] = value
    return out


_HINT_CACHE: dict[type, dict[str, Any]] = {}


def _hints(cls: type) -> dict[str, Any]:
    """Resolved type hints for *cls*.

    ``from __future__ import annotations`` turns every annotation into a string,
    so dataclass ``field.type`` is unusable for coercion. This resolves them once
    per class and caches the result.
    """
    if cls not in _HINT_CACHE:
        _HINT_CACHE[cls] = get_type_hints(cls)
    return _HINT_CACHE[cls]


def _is_optional(hint: Any) -> bool:
    return get_origin(hint) in (Union, UnionType) and type(None) in get_args(hint)


def _coerce(value: Any, hint: Any) -> Any:
    """Coerce a raw config value (often a string from the env) to *hint*."""
    if hint is Any or hint is None:
        return value

    origin = get_origin(hint)

    # Optional[X] / X | None
    if origin in (Union, UnionType):
        args = [a for a in get_args(hint) if a is not type(None)]
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
            return None
        if len(args) == 1:
            return _coerce(value, args[0])
        return value

    if is_dataclass(hint):
        if isinstance(value, dict):
            return _build(hint, value)
        log.warning("expected a table for %s, got %r; keeping the default", hint.__name__, value)
        return None

    if origin in (list, list):
        if isinstance(value, str):
            value = [part.strip() for part in value.split(",") if part.strip()]
        args = get_args(hint)
        item_hint = args[0] if args else Any
        return [_coerce(item, item_hint) for item in value]

    if hint is bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    if hint is int:
        try:
            return int(value)
        except (TypeError, ValueError):
            # Not fatal: a typo in an env var should not stop the bot from
            # booting. _build logs it and keeps the default.
            log.warning("expected an integer, got %r", value)
            return None

    if hint is float:
        try:
            return float(value)
        except (TypeError, ValueError):
            log.warning("expected a number, got %r", value)
            return None

    if hint is str:
        return str(value)

    return value


def _build(cls: type, data: dict[str, Any]) -> Any:
    """Instantiate a dataclass from a nested dict, ignoring unknown keys.

    Keys that are not fields of *cls* are dropped with a debug log, so a config
    written for a future version still boots.
    """
    hints = _hints(cls)
    kwargs: dict[str, Any] = {}
    known = {f.name for f in fields(cls)}
    for key, raw in data.items():
        if key not in known:
            log.debug("ignoring unknown config key %s.%s", cls.__name__, key)
            continue
        hint = hints.get(key)
        value = _coerce(raw, hint)
        if value is None and raw is not None and not _is_optional(hint):
            # Coercion failed for a field with no null state: keep the default
            # rather than silently blanking it out.
            log.warning("%s.%s: cannot interpret %r; keeping the default", cls.__name__, key, raw)
            continue
        kwargs[key] = value
    return cls(**kwargs)


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; *overlay* wins."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _hoist_web_providers(merged: dict[str, Any]) -> dict[str, Any]:
    """Fold ``[tools.web.providers.<name>]`` into the flat ``tools.web.<name>``.

    ``WebConfig`` holds each provider as ``tavily`` / ``firecrawl`` / ``exa`` /
    ``mcp``, but config.toml nests them under ``providers`` — a table ``_build``
    would drop as unknown, so ``[tools.web.providers.tavily] search_depth =
    "advanced"`` used to be silently ignored.

    Called twice in :func:`load_config`: once after the TOML is merged, once
    after the env overrides. That way an env override wins over a TOML value
    no matter which spelling each one uses, and within one layer the nested
    table wins over a flat one of the same name.
    """
    tools = merged.get("tools")
    web = tools.get("web") if isinstance(tools, dict) else None
    providers = web.get("providers") if isinstance(web, dict) else None
    if not isinstance(web, dict) or not isinstance(providers, dict):
        return merged

    hints = _hints(WebConfig)
    known = {f.name for f in fields(WebConfig) if is_dataclass(hints.get(f.name))}

    hoisted = {k: v for k, v in web.items() if k != "providers"}
    for name, table in providers.items():
        if name not in known:
            log.warning(
                "unknown web provider %r in tools.web.providers; ignoring. Known: %s",
                name,
                ", ".join(sorted(known)),
            )
            continue
        if not isinstance(table, dict):
            log.warning("tools.web.providers.%s: expected a table; ignoring", name)
            continue
        existing = hoisted.get(name)
        hoisted[name] = _merge(existing, table) if isinstance(existing, dict) else table
    return {**merged, "tools": {**tools, "web": hoisted}}


def load_config(root: Path | None = None) -> Config:
    """Build a :class:`Config` from disk plus environment overrides.

    Three file layers, each optional, later winning: the user config home's
    ``config.toml`` (``~/.config/lumi``), then the project's ``config.toml``
    and ``config.local.toml``. The project wins over the user home — the
    repo carries the behaviour, the user home carries the person. Both
    ``.env`` files are loaded first, the project's before the user home's:
    with ``override=False`` the first loader wins a conflict, so the project
    value beats the machine-wide one — the same rule the toml layers follow —
    and a real environment variable beats both.
    """
    root = (root or project_root()).resolve()
    user_dir = user_config_dir()
    load_dotenv(root)
    load_dotenv(user_dir)

    merged: dict[str, Any] = {}
    config_path: Path | None = None
    layers = (user_dir / CONFIG_FILENAME, root / CONFIG_FILENAME, root / LOCAL_CONFIG_FILENAME)
    for path in layers:
        if path.is_file():
            merged = _merge(merged, _read_toml(path))
            # The highest layer loaded is the one that decided: with a user
            # base under a project file, the project path is what /status and
            # the doctor should name.
            config_path = path

    if config_path is None:
        log.info("no %s found; using built-in defaults", CONFIG_FILENAME)
    else:
        log.debug("loaded config from %s", config_path)

    # [tools.web.providers.*] is how config.toml spells the provider tables, so
    # fold it up before the tree is built (and again after the env layer, which
    # may spell the same tables the same way).
    merged = _hoist_web_providers(merged)
    merged = _merge(merged, _env_overrides())
    merged = _hoist_web_providers(merged)

    # Unknown top-level sections are ignored rather than fatal, so a config
    # written for a newer version still boots.
    known = {f.name for f in fields(Config)}
    data = {k: v for k, v in merged.items() if k in known}

    config = _build(Config, data)
    # A legacy "mcp" entry in provider_order still loads: warn once and drop it
    # so every consumer sees the effective order, not the historical spelling.
    config.tools.web.provider_order = _without_legacy_web_providers(config.tools.web.provider_order)
    config.root = root
    config.config_path = config_path
    config.user_dir = user_dir if (user_dir / CONFIG_FILENAME).is_file() else None

    data_dir = resolve(config.data_dir, base=root)
    config.data_dir = data_dir
    config.personality_file = resolve("PERSONALITY.md", base=root)
    config.memory_file = resolve("MEMORY.md", base=root)
    return config


def validate(config: Config) -> list[str]:
    """Return a list of human-readable problems. Empty means good to go."""
    problems: list[str] = []

    if not config.llm.api_key():
        problems.append(
            f"{config.llm.api_key_env} is unset — the bot cannot talk to a model. "
            "Add it to .env, or point llm.base_url at a local server "
            f"(currently {config.llm.base_url_of()})."
        )
    elif config.llm.key_strategy.strip().lower() not in KEY_STRATEGIES:
        problems.append(
            f"unknown llm.key_strategy {config.llm.key_strategy!r}. "
            f"Known: {', '.join(KEY_STRATEGIES)}"
        )
    # Reported rather than fatal, because Lumi omits the parameter and lets the
    # provider's default stand — a typo here should be visible, not silent.
    if config.llm.reasoning_effort.strip().lower() not in ("", *REASONING_EFFORTS):
        problems.append(
            f"unknown llm.reasoning_effort {config.llm.reasoning_effort!r}. "
            f"Known: {', '.join(REASONING_EFFORTS)} (or empty for {DEFAULT_REASONING_EFFORT} "
            "while reasoning = true)"
        )
    if config.llm.reasoning and config.llm.reasoning_tokens < 0:
        problems.append("llm.reasoning_tokens cannot be negative")
    if config.llm.inference_retries < 0:
        problems.append("llm.inference_retries cannot be negative")
    if config.llm.inference_retry_delay < 0:
        problems.append("llm.inference_retry_delay cannot be negative")
    # 0 is the "no limit" state for these, so only a negative number is a
    # mistake — a limit is something you opt into here, not something the
    # defaults impose on you. The tool budgets (main loop and subagent) are
    # the exception: since the wrap-up call, 0 lands the run at exactly one
    # tool-less call, so their message says what 0 means instead of copying
    # the loop's.
    for label, value in (
        ("llm.max_tokens", config.llm.max_tokens),
        ("llm.reasoning_tokens", config.llm.reasoning_tokens),
        ("llm.max_tool_iterations", config.llm.max_tool_iterations),
        ("llm.history_turns", config.llm.history_turns),
        ("llm.max_memory_chars", config.llm.max_memory_chars),
        ("llm.context_headroom", config.llm.context_headroom),
        ("llm.context_keep_recent", config.llm.context_keep_recent),
        ("llm.max_conversations", config.llm.max_conversations),
        ("tools.shell.max_output_chars", config.tools.shell.max_output_chars),
        ("tools.files.max_read_chars", config.tools.files.max_read_chars),
        ("tools.web.max_results", config.tools.web.max_results),
        ("tools.web.max_content_chars", config.tools.web.max_content_chars),
        ("tools.ocr.max_pages", config.tools.ocr.max_pages),
        ("tools.subagent.max_iterations", config.tools.subagent.max_iterations),
    ):
        if value < 0:
            zero_means = (
                "(0 means: one tool-less wrap-up call)"
                if label in ("llm.max_tool_iterations", "tools.subagent.max_iterations")
                else "(0 means: no limit)"
            )
            problems.append(f"{label} cannot be negative {zero_means}")
    if config.tools.ocr.render_scale <= 0:
        problems.append("tools.ocr.render_scale must be a positive number (1.0 = 72 DPI)")
    if config.tools.subagent.max_parallel < 1:
        problems.append("tools.subagent.max_parallel must be at least 1")
    if config.tools.ocr.timeout_seconds <= 0:
        problems.append("tools.ocr.timeout_seconds must be a positive number of seconds")
    table_format = config.tools.ocr.table_format.strip().lower()
    if table_format and table_format not in ("markdown", "html"):
        problems.append(
            'tools.ocr.table_format must be "markdown" or "html" '
            "(or empty for the endpoint's default)"
        )
    if config.tools.web.mcp.timeout_seconds <= 0:
        problems.append(
            "tools.web.providers.mcp.timeout_seconds must be a positive number of seconds"
        )
    if config.tools.web.mcp.code_timeout_seconds <= 0:
        problems.append(
            "tools.web.providers.mcp.code_timeout_seconds must be a positive number of seconds"
        )
    if config.tools.web.mcp.max_code_calls <= 0:
        problems.append("tools.web.providers.mcp.max_code_calls must be a positive number")
    if problem := config.tools.ocr.endpoint_problem():
        problems.append(problem)
    if problem := config.tools.image_gen.endpoint_problem():
        problems.append(problem)
    if config.tools.image_gen.timeout_seconds <= 0:
        problems.append("tools.image_gen.timeout_seconds must be a positive number of seconds")
    # A route states what differs from [llm]; an unknown rotation strategy in
    # one is a typo worth naming, same as in the main block.
    for label, route in (("llm.vision", config.llm.vision), ("llm.file", config.llm.file)):
        if route.key_strategy.strip() and route.key_strategy.strip().lower() not in KEY_STRATEGIES:
            problems.append(
                f"unknown {label}.key_strategy {route.key_strategy!r}. "
                f"Known: {', '.join(KEY_STRATEGIES)}"
            )
    if config.llm.context_window <= 0:
        problems.append("llm.context_window must be a positive number of tokens")
    if config.llm.context_headroom >= config.llm.context_window:
        problems.append(
            "llm.context_headroom leaves no room for history; it must be smaller "
            "than llm.context_window"
        )
    if config.llm.chars_per_token <= 0:
        problems.append("llm.chars_per_token must be a positive number")
    if not 0.0 < config.llm.context_target <= 1.0:
        problems.append(
            "llm.context_target must be a fraction in (0.0, 1.0] — the share of the "
            "usable budget (llm.context_window minus llm.context_headroom) the "
            "conversation tries to stay under"
        )
    if not 0 <= config.llm.auto_compact_percent <= 100:
        problems.append(
            "llm.auto_compact_percent must be 0 (off) or a percentage in 1-100 — the "
            "share of the usable budget (llm.context_window minus llm.context_headroom) "
            "at which the conversation is condensed. A bare number: 70, not 70%"
        )
    if config.tools.files.max_write_chars <= 0:
        problems.append("tools.files.max_write_chars must be a positive number of characters")
    # Deferred import: tools.safety pulls in nothing from config, but the
    # lumi.tools package __init__ imports the tool modules, which import this
    # file — a module-level import would be a cycle. At call time it is flat.
    from .tools.safety import MODES

    if config.tools.mode.strip().lower() not in {m.value for m in MODES}:
        problems.append(
            f"unknown tools.mode {config.tools.mode!r}. Known: {', '.join(m.value for m in MODES)}"
        )
    if config.telegram_token is None:
        problems.append("TELEGRAM_BOT_TOKEN is unset — the Telegram bot cannot start.")
    if config.bot.group_reply_mode.strip().lower() not in {"mention", "always", "off"}:
        problems.append(
            f"unknown bot.group_reply_mode {config.bot.group_reply_mode!r}. "
            "Known: mention, always, off"
        )
    if config.bot.connect_timeout <= 0:
        problems.append("bot.connect_timeout must be a positive number of seconds")
    if config.bot.bootstrap_retries < -1:
        problems.append("bot.bootstrap_retries cannot be less than -1 (-1 retries forever)")
    if config.bot.require_owner and config.owner_id is None:
        problems.append(
            "TELEGRAM_OWNER_ID is unset. The shell and file tools are locked to the owner, "
            "so the bot refuses to start without it. Find your id via "
            "https://api.telegram.org/bot<TOKEN>/getUpdates"
        )
    if not config.personality_file.is_file():
        problems.append(f"PERSONALITY.md not found at {config.personality_file}")
    # No MEMORY.md check: since memory became per-chat, every scope's file is
    # created on demand under memory_dir. The legacy root file is an optional
    # one-time seed, reported by `lumi doctor` at most.

    for name in config.tools.enabled:
        if canonical_tool_name(name) not in {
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
        }:
            problems.append(f"unknown tool {name!r} in tools.enabled")

    if config.bot.max_upload_mb <= 0:
        problems.append("bot.max_upload_mb must be a positive number of megabytes")
    if config.bot.chatlog_max_messages <= 0:
        problems.append(
            "bot.chatlog_max_messages must be a positive number of messages the "
            "room log keeps per chat"
        )

    providers = [
        p
        for p in _without_legacy_web_providers(config.tools.web.provider_order)
        if p
        not in {
            "tavily",
            "firecrawl",
            "exa",
            "contextdev",
            "keenable",
            "jina",
            "you",
        }
    ]
    if providers:
        problems.append(
            f"unknown web providers in tools.web.provider_order: {', '.join(providers)}"
        )

    # The context7 tool degrades silently when no key is set, so it never blocks
    # startup; flag an unknown strategy though, because that one is a typo.
    if (
        config.tools.context7.enabled
        and config.tools.context7.key_strategy.strip().lower() not in CONTEXT7_KEY_STRATEGIES
    ):
        problems.append(
            f"unknown tools.context7.key_strategy {config.tools.context7.key_strategy!r}. "
            f"Known: {', '.join(CONTEXT7_KEY_STRATEGIES)}"
        )

    for label, enabled, strategy in (
        ("tools.web.tavily", config.tools.web.tavily.enabled, config.tools.web.tavily.key_strategy),
        (
            "tools.web.firecrawl",
            config.tools.web.firecrawl.enabled,
            config.tools.web.firecrawl.key_strategy,
        ),
        (
            "tools.web.exa",
            config.tools.web.exa.enabled,
            config.tools.web.exa.key_strategy,
        ),
        (
            "tools.web.contextdev",
            config.tools.web.contextdev.enabled,
            config.tools.web.contextdev.key_strategy,
        ),
        (
            "tools.web.keenable",
            config.tools.web.keenable.enabled,
            config.tools.web.keenable.key_strategy,
        ),
        (
            "tools.web.jina",
            config.tools.web.jina.enabled,
            config.tools.web.jina.key_strategy,
        ),
    ):
        if enabled and strategy.strip().lower() not in WEB_KEY_STRATEGIES:
            problems.append(
                f"unknown {label}.key_strategy {strategy!r}. Known: {', '.join(WEB_KEY_STRATEGIES)}"
            )

    return problems

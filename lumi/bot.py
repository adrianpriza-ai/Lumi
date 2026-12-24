"""The Telegram layer.

Responsibilities stop at the edges: authenticate the sender, translate a message
into one :meth:`lumi.agent.Agent.handle` call, translate the result back into
Telegram (splitting long text, streaming a typing indicator, drawing the
Confirm/Cancel keyboard). All the intelligence lives in the agent, which is why
the same agent also drives ``lumi chat`` in a terminal.

Owner gating is applied twice on purpose: as a handler filter so strangers cost
nothing, and as an explicit check in each privileged handler so a routing change
cannot silently expose the shell.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import re
import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from telegram import Chat, InlineKeyboardButton, InlineKeyboardMarkup, MessageEntity, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, Forbidden, TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    ChatMemberHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from . import __version__
from .agent import Agent, PendingAction, TurnHooks, TurnResult
from .artifacts import Artifact, ArtifactError, ArtifactStore
from .chatlog import CHATLOG, entry_from, media_entry_from
from .config import Config, ConfigError, validate
from .doctor import platform_line, run_checks
from .llm.catalog import CatalogError
from .memory import History, MemoryFile, MemoryStore
from .personality import Personality
from .tools.docread import DocumentReader
from .tools.mcp.codemode import CheckOutcome
from .tools.mcp.oauth import authorize_server as mcp_authorize_server
from .tools.safety import MODES, parse_mode
from .util.env import SECRET_PATTERN
from .util.log import get_logger
from .util.text import (
    TELEGRAM_LIMIT,
    escape_html,
    format_error,
    markdown_bold_to_html,
    markdown_code_to_html,
    markdown_table_to_html,
    sanitize_html,
    split_message,
    truncate,
)

log = get_logger(__name__)

#: Callback data prefix; keeps our buttons from colliding with anything else.
CB_OK = "lumi:ok:"
CB_NO = "lumi:no:"
#: The cancel button on the live step note. Not an approval — it stops the turn
#: the note is reporting — so it names no action id.
CB_CANCEL = "lumi:cancel"
#: The pseudo action id behind ``run all`` / ``cancel all``. Action ids are
#: uuids, so this can never name a real pending action.
CB_ALL = "all"

TYPING_INTERVAL = 4.0
UPLOAD_CLEANUP_INTERVAL = 3600.0

#: Pool size for the getUpdates request object. PTB sizes it at 1 connection;
#: that is fine except with a non-empty bot.proxy_url, where httpx with
#: ``max_connections=1`` is documented to misbehave (PTB wiki: "Working with
#: proxies"). One extra connection is harmless without a proxy.
GET_UPDATES_POOL_SIZE = 2

#: Step lines shown plainly before the feed folds. Past this the lines move
#: into an ``<blockquote expandable>`` under a one-line summary — Telegram shows
#: the first three and opens the rest on tap — so a twenty-call turn stays one
#: line in the chat instead of a wall the message limit would eventually cut.
STEP_COLLAPSE_AFTER = 3

#: The last line of a feed whose turn stopped on an approval prompt. Not a tool
#: label: nothing ran, and the prompt below is what happens next.
PAUSED_LABEL = "⏸ Waiting for your approval"

#: The last line of a feed whose turn the owner stopped from its cancel button.
#: Like the pause marker it is not a tool, so it does not count as a step.
CANCELED_LABEL = "✖ Cancelled"

# All bot-authored strings are Telegram HTML: <b>…</b> for headers, <code>…</code>
# around commands and paths, <i>…</i> for asides. HTML only reserves < > & —
# and every dynamic value goes through escape_html/sanitize_html — so a path
# with underscores or a model name with asterisks can never break a message the
# way the legacy Markdown modes did.
HELP_TEXT = """\
<b>what i can do</b>
just talk to me. i remember you between sessions, look things up on the web,
read and write files in this project, and run shell commands.

send a photo (the caption tells me what to look for) or a document — it lands
in workspace/uploads/ and i work with it from there. ask me to make a file and
i'll send it back as one.

while i'm working you'll see a small live note above my answer — thinking, then
each thing i run, and a <b>✖ cancel</b> button to stop the request. the thinking
itself stays in my head; the note only shows the steps.

<b>slash commands</b>
<code>/memory</code> — show what i remember in this chat
<code>/remember &lt;fact&gt;</code> — save a fact
<code>/personality</code> — show the personality file
<code>/reasoning</code> — reasoning setup, or <code>on</code>/<code>off</code> to show or hide the live step list
<code>/context</code> — what i'm holding in my context window right now
<code>/status</code> — model, tools and provider health
<code>/doctor</code> — diagnose the whole setup

dangerous commands ask for confirmation first. i can't delete that, on purpose.
running one is the owner's call; cancelling it is not — if you asked for it, the
card's cancel button or <code>/deny</code> takes it back, and ✖ cancel or
<code>/cancel</code> stops your own running request.
dropping saved facts, clearing this conversation and reloading are owner-only —
they live in <code>/own_help</code> with the rest of the owner commands.
"""

#: The owner-only commands, listed by ``/own_help`` and nowhere else. Kept
#: out of :data:`HELP_TEXT` so ``/start`` stays a glance, not a manual — and
#: so a whitelisted user in a shared group never sees the backend inventory.
OWNER_HELP_TEXT = """\
<b>owner commands</b>
<code>/approve</code> / <code>/deny</code> — answer a waiting action from the keyboard, for a client where the buttons do not reach (<code>/yes</code>, <code>/y</code>, <code>/no</code>, <code>/n</code> work too)
<code>/cancel</code> — stop the request that is running, the same as the ✖ cancel button on its steps note
<code>/config</code> — the resolved configuration this process runs on
<code>/env</code> — which credentials are set, values masked
<code>/forget [n]</code> — drop the newest n saved facts (erasing memory is a human decision, and yours)
<code>/mcp help|list|check|auth|approve|revoke</code> — the configured MCP servers: what they are, whether one answers, browser login for OAuth ones, and which project entries you have approved to connect
<code>/mode [name]</code> — show or switch the permission mode (default, accept-edits, bypass, bypass-sudo)
<code>/model [list|&lt;id&gt;|default]</code> — show, switch or reset this chat's model from the catalog (persists)
<code>/reload</code> — re-read personality, memory and config
<code>/reset</code> — forget this conversation (keeps long-term memory)
<code>/whitelist</code> — show whitelisted users and groups
<code>/whitelist_add_user &lt;id&gt;</code> — add a user to the whitelist
<code>/whitelist_remove_user &lt;id&gt;</code> — remove a user from the whitelist
<code>/whitelist_add_group &lt;id&gt;</code> — add a group to the whitelist
<code>/whitelist_remove_group &lt;id&gt;</code> — remove a group from the whitelist
"""

NOT_AUTHORISED = "this bot is private. your id is not whitelisted."
NOT_OWNER = "only the owner can manage the whitelist."
NOT_OWNER_SENSITIVE = "only the owner can see that."
#: Running a waiting action is the owner's decision alone. Taking one back is
#: not: whoever asked for it may withdraw it — their own, nobody else's — and
#: may stop the turn they started, exactly as the owner can. A whitelisted
#: user could raise an approval they then had no way to retract.
NOT_OWNER_APPROVAL = "only the owner can approve a pending action."
NOT_ASKER_CANCEL = "only the person who asked or the owner can cancel this."
NOT_ASKER_CANCEL_TURN = "only the person who asked or the owner can cancel a running request."
#: What a non-owner's cancel comes to when nothing waiting is theirs.
NOTHING_OF_YOURS = "nothing of yours is waiting for approval."
#: /forget, /reset and /reload. These change what the bot remembers — a chat's
#: saved facts, its transcript, its loaded state — and the policy is that only
#: the owner does that, matching docs/policy/policy.md ("only the account ID
#: registered by the person running the instance may … change stored notes").
NOT_OWNER_ACTION = "only the owner can change what this bot remembers there."

#: ``/mcp check`` with no name, and the fallback for a subcommand it does not
#: know. ``/mcp`` with *no* argument shows :data:`MCP_HELP` instead.
MCP_USAGE = (
    "usage: <code>/mcp help</code>, <code>/mcp list</code>, "
    "<code>/mcp check &lt;name&gt;</code>, <code>/mcp auth &lt;name&gt;</code>, "
    "<code>/mcp approve [name]</code>, <code>/mcp revoke &lt;name&gt;</code>"
)

MCP_HELP = """\
<b>mcp</b> — the configured MCP servers (bare <code>/mcp</code> shows this too)

<code>/mcp list</code> — what is configured: transport, command or URL, env
<code>/mcp check &lt;name&gt;</code> — connect to one and report, retrying if it fails
<code>/mcp auth &lt;name&gt;</code> — browser login for a server marked <code>"auth": "oauth"</code>
<code>/mcp approve [name]</code> — bare: list entries waiting · named: allow that entry to connect
<code>/mcp revoke &lt;name&gt;</code> — withdraw an approval
<code>/mcp help</code> — this message

<b>sources:</b> <code>.mcp.json</code> (this project) + <code>~/.agents/mcp.json</code> (shared across projects); project wins on a name clash
<b>transports:</b> stdio (<code>command</code>/<code>args</code>, optional <code>cwd</code>) · streamable HTTP (<code>url</code>, optional <code>headers</code>) — a command with no <code>type</code> is stdio already
<b>approvals:</b> a cloned <code>.mcp.json</code> connects to nothing until <code>/mcp approve &lt;name&gt;</code>; an edit asks again; <code>/mcp revoke</code> withdraws
<b>oauth:</b> <code>/mcp auth &lt;name&gt;</code> sends a browser link; tokens live in <code>.mcp-tokens/</code> (0600, never sent to chat) and refresh themselves; the redirect lands on localhost
<b>scopes:</b> some providers (Atlassian) want them named in the entry: <code>"auth": {"type": "oauth", "scopes": "read:jira-work offline_access"}</code>

None of these calls a server's tools — that is the model's <code>mcp</code> tool: it writes one Python script against the discovered tools, runs it in a sandbox, and asks you before the script runs."""


def _humanize_uptime(seconds: float) -> str:
    """Uptime in chat words: 45s, 3m 12s, 2h 14m, 5d 3h — never raw seconds."""
    seconds = int(seconds)
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _human_bytes(size: int) -> str:
    """Bytes in chat words: 512 B, 3.4 KB, 12.4 MB — never a raw count."""
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} B"


def _outbox_stats(store: ArtifactStore) -> tuple[int, int]:
    """The outbox as (file count, total bytes); 0/0 when it does not exist yet.

    Walks ``data/outbox`` on every call — the store stages one copy per
    delivered artifact there, so in a long-lived process it holds at most a
    few hundred small files and the walk is cheap next to the reply itself.
    """
    root = store.outbox_dir()
    if not root.is_dir():
        return 0, 0
    files = 0
    total = 0
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        files += 1
        with contextlib.suppress(OSError):
            total += path.stat().st_size
    return files, total


def _mask(value: str | None) -> str:
    """A credential safe to show in chat.

    Stricter than :func:`lumi.llm.keypool.mask`, which is tuned for log lines:
    only the first two and last four characters survive, and anything shorter
    than 12 characters is described by length instead. Full values are never
    sent to Telegram — a chat lives on Telegram's servers and on every device
    logged into the account, so even an owner-only command keeps its secrets.
    """
    if not value:
        return ""
    if len(value) < 12:
        return f"(len {len(value)})"
    return f"{value[:2]}…{value[-4:]}"


def _render_env(config: Config) -> str:
    """The ``/env`` body: which credentials exist, masked, never in full."""
    lines = [
        "<b>env</b> — credential status (masked)",
        "<i>full values are never sent to this chat.</i>",
        "",
    ]

    token = config.telegram_token
    lines.append(
        f"<code>TELEGRAM_BOT_TOKEN</code> = <code>{_mask(token)}</code>"
        if token
        else "<code>TELEGRAM_BOT_TOKEN</code> — unset (the bot cannot start)"
    )

    # One line per key-bearing variable, in web tier order for the providers.
    # unset is a normal state for tavily (keyless tier) and context7 (hidden
    # until set), so the role says what an unset means rather than alarming.
    specs = (
        (
            config.llm.api_key_env,
            config.llm.api_keys(),
            config.llm.strategy_of(),
            "the model endpoint",
        ),
        (
            config.tools.web.firecrawl.api_key_env,
            config.tools.web.firecrawl.api_keys(),
            config.tools.web.firecrawl.key_strategy_of(),
            "web tier 1: firecrawl",
        ),
        (
            config.tools.web.exa.api_key_env,
            config.tools.web.exa.api_keys(),
            config.tools.web.exa.key_strategy_of(),
            "web tier 2: exa",
        ),
        (
            config.tools.web.tavily.api_key_env,
            config.tools.web.tavily.api_keys(),
            config.tools.web.tavily.key_strategy_of(),
            "web tier 3: tavily (free keyless tier when unset)",
        ),
        (
            config.tools.context7.api_key_env,
            config.tools.context7.api_keys(),
            config.tools.context7.key_strategy_of(),
            "context7 (hidden from the model until set)",
        ),
    )
    for name, keys, strategy, role in specs:
        name = escape_html(name)
        if keys:
            pool = f" ({len(keys)} keys, {escape_html(strategy)})" if len(keys) > 1 else ""
            lines.append(f"<code>{name}</code> = <code>{_mask(keys[0])}</code>{pool} — {role}")
        else:
            lines.append(f"<code>{name}</code> — unset — {role}")

    overrides = sorted(key for key in os.environ if key.startswith("LUMI__"))
    if overrides:
        lines += ["", "<b>LUMI__ overrides:</b>"]
        for name in overrides:
            # The name stays plain — it says what is overridden — but the value
            # is masked like every other credential here: an override such as
            # LUMI__BOT__PROXY_URL routinely carries a password in its URL.
            lines.append(
                f"- <code>{escape_html(name)}={escape_html(_mask(os.environ[name]))}</code>"
            )

    lines += [
        "",
        "<i>keys are read at startup: edit .env, then restart. /reload does not re-read credentials.</i>",
    ]
    return "\n".join(lines)


def _render_config(config: Config, memory_limit: int) -> str:
    """The ``/config`` body: the resolved configuration this process runs on.

    Same values ``lumi config`` prints in a terminal, shaped for chat. Reads
    only the config tree — no bot_data — so it stays a pure function and the
    live view is exactly what the running handlers closed over.

    *memory_limit* is ``Agent.memory_limit()`` — the cap actually applied to
    the system prompt — rather than a re-derivation, so the display cannot
    drift from behaviour.
    """
    llm = config.llm
    web = config.tools.web
    shell = config.tools.shell
    files = config.tools.files
    bot = config.bot
    temperature = "provider default" if llm.temperature is None else str(llm.temperature)
    # Every one of these reports "provider default" or "no cap" at 0, because
    # 0 is the state most of them ship in. Memory is the exception: 0 means the
    # file is bounded by its share of the window rather than sent whole.
    ceiling = f"{llm.max_tokens:,}" if llm.max_tokens > 0 else "provider default (no cap sent)"
    memory_cap = f"{memory_limit:,} chars"
    # The landing point auto-compact trims back to, mirroring
    # lumi.context.DEFAULT_COMPACT_LANDING: half the usable budget unless the
    # owner set a context_target of their own, and never above the trigger.
    compact_landing = min(
        llm.context_target if 0.0 < llm.context_target < 1.0 else 0.5,
        llm.auto_compact_percent / 100 if llm.auto_compact_percent else 1.0,
    )
    if llm.max_memory_chars <= 0:
        memory_cap += " (an eighth of the effective context target)"
    web_content = f"{web.max_content_chars:,} chars" if web.max_content_chars > 0 else "uncapped"
    shell_output = f"{shell.max_output_chars:,} chars" if shell.max_output_chars > 0 else "uncapped"
    return "\n".join(
        [
            "<b>config</b> — resolved, live",
            "",
            "<b>model</b>",
            f"- <code>{escape_html(llm.model_of())}</code> via {escape_html(_redact_url(llm.base_url_of()))} (from {escape_html(llm.where_from())})"
            + (
                f"\n- vision: <code>{escape_html(llm.vision_model_of())}</code> for image turns"
                if llm.vision_model_of()
                else "\n- vision: unset — photos go to the default model"
            ),
            f"- temperature: {escape_html(temperature)} · max_tokens: {escape_html(ceiling)} · keys: {escape_html(llm.strategy_of())}",
            f"- reasoning: {'on at ' + escape_html(llm.effort_of() or 'provider default') if llm.reasoning else 'off'}"
            f" · live steps in chat: {'on' if llm.show_reasoning else 'off'}",
            f"- context: {llm.context_window:,} token window, {llm.context_headroom:,} held back"
            f" · keep {llm.context_keep_recent} recent"
            f" · compaction {'on' if llm.compaction else 'off'}"
            + (
                f" · summariser {escape_html(llm.summary_model.strip())}"
                if llm.summary_model.strip()
                else ""
            )
            + f" · {llm.max_conversations} chats in memory"
            + (
                f"\n- fill target: {llm.context_target:.0%} of the usable budget"
                " — older messages trimmed back to it; system prompt and memory untouched"
                if 0.0 < llm.context_target < 1.0
                else ""
            )
            + (
                f"\n- auto-compact: condenses at {llm.auto_compact_percent}% of the usable"
                f" budget — trims back to {compact_landing:.0%} (the landing point;"
                " context_target overrides)"
                if llm.auto_compact_percent
                else ""
            ),
            f"- agent: {llm.max_tool_iterations} tool iterations"
            f" · history: {'as much as fits' if not llm.history_turns else f'at least {llm.history_turns} turns'}"
            f" · memory {memory_cap}",
            f"- content filter fallback: {'on' if llm.content_filter_fallback else 'off'}",
            "",
            f"<b>web</b> — {'enabled' if web.enabled else 'DISABLED'}",
            f"- order: {' → '.join(escape_html(p) for p in web.provider_order)}",
            f"- results: {web.max_results or 'unlimited'} per search · floor {web.min_results}",
            f"- firecrawl: scrape top {web.firecrawl.auto_scrape_top_n} · {escape_html(web.firecrawl.key_strategy_of())}",
            f"- exa: type {escape_html(web.exa.search_type)}"
            + (f", category {escape_html(web.exa.category)}" if web.exa.category else ""),
            f"- tavily: depth {escape_html(web.tavily.search_depth)}, topic {escape_html(web.tavily.topic)}",
            "- mcp: "
            + escape_html(
                " + ".join(v for v in (web.mcp.user_config_file, web.mcp.config_file) if v)
                or "none"
            )
            + f" · timeout {web.mcp.timeout_seconds}s"
            + f" · code {web.mcp.code_timeout_seconds:g}s / {web.mcp.max_code_calls} calls"
            + (
                " · asks before each script" if web.mcp.ask_before_call else " · no approval prompt"
            ),
            f"- call timeout {web.timeout_seconds}s · page content {web_content}",
            "",
            f"<b>shell</b> — cwd {escape_html(str(shell.cwd))} · timeout {shell.timeout_seconds}s"
            f" · output {shell_output}",
            f"- mode: <code>{escape_html(config.tools.mode)}</code>"
            f" · safety: {'asks before risky' if shell.ask_before_risky else 'hard block, no prompts'}"
            f" · home: {escape_html(str(shell.home))} · writes: {escape_html(', '.join(shell.writable)) or 'whole project'}",
            "",
            "<b>files</b>",
            f"- writable: {escape_html(', '.join(files.writable)) or 'none'}"
            f" · read {'no cap' if files.max_read_chars <= 0 else f'{files.max_read_chars:,}'}"
            f" · write cap {files.max_write_chars:,}",
            "",
            "<b>bot</b>",
            f"- group mode: {escape_html(bot.group_reply_mode)} · whitelisted users: {len(bot.whitelisted_users)}"
            f" · groups: {len(bot.whitelisted_groups)}"
            f" · always-reply chats: {len(bot.always_reply_chats)}",
            f"- file delivery: documents up to {bot.max_upload_mb} MB"
            f" · upload retention: {bot.group_upload_retention_days}d groups / {bot.personal_upload_retention_days}d personal"
            f" · files tool: {'uploads on' if files.uploads else 'uploads off'}",
            f"- logging: {escape_html(config.logging.level)} → {escape_html(str(config.logging.file))}",
            f"- config file: {escape_html(str(config.config_path)) if config.config_path else 'none (built-in defaults)'}",
        ]
    )


# --------------------------------------------------------------------------- #
# /mcp — the configured servers, and whether one answers
# --------------------------------------------------------------------------- #


#: One word inside a config key: split on case changes as well as punctuation,
#: so ``tavilyApiKey`` is seen as ``tavily`` + ``Api`` + ``Key`` and its value
#: can be judged word by word.
_CAMEL_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+")


def _secret_name(name: str) -> bool:
    """Whether a config key reads like a credential.

    :data:`~lumi.util.env.SECRET_PATTERN` needs a non-letter in front of the
    secret word, which a camelCase key never gives it — ``tavilyApiKey`` has an
    ``y`` before the ``A``, so the pattern sees no boundary and lets the value
    through. So the name is broken into words first (``tavily``, ``Api``,
    ``Key``) and each word is judged alone, where the boundary rules hold and
    the documented exceptions (``monkey``, ``passport``) still pass.
    """
    if SECRET_PATTERN.search(name):
        return True
    for chunk in re.split(r"[^A-Za-z0-9]+", name):
        for word in _CAMEL_WORD.findall(chunk):
            if SECRET_PATTERN.search(word):
                return True
    return False


def _redact_word(word: str) -> str:
    """One command-line word, with a credential-shaped value masked.

    A server is usually spawned as ``npx -y pkg --token=ghp_…``, and this text
    is headed for Telegram, so a ``key=value`` whose key reads like a secret
    (and a bare value that looks like one) goes through :func:`_mask`. Flag
    names are kept — ``--token`` says what the server wants without saying
    what it is.
    """
    key, sep, value = word.partition("=")
    if sep and _secret_name(key):
        return f"{key}={_mask(value)}"
    if not sep and not word.startswith("-") and len(word) >= 12 and _secret_name(word):
        return _mask(word)
    return word


def _redact_url(url: str) -> str:
    """*url* with credentials masked: secret-looking query values and userinfo.

    The documented Tavily URL is ``…/mcp/?tavilyApiKey=${TAVILY_API_KEY}``, so
    a URL in this project routinely *is* the credential — and a proxy-style
    ``scheme://user:pass@host`` hides one in the authority just as well.
    """
    scheme, sep, rest = url.partition("://")
    if sep:
        authority, slash, tail = rest.partition("/")
        if "@" in authority:
            # Everything before the last '@' is the credential; mask it whole.
            userinfo, _, host = authority.rpartition("@")
            authority = f"{_mask(userinfo)}@{host}"
        url = scheme + "://" + authority + ("/" + tail if slash else "")
    base, sep, query = url.partition("?")
    if not sep:
        return url
    pairs = []
    for pair in query.split("&"):
        key, eq, value = pair.partition("=")
        pairs.append(f"{key}={_mask(value)}" if eq and _secret_name(key) else pair)
    return base + sep + "&".join(pairs)


def _mcp_pairs(spec: Any, which: str, label: str) -> str:
    """``env: <code>TOKEN=(len 8)</code>, <code>PORT=8080</code>`` — values masked
    when the name reads like a credential, truncated when it does not.

    A pair whose value was expanded from a secret-named environment variable —
    or whose raw form still holds a ``${VAR}`` placeholder — is rendered as the
    config file wrote it, so the display matches what the trust digest covers
    and no environment-sourced secret reaches the chat.
    """
    pairs = getattr(spec, which, None) or {}
    if not pairs:
        return ""
    raw = getattr(spec, f"raw_{which}", None) or {}
    sourced = getattr(spec, "env_sourced", None) or set()
    rendered = []
    for key, value in pairs.items():
        raw_value = raw.get(key, "")
        if raw_value and (key in sourced or "${" in raw_value):
            shown = raw_value
        elif key in sourced or _secret_name(key):
            shown = _mask(value)
        else:
            shown = truncate(value, 40, " …")
        rendered.append(f"<code>{escape_html(key)}={escape_html(shown)}</code>")
    return f"{label}: " + ", ".join(rendered)


def _mcp_transport(spec: Any) -> str:
    """How *spec* is spoken to — stdio or streamable HTTP, in chat words."""
    kind = "stdio (local command)" if spec.is_local else "streamable HTTP"
    if getattr(spec, "oauth", False):
        kind += " · oauth"
        if getattr(spec, "oauth_scope", ""):
            # What the authorization request will ask for, so an owner can
            # spot a missing/extra scope without re-reading the config file.
            kind += f" · scopes: <code>{escape_html(spec.oauth_scope)}</code>"
    if getattr(spec, "fetches", None) is False:
        # The declaration that turns the SSRF check off for this server: an
        # owner approving a project entry should see it.
        kind += " · URL arguments unchecked"
    return kind


def _mcp_endpoint(spec: Any) -> str:
    """The command or URL a server runs, plus its cwd/env/headers. HTML, masked."""
    if spec.is_local:
        parts = [
            f"<code>{escape_html(' '.join(_redact_word(w) for w in (spec.command, *spec.args)))}</code>"
        ]
        if spec.cwd:
            # Only worth a line when it differs from the default (the project
            # root), which is what the command's relative paths already mean.
            parts.append(f"cwd: <code>{escape_html(spec.cwd)}</code>")
        extra = _mcp_pairs(spec, "env", "env")
    else:
        parts = [f"<code>{escape_html(_redact_url(spec.url))}</code>"]
        extra = _mcp_pairs(spec, "headers", "headers")
    if extra:
        parts.append(extra)
    return "\n  ".join(parts)


def _render_mcp_list(tool: Any) -> str:
    """The ``/mcp list`` body: the inventory, read straight from the config files.

    Deliberately connects to nothing — a list that dialed every server would
    be slow whenever one is down, and *that* is what ``/mcp check`` is for.
    """
    servers = tool.provider.servers()
    sources = ", ".join(f"<code>{escape_html(s)}</code>" for s in tool.provider.sources)
    lines = [f"<b>mcp</b> — {len(servers)} server(s) from {sources or 'the configured files'}"]
    ok, reason = tool.available()
    if not ok:
        lines.append(f"<i>unavailable: {escape_html(reason)}</i>")
    lines.append("")
    for spec in servers:
        lines.append(f"• <b>{escape_html(spec.name)}</b> — {_mcp_transport(spec)}")
        if endpoint := _mcp_endpoint(spec):
            lines.append(f"  {endpoint}")
        if missing := spec.unresolved():
            lines.append(
                f"  <i>needs <code>${{{escape_html(missing)}}}</code> set in the environment</i>"
            )
        if tool.provider._trust_refusal(spec):
            lines.append(
                f"  <i>not approved to connect — <code>/mcp approve {escape_html(spec.name)}</code></i>"
            )
    lines += [
        "",
        "<code>/mcp check &lt;name&gt;</code> connects to one and reports"
        " · <code>/mcp help</code> for usage",
    ]
    return "\n".join(lines)


def _render_mcp_check(outcome: CheckOutcome, spec: Any) -> str:
    """The ``/mcp check <name>`` body: the verdict, then the attempts behind it."""
    lines = [
        f"<b>mcp check — {escape_html(outcome.name)}</b>",
        f"transport: {_mcp_transport(spec)}",
    ]
    if outcome.ok or not outcome.attempts:
        # Connected, or refused before any attempt (an unset variable, the tool
        # off) — one line either way, and the reason *is* the verdict.
        lines.append(("✓ " if outcome.ok else "✗ ") + escape_html(outcome.detail))
    else:
        # A server that was tried and refused: the verdict stays short, and
        # whatever it said back arrives already fenced as data.
        lines.append("✗ did not connect")
        lines.append(escape_html(outcome.detail))
    if outcome.attempts:
        stats = f"attempts: {outcome.attempts} · {outcome.seconds:.1f}s"
        if outcome.ok:
            stats += f" · {outcome.tools} tool(s)"
        lines.append(stats)
    # One attempt failing reads in the line above; a retry that finally worked
    # (or a server that refused three times) earns the trail.
    if len(outcome.trail) > 1:
        lines += ["", f"<pre>{escape_html(chr(10).join(outcome.trail))}</pre>"]
    if outcome.attempts and not outcome.ok:
        lines += [
            "",
            "<i>it retried on its own; if it still fails, the server or its config is the place to look.</i>",
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Group / private chat routing
# --------------------------------------------------------------------------- #

#: Message attributes that carry something a human actually sent. A message
#: with none of them is a Telegram service notice — "X added the bot", "Y left",
#: "the chat was renamed" — and there is nothing in it to answer. Telegram
#: delivers the "the bot was added" notice as an ordinary message, so without
#: this check the bot greets its own arrival with "i read text and images only".
CONTENT_FIELDS = (
    "text",
    "caption",
    "photo",
    "document",
    "video",
    "audio",
    "voice",
    "animation",
    "video_note",
    "sticker",
    "contact",
    "location",
    "venue",
    "poll",
    "dice",
    "game",
    "paid_media",
    "story",
)


def _is_service_message(message: Any) -> bool:
    """Whether *message* is a Telegram service notice rather than content.

    Deliberately content-based instead of field-based: the Bot API keeps
    adding service fields (``new_chat_members``, ``new_chat_participants``,
    ``left_chat_member``, ``migrate_to_chat_id`` …) and a list of the known
    ones would go stale. "Carries nothing a person wrote or sent" is the
    property that actually matters.
    """
    if message is None:
        return True
    return not any(getattr(message, field, None) for field in CONTENT_FIELDS)


def _is_group(chat: Any) -> bool:
    """Whether *chat* is a group or supergroup (as opposed to a private chat)."""
    return chat is not None and chat.type in (Chat.GROUP, Chat.SUPERGROUP)


def _reply_target(update: Update) -> int | None:
    """The message a turn's step note should reply to: the asker's, in a room.

    The Telegram library already quotes the request under everything a handler
    replies with — ``Message.reply_text`` quotes outside private chats and not
    inside them — but the step note is sent straight to the chat, so it was the
    one bot message in a group that did not say whose request it belonged to.
    This is the library's own rule, applied to that note: a private chat gets
    ``None``, because one person is talking and a quote on every note is chrome.
    """
    message = update.effective_message
    if message is None or not _is_group(update.effective_chat):
        return None
    return message.message_id


def _should_reply(update: Update, context: ContextTypes.DEFAULT_TYPE, config: Config) -> bool:
    """Whether the bot should respond to this update.

    Private chats always respond — same as a normal 1:1 chat. Group and
    supergroup chats follow ``bot.group_reply_mode``:

    - ``"mention"`` (default): only respond when the bot is mentioned
      (``@Lumi_a_bot``), replied to, or sent a slash command targeting this bot
      (``/start@Lumi_a_bot``). Plain ``/start`` in a group is left alone because
      Telegram routes commands without ``@botname`` to whichever bot claims
      them first.
    - ``"always"``: respond to every owner message regardless of chat type.
    - ``"off"``: never respond in groups; private chats are unaffected.

    ``bot.always_reply_chats`` is consulted first and overrides the mode, so a
    dedicated "Lumi lab" group can opt in by id without flipping the global
    setting.

    Note what is *not* here: ``bot.whitelisted_groups``. Being whitelisted
    decides *who* the bot talks to (see :func:`_is_allowed`), never *when* —
    a whitelisted group is still a group, so the bot only answers when it is
    addressed. The one exception is ``always_reply_chats``, which is exactly
    the "answer me in this room without the mention ritual" switch.
    """
    chat = update.effective_chat
    if chat is None:
        return True
    if str(chat.id) in config.bot.always_reply_chats:
        return True
    if chat.type == Chat.PRIVATE:
        return True
    if not _is_group(chat):
        # Channels are a corner case; stay quiet by default — there is no
        # good way to address a bot in a channel without an inline query.
        return False

    mode = (config.bot.group_reply_mode or "mention").strip().lower()
    if mode == "off":
        return False
    if mode == "always":
        return True
    return _is_addressed(update, context)


def _entity_text(text: str, entity: MessageEntity) -> str:
    """The slice of *text* that *entity* covers.

    Telegram counts entity offsets in UTF-16 code units while Python counts
    characters, and the two disagree as soon as an emoji sits in front of the
    mention. Slicing the UTF-16 view and decoding it back is exact; slicing
    the string directly would read the wrong characters.
    """
    units = text.encode("utf-16-le")
    start = entity.offset * 2
    end = (entity.offset + entity.length) * 2
    return units[start:end].decode("utf-16-le", errors="ignore")


def _is_addressed(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """Whether this message is aimed at *this* bot in a group context.

    Three positive signals, any one of which is enough:

    1. The message is a reply to a message sent by *this* bot. A reply to
       somebody else's message — a human's, or another bot's — is not
       addressed to the bot and is ignored.
    2. The text starts with a slash command that names this bot
       (e.g. ``/start@Lumi_a_bot``). Plain ``/start`` is *not* enough — Telegram
       routes commands without ``@botname`` to whichever bot claims them first.
    3. The message text contains a ``@Lumi_a_bot`` mention, either as a plain
       ``mention`` entity or as a ``text_mention`` entity pointing at the bot.
    """
    message = update.effective_message
    if message is None:
        return False
    bot_username = (context.bot.username or "").lower()
    if not bot_username:
        # The bot has no username (rare) — fall back to "always reply" rather
        # than silently swallowing everything.
        return True

    text = message.text or message.caption or ""

    # 1. Reply to a message from this bot. Checked before the command rule on
    #    purpose: replying to the bot *is* addressing the bot, so a command
    #    sent as a reply ("/start" quoted under the bot's answer) counts even
    #    without the @botname suffix. The reply has to be one of ours — the
    #    username has to match, so a reply to another bot in the room (or to
    #    a person) leaves the bot alone.
    reply = message.reply_to_message
    if (
        reply is not None
        and reply.from_user is not None
        and reply.from_user.is_bot
        and (reply.from_user.username or "").lower() == bot_username
    ):
        return True

    # 2. Slash command targeting this bot.
    if text.startswith("/"):
        cmd = text.split(maxsplit=1)[0]
        if "@" in cmd:
            target = cmd.split("@", 1)[1].lower().rstrip(",.;:!?")
            if target == bot_username:
                return True
        return False  # command in a group with no @botname: assume different bot

    # 3. Mention entity anywhere in the message (text or caption).
    entities = list(message.entities or []) + list(message.caption_entities or [])
    for entity in entities:
        if entity.type == MessageEntity.MENTION:
            snippet = _entity_text(text, entity).lower().lstrip("@")
            if snippet == bot_username:
                return True
        elif (
            entity.type == MessageEntity.TEXT_MENTION
            and entity.user is not None
            and (entity.user.username or "").lower() == bot_username
        ):
            return True

    return False


#: How many messages a reply chain may quote into the prompt. Telegram puts
#: no bound on the chain — a pinned message can be answered for weeks — and
#: every link is another block in front of the model's question, so the walk
#: stops here and says so rather than letting the prefix grow unbounded.
REPLY_CHAIN_MAX = 5


def _who(quoted: Any) -> str:
    """Display name of a quoted message's sender — ``"someone"`` as the floor."""
    sender = getattr(quoted, "from_user", None)
    return "someone" if sender is None else (sender.first_name or sender.username or "someone")


def _quote_body(quoted: Any, excerpt: str = "") -> tuple[str, str]:
    """``(sender, text)`` for one replied-to message.

    A message with no text of its own — a photo, a sticker, a poll — still
    gets named, because the reply points at it: dropping it would leave the
    model holding a pointer to nothing. Telegram can also provide only an
    inaccessible reply target plus a selected quote excerpt, so *excerpt* is
    used as the best available text in that case.
    """
    who = _who(quoted)
    body = (getattr(quoted, "text", None) or getattr(quoted, "caption", None) or "").strip()
    excerpt = excerpt.strip()
    if not body:
        body = excerpt
        if not body:
            kind = next((field for field in CONTENT_FIELDS if getattr(quoted, field, None)), "")
            body = f"(a {kind} with no text)" if kind else "(an inaccessible or empty message)"
    return who, body


def _quoted_prefix(message: Any, media: dict[int, str] | None = None) -> str:
    """The message *message* replies to, shaped as a prompt prefix.

    A reply carries its meaning in the thing it quotes: ``@lumi try this`` is
    unanswerable without the message above it. But Telegram delivers only the
    new text, and nothing else fills the gap either — the quoted message was
    addressed to a person (or is older than the turns this conversation kept),
    so it never became a turn here and is not in the transcript. Unless it is
    folded into the prompt at this point, the model is handed a word like
    "this" with nothing for it to point at.

    Replies chain in Telegram (a reply to a reply to a reply…), and one link
    is rarely the whole story — "no it isn't" answers the message *above the
    quote*. So the chain is walked too, up to :data:`REPLY_CHAIN_MAX` links,
    rendered oldest first so the prompt reads in the order things were said.
    A single link keeps the one-message format; deeper chains get numbered
    blocks. Returns ``""`` for a message that is not a reply, so the ordinary
    path is byte-for-byte what it was.

    *media* — built by :func:`_chain_media` — maps a chain message id to a
    note about that link's photo or document (what it shows, where it was
    saved), because "look at the picture above" is not something a prompt
    prefix can say. The note rides inside the link's quote block, so it is
    fenced as data like everything else quoted.
    """
    quoted = getattr(message, "reply_to_message", None)
    if quoted is None:
        return ""
    media = media or {}

    # Telegram may include the manually selected part of a reply separately
    # from the replied-to message. It is especially important when the target
    # is inaccessible, because that excerpt may be the only readable content.
    reply_quote = getattr(message, "quote", None)
    excerpt = (getattr(reply_quote, "text", None) or "").strip()

    # chain[0] is the direct quote, chain[-1] the oldest ancestor reachable.
    # The seen-set is paranoia: Telegram has no cycles, but one would spin
    # this loop to the cap and back if it ever did.
    chain: list[Any] = []
    seen: set[int] = set()
    while quoted is not None and len(chain) < REPLY_CHAIN_MAX:
        chain.append(quoted)
        marker = getattr(quoted, "message_id", None)
        if marker is not None:
            if marker in seen:
                break
            seen.add(marker)
        quoted = getattr(quoted, "reply_to_message", None)

    def body_of(link: Any, excerpt: str = "") -> str:
        who, body = _quote_body(link, excerpt)
        if note := media.get(getattr(link, "message_id", None)):
            # "(a photo with no text)" + the note would say the same nothing
            # twice; the note is the real content, so it replaces the
            # placeholder rather than stacking onto it.
            body = note if body.startswith("(") and body.endswith(")") else f"{body}\n{note}"
        return body

    if len(chain) == 1:
        return f'[the message this replies to, from {_who(chain[0])}:\n"""\n{body_of(chain[0], excerpt)}\n"""\n]\n\n'

    blocks: list[str] = []
    for index, link in enumerate(reversed(chain)):
        body = body_of(link, excerpt if index == len(chain) - 1 else "")
        blocks.append(f'(from {_who(link)}):\n"""\n{body}\n"""')
    note = " — chain cut at the cap" if quoted is not None else ""
    head = f"[reply chain: the {len(chain)} message(s) this replies to, oldest first{note}:"
    return f"{head}\n" + "\n\n".join(blocks) + "\n]\n\n"


def _record_room(update: Update) -> None:
    """Keep a group message the bot is about to drop.

    Called from the paths that stay silent — the mention rule and the
    stranger gate — because those messages are exactly the ones the model
    will never see any other way: not addressed to it, so never a turn of its
    conversation. The log is what ``more_context`` reads back later.

    Private chats are skipped on purpose: there every message becomes a turn,
    so the log would only duplicate what the transcript already holds.
    """
    chat = update.effective_chat
    message = update.effective_message
    if message is None or not _is_group(chat):
        return
    sender = message.from_user
    if sender is not None and sender.is_bot:
        return  # never another bot's lines — and never our own
    entry = entry_from(message)
    if entry is not None:
        CHATLOG.record(chat.id, entry)


async def _record_room_media(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Keep a dropped *media* message: save the attachment, log the pointer.

    Text-only drops go through :func:`_record_room`; a photo or document used
    to be logged as nothing at all, which meant "as they said above" hit a
    hole exactly where someone had sent the thing being talked about. The
    attachment lands under ``workspace/uploads/<chat>/`` — the same place a
    document sent *to* the bot lands — and the log line names its path, so
    ``more_context`` hands the model something it can actually read.

    Every failure degrades to a log entry without a path (the caption still
    shows, marked "not saved"): a dropped photo must never break the handler
    that chose to stay silent.
    """
    chat = update.effective_chat
    message = update.effective_message
    if message is None or not _is_group(chat):
        return
    sender = message.from_user
    if sender is not None and sender.is_bot:
        return
    if getattr(message, "photo", None):
        kind, name, file_id = "photo", f"photo-{message.message_id}.jpg", message.photo[-1].file_id
    elif getattr(message, "document", None):
        kind = "document"
        name = message.document.file_name or "upload.bin"
        file_id = message.document.file_id
    else:
        return
    path = ""
    try:
        file = await context.bot.get_file(file_id)
        blob = bytes(await file.download_as_bytearray())
        bot_data = context.application.bot_data
        store: ArtifactStore = bot_data["artifacts"]
        config: Config = bot_data["config"]
        artifact = store.ingest(blob, name, chat.id, config.root)
        path = artifact.path
        log.info("dropped %s from chat %s saved as %s", kind, chat.id, path)
    except (TelegramError, BadRequest, Forbidden, OSError, ArtifactError, KeyError) as exc:
        log.warning("could not save dropped %s in chat %s: %s", kind, chat.id, exc)
    if entry := media_entry_from(message, kind, path):
        CHATLOG.record(chat.id, entry)


#: How many media items one reply chain will fetch, describe or transcribe.
#: The chain is walked newest-first and every item is a download plus a vision
#: call, so a chain of screenshots could otherwise turn one "what do you mean?"
#: into half a minute of fetching before the model is even asked.
REPLY_CHAIN_MEDIA_MAX = 2

#: One media note is capped at about this many characters: a full transcription
#: belongs in the file the note names, not in front of the question.
CHAIN_NOTE_CHARS = 3000

#: The reply chain's shared reader, built on first use. One bot process, one
#: config — the same singleton reasoning as CHATLOG.
_DOCREADER: DocumentReader | None = None


def _docreader(config: Config) -> DocumentReader:
    global _DOCREADER
    if _DOCREADER is None:
        _DOCREADER = DocumentReader(config)
    return _DOCREADER


async def _chain_media(update: Update, context: ContextTypes.DEFAULT_TYPE) -> dict[int, str]:
    """What the model needs to know about media inside the reply chain.

    ``_quoted_prefix`` quotes a chain's text, but a photo in the chain
    rendered as "(a photo with no text)" — the model held a pointer to
    nothing. This walks the same chain and, for each photo or document
    (up to :data:`REPLY_CHAIN_MEDIA_MAX`), saves the attachment the way
    incoming media is saved, then asks the vision model what the photo shows
    or the OCR path what the PDF says. The returned map — chain message id →
    note — rides inside the quote block, so the model sees the content *and*
    the path it can re-read with ``read_file``.

    Every failure degrades to no note for that link; media never blocks the
    reply the owner actually typed.
    """
    message = update.effective_message
    quoted = getattr(message, "reply_to_message", None)
    if quoted is None:
        return {}

    chain: list[Any] = []
    seen: set[int] = set()
    while quoted is not None and len(chain) < REPLY_CHAIN_MAX:
        chain.append(quoted)
        marker = getattr(quoted, "message_id", None)
        if marker is not None:
            if marker in seen:
                break
            seen.add(marker)
        quoted = getattr(quoted, "reply_to_message", None)

    bot_data = context.application.bot_data
    config: Config = bot_data["config"]
    store: ArtifactStore = bot_data["artifacts"]
    chat = update.effective_chat
    reader = _docreader(config)

    notes: dict[int, str] = {}
    processed = 0
    for link in chain:
        if processed >= REPLY_CHAIN_MEDIA_MAX:
            break
        mid = int(getattr(link, "message_id", 0) or 0)
        try:
            if getattr(link, "photo", None):
                kind, name, file_id = "photo", f"photo-{mid}.jpg", link.photo[-1].file_id
            elif getattr(link, "document", None):
                kind, name, file_id = (
                    "document",
                    link.document.file_name or "upload.bin",
                    link.document.file_id,
                )
            else:
                continue
            processed += 1

            file = await context.bot.get_file(file_id)
            blob = bytes(await file.download_as_bytearray())
            artifact = store.ingest(blob, name, chat.id, config.root)
            absolute = Path(config.root) / artifact.path

            body = ""
            if kind == "photo":
                body = await reader.describe_file(absolute, "image/jpeg")
                body = f'the image shows: "{truncate(body.strip(), CHAIN_NOTE_CHARS)}"'
            elif artifact.path.lower().endswith(".pdf"):
                result = await reader.read_pdf(absolute, start_page=1, max_pages=3)
                body = (
                    f'its first pages say: "{truncate(result.text, CHAIN_NOTE_CHARS)}" '
                    "(read the file for the rest)"
                    if result.ok
                    else f"reading it failed: {result.text}"
                )
            notes[mid] = (
                f"[this is a {kind}, saved as {artifact.path} — readable with `read_file`"
                + (f"]\n{body}" if body else "]")
            )
        except (TelegramError, BadRequest, Forbidden, OSError, ArtifactError) as exc:
            log.warning("reply-chain media in chat %s not readable: %s", chat.id, exc)
        except Exception as exc:  # noqa: BLE001 - a media note must never kill the reply
            log.warning("reply-chain media in chat %s failed: %s", chat.id, exc)
    return notes


# --------------------------------------------------------------------------- #
# Outbound helpers
# --------------------------------------------------------------------------- #


async def reply(
    update: Update,
    text: str,
    *,
    strict: bool = False,
    reply_to_message_id: int | None = None,
    **kwargs: Any,
) -> None:
    """Send *text*, splitting it and degrading gracefully on bad HTML.

    *text* is arbitrary — model prose, shell output, web results — so it goes
    through :func:`sanitize_html` first: Telegram's formatting tags survive,
    everything else (stray angle brackets, a bare ``&`` in ``R&D``) is escaped
    into literal text. That is the whole reason the bot speaks HTML rather than
    legacy Markdown: an underscore in a filename cannot fail the parse, and the
    fallback below is paranoia rather than a load-bearing path.

    With ``strict=True`` a chunk that cannot be delivered after the raw-text
    fallback re-raises, so the caller (the live ``on_message`` hook) can hand
    the failure back to the agent: the agent then appends the message to
    ``TurnResult.messages`` and the turn-tail flush re-sends it instead of the
    message vanishing into a log line.
    """
    if not text.strip():
        return

    message = update.effective_message
    chat = update.effective_chat
    bot = getattr(update, "_bot", None)
    if bot is None and hasattr(update, "get_bot"):
        with contextlib.suppress(Exception):
            bot = update.get_bot()

    if message is None and chat is None:
        if strict:
            raise TelegramError(
                "cannot deliver reply: effective_message and effective_chat are None"
            )
        return

    async def _send_chunk(chunk: str, *, formatted: bool) -> None:
        parse_mode = ParseMode.HTML if formatted else None
        body = sanitize_html(chunk) if formatted else chunk
        if reply_to_message_id is not None and chat is not None and bot is not None:
            await bot.send_message(
                chat_id=chat.id,
                text=body,
                parse_mode=parse_mode,
                disable_web_page_preview=True,
                reply_to_message_id=reply_to_message_id,
                **kwargs,
            )
        elif message is not None:
            await message.reply_text(
                body,
                parse_mode=parse_mode,
                disable_web_page_preview=True,
                **kwargs,
            )
        elif chat is not None and bot is not None:
            await bot.send_message(
                chat_id=chat.id,
                text=body,
                parse_mode=parse_mode,
                disable_web_page_preview=True,
                **kwargs,
            )
        else:
            raise TelegramError("no target to deliver chunk to")

    # Order matters: code fences first (their <pre> is protected from every
    # later pass), then tables — so bold markers inside cells are stripped by
    # the table renderer instead of turning into literal <b> tags — and bold
    # last, skipping every <pre>/<code> the first two passes created.
    for chunk in split_message(
        markdown_bold_to_html(markdown_table_to_html(markdown_code_to_html(text)))
    ):
        try:
            await _send_chunk(chunk, formatted=True)
        except BadRequest:
            # First try raw text if markup was rejected
            try:
                await _send_chunk(chunk, formatted=False)
            except BadRequest:
                # If replying to the message failed (e.g. original message was deleted),
                # fall back to sending directly to the chat without reply_to_message_id.
                if chat is not None and bot is not None:
                    try:
                        await bot.send_message(
                            chat_id=chat.id,
                            text=chunk,
                            disable_web_page_preview=True,
                            **kwargs,
                        )
                    except (TelegramError, OSError) as exc:
                        log.warning("could not deliver a chunk to chat: %s", exc)
                        if strict:
                            raise
                else:
                    log.warning("could not deliver a chunk: rejected by Telegram")
                    if strict:
                        raise
            except (TelegramError, OSError) as exc:
                log.warning("could not deliver a chunk: %s", exc)
                if strict:
                    raise
        except (TelegramError, OSError) as exc:
            log.warning("could not deliver a chunk: %s", exc)
            if strict:
                raise


async def reply_html(
    update: Update,
    text: str,
    *,
    reply_to_message_id: int | None = None,
    **kwargs: Any,
) -> None:
    """Send our own UI strings, where the HTML tags are ours and therefore exact.

    Unlike :func:`reply` this does not sanitise — the markup was written by
    hand — but the fallback still escapes everything, so a caller bug degrades
    to a plain message instead of a silently dropped one.
    """
    message = update.effective_message
    chat = update.effective_chat
    bot = getattr(update, "_bot", None)
    if bot is None and hasattr(update, "get_bot"):
        with contextlib.suppress(Exception):
            bot = update.get_bot()
    if message is None and (chat is None or bot is None):
        return

    async def _send_chunk(chunk: str, *, formatted: bool) -> None:
        parse_mode = ParseMode.HTML if formatted else None
        if reply_to_message_id is not None and chat is not None and bot is not None:
            await bot.send_message(
                chat_id=chat.id,
                text=chunk,
                parse_mode=parse_mode,
                disable_web_page_preview=True,
                reply_to_message_id=reply_to_message_id,
                **kwargs,
            )
        elif message is not None:
            await message.reply_text(
                chunk,
                parse_mode=parse_mode,
                disable_web_page_preview=True,
                **kwargs,
            )
        elif chat is not None and bot is not None:
            await bot.send_message(
                chat_id=chat.id,
                text=chunk,
                parse_mode=parse_mode,
                disable_web_page_preview=True,
                **kwargs,
            )

    for chunk in split_message(text):
        try:
            await _send_chunk(chunk, formatted=True)
        except (BadRequest, TelegramError):
            try:
                await _send_chunk(escape_html(chunk), formatted=False)
            except BadRequest:
                # If replying to the message failed (e.g. original message was deleted),
                # fall back to sending directly to the chat without reply_to_message_id.
                if chat is not None and bot is not None:
                    try:
                        await bot.send_message(
                            chat_id=chat.id,
                            text=escape_html(chunk),
                            disable_web_page_preview=True,
                            **kwargs,
                        )
                    except (TelegramError, OSError) as exc:
                        log.warning("could not deliver a chunk to chat: %s", exc)
                else:
                    log.warning("could not deliver a chunk: rejected by Telegram")
            except (TelegramError, OSError) as exc:
                log.warning("could not deliver a chunk: %s", exc)
        # TelegramError on the formatted attempt already went to the escaped
        # retry above; only a transport failure skips it.
        except OSError as exc:
            log.warning("could not deliver a chunk: %s", exc)


class _Typing:
    """Keeps the typing indicator alive for as long as the agent is working."""

    def __init__(self, bot: Any, chat_id: int) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> _Typing:
        # Send the first action inline rather than waiting for the task to be
        # scheduled: a fast turn would otherwise finish before the indicator
        # ever appeared.
        await self._send()
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            # Best effort: swallow the cancellation and anything the loop raised,
            # because this runs in a finally-ish path.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task

    async def _send(self) -> None:
        """Best effort: a failed chat action must never break the turn."""
        with contextlib.suppress(Forbidden, TelegramError, asyncio.CancelledError):
            await self._bot.send_chat_action(self._chat_id, ChatAction.TYPING)

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=TYPING_INTERVAL)
            except TimeoutError:
                await self._send()


# --------------------------------------------------------------------------- #
# Approval UI
# --------------------------------------------------------------------------- #


#: Room for one action's preview when every pending action shares one card.
#: A card that has to be split is not one question any more, so the budget is
#: divided across the actions rather than truncating one of them harder.
APPROVAL_PREVIEW_CHARS = 1200


def _approval_tool_label(tool: str) -> str:
    """The owner-facing name of a tool: ``Run Bash``, not ``run_shell``."""
    label = STEP_LABELS.get(tool)
    return label.split(" ", 1)[-1] if label else tool


def _approval_preview_budget(count: int) -> int:
    """Characters of preview each action gets so the whole card fits one message."""
    room = TELEGRAM_LIMIT - 900 - 90 * count
    return max(60, min(APPROVAL_PREVIEW_CHARS, room // count))


def render_approvals(actions: list[PendingAction]) -> str:
    """Every action waiting on the owner, as one card.

    A turn can stop on more than one action (an assistant reply carrying two
    calls, or an action still waiting from an earlier turn), and each used to
    get a message of its own — three "needs your approval" blocks for what is
    really one question. They are numbered under a single header instead, and
    stay one Telegram message: a long preview is shortened, never split.
    """
    budget = _approval_preview_budget(len(actions))

    def _preview(action: PendingAction) -> str:
        detail = truncate(action.preview, budget, marker="\n…")
        return f"<pre>{escape_html(detail)}</pre>"

    if len(actions) == 1:
        action = actions[0]
        return (
            "🔐 <b>needs your approval</b>\n"
            f"<b>{escape_html(_approval_tool_label(action.tool))}</b> — "
            f"{escape_html(action.reason)}\n\n"
            f"{_preview(action)}"
        )
    lines = [f"🔐 <b>{len(actions)} actions need your approval</b>"]
    for index, action in enumerate(actions, 1):
        lines.append(
            f"\n<b>{index}.</b> {escape_html(_approval_tool_label(action.tool))} — "
            f"{escape_html(action.reason)}\n{_preview(action)}"
        )
    return "\n".join(lines)


def approval_keyboard(actions: list[PendingAction]) -> InlineKeyboardMarkup:
    """A run/cancel row per action, plus one answer for the whole card.

    The bulk row exists only when there is more than one action: on a single
    prompt ``run it`` already is ``run all``, and two rows saying so would be
    the clutter the card is trying to avoid.
    """
    numbered = len(actions) > 1
    rows = [
        [
            InlineKeyboardButton(
                f"run {index}" if numbered else "run it", callback_data=CB_OK + action.id
            ),
            InlineKeyboardButton(
                f"cancel {index}" if numbered else "cancel", callback_data=CB_NO + action.id
            ),
        ]
        for index, action in enumerate(actions, 1)
    ]
    if numbered:
        rows.append(
            [
                InlineKeyboardButton("run all", callback_data=CB_OK + CB_ALL),
                InlineKeyboardButton("cancel all", callback_data=CB_NO + CB_ALL),
            ]
        )
    return InlineKeyboardMarkup(rows)


def _withdrawable(
    pending: list[PendingAction],
    askers: dict[str, frozenset[int]],
    user_id: int | None,
    action_id: str | None,
) -> list[str]:
    """What a non-owner's cancel resolves to: the actions *they* asked for.

    * ``None`` is ``/deny`` — the oldest question, so the oldest of theirs
      that has not expired. An expired one is not waiting on anybody; picking
      it would settle it, answer "that request expired", and leave the next of
      theirs up, so the same ``/deny`` withdrew nothing.
    * ``CB_ALL`` is the card's ``cancel all``, which for them means all of
      theirs; the rest of the card is left for its own askers and the owner.
    * A single id is theirs to cancel, or nobody's.

    Only ``/deny`` picks, so only it skips the expired ones. An id or
    ``cancel all`` names requests the asker chose, and an expired one is still
    theirs to cancel: the agent then answers that it expired. Filtering those
    two as well would turn their own tap into a refusal — ``nothing of
    theirs``, or worse ``only the person who asked`` — for a request that is
    still on the card.

    An action with no entry is nobody's: it was not raised by a turn the bot
    saw a sender for, so only the owner may withdraw it. A *user_id* of
    ``None`` — no sender on the update — matches nothing for the same reason.
    """
    theirs = [action for action in pending if user_id in askers.get(action.id, ())]
    if action_id is None:
        return [action.id for action in theirs if not action.expired()][:1]
    mine = [action.id for action in theirs]
    if action_id != CB_ALL:
        return [action_id] if action_id in mine else []
    return mine


def _record_raised(
    per_action: dict[Any, dict[Any, Any]],
    chat_id: int | str,
    pending: list[PendingAction],
    before: dict[str, PendingAction],
    value: Any,
) -> None:
    """File *value* against every action this turn raised, under the chat.

    ``pending_askers`` and ``pending_feed`` are written through this. Both
    describe the request an action came from — who asked for it, and the step
    note that reports it — so both are kept per action: a room can hold several
    waiting requests at once, and each keeps its own.

    An action still waiting from an earlier turn keeps what it was filed with.
    The objects are compared, not the ids: a backend that numbers its tool
    calls ``call_0`` afresh on every turn hands a new action the id of a
    resolved one, and an id-keyed ``setdefault`` would leave it wearing the
    previous asker — who could then cancel a request they never made.
    """
    entries = per_action.setdefault(chat_id, {})
    for action in pending:
        if before.get(action.id) is not action:
            entries[action.id] = value


def _forget_resolved(
    per_action: dict[Any, dict[Any, Any]], chat_id: int | str, live: set[str]
) -> None:
    """Drop a chat's per-action entries for actions that are no longer pending.

    ``pending_reply_to``, ``pending_askers`` and ``pending_feed`` are keyed by
    action id and only popped in ``_resolve`` and ``/reset`` — an approval the
    owner never answered expires on the agent's side (its TTL, cancelled with
    no tap) and so leaves its entries behind. The next turn reconciles all
    three against what is actually still waiting; ids the agent no longer
    holds go, the rest survive.
    """
    entries = per_action.get(chat_id)
    if not entries:
        return
    for action_id in [aid for aid in entries if aid not in live]:
        entries.pop(action_id, None)
    if not entries:
        per_action.pop(chat_id, None)


# --------------------------------------------------------------------------- #
# Step feed (live progress)
# --------------------------------------------------------------------------- #

#: How each step kind reads in the chat. The thinking line is the header —
#: it is there from the first model call and stays while the steps stack
#: under it. An unknown tool falls back to a wrench and its raw name, so a
#: newly added tool still shows up rather than silently not.
STEP_LABELS = {
    "thinking": "🧠 Thinking",
    "run_shell": "💻 Run Bash",
    "files": "📁 Files",
    "read_file": "📖 Read File",
    "list_files": "📂 List Files",
    "grep": "🔍 Search",
    "web": "🌐 Web",
    # The web step says which action ran: a search reads one way in the feed,
    # a page fetch another. Keys come from Tool.step_detail.
    "web.search": "🌐 Web Search",
    "web.fetch": "🌐 Web Fetch",
    # A ``files`` step names its action and the file it touches, so the feed
    # says "📝 Write notes.md" instead of one bare "📁 Files" for every call.
    # Dotted like web.* and mcp.*, with the subject after the space.
    "files.read": "📖 Read",
    "files.write": "📝 Write",
    "files.append": "📝 Append",
    "files.edit": "✏️ Edit",
    "files.list": "📂 List",
    "files.search": "🔍 Search",
    "files.stat": "🔎 Stat",
    "files.upload": "📤 Upload",
    "mcp": "🔌 MCP",
    "mcp.search": "🔌 MCP Search",
    "mcp.execute": "🔌 MCP Code",
    "memory": "📌 Memory",
    "more_context": "🕒 More Context",
    "context7": "📚 Context7",
    "ocr": "📄 OCR",
    "image_gen": "🎨 Image Gen",
    "send": "✉️ Send",
    "skills": "🧩 Skills",
    "subagent": "🤖 Subagent",
    "spawn_agents": "🐝 Swarm",
}


def step_label(kind: str, detail: str = "") -> str:
    """One step of a turn as a line of chat: ``🧠 Thinking``, ``💻 Run Bash``…

    Some kinds carry their own text rather than a fixed label: a ``send`` step
    says what was sent (the tool's ``step_detail`` is ``send <first words>``),
    a ``files`` step names its action and the file (``files.write notes.md``
    reads as ``📝 Write notes.md``), and the agent loop's ``budget`` /
    ``wrap_up`` steps say how much of the tool budget is left — the owner sees
    the meter the model sees. The ``safe_mode`` step explains a persona the
    model did not choose.
    """
    if kind == "thinking":
        return STEP_LABELS["thinking"]
    if kind == "budget":
        return f"⏳ {detail} tool round trip{'s' if detail != '1' else ''} left"
    if kind == "wrap_up":
        return "📝 Tool limit reached, wrapping up"
    if kind == "safe_mode":
        return "🛡 Provider rejected the persona; continuing neutral until /reload"
    if kind == "tool":
        if detail == "send" or detail.startswith("send "):
            return f"{STEP_LABELS['send']}{detail[len('send') :]}"
        if detail.startswith("files."):
            key, _, subject = detail.partition(" ")
            if label := STEP_LABELS.get(key):
                return f"{label} {subject}".rstrip()
        if detail.startswith("subagent."):
            _, _, subject = detail.partition(".")
            return f"{STEP_LABELS['subagent']} {subject}".rstrip()
        if detail == "spawn_agents" or detail.startswith("spawn_agents "):
            subject = detail[len("spawn_agents") :].strip()
            return f"{STEP_LABELS['spawn_agents']} {subject}".rstrip()
        return STEP_LABELS.get(detail, f"🔧 {detail}")
    return f"· {kind}{f' {detail}' if detail else ''}"


class StepFeed:
    """The live progress message: one message, edited in place as the turn runs.

    This replaces the old collapsed-thinking button. The thinking trace itself
    stays internal — never shown, not behind a button — and what the chat sees
    is the steps the turn actually took. Up to three of them read as plain
    lines (`🧠 Thinking`, `💻 Run Bash`, …, which is what a normal turn looks
    like); past that the list folds under a one-line count, with the steps
    themselves inside a quote Telegram collapses and opens on tap:

        ▸ 7 steps
        > 🧠 Thinking
        > 💻 Run Bash (approved)
        > 🌐 Web Search

    Sent on the first step and edited after that, so a turn reads as one
    growing note above the answer. Every failure degrades the same way: if the
    message cannot be edited (or a test's Bot stub returns nothing to edit),
    each step falls back to a fresh message carrying the list so far — noisy
    but never wrong, and never an exception into the turn.

    While the turn runs the note carries one button — ``✖ cancel`` — because
    the note is exactly where someone watching a slow turn looks. The button is
    dropped the moment the turn stops, by any route: a finished turn
    (:meth:`finish`), a pause for approval (:meth:`paused`), or the owner's
    tap itself (:meth:`cancelled`).

    When a tool needs approval the turn pauses. The feed is stored per-chat so
    ``_resolve`` can retrieve it, annotate the pending step line with
    ``(approved)`` or ``(canceled)``, and continue adding steps to that same
    message rather than opening a fresh one.

    In a group the note is sent as a reply to the message that asked — see
    :func:`_reply_target`. Several people can be talking to the bot at once,
    and the answer already quotes its own request, so the note above it says
    whose it is the same way.
    """

    def __init__(self, bot: Any, chat_id: int | str, reply_to: int | None = None) -> None:
        self._bot = bot
        self._chat_id = chat_id
        #: The message the note is a reply to: the asker's. ``None`` sends it
        #: as a plain message, which is what a private chat gets.
        self._reply_to = reply_to
        self._steps: list[str] = []
        self._message: Any = None
        #: Whether the turn is still running — and so whether the note offers
        #: to cancel it. A paused or finished turn must not.
        self._running = False

    async def step(self, kind: str, detail: str = "") -> None:
        """Append one step (deduplicated against the previous line) and render."""
        self._running = True
        label = step_label(kind, detail)
        if kind == "thinking" and not self._steps:
            # The header. Not worth a message of its own: a turn that never
            # touches a tool just answers, as it always did. It goes on screen
            # the moment there is a step to sit above.
            self._steps.append(label)
            return
        if self._steps and self._steps[-1] == label:
            # A second model call after a tool result would otherwise stack
            # identical lines.
            return
        self._steps.append(label)
        await self._render()

    async def mark_outcome(self, suffix: str) -> None:
        """Annotate the last non-paused step with *(approved)* or *(canceled)*.

        Called by ``_resolve`` before the continuation runs so the step line
        that triggered the approval prompt reflects the owner's decision inline.
        The paused marker (if present) is replaced — the outcome label is the
        closure, not the pause. Nothing is posted if the feed has no steps yet.
        """
        if not self._steps:
            return
        # Drop the paused marker — the outcome replaces it.
        if self._steps and self._steps[-1] == PAUSED_LABEL:
            self._steps.pop()
        if not self._steps:
            return
        last = self._steps[-1]
        # Avoid double-annotating if mark_outcome is called twice.
        if not last.endswith((" (approved)", " (canceled)")):
            self._steps[-1] = f"{last} {suffix}"
        await self._render()

    async def paused(self) -> None:
        """Close the note: the turn stopped on a safety prompt, not mid-step.

        Without the marker the list just stops at the tool that needed approval
        and reads as though it were cut off — the prompt below explains it, but
        the note has to agree. A turn with no steps posts nothing, as always.
        """
        await self._close(PAUSED_LABEL)

    async def cancelled(self) -> None:
        """Close the note when the owner stopped the turn from its own button.

        Same reasoning as :meth:`paused`: without the marker the cancelled
        request reads as one still working.
        """
        await self._close(CANCELED_LABEL)

    async def finish(self) -> None:
        """The turn is over: the note stops offering to stop it."""
        await self._close()

    async def _close(self, label: str | None = None) -> None:
        """End the note — at *label*, if it earns one — and drop the button."""
        was_running = self._running
        self._running = False
        if label is not None and self._steps and self._steps[-1] != label:
            self._steps.append(label)
            await self._render()
        # Only a note that offered the button needs an edit to take it away;
        # a note that never ran (or was already closed) costs no round trip.
        if was_running:
            await self._clear_cancel()

    async def _clear_cancel(self) -> None:
        """Best effort: drop the cancel button from the note.

        Editing the text alone leaves the keyboard in place, so Telegram's
        "edit only the markup, send none" call is what actually removes it. A
        bot without the method (the tests' recorder) simply keeps the button.
        """
        edit = getattr(self._bot, "edit_message_reply_markup", None)
        if self._message is None or edit is None:
            return
        try:
            await edit(chat_id=self._chat_id, message_id=self._message.message_id)
        except (BadRequest, TelegramError) as exc:
            log.debug("could not clear the cancel button: %s", exc)

    def summary(self) -> str:
        """How much happened, and nothing else: `▸ 7 steps`.

        The kinds live in the quote, one line each, where they can be opened;
        repeating them in the header is the same noise in a shorter box. The
        pause marker is not a step, so it does not inflate the count.
        """
        steps = sum(1 for line in self._steps if line not in (PAUSED_LABEL, CANCELED_LABEL))
        return f"▸ {steps} steps"

    def _body(self) -> str:
        """Plain lines while the run is short, summary + expandable quote after.

        The quote holds every step, not the tail of them: the old "… (+2
        earlier)" marker hid exactly the steps someone scrolling back wants to
        see, which is how a paused-for-approval turn looked cut off. Telegram's
        collapsed quote shows the first three lines and keeps the rest one tap
        away, so the cap is the message limit alone.
        """
        if len(self._steps) <= STEP_COLLAPSE_AFTER:
            return "\n".join(self._steps)
        lines = truncate("\n".join(self._steps), TELEGRAM_LIMIT - 400, marker="\n…")
        return f"{self.summary()}\n<blockquote expandable>{lines}</blockquote>"

    def _cancel_markup(self) -> dict[str, Any]:
        """The ✖ cancel button on a running note, and nothing once it stops.

        Chat-scoped rather than action-scoped — there is at most one turn
        running per chat — so the tap names no action id.
        """
        if not self._running:
            return {}
        return {
            "reply_markup": InlineKeyboardMarkup(
                [[InlineKeyboardButton("✖ cancel", callback_data=CB_CANCEL)]]
            )
        }

    async def _render(self) -> None:
        text = sanitize_html(self._body())
        if self._message is not None:
            try:
                await self._bot.edit_message_text(
                    chat_id=self._chat_id,
                    message_id=self._message.message_id,
                    text=text,
                    parse_mode=ParseMode.HTML,
                    **self._cancel_markup(),
                )
                return
            except (BadRequest, TelegramError) as exc:
                log.debug("could not edit the step message, sending a fresh one: %s", exc)
        sent = await self._send(text)
        if sent is not None:
            self._message = sent

    async def _send(self, text: str) -> Any:
        """Best effort: a progress message must never fail the turn it reports.

        A reply to the asker's message when there is one to reply to. If
        Telegram refuses that — the message was deleted while the turn ran —
        the note still goes out, unquoted: losing the quote costs a little
        context, losing the note costs the turn its ✖ button.
        """
        markup = self._cancel_markup()
        target: dict[str, Any] = (
            {"reply_to_message_id": self._reply_to} if self._reply_to is not None else {}
        )
        try:
            if target:
                try:
                    return await self._bot.send_message(
                        chat_id=self._chat_id,
                        text=text,
                        parse_mode=ParseMode.HTML,
                        **target,
                        **markup,
                    )
                except BadRequest as exc:
                    log.debug("could not quote the asker's message, sending a plain note: %s", exc)
            return await self._bot.send_message(
                chat_id=self._chat_id,
                text=text,
                parse_mode=ParseMode.HTML,
                **markup,
            )
        except (Forbidden, TelegramError) as exc:
            log.debug("could not send a step message: %s", exc)
            return None


async def _settle_feed(feed: StepFeed | None, result: TurnResult) -> None:
    """Close the step note the way *result* ended the turn.

    A turn that stopped on an approval prompt says so — the prompt below is
    what happens next. Any other ending just drops the cancel button, so a
    note from a finished turn cannot offer to stop something that is over.
    """
    if feed is None:
        return
    if result.pending:
        await feed.paused()
    else:
        await feed.finish()


async def _toast(query: Any, text: str = "", **kwargs: Any) -> None:
    """Answer a callback query, suppressing errors from stale queries.

    Telegram expires callback queries quickly, and PTB processes updates
    sequentially, so a tap that queues behind a long agent turn can easily be
    answered late. ``BadRequest`` from an expired query must not propagate —
    the follow-up action (edit, resolve) does not depend on the toast.
    """
    with contextlib.suppress(BadRequest, TelegramError):
        await query.answer(text, **kwargs)


def _chat_lock(context: ContextTypes.DEFAULT_TYPE, chat_id: int | str) -> asyncio.Lock:
    """The per-chat lock turns and approvals are serialised on.

    Updates are processed concurrently so a cancel tap can reach the bot while
    a turn awaits the model (see :func:`build_application`). That must not let
    two turns — or a turn and an approval — touch one conversation at once, so
    everything that runs the agent for a chat takes this lock first. The cancel
    tap deliberately does not: it has to act while the turn holds the lock.
    """
    locks: dict[int | str, asyncio.Lock] = context.application.bot_data.setdefault("chat_locks", {})
    return locks.setdefault(chat_id, asyncio.Lock())


async def _refresh_approvals(
    query: Any, agent: Agent, chat_id: int | str, result: TurnResult
) -> None:
    """Redraw a tapped approval card with the actions still waiting.

    The tap first rewrites the card to ``running…``, which is right for a card
    holding one action and wrong for one holding several: it would erase the
    buttons of every action the tap did not resolve. What is left is drawn back
    onto the same message, so the owner answers the rest where they already are.
    When the resumed turn asked something new, ``deliver`` posts the whole queue
    as a fresh card and this message stays the status line instead.
    """
    if result.pending:
        return
    remaining = agent.conversation(chat_id).pending
    if not remaining:
        return
    with contextlib.suppress(BadRequest, TelegramError):
        await query.edit_message_text(
            render_approvals(remaining),
            parse_mode=ParseMode.HTML,
            reply_markup=approval_keyboard(remaining),
        )


# --------------------------------------------------------------------------- #
# Artifacts (file delivery)
# --------------------------------------------------------------------------- #


#: MIME types Telegram renders as an inline photo. Everything else (zip,
#: pdf, svg — Telegram does not rasterise svg photos) goes out as a document.
PHOTO_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})


async def send_artifact(
    update: Update, artifact: Artifact, *, reply_to_message_id: int | None = None
) -> None:
    """Send one artifact, degrading to a path when it fails.

    Images go out as photos so they display in the chat instead of arriving
    as a file attachment the owner has to tap open; a send that Telegram
    refuses falls back to the document path rather than dropping the file.
    The caption is deliberately plain text (no parse mode): filenames with
    underscores would fight legacy Markdown parsing, and the file is the
    payload — the caption only has to identify it.
    """
    message = update.effective_message
    chat = update.effective_chat
    bot = getattr(update, "_bot", None)
    if bot is None and hasattr(update, "get_bot"):
        with contextlib.suppress(Exception):
            bot = update.get_bot()
    if message is None and (chat is None or bot is None):
        return
    try:
        with artifact.absolute.open("rb") as handle:
            if artifact.mime in PHOTO_MIMES:
                try:
                    if reply_to_message_id is not None and chat is not None and bot is not None:
                        await bot.send_photo(
                            chat_id=chat.id,
                            photo=handle,
                            caption=artifact.caption(),
                            reply_to_message_id=reply_to_message_id,
                        )
                    elif message is not None:
                        await message.reply_photo(photo=handle, caption=artifact.caption())
                    else:
                        await bot.send_photo(
                            chat_id=chat.id, photo=handle, caption=artifact.caption()
                        )
                    return
                except (BadRequest, TelegramError) as exc:
                    log.warning("photo send failed for %s, falling back: %s", artifact.path, exc)
                    handle.seek(0)
            if reply_to_message_id is not None and chat is not None and bot is not None:
                await bot.send_document(
                    chat_id=chat.id,
                    document=handle,
                    filename=Path(artifact.path).name,
                    caption=artifact.caption(),
                    reply_to_message_id=reply_to_message_id,
                )
            elif message is not None:
                await message.reply_document(
                    document=handle,
                    filename=Path(artifact.path).name,
                    caption=artifact.caption(),
                )
            else:
                await bot.send_document(
                    chat_id=chat.id,
                    document=handle,
                    filename=Path(artifact.path).name,
                    caption=artifact.caption(),
                )
    except (BadRequest, TelegramError, OSError) as exc:
        log.warning("could not send artifact %s: %s", artifact.path, exc)
        await reply(
            update,
            f"📎 couldn't attach {escape_html(artifact.path)} ({artifact.size} bytes) — "
            f"it's on disk at <code>{escape_html(artifact.path)}</code>",
            reply_to_message_id=reply_to_message_id,
        )


# --------------------------------------------------------------------------- #
# Result rendering
# --------------------------------------------------------------------------- #


async def deliver(
    update: Update,
    result: TurnResult,
    config: Config,
    *,
    reply_to_message_id: int | None = None,
) -> None:
    """Turn an agent result into messages, documents included.

    The live step message is already on screen by the time this runs — the
    runner owns its lifecycle — so this is only the tail: messages the model
    sent mid-turn but that found no channel, the answer, files, approvals.
    """
    if result.error and not result.text:
        await reply(
            update,
            f"that didn't work: {escape_html(result.error)}",
            reply_to_message_id=reply_to_message_id,
        )
        # A crashed turn can still have staged files (e.g. the model wrote with
        # upload: true and a later iteration hit the cap). Deliver what exists.
        for artifact in result.artifacts:
            await send_artifact(update, artifact, reply_to_message_id=reply_to_message_id)
        return

    # Mid-turn messages (the `send` tool) normally go out live through the
    # hooks; anything still sitting on the result got there because the live
    # channel failed, so flush it here rather than dropping it.
    for message in result.messages:
        await reply(update, message, reply_to_message_id=reply_to_message_id)

    # Compaction happened before the answer, so the note goes first: the chat
    # should know the verbatim past was condensed before reading what was
    # built on top of it.
    if result.notice:
        await reply(update, f"<i>{escape_html(result.notice)}</i>")

    if result.text:
        await reply(update, result.text, reply_to_message_id=reply_to_message_id)

    # Deliver artifacts after the text — the chat reads the explanation first,
    # then gets the file.
    for artifact in result.artifacts:
        await send_artifact(update, artifact, reply_to_message_id=reply_to_message_id)

    if result.pending:
        # One card, one question: several waiting actions used to arrive as
        # several separate prompts, each with its own buttons.
        await reply_html(
            update,
            render_approvals(result.pending),
            reply_to_message_id=reply_to_message_id,
            reply_markup=approval_keyboard(result.pending),
        )

    if result.error and result.text:
        note = f"<i>note: {escape_html(result.error)}</i>"
        if result.tools_used:
            note += (
                f"\n<i>tools used: {escape_html(', '.join(dict.fromkeys(result.tools_used)))}</i>"
            )
        await reply(update, note, reply_to_message_id=reply_to_message_id)


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #


def _is_allowed(user: Any, config: Config, chat: Any = None) -> bool:
    """Whether *user* may talk to the bot in *chat*.

    Three ways in:

    1. the owner,
    2. a user id on ``bot.whitelisted_users``,
    3. anybody at all — in a group that is itself on ``bot.whitelisted_groups``.

    The third one is what the group whitelist is for: it names the rooms where
    the bot answers the *room* rather than one person. It grants nothing in a
    private chat, and nothing outside the whitelisted group.
    """
    owner = config.owner_id
    if owner is not None and user.id == owner:
        return True
    # Another bot account is never a member: bots do receive other bots'
    # messages in groups, so a bot added to a whitelisted room could otherwise
    # @mention this one and drive the whole agent loop. The bot's own messages
    # never arrive through getUpdates, so this only filters third-party bots.
    if getattr(user, "is_bot", False):
        return False
    if str(user.id) in config.bot.whitelisted_users:
        return True
    # A whitelisted group opens the bot to every member of that room.
    return _is_group(chat) and str(chat.id) in config.bot.whitelisted_groups


def _is_owner(user: Any, config: Config) -> bool:
    """Whether *user* is the owner (not just whitelisted)."""
    owner = config.owner_id
    return owner is not None and user.id == owner


def _toml_value(value: Any) -> str:
    """Serialize a value to TOML."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return f'"{value}"'


def _toml_key(key: Any) -> str:
    """Render a dict key so it round-trips as *that key*.

    A bare TOML key cannot contain a dot, and writing one bare would make the
    parser read it as a nested table — silently restructuring the file on the
    next load. Anything that is not a bare key is quoted instead.
    """
    text = str(key)
    if text and all(c.isascii() and (c.isalnum() or c in "_-") for c in text):
        return text
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _write_toml(f: Any, data: dict[str, Any], prefix: str = "") -> None:
    """Write a dict as TOML that ``tomllib`` reads back unchanged.

    Scalar keys are emitted before any table header (after a ``[table]`` line
    a bare key would be read as belonging to that table), and every key goes
    through :func:`_toml_key`, so a name containing a dot stays one key.
    """
    for key, value in data.items():
        if isinstance(value, dict):
            continue
        f.write(f"{_toml_key(key)} = {_toml_value(value)}\n")
    for key, value in data.items():
        if isinstance(value, dict):
            section = f"{prefix}{_toml_key(key)}"
            f.write(f"\n[{section}]\n")
            _write_toml(f, value, prefix=f"{section}.")


def build_handlers(config: Config) -> list[Any]:
    class AllowedFilter(filters.UpdateFilter):
        """Filter that checks the live config for authorisation.

        This admits *allowed* principals, not the owner: the owner, users on
        ``bot.whitelisted_users``, and every member of a whitelisted group (see
        :func:`_is_allowed`). The name says so on purpose. An earlier version
        called this ``OwnerFilter`` while returning ``_is_allowed``, which read
        as a much narrower gate than it was — and it is how the owner-only
        checks in this module were easy to miss.

        Owner-only handlers do *not* rely on this filter: it lets whitelisted
        principals through. They re-check :func:`_is_owner` inline, so the
        filter answers "may this person talk to the bot?" and the handler
        answers "may this person do *that*?".

        Must subclass :class:`telegram.ext.filters.UpdateFilter`, not
        ``BaseFilter``: ``BaseFilter.check_update`` only tests that the update
        *contains a message* and never calls ``filter()``, which would silently
        turn this gate into a no-op (every handler re-checks internally, so the
        damage is that ``on_stranger`` never fires and strangers walk into each
        handler before being rejected there).
        """

        def __init__(self, cfg: Config):
            super().__init__()
            self.cfg = cfg

        def filter(self, update: Update) -> bool:
            user = update.effective_user
            return user is not None and _is_allowed(user, self.cfg, update.effective_chat)

    allowed_filter = AllowedFilter(config)

    async def authorised(update: Update) -> bool:
        user = update.effective_user
        if user is not None and _is_allowed(user, config, update.effective_chat):
            return True
        await reply(update, NOT_AUTHORISED)
        log.warning(
            "rejected %s from user %s", update.effective_message and "message", user and user.id
        )
        return False

    def gated(handler):
        """Apply the group/mention gating to a command handler.

        Each command is wrapped so a group-chat message that is not addressed
        to the bot is dropped before the handler runs — and before the
        authorisation check, so an unaddressed command from a stranger stays
        silent instead of announcing the bot's existence in the room.
        """

        async def wrapper(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            if not _should_reply(update, context, config):
                return
            if not await authorised(update):
                return
            await handler(update, context)

        return wrapper

    def agent_of(context: ContextTypes.DEFAULT_TYPE) -> Agent:
        agent: Agent = context.application.bot_data["agent"]
        return agent

    def chat_of(update: Update) -> int | str:
        chat = update.effective_chat
        return chat.id if chat else 0

    def memory_of(update: Update, context: ContextTypes.DEFAULT_TYPE) -> MemoryFile:
        """The long-term memory scoped to the chat this update arrived in.

        A private chat resolves to that user's own memory file and a group to
        the group's — the same file the model's prompt and the `memory` tool
        use for this chat, so /memory, /remember and /forget act on exactly
        what the bot remembers *here*.
        """
        store: MemoryStore = context.application.bot_data["memory"]
        cfg: Config = context.application.bot_data.get("config", config)
        return store.get(cfg.memory_scope_of(chat_of(update) or None))

    def hooks_for(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        *,
        feed: StepFeed | None = None,
        reply_to_message_id: int | None = None,
    ) -> TurnHooks:
        """Wire one turn to the chat: mid-turn messages reply live, and the
        step feed (unless the owner turned traces off) grows above the answer.

        Built per turn because both close over *update* — the reply target —
        and because a turn that never touches a tool never creates a message.
        *feed* is passed back by a caller that also wants to close the note off
        when the turn pauses for approval (`run_agent` and `_resolve` do); a
        caller with no use for it lets this build one.
        """
        if feed is None and config.llm.show_reasoning:
            feed = StepFeed(context.bot, chat_of(update), reply_to=reply_to_message_id)

        async def _on_message(text: str) -> None:
            await reply(
                update,
                text,
                strict=True,
                reply_to_message_id=reply_to_message_id,
            )

        return TurnHooks(
            # strict: a failed live send must surface to the agent, which then
            # appends the message to TurnResult.messages so the turn-tail flush
            # in deliver() re-sends it. Without strict the error is swallowed
            # here and the message is lost.
            on_message=_on_message,
            on_step=feed.step if feed is not None else None,
        )

    def artifacts_of(context: ContextTypes.DEFAULT_TYPE) -> ArtifactStore:
        """The store that stages incoming document uploads."""
        store: ArtifactStore = context.application.bot_data["artifacts"]
        return store

    def history_of(context: ContextTypes.DEFAULT_TYPE) -> History:
        """The transcript store, for ``/context``."""
        store: History = context.application.bot_data["history"]
        return store

    # -- basic commands ---------------------------------------------------- #

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        name = escape_html(user.first_name) if user else "there"
        log.info("start from %s (%s)", name, user and user.id)
        await reply(update, f"hey {name}. i'm up.\n\n{HELP_TEXT}")

    async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """``/help`` is no longer the list — it points at ``/start`` instead.

        The command itself stays one hop wide on purpose: anyone who types it
        (muscle memory, an old message, a client with it in the menu) gets a
        one-line redirect rather than "i don't know /help".
        """
        if not await authorised(update):
            return
        await reply(update, "the list lives on <code>/start</code> — send that.")

    async def own_help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """The owner-only commands, for the owner only.

        Double-gated like ``/config`` and ``/env``: the handler filter admits
        owner *and* whitelisted users, so the explicit ``_is_owner`` check
        inside is what makes this owner-only. A whitelisted user in a shared
        group must not collect the backend's command inventory from a help
        text.
        """
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_SENSITIVE)
            return
        await reply(update, OWNER_HELP_TEXT)

    # -- memory ------------------------------------------------------------ #

    async def memory_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        memory = memory_of(update, context)
        memory.ensure_loaded()
        stats = memory.stats()
        # The chat view is a window onto the file, so it shows what the model
        # actually gets — including the part that did not fit, which is the one
        # worth knowing about.
        limit = agent_of(context).memory_limit(chat_of(update))
        size = memory.prompt_size(limit)
        body = memory.for_prompt(limit)
        lines = [
            f"<b>memory</b> — {stats['managed_count']} saved fact(s), {stats['chars']} chars",
            f"<code>{escape_html(stats['path'])}</code>",
        ]
        if size["over"]:
            lines.append(
                f"showing {size['sent_chars']:,} of {size['chars']:,} chars "
                f"(budget {limit:,}); {size['withheld']} on disk "
                f"but not being sent — raise <code>llm.max_memory_chars</code>"
            )
        lines += [
            "",
            sanitize_html(body),
            "",
            "add one with <code>/remember &lt;fact&gt;</code>, drop the newest with <code>/forget</code>.",
        ]
        await reply(update, "\n".join(lines))

    async def remember_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        fact = " ".join(context.args).strip() if context.args else ""
        if not fact:
            await reply(update, "usage: `/remember <fact>`")
            return
        # by="human": this fact was typed by a person, so it is injected as
        # ordinary memory rather than fenced as model-authored data. The model
        # writing memories through its own tool takes the other path.
        await reply(update, memory_of(update, context).remember(fact, source="chat", by="human"))

    async def forget_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_ACTION)
            return
        count = 1
        if context.args:
            try:
                count = max(1, int(context.args[0]))
            except ValueError:
                await reply(
                    update, "usage: <code>/forget [count]</code> — count has to be a number"
                )
                return
        removed = memory_of(update, context).forget(count)
        if not removed:
            await reply(update, "nothing to forget — there are no saved facts.")
            return
        listed = "\n".join(f"- {escape_html(item)}" for item in removed)
        await reply(update, f"forgot {len(removed)}:\n{listed}")

    # -- introspection ----------------------------------------------------- #

    async def personality_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Send PERSONALITY.md as one document, not a chain of chat messages.

        The file is the prompt, so the bytes are the honest answer to "what is
        my personality". A long file used to come back as several split
        messages that buried the chat; one attachment keeps the whole answer
        in a single item, whatever its length.
        """
        if not await authorised(update):
            return
        personality: Personality = context.application.bot_data["personality"]
        message = update.effective_message
        if message is None:
            return
        payload = io.BytesIO(personality.text.encode("utf-8"))
        caption = f"PERSONALITY.md — {len(personality.text):,} chars"
        try:
            await message.reply_document(
                document=payload,
                filename="PERSONALITY.md",
                caption=caption,
            )
        except (BadRequest, TelegramError) as exc:
            log.warning("could not send PERSONALITY.md as a document: %s", exc)
            await reply(
                update,
                f"couldn't attach PERSONALITY.md — it's on disk at "
                f"<code>{escape_html(str(personality.path))}</code>"
                f" ({len(personality.text):,} chars)",
            )

    async def reasoning_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Report the reasoning setup, and toggle the live step list.

        ``/reasoning`` with no argument only reports. ``on`` and ``off`` flip
        ``llm.show_reasoning`` for this process, which is the same scope as
        every other config change here: a restart restores config.toml, and that
        is the right time to make it stick. The thinking trace itself is never
        shown either way — the toggle only controls the step list above the
        answer (🧠 Thinking / 💻 Run Bash …).
        """
        if not await authorised(update):
            return
        llm = config.llm
        argument = context.args[0].strip().lower() if context.args else ""

        if argument in ("on", "off"):
            llm.show_reasoning = argument == "on"
            log.info("the step feed turned %s by chat %s", argument, chat_of(update))
        elif argument:
            await reply(update, "usage: <code>/reasoning</code> or <code>/reasoning on|off</code>")
            return

        effort = llm.effort_of() or "provider default"
        budget = (
            f"{llm.reasoning_tokens:,} tokens on top of {llm.max_tokens:,}"
            if llm.max_tokens > 0
            else "none — no output ceiling is sent, the provider decides"
        )
        await reply(
            update,
            "<b>reasoning</b>\n"
            f"model mode: {'on' if llm.reasoning else 'off'}\n"
            f"effort: {escape_html(effort)}\n"
            f"thinking budget: {escape_html(budget)}\n"
            f"temperature: {'omitted' if llm.reasoning and llm.temperature is not None else llm.temperature}\n"
            f"live steps in chat: {'on' if llm.show_reasoning else 'off'}"
            f" (the thinking trace itself is never shown)",
        )

    async def mode_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show or switch the permission mode.

        ``/mode`` reports; ``/mode <name>`` flips ``tools.mode`` for this
        process — the same scope as every other config change here: a restart
        returns to config.toml, or to ``LUMI__TOOLS__MODE`` when the
        environment (or .env) sets it, which is the right time to make a
        choice stick.
        Owner-only, because the mode is the dial on how much runs without a
        tap: ``accept-edits`` stops asking about file writes, ``bypass`` stops
        asking about everything short of the hard denies, ``bypass-sudo`` even
        lets sudo through. The hard denies (fork bomb, ``rm -rf /``, reverse
        shells, ...) survive every mode but bypass-sudo's lifted sudo rule —
        they are the guard against a hallucinated command, not an
        inconvenience tax.
        """
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_SENSITIVE)
            return
        argument = context.args[0].strip().lower() if context.args else ""
        if argument:
            if argument not in {mode.value for mode in MODES}:
                known = ", ".join(f"<code>{mode.value}</code>" for mode in MODES)
                await reply(
                    update, f"unknown mode <code>{escape_html(argument)}</code>.\nknown: {known}"
                )
                return
            config.tools.mode = argument
            log.info("permission mode set to %s by chat %s", argument, chat_of(update))

        descriptions = {
            "default": "creating runs, mutating asks, destroying refuses",
            "accept-edits": "file writes in the project run without asking; destructive commands still ask",
            "bypass": "nothing asks; the hard denies still refuse",
            "bypass-sudo": "bypass, plus sudo runs",
        }
        current = parse_mode(config.tools.mode)
        await reply(
            update,
            f"<b>mode</b>: <code>{current.value}</code> — {descriptions[current.value]}\n"
            f"switch: <code>/mode {' | '.join(mode.value for mode in MODES)}</code>\n"
            "(a restart returns to config.toml / <code>LUMI__TOOLS__MODE</code>)",
        )

    async def model_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Show, list, switch or reset this chat's model.

        ``/model`` reports; ``/model list`` shows the catalog's chat models;
        ``/model <id>`` switches this chat and persists the choice in
        data/chat-models.json, so a restart keeps it; ``/model default``
        returns to the configured model. Owner-only, like /mode: a switch
        points the chat at another endpoint with another key pool, and which
        keys get spent is not a room's decision.
        """
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_SENSITIVE)
            return
        agent = agent_of(context)
        chat_id = chat_of(update)
        # Joined, not the first token: an id is one string, and a model key
        # may itself carry a space. Extra words then fail resolution loudly
        # instead of being dropped silently.
        argument = " ".join(context.args).strip() if context.args else ""
        try:
            if argument.lower() == "list":
                listing = "\n".join(agent.model_list_lines(chat_id))
                await reply(update, f"<b>models</b>\n{sanitize_html(listing)}")
            elif argument.lower() in ("default", "reset"):
                agent.reset_model(chat_id)
                await reply(
                    update,
                    f"<b>model</b>: {sanitize_html(agent.model_report(chat_id))}\n"
                    "back to the configured default — this chat keeps it across restarts",
                )
            elif argument:
                model = agent.set_model(chat_id, argument)
                await reply(
                    update,
                    f"<b>model</b>: {sanitize_html(f'{model.label} ({model.id})')}\n"
                    f"endpoint: {sanitize_html(agent.model_endpoint_of(chat_id))}\n"
                    "persists for this chat · <code>/model list</code> shows the rest",
                )
            else:
                await reply(
                    update,
                    f"<b>model</b>: {sanitize_html(agent.model_report(chat_id))}\n"
                    "switch: <code>/model &lt;id&gt;</code> · list: <code>/model list</code>"
                    " · back: <code>/model default</code>",
                )
        except CatalogError as exc:
            await reply(update, sanitize_html(str(exc)))
        except OSError as exc:
            # set_model persists the switch before answering; a failing write
            # (read-only data dir, disk full) must reach the owner, not just
            # the error handler's log.
            log.warning("chat %s: /model switch could not be persisted: %s", chat_id, exc)
            await reply(update, sanitize_html(f"could not save the model choice: {exc}"))

    async def context_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """What the model is actually holding for this chat right now.

        A bot that forgets is hard to argue with, so the state behind that is
        inspectable: the window, the budget, how much of it is in use, and what
        has been condensed to make room. The record itself is quoted when there
        is one, because that text is now the only version of the old
        conversation the model has.
        """
        if not await authorised(update):
            return
        agent = agent_of(context)
        chat_id = chat_of(update)
        report = agent.context_report(chat_id)
        lines = ["<b>context</b>", *report.lines()]

        conv = agent.conversation_state(chat_id)
        if conv is not None and conv.summary:
            lines += ["", "<b>condensed record</b>", sanitize_html(conv.summary)]
        transcript = history_of(context).stats(chat_id)
        lines += [
            "",
            f"transcript: {truncate(str(transcript['path']), 60, '…')}"
            f" · {transcript['bytes']:,} bytes"
            + (" (replay reads the tail only)" if transcript["truncated"] else ""),
            f"in memory: {agent.conversations_in_memory()} chat(s),"
            f" each bounded by its {report.window:,}-token window",
        ]
        await reply(update, "\n".join(lines))

    async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """The one-glance view, in sections: process, model, this chat, tools, web.

        ``/context`` stays the deep dive (the full budget breakdown, the
        condensed record, the transcript path); this is the digest — one line
        per area, a pointer's depth. Tools that are off are named with the
        reason so the owner sees why without running ``/doctor`` first, and
        the key count is a count: the keys themselves are ``/env``'s secret.
        """
        if not await authorised(update):
            return
        agent = agent_of(context)
        uptime = time.monotonic() - STARTED
        lines = [
            "<b>status</b>",
            f"up {_humanize_uptime(uptime)} · v{__version__} · "
            f"mode <code>{parse_mode(config.tools.mode).value}</code>",
            "",
            "<b>model</b>",
            f"model: <code>{escape_html(config.llm.model_of())}</code>"
            f" · reasoning: {'on' if config.llm.reasoning else 'off'}"
            + (f" at {escape_html(config.llm.effort_of())}" if config.llm.reasoning else ""),
            f"endpoint: {escape_html(_redact_url(config.llm.base_url_of()))}"
            f" (from {escape_html(config.llm.where_from())})"
            f" · {len(config.llm.api_keys())} key(s), {escape_html(config.llm.strategy_of())}",
        ]
        vision = config.llm.vision_model_of()
        if vision:
            lines.append(f"vision: <code>{escape_html(vision)}</code> (photos)")
        # The file model never falls back to the chat model, so "unset" is
        # the honest state to show — not the model that would have been
        # wrongly sent.
        file_model = config.llm.file_model_of()
        lines.append(
            f"file model: <code>{escape_html(file_model)}</code> (scanned PDFs)"
            if file_model
            else "file model: unset — scanned PDFs are refused"
        )

        # The chat this was typed in — the same numbers /context expands.
        chat_id = chat_of(update)
        report = agent.context_report(chat_id)
        transcript = history_of(context).stats(chat_id)
        facts = len(memory_of(update, context).managed())
        lines += [
            "",
            "<b>this chat</b>",
            f"context: {report.tokens:,} / {report.budget:,} tokens ({report.fill:.0%})"
            f" · {report.messages} message(s)",
            f"memory: {facts} fact(s) · transcript {_human_bytes(transcript['bytes'])}"
            f" · {transcript['turns']} turn(s) on replay",
        ]
        if report.summarised or report.elided or report.dropped:
            lines.append(
                f"condensed: {report.summarised} summarised · {report.elided} elided"
                f" · {report.dropped} dropped"
            )
        if report.over_window:
            lines.append(
                "⚠ the system prompt and the newest turn alone exceed the window — "
                "raise llm.context_window or lower llm.context_keep_recent"
            )

        tools = agent.registry.all()
        off = [t for t in tools if not agent.registry.availability(t)[0]]
        lines += ["", "<b>tools</b>"]
        summary = f"{len(tools) - len(off)} on"
        if off:
            summary += f" · {len(off)} off"
        lines.append(f"tools: {summary}")
        if tools:
            lines.append(
                f"enabled: {escape_html(', '.join(t.name for t in tools if t not in off))}"
            )
        for tool in off:
            _, reason = agent.registry.availability(tool)
            lines.append(f"  <code>{tool.name}</code>: {escape_html(reason)}")

        web = agent.registry.get("web")
        status = getattr(web, "status_lines", None)
        if status is not None:
            lines += ["", "<b>web</b>"]
            lines.extend(escape_html(line) for line in status())

        # Process-wide state that is not the model's business: how many chats
        # the loop holds, and what is staged for delivery in the outbox.
        artifacts: ArtifactStore = context.application.bot_data["artifacts"]
        outbox_files, outbox_bytes = _outbox_stats(artifacts)
        lines += [
            "",
            "<b>process</b>",
            f"chats in memory: {agent.conversations_in_memory()}"
            f" · outbox: {outbox_files} file(s), {_human_bytes(outbox_bytes)}",
        ]
        await reply(update, "\n".join(lines))

    async def doctor_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        checks = run_checks(config, agent_of(context).registry)
        await reply(
            update, "<b>doctor</b>\n" + sanitize_html("\n".join(check.render() for check in checks))
        )

    async def mcp_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """``/mcp help`` · ``/mcp list`` · ``/mcp check <server>`` · ``/mcp auth <server>``
        · ``/mcp approve [name]`` · ``/mcp revoke <name>``.

        Owner-only on the same rule as ``/config`` and ``/env``: the body
        names the commands, URLs and variables the configured servers run with
        — backend inventory — and ``check`` spawns a process, which a
        whitelisted user in a shared group has no business starting.

        ``list`` reads the config files and touches no network; ``check`` is
        the one that connects, through :meth:`~lumi.tools.mcp.codemode.MCPTool.check`
        so stdio and remote servers are probed exactly the way the model's own
        calls reach them. ``auth`` is the OAuth login: owner-only for the same
        reason *and* because the tokens minted are the owner's own account.
        ``approve`` and ``revoke`` are the trust store's hands: an entry in the
        project ``.mcp.json`` — which a clone delivers as easily as the owner's
        own edit — spawns or dials nothing until approved here, so granting
        that is the owner's decision and nobody else's.
        """
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_SENSITIVE)
            return

        args = [part for part in context.args if part]
        sub = args[0].lower() if args else "help"
        if sub in {"help", "-h", "--help"}:
            await reply(update, MCP_HELP)
            return

        tool = agent_of(context).registry.get("mcp")
        if tool is None:
            await reply(
                update,
                "the <code>mcp</code> tool is switched off "
                "(<code>tools.enabled</code>), so there is nothing to show.",
            )
            return

        if sub == "list":
            if not tool.provider.servers():
                await reply(
                    update,
                    "no MCP servers are configured. add them to <code>.mcp.json</code> "
                    "(this project) or <code>~/.agents/mcp.json</code> (every project), "
                    "then run <code>/mcp list</code> again.",
                )
                return
            await reply(update, _render_mcp_list(tool))
            return

        if sub == "check":
            if len(args) < 2:
                await reply(update, f"{MCP_USAGE} — the name comes from <code>/mcp list</code>")
                return
            servers = tool.provider.servers()
            spec = next((s for s in servers if s.name == args[1]), None)
            if spec is None:
                names = ", ".join(escape_html(s.name) for s in servers) or "none"
                await reply(
                    update,
                    f"no server named <code>{escape_html(args[1])}</code>; configured: {names}",
                )
                return
            await reply(update, _render_mcp_check(await tool.check(spec), spec))
            return

        if sub == "auth":
            if len(args) < 2:
                await reply(update, f"{MCP_USAGE} — the name comes from <code>/mcp list</code>")
                return
            servers = tool.provider.servers()
            spec = next((s for s in servers if s.name == args[1]), None)
            if spec is None:
                names = ", ".join(escape_html(s.name) for s in servers) or "none"
                await reply(
                    update,
                    f"no server named <code>{escape_html(args[1])}</code>; configured: {names}",
                )
                return
            if spec.is_local:
                await reply(
                    update,
                    f"<code>{escape_html(spec.name)}</code> is a local stdio server — "
                    "oauth only applies to remote ones (a <code>url</code> entry).",
                )
                return
            if not spec.oauth:
                await reply(
                    update,
                    f"<code>{escape_html(spec.name)}</code> does not ask for oauth. to make "
                    f'it, add <code>"auth": "oauth"</code> to its entry in the config file.',
                )
                return
            await reply(
                update,
                f"starting the login for <b>{escape_html(spec.name)}</b> — "
                "the link follows in my next message; approve access in your browser.",
            )

            async def send_link(url: str) -> None:
                await reply(
                    update,
                    f"open this and approve <b>{escape_html(spec.name)}</b>'s access "
                    f"(the page confirms, then you can close it):\n{escape_html(url)}",
                )

            try:
                summary = await mcp_authorize_server(spec, config.root, on_redirect=send_link)
            except TimeoutError:
                # asyncio.timeout's own cancellation, not the server's word:
                # the owner never came back to the browser. Worth its own
                # sentence — the default rendering would be "TimeoutError: ".
                await reply(
                    update,
                    f"the login for <code>{escape_html(spec.name)}</code> timed out — the "
                    "link expired before the browser came back. run "
                    f"<code>/mcp auth {escape_html(spec.name)}</code> again when you are ready.",
                )
                return
            except Exception as exc:  # noqa: BLE001 - every failure is chat feedback
                await reply(
                    update,
                    f"the login for <code>{escape_html(spec.name)}</code> did not complete: "
                    f"<i>{escape_html(truncate(f'{type(exc).__name__}: {exc}', 300, ' …'))}</i>",
                )
                return
            scopes = escape_html(summary["scopes"]) if summary["scopes"] else "none named"
            fresh = "registered this bot as a new client; " if summary["registered"] else ""
            await reply(
                update,
                f"<b>{escape_html(spec.name)}</b> is authorized. {fresh}token stored under "
                f"<code>.mcp-tokens/</code> (never sent here), scopes: {scopes}. "
                f"<code>/mcp check {escape_html(spec.name)}</code> to confirm.",
            )
            return

        if sub in {"approve", "revoke"}:
            servers = tool.provider.servers()
            if sub == "approve" and len(args) < 2:
                # No name: show what is waiting, so the owner can decide from
                # the list without paging through config files first.
                pending = [s for s in servers if tool.provider._trust_refusal(s)]
                if not pending:
                    await reply(
                        update,
                        "nothing is waiting — every project server that can connect "
                        "is approved. <code>/mcp approve &lt;name&gt;</code> is only "
                        "needed after a new or edited entry in <code>.mcp.json</code>.",
                    )
                    return
                lines = [
                    "<b>mcp approve</b> — these entries in <code>.mcp.json</code> have "
                    "never been approved, and connect to nothing until they are:"
                ]
                for spec in pending:
                    lines.append(f"• <b>{escape_html(spec.name)}</b> — {_mcp_transport(spec)}")
                    if endpoint := _mcp_endpoint(spec):
                        lines.append(f"  {endpoint}")
                lines += [
                    "",
                    "read what each one runs or dials, then "
                    "<code>/mcp approve &lt;name&gt;</code> the ones you want.",
                ]
                await reply(update, "\n".join(lines))
                return
            if len(args) < 2:
                await reply(update, f"{MCP_USAGE} — the name comes from <code>/mcp list</code>")
                return
            spec = next((s for s in servers if s.name == args[1]), None)
            if spec is None:
                names = ", ".join(escape_html(s.name) for s in servers) or "none"
                await reply(
                    update,
                    f"no server named <code>{escape_html(args[1])}</code>; configured: {names}",
                )
                return
            if spec.origin != "project":
                await reply(
                    update,
                    f"<code>{escape_html(spec.name)}</code> comes from your user-level "
                    "<code>~/.agents/mcp.json</code> — you wrote that file yourself, so it "
                    "needs no approval.",
                )
                return
            if sub == "revoke":
                if tool.provider.trust.revoke(spec.name):
                    await reply(
                        update,
                        f"approval for <b>{escape_html(spec.name)}</b> withdrawn — it will not "
                        "connect again until you approve it. Any session still open closes "
                        f"when the config next changes; <code>/mcp check {escape_html(spec.name)}</code> now reports it as waiting.",
                    )
                else:
                    await reply(
                        update,
                        f"<code>{escape_html(spec.name)}</code> had no approval to withdraw — "
                        "it was already waiting for one.",
                    )
                return
            if not tool.provider._trust_refusal(spec):
                await reply(
                    update,
                    f"<b>{escape_html(spec.name)}</b> is already approved exactly as it stands "
                    "in the config. If you meant to re-check it, "
                    f"<code>/mcp check {escape_html(spec.name)}</code>.",
                )
                return
            # The one step that grants authority, so the reply restates what
            # was approved: approving a name means approving this command or
            # URL, and an edited entry asks again regardless.
            tool.provider.trust.approve(spec.name, spec.digest)
            await reply(
                update,
                f"<b>{escape_html(spec.name)}</b> is approved to connect:\n{_mcp_endpoint(spec)}\n\n"
                "editing its entry will ask again, and "
                f"<code>/mcp revoke {escape_html(spec.name)}</code> withdraws this. "
                f"<code>/mcp check {escape_html(spec.name)}</code> to try it now.",
            )
            return

        await reply(
            update,
            f"{MCP_USAGE} — i don't know <code>/mcp {escape_html(truncate(sub, 30))}</code>",
        )

    async def config_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Owner-only view of the resolved configuration.

        Shows what this process is actually running with — config.toml merged
        with config.local.toml and LUMI__ env overrides. Nothing here is secret
        (keys are ``/env``'s job), but it is owner-only anyway: a whitelisted
        user in a shared group does not need to see the endpoint or the layout.
        """
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_SENSITIVE)
            return
        await reply(update, _render_config(config, agent_of(context).memory_limit()))

    async def env_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Owner-only credential status, masked.

        Deliberately never prints a full key: the double gate (owner filter on
        the handler, explicit check inside) is the same defence as ``/own_help``,
        but the payload here would be credentials, so the values themselves are
        masked too. See :func:`_mask` for why.
        """
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_SENSITIVE)
            return
        await reply(update, _render_env(config))

    async def reload_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_ACTION)
            return
        notes = agent_of(context).reload()
        await reply(update, "reloaded:\n" + "\n".join(f"- {note}" for note in notes))

    async def reset_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_ACTION)
            return
        agent = agent_of(context)
        chat_id = chat_of(update)
        agent.reset(chat_id)
        context.bot_data.get("pending_reply_to", {}).pop(chat_id, None)
        context.bot_data.get("pending_askers", {}).pop(chat_id, None)
        context.bot_data.get("pending_feed", {}).pop(chat_id, None)
        history: History = context.application.bot_data["history"]
        if history.clear(chat_id):
            await reply(
                update,
                "cleared this conversation and its transcript. long-term memory is untouched.",
            )
        else:
            await reply(update, "cleared this conversation. long-term memory is untouched.")

    # -- approvals --------------------------------------------------------- #

    async def approve(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER_APPROVAL)
            return
        async with _chat_lock(context, chat_of(update)):
            await _resolve(update, context, approved=True)

    async def deny(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """``/deny``: the owner answers the oldest question, a whitelisted user
        withdraws the oldest of their own. ``_resolve`` tells the two apart, and
        does it under the chat lock so the decision is made on the same queue it
        acts on."""
        if not await authorised(update):
            return
        async with _chat_lock(context, chat_of(update)):
            await _resolve(update, context, approved=False)

    async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """The ✖ cancel button as text, for a client where it does not reach."""
        if not await authorised(update):
            return
        await _cancel_turn(update, context)

    # -- whitelist management (owner only) --------------------------------- #

    async def whitelist_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER)
            return
        lines = ["<b>whitelist</b>"]
        lines.append(f"owner: <code>{config.owner_id}</code>")
        lines.append("")
        lines.append("<b>whitelisted users:</b>")
        if config.bot.whitelisted_users:
            for uid in config.bot.whitelisted_users:
                lines.append(f"- <code>{escape_html(uid)}</code>")
        else:
            lines.append("- <i>(none)</i>")
        lines.append("")
        lines.append("<b>whitelisted groups:</b>")
        if config.bot.whitelisted_groups:
            for gid in config.bot.whitelisted_groups:
                lines.append(f"- <code>{escape_html(gid)}</code>")
        else:
            lines.append("- <i>(none)</i>")
        await reply(update, "\n".join(lines))

    async def whitelist_add_user(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER)
            return
        if not context.args:
            await reply(update, "usage: <code>/whitelist_add_user &lt;id&gt;</code>")
            return
        new_id = context.args[0].strip()
        try:
            int(new_id)
        except ValueError:
            await reply(update, f"<code>{escape_html(new_id)}</code> is not a valid id")
            return
        if new_id not in config.bot.whitelisted_users:
            config.bot.whitelisted_users.append(new_id)
            _save_whitelist(config)
            await reply(update, f"added <code>{escape_html(new_id)}</code> to the user whitelist.")
        else:
            await reply(update, f"<code>{escape_html(new_id)}</code> is already whitelisted.")

    async def whitelist_remove_user(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER)
            return
        if not context.args:
            await reply(update, "usage: <code>/whitelist_remove_user &lt;id&gt;</code>")
            return
        remove_id = context.args[0].strip()
        if remove_id in config.bot.whitelisted_users:
            config.bot.whitelisted_users.remove(remove_id)
            _save_whitelist(config)
            await reply(
                update, f"removed <code>{escape_html(remove_id)}</code> from the user whitelist."
            )
        else:
            await reply(
                update, f"<code>{escape_html(remove_id)}</code> is not in the user whitelist."
            )

    async def whitelist_add_group(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER)
            return
        if not context.args:
            await reply(update, "usage: <code>/whitelist_add_group &lt;id&gt;</code>")
            return
        new_id = context.args[0].strip()
        try:
            int(new_id)
        except ValueError:
            await reply(update, f"<code>{escape_html(new_id)}</code> is not a valid id")
            return
        if new_id not in config.bot.whitelisted_groups:
            config.bot.whitelisted_groups.append(new_id)
            _save_whitelist(config)
            await reply(update, f"added <code>{escape_html(new_id)}</code> to the group whitelist.")
        else:
            await reply(update, f"<code>{escape_html(new_id)}</code> is already whitelisted.")

    async def whitelist_remove_group(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not await authorised(update):
            return
        user = update.effective_user
        if user is None or not _is_owner(user, config):
            await reply(update, NOT_OWNER)
            return
        if not context.args:
            await reply(update, "usage: <code>/whitelist_remove_group &lt;id&gt;</code>")
            return
        remove_id = context.args[0].strip()
        if remove_id in config.bot.whitelisted_groups:
            config.bot.whitelisted_groups.remove(remove_id)
            _save_whitelist(config)
            await reply(
                update, f"removed <code>{escape_html(remove_id)}</code> from the group whitelist."
            )
        else:
            await reply(
                update, f"<code>{escape_html(remove_id)}</code> is not in the group whitelist."
            )

    async def _cancel_turn(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Stop the turn this chat is running — the note's ✖ cancel, tapped or typed.

        The tap arrives while the turn's own handler is still awaiting the
        model, so the work is a task in ``bot_data`` and cancelling that task is
        all this does. Taking the task out of the registry first is also how the
        turn tells an owner's cancel from the process shutting down; the
        teardown — sealing dangling tool calls, closing the note, telling the
        chat — happens in ``_run_turn``, where the turn's state lives.

        The owner may stop any turn. Anyone else may stop only one they asked
        for — ``turn_askers`` holds, beside the task, who that is — so the
        registry is read before anything is popped: a refused tap must leave the
        running turn registered.
        """
        chat_id = chat_of(update)
        query = update.callback_query
        running: dict[Any, asyncio.Task[Any]] = context.bot_data.get("running_turns", {})
        turn = running.get(chat_id)
        if turn is None or turn.done():
            # A button tap answers on the button; /cancel answers in the chat.
            if query is None:
                await reply(update, "nothing is running here.")
            else:
                await _toast(query, "nothing is running here", show_alert=True)
            return
        user = update.effective_user
        askers: frozenset[int] = context.bot_data.get("turn_askers", {}).get(chat_id, frozenset())
        if user is None or not (_is_owner(user, config) or user.id in askers):
            if query is None:
                await reply(update, NOT_ASKER_CANCEL_TURN)
            else:
                await _toast(query, NOT_ASKER_CANCEL_TURN, show_alert=True)
            return
        running.pop(chat_id, None)
        turn.cancel()
        if query is not None:
            await _toast(query, "cancelling…")
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await turn

    async def button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return
        user = update.effective_user
        if user is None or not _is_allowed(user, config, update.effective_chat):
            await _toast(query, "not authorised", show_alert=True)
            return
        data = query.data or ""
        if data == CB_CANCEL:
            # Stopping a turn is checked inside _cancel_turn: the owner, or
            # whoever asked for the turn that is running.
            await _cancel_turn(update, context)
            return
        # ``_is_allowed`` decides who may *talk* to the bot (whitelisted users
        # and every member of a whitelisted group included). Running an action
        # is a separate, owner-reserved decision, so ``run`` re-checks
        # ``_is_owner`` — otherwise the confirm tap gives no separation of duty
        # at all. Cancelling is not reserved: whoever asked for an action may
        # take it back, and _resolve decides who that was.
        approved = data.startswith(CB_OK)
        action_id = data[len(CB_OK) :] if approved else data[len(CB_NO) :]
        if not action_id:
            await _toast(query, "malformed button", show_alert=True)
            return
        note = "ok"
        if not _is_owner(user, config):
            if approved:
                await _toast(query, NOT_OWNER_APPROVAL, show_alert=True)
                return
            # Decided here, before the tap is answered: Telegram answers a
            # callback once, so a refusal sent after "ok" is never shown. This
            # is the snapshot; _resolve re-checks it under the chat lock, on
            # the queue it actually acts on.
            chat_id = chat_of(update)
            live = agent_of(context).conversation_state(chat_id)
            pending = live.pending if live is not None else []
            mine = _withdrawable(
                pending,
                context.bot_data.get("pending_askers", {}).get(chat_id, {}),
                user.id,
                action_id,
            )
            # Only what is still waiting can be refused. A card keeps its
            # buttons after one of its actions was settled by command, and on
            # that stale button its own asker has nothing to be refused.
            waiting = pending if action_id == CB_ALL else [a for a in pending if a.id == action_id]
            if waiting and not mine:
                await _toast(query, NOT_ASKER_CANCEL, show_alert=True)
                return
            if action_id == CB_ALL and len(mine) < len(pending):
                # ``cancel all`` from someone with one action on a card holding
                # another person's: theirs go, the rest stay on the card.
                note = "cancelled the ones you asked for"
        await _toast(query, note)
        async with _chat_lock(context, chat_of(update)):
            await _resolve(update, context, approved=approved, action_id=action_id)

    # -- the main text path ------------------------------------------------ #

    async def fetch_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str | None:
        """Download the largest photo size and return it as base64.

        Telegram sends one message per resolution; the last entry is the
        biggest. Returns None (after explaining itself) if the download fails,
        so a bad image never turns into a model call with a broken payload.
        """
        message = update.effective_message
        if message is None or not message.photo:
            return None
        try:
            file = await context.bot.get_file(message.photo[-1].file_id)
            buffer = await file.download_as_bytearray()
        except (TelegramError, BadRequest, OSError) as exc:
            log.warning("could not download photo: %s", exc)
            await reply(update, "i couldn't download that image — try sending it again.")
            return None
        return base64.b64encode(bytes(buffer)).decode("ascii")

    async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None or not message.text:
            return
        if not _should_reply(update, context, config):
            # The bot stays silent; the room does not. Keep what it said so
            # `more_context` can show the model a conversation it was never
            # addressed in (see lumi.chatlog).
            _record_room(update)
            return
        if not await authorised(update):
            return
        await run_agent(update, context, message.text)

    async def on_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """An incoming file: store it in the project, then let the model at it.

        Documents arrive through the non-text handler (a document with a caption
        has ``text`` unset, so it never reaches ``on_text`` — the caption rides
        along in ``message.caption``). The file lands under
        ``workspace/uploads/<chat_id>/`` and the model gets a prompt naming the
        path and the file's facts, so it can read, rename, summarise or process
        it like any other project file.
        """
        message = update.effective_message
        if message is None or message.document is None:
            return
        chat_id = chat_of(update)

        try:
            file = await context.bot.get_file(message.document.file_id)
            buffer = await file.download_as_bytearray()
        except (TelegramError, BadRequest, OSError) as exc:
            log.warning("could not download document: %s", exc)
            await reply(update, "i couldn't download that file — try sending it again.")
            return

        store = artifacts_of(context)
        name = message.document.file_name or "upload.bin"
        try:
            artifact = store.ingest(bytes(buffer), name, chat_id, config.root)
        except ArtifactError as exc:
            await reply(update, f"i can't take that file: {escape_html(str(exc))}")
            return
        except OSError as exc:
            log.warning("could not store document %s: %s", name, exc)
            await reply(update, "i couldn't store that file — check the logs.")
            return

        log.info("document %s (%d bytes) stored for chat %s", artifact.path, artifact.size, chat_id)
        await reply(
            update, f"📎 saved <code>{escape_html(artifact.path)}</code> ({artifact.size:,} bytes)"
        )

        caption = (message.caption or "").strip()
        prompt = (
            f"[The owner sent a file: {artifact.path} ({artifact.size} bytes, {artifact.mime}). "
            "It is in the project; read it with the `files` tool before acting on it. "
            "For a PDF, the `ocr` tool extracts its text (scanned pages included)."
            f"]\n\n{caption or 'What is this file, and what should I do with it?'}"
        )
        await run_agent(update, context, prompt)

    async def on_non_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.effective_message
        if message is None:
            return
        if _is_service_message(message):
            # "X added the bot to the group", "Y left", "the chat was renamed":
            # Telegram service notices. Nothing was said to the bot and there
            # is nothing to answer — the bot stays silent instead of replying
            # "i read text and images only" to its own arrival.
            log.debug("ignoring a service message in chat %s", chat_of(update))
            return
        if not _should_reply(update, context, config):
            # Same as on_text: a dropped message is the only kind worth
            # logging — anything the bot answers is already in its history.
            _record_room(update)
            await _record_room_media(update, context)
            return
        if not await authorised(update):
            return

        # A document (with or without a caption): store it in the project so
        # the model can work on it like any other file, then hand the model a
        # prompt that says where it landed.
        if message.document:
            await on_document(update, context)
            return

        # A photo: use the caption if present, otherwise ask the obvious question.
        if message.photo:
            image_b64 = await fetch_photo(update, context)
            if image_b64 is None:
                return
            prompt = (message.caption or "").strip() or "what's in this image?"
            await run_agent(update, context, prompt, image_b64=image_b64)
            return

        await reply(update, "i read text and images only — send a message or a photo.")

    async def on_unknown_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _should_reply(update, context, config):
            return
        if not await authorised(update):
            return
        message = update.effective_message
        text = (message.text if message else "") or ""
        # context.args is None when a command was sent with no arguments, so the
        # name has to come from the text itself.
        command = text.split(maxsplit=1)[0] if text.strip() else "that"
        await reply(
            update,
            f"i don't know <code>{escape_html(command)}</code>. try /start for what i can do.",
        )

    async def on_stranger(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Anyone who is not allowed gets one clear sentence and nothing else.

        Deliberately does not enumerate tools, models, or the filesystem: a
        stranger should not be able to learn what this bot can reach.

        In a group the sentence is only for a message that was *addressed* to
        the bot. Answering a stranger's ordinary chatter would make the bot
        interrupt every conversation in the room and announce that it is
        there — the opposite of "only reply when mentioned".
        """
        if _is_group(update.effective_chat) and not _is_addressed(update, context):
            # A stranger talking to the room, not to the bot. Silent, but not
            # invisible: it goes to the log `more_context` reads.
            _record_room(update)
            await _record_room_media(update, context)
            log.debug(
                "ignoring an unaddressed group message from user %s",
                update.effective_user and update.effective_user.id,
            )
            return
        log.warning(
            "rejected a message from non-owner %s",
            update.effective_user and update.effective_user.id,
        )
        await reply(update, NOT_AUTHORISED)

    async def on_my_chat_member(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """The bot was added to — or removed from — a chat. Say nothing.

        Telegram reports the bot's own membership change, and the room shows a
        service message for it as well. Neither is a question, so the bot
        stays silent: no greeting, no error, nothing in the chat. The event is
        only written to the log, where the operator can see who added it.
        """
        member = update.my_chat_member
        if member is None:
            return
        log.info(
            "membership in chat %s changed: %s -> %s (by user %s)",
            member.chat.id,
            member.old_chat_member.status,
            member.new_chat_member.status,
            member.from_user.id if member.from_user else "?",
        )

    # -- shared runners ---------------------------------------------------- #

    async def _run_turn(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        chat_id: int | str,
        work: Any,
        feed: StepFeed | None,
        askers: frozenset[int],
    ) -> tuple[bool, Any]:
        """Run one agent coroutine with the note's cancel button able to stop it.

        *askers* is who the turn is for: the user whose message started it, or
        — when an approval resumed it — everyone who asked for the actions the
        approval answered. ``✖ cancel`` checks a non-owner's tap against it.

        Returns ``(cancelled, result)``. A cancelled turn is already torn down
        here — dangling tool calls sealed, note closed, chat told — so the
        caller must deliver nothing. Any other exception is the caller's.
        """
        agent = agent_of(context)
        turn = asyncio.create_task(work)
        running: dict[Any, asyncio.Task[Any]] = context.bot_data.setdefault("running_turns", {})
        running[chat_id] = turn
        turn_askers: dict[Any, frozenset[int]] = context.bot_data.setdefault("turn_askers", {})
        turn_askers[chat_id] = askers

        async def stop() -> None:
            """Cancel the work and wait until it has actually stopped.

            Cancelling this wrapper only abandons the ``await`` below; the
            model call would keep running — and keep running tools — behind a
            chat that has been told it was cancelled. Waiting for it also keeps
            the seal below honest: sealing while the work is mid-tool would
            erase the answer it is about to write.
            """
            turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await turn

        try:
            return False, await turn
        except asyncio.CancelledError:
            await stop()
            # The cancel tap takes the turn out of the registry before it
            # cancels; still being in it means the process is going down, so
            # let the cancellation through instead of talking to a dying bot.
            if running.get(chat_id) is turn:
                raise
            agent.seal_dangling_tool_calls(chat_id)
            if feed is not None:
                await feed.cancelled()
            await reply(update, "✖ cancelled")
            return True, None
        finally:
            # Only ever remove this turn's own entries: a cancel has usually
            # taken the task already, and a stale pop must not unsaddle a later
            # turn.
            if running.get(chat_id) is turn:
                running.pop(chat_id, None)
            if turn_askers.get(chat_id) is askers:
                turn_askers.pop(chat_id, None)

    async def run_agent(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        text: str,
        *,
        image_b64: str | None = None,
        image_mime: str = "image/jpeg",
    ) -> None:
        agent = agent_of(context)
        chat_id = chat_of(update)
        user = update.effective_user
        # Who the turn is for: the sender. It is what ✖ cancel will hold a
        # non-owner's tap against, and what every action the turn raises is
        # credited to, so they can withdraw what they asked for.
        askers = frozenset({user.id}) if user is not None else frozenset()
        # In a room the note replies to the asker's message, the way the answer
        # under it does, so it is plain whose request it belongs to.
        feed = (
            StepFeed(context.bot, chat_id, reply_to=_reply_target(update))
            if config.llm.show_reasoning
            else None
        )
        hooks = hooks_for(update, context, feed=feed)
        # If this message is a reply, the message it quotes goes in front of
        # the text — see _quoted_prefix: it is the only place that quote can
        # still be recovered, and without it "try this" has no referent. Media
        # in the chain is fetched, described or transcribed first, so a photo
        # in the quote is content the model can see, not "(a photo with no
        # text)".
        text = _quoted_prefix(update.effective_message, await _chain_media(update, context)) + text

        def file_raised() -> None:
            """File what this turn raised, before the chat is let go.

            All three per-action maps are reconciled against what is actually
            still waiting: what survivors were filed with is kept, and the
            actions this turn raised are filed with this turn's thread, sender
            and step note. So _resolve annotates the note of the request it
            answers — never the note of a later request paused in the same
            room — and the sender is who may withdraw the action. Only what
            this turn raised is written, so a tail of an earlier turn that is
            still closing its note cannot be mixed up with it.
            """
            still_pending = {action.id for action in agent.conversation(chat_id).pending}
            for registry in ("pending_reply_to", "pending_askers", "pending_feed"):
                _forget_resolved(context.bot_data.get(registry, {}), chat_id, still_pending)
            if not result.pending:
                return
            if update.effective_message is not None:
                _record_raised(
                    context.bot_data.setdefault("pending_reply_to", {}),
                    chat_id,
                    result.pending,
                    before,
                    update.effective_message.message_id,
                )
            _record_raised(
                context.bot_data.setdefault("pending_askers", {}),
                chat_id,
                result.pending,
                before,
                askers,
            )
            if feed is not None:
                _record_raised(
                    context.bot_data.setdefault("pending_feed", {}),
                    chat_id,
                    result.pending,
                    before,
                    feed,
                )

        async with _chat_lock(context, chat_id), _Typing(context.bot, chat_id):
            # What was already waiting when this turn starts. It has to be read
            # here, under the chat lock: a message that queued behind a running
            # turn would otherwise snapshot the queue as it stood on arrival,
            # before that turn paused, and file the action it raised in between
            # as this turn's own — under this sender's name.
            live = agent.conversation_state(chat_id)
            before = {action.id: action for action in live.pending} if live is not None else {}
            try:
                cancelled, result = await _run_turn(
                    update,
                    context,
                    chat_id,
                    agent.handle(
                        chat_id,
                        text,
                        image_b64=image_b64,
                        image_mime=image_mime,
                        hooks=hooks,
                    ),
                    feed,
                    askers,
                )
                if cancelled:
                    return
            except Exception as exc:  # noqa: BLE001 - a crash must not kill the bot
                log.exception("agent turn failed")
                await reply(update, f"i broke on that: {format_error(exc)}")
                if feed is not None:
                    await feed.finish()
                return
            # Still under the lock, so the chat is never let go with an action
            # waiting that is not filed yet. Closing the note and posting the
            # card take two round trips to Telegram; a /deny or /approve typed
            # in that time would otherwise find nothing of the asker's, and
            # resume the turn as nobody's.
            file_raised()
        await _settle_feed(feed, result)
        await deliver(update, result, config)

    async def _resolve(
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        *,
        approved: bool,
        action_id: str | None = None,
    ) -> None:
        agent = agent_of(context)
        chat_id = chat_of(update)
        user = update.effective_user
        asker_map: dict[int | str, dict[str, frozenset[int]]] = context.bot_data.get(
            "pending_askers", {}
        )
        chat_askers = asker_map.get(chat_id, {})
        pending = agent.conversation(chat_id).pending
        # The owner answers any of it: ``None`` is /approve and /deny (the
        # oldest question), CB_ALL is the card's bulk row, which answers
        # everything still on it, and a single id is one button. Anyone else
        # may only cancel — never run — and only what they asked for, so their
        # request is narrowed to that or to nothing. Decided under the chat
        # lock (the callers hold it), on the queue settled below.
        by_asker = False
        if approved or (user is not None and _is_owner(user, config)):
            if action_id is None or action_id == CB_ALL:
                if not pending:
                    await reply(update, "nothing is waiting for approval.")
                    return
                action_ids = (
                    [action.id for action in pending] if action_id == CB_ALL else [pending[0].id]
                )
            else:
                action_ids = [action_id]
        else:
            by_asker = True
            action_ids = _withdrawable(pending, chat_askers, getattr(user, "id", None), action_id)
            if not action_ids:
                await reply(update, NOTHING_OF_YOURS)
                return
        before = {action.id: action for action in pending}
        # The continuation serves the actions just answered, so it belongs to
        # everyone who asked for them: each can still stop it with ✖ cancel,
        # and whatever it raises anew is credited to them.
        askers = frozenset().union(*(chat_askers.get(aid, frozenset()) for aid in action_ids))

        reply_origins: dict[int | str, dict[str, int]] = context.bot_data.get(
            "pending_reply_to", {}
        )
        chat_origins = reply_origins.get(chat_id, {})
        reply_to_message_id = next(
            (chat_origins[aid] for aid in action_ids if aid in chat_origins), None
        )

        outcome_suffix = "(approved)" if approved else "(canceled)"

        # The notes the paused turns left for these actions, if they left any.
        # Keyed by action rather than by chat: another member's turn may have
        # paused in the same room since, and writing this decision onto *their*
        # note would say their request was the one answered. Each note takes its
        # own request's outcome; the first carries the continuation's steps.
        pending_feeds: dict[Any, dict[str, StepFeed]] = context.bot_data.get("pending_feed", {})
        chat_feeds = pending_feeds.get(chat_id, {})
        notes = [chat_feeds.pop(aid) for aid in action_ids if aid in chat_feeds]
        # None is taken with the step list off. The owner asked not to see
        # steps; the continuation used to go on drawing into the paused note
        # regardless, ✖ button included.
        feed: StepFeed | None = notes[0] if notes and config.llm.show_reasoning else None

        if feed is not None:
            # Annotate the step that triggered the prompt with the decision,
            # then keep using the same message below.
            for note in notes:
                await note.mark_outcome(outcome_suffix)
        elif config.llm.show_reasoning:
            # No stashed note (e.g. /approve typed without a prior inline turn,
            # or a request that ran with the step list off): start a fresh step
            # message for the continuation, on the thread the answers go out
            # on — the requester's original message.
            feed = StepFeed(context.bot, chat_id, reply_to=reply_to_message_id)

        # Remove the buttons from the approval card and replace it with a
        # one-line status so it is clear the decision was recorded.
        if update.callback_query is not None:
            with contextlib.suppress(BadRequest, TelegramError):
                label = "✅ approved" if approved else "❌ canceled"
                await update.callback_query.edit_message_text(label, parse_mode=ParseMode.HTML)

        async with _Typing(context.bot, chat_id):
            try:
                cancelled, result = await _run_turn(
                    update,
                    context,
                    chat_id,
                    agent.resolve_all(
                        chat_id,
                        action_ids,
                        approved,
                        declined_by_asker=by_asker,
                        hooks=hooks_for(
                            update,
                            context,
                            feed=feed,
                            reply_to_message_id=reply_to_message_id,
                        ),
                    ),
                    feed,
                    askers,
                )
                if cancelled:
                    return
            except Exception as exc:  # noqa: BLE001 - a crash must not kill the bot
                log.exception("resolving approval failed")
                await reply(
                    update,
                    f"i broke on that: {format_error(exc)}",
                    reply_to_message_id=reply_to_message_id,
                )
                # The continuation is over however it ended; its note must not
                # go on offering to stop a turn that is no longer running.
                if feed is not None:
                    await feed.finish()
                return

        remaining_ids = {action.id for action in agent.conversation(chat_id).pending}
        for aid in action_ids:
            if aid not in remaining_ids:
                chat_origins.pop(aid, None)
                chat_askers.pop(aid, None)
        if reply_to_message_id is not None:
            # What the continuation raised goes out on the same thread. Only
            # what it raised: a request still waiting from someone else keeps
            # its own, even if the turn that paused on it has not finished
            # filing it yet.
            _record_raised(reply_origins, chat_id, result.pending, before, reply_to_message_id)
        if not chat_origins:
            reply_origins.pop(chat_id, None)
        if result.pending:
            # Raised by the continuation: its askers' and its note. Survivors
            # from earlier requests keep theirs (_record_raised compares the
            # objects), so a note is only ever continued for what it reports.
            _record_raised(
                context.bot_data.setdefault("pending_askers", {}),
                chat_id,
                result.pending,
                before,
                askers,
            )
            if feed is not None:
                _record_raised(
                    context.bot_data.setdefault("pending_feed", {}),
                    chat_id,
                    result.pending,
                    before,
                    feed,
                )

        await _settle_feed(feed, result)

        if update.callback_query is not None:
            await _refresh_approvals(update.callback_query, agent, chat_id, result)
        await deliver(
            update,
            result,
            config,
            reply_to_message_id=reply_to_message_id,
        )

    # -- whitelist persistence --------------------------------------------- #

    def _save_whitelist(cfg: Config) -> None:
        """Persist the whitelist to data/whitelist.json.

        Uses a dedicated JSON file rather than rewriting ``config.local.toml``
        to avoid corrupting the user's personal config with a hand-rolled TOML
        writer that cannot round-trip all value types.
        """
        path = cfg.root / "data" / "whitelist.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "whitelisted_users": cfg.bot.whitelisted_users,
            "whitelisted_groups": cfg.bot.whitelisted_groups,
        }
        # Atomic write: a crash mid-write must not truncate the whitelist,
        # or a revocation would silently revert at the next load.
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def _load_whitelist(cfg: Config) -> None:
        """Load the whitelist from data/whitelist.json into the config.

        Called during ``build_handlers`` so that whitelist changes take effect
        immediately without requiring a process restart.
        """
        path = cfg.root / "data" / "whitelist.json"
        if not path.is_file():
            return
        try:
            with path.open("r") as f:
                data = json.load(f)
            # Only accept a list of scalars: ``str(user.id) in <str>`` would
            # otherwise be a substring test, so a crafted file could admit
            # unintended ids.
            for key in ("whitelisted_users", "whitelisted_groups"):
                value = data.get(key, [])
                if not isinstance(value, list):
                    log.warning("whitelist key %s is not a list; ignoring", key)
                    continue
                setattr(cfg.bot, key, [str(item) for item in value])
        except Exception:
            log.warning("could not read whitelist file %s", path, exc_info=True)

    # -- assembly ---------------------------------------------------------- #

    _load_whitelist(config)

    return [
        # Commands, all before the catch-all text handler. Every command is
        # wrapped in ``gated`` so the group/mention rule applies uniformly: in a
        # group, only addressed commands run. ``allowed_filter`` admits
        # whitelisted principals as well as the owner, so each handler decides
        # for itself whether the caller needs to be the owner.
        CommandHandler("start", gated(start), filters=allowed_filter),
        # /help used to be the command list; it now points at /start.
        CommandHandler("help", gated(help_command), filters=allowed_filter),
        CommandHandler("memory", gated(memory_command), filters=allowed_filter),
        CommandHandler("remember", gated(remember_command), filters=allowed_filter),
        CommandHandler("forget", gated(forget_command), filters=allowed_filter),
        CommandHandler("personality", gated(personality_command), filters=allowed_filter),
        CommandHandler("reasoning", gated(reasoning_command), filters=allowed_filter),
        CommandHandler("mode", gated(mode_command), filters=allowed_filter),
        CommandHandler("model", gated(model_command), filters=allowed_filter),
        CommandHandler("context", gated(context_command), filters=allowed_filter),
        CommandHandler("status", gated(status_command), filters=allowed_filter),
        CommandHandler("doctor", gated(doctor_command), filters=allowed_filter),
        CommandHandler("mcp", gated(mcp_command), filters=allowed_filter),
        # Owner only, checked inside each handler on top of the filter: these
        # expose the backend (endpoint, layout, credential inventory).
        # Owner-only help: the backend commands, for the owner alone.
        # ``/own-help`` is also accepted, but only via a regex match below:
        # Telegram commands allow letters, digits and underscores only
        # (clients autocomplete ``/own_help``), and PTB's CommandHandler
        # rejects a hyphen outright with a ValueError at build time.
        CommandHandler("own_help", gated(own_help_command), filters=allowed_filter),
        MessageHandler(
            callback=gated(own_help_command),
            filters=filters.Regex(r"^/own-help(?:\s|$|@)") & allowed_filter,
        ),
        CommandHandler("config", gated(config_command), filters=allowed_filter),
        CommandHandler("env", gated(env_command), filters=allowed_filter),
        CommandHandler("reload", gated(reload_command), filters=allowed_filter),
        CommandHandler("reset", gated(reset_command), filters=allowed_filter),
        # Approvals: running a waiting action is owner only (checked inside
        # each handler and in ``button``), unlike the whitelisted-principal
        # commands. Cancelling one is not — whoever asked may withdraw their
        # own, which ``_resolve`` decides per action.
        CommandHandler(["approve", "yes", "y"], gated(approve), filters=allowed_filter),
        CommandHandler(["deny", "no", "n"], gated(deny), filters=allowed_filter),
        # /cancel is the steps note's ✖ cancel button in words, the way
        # /approve and /deny are the approval card's buttons in words. It
        # stops the owner's turn, or the sender's own (_cancel_turn).
        CommandHandler("cancel", gated(cancel_command), filters=allowed_filter),
        # Whitelist management — owner only (checked inside each handler).
        CommandHandler("whitelist", gated(whitelist_command), filters=allowed_filter),
        CommandHandler("whitelist_add_user", gated(whitelist_add_user), filters=allowed_filter),
        CommandHandler(
            "whitelist_remove_user", gated(whitelist_remove_user), filters=allowed_filter
        ),
        CommandHandler("whitelist_add_group", gated(whitelist_add_group), filters=allowed_filter),
        CommandHandler(
            "whitelist_remove_group", gated(whitelist_remove_group), filters=allowed_filter
        ),
        # Inline buttons: the approval Confirm/Cancel pair. Taps are never
        # messages in a group, so the mention rule does not apply, and
        # ``button`` checks the sender itself.
        # (CallbackQueryHandler takes a ``pattern``, not ``filters``, in v22.)
        CallbackQueryHandler(button),
        # The bot's own membership changes ("the bot was added to this group").
        # Handled so the event is logged instead of falling through to a
        # handler that would answer it — the bot stays silent on arrival.
        ChatMemberHandler(on_my_chat_member),
        # Keyword arguments on purpose: MessageHandler's parameter order changed
        # between python-telegram-bot v20 and v22, and the keyword form is stable.
        # UpdateType.MESSAGE keeps edits out: without it an edited message is
        # delivered again (effective_message is the edited one) and the agent
        # would run a whole second turn nobody asked for. Channel posts are
        # dropped with it — they have no effective_user, so every one of them
        # would otherwise end up in on_stranger posting NOT_AUTHORISED into
        # the channel.
        MessageHandler(
            callback=on_text,
            filters=filters.UpdateType.MESSAGE & filters.TEXT & ~filters.COMMAND & allowed_filter,
        ),
        MessageHandler(
            callback=on_non_text,
            filters=filters.UpdateType.MESSAGE & ~filters.TEXT & ~filters.COMMAND & allowed_filter,
        ),
        # An unrecognised command from the owner still deserves an answer.
        MessageHandler(
            callback=on_unknown_command,
            filters=filters.UpdateType.MESSAGE & filters.COMMAND & allowed_filter,
        ),
        # Everyone else. Last, so an owner's message is never caught here.
        MessageHandler(callback=on_stranger, filters=filters.UpdateType.MESSAGE & ~allowed_filter),
    ]


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #

STARTED = time.monotonic()


def _apply_network_settings(builder: ApplicationBuilder, config: Config) -> None:
    """Apply the network settings from ``[bot]`` to *builder*.

    The connect timeout is deliberately generous: the first thing PTB does is a
    TCP connect to api.telegram.org, and on a slow or censored network the
    library default of 5s is not enough for even that handshake — the bot then
    dies in bootstrap before printing a single line. Skipped entirely when a
    test injected its own Bot object, because the request objects were already
    built and there is nothing to tune.
    """
    if config.bot.proxy_url:
        builder.proxy(config.bot.proxy_url).get_updates_proxy(config.bot.proxy_url)
    builder.connect_timeout(config.bot.connect_timeout)
    builder.get_updates_connect_timeout(config.bot.connect_timeout)
    builder.get_updates_connection_pool_size(GET_UPDATES_POOL_SIZE)


def build_application(
    config: Config, agent: Agent | None = None, *, bot: Any = None
) -> Application:
    """Assemble the python-telegram-bot Application.

    *bot* is an injection point for tests: pass a Bot subclass that records what
    it was asked to send. When omitted, a real bot is built from the token.
    """
    token = config.telegram_token
    if bot is None and not token:
        raise ConfigError("TELEGRAM_BOT_TOKEN is not set. Add it to .env and try again.")

    problems = validate(config)
    if problems:
        log.error("configuration problems:\n  - %s", "\n  - ".join(problems))

    # The room log is a process-wide singleton, so its size is applied here —
    # before the agent (and with it ``more_context``) is built, so the tool's
    # offset/limit caps match the log the bot will actually fill.
    CHATLOG.set_maxlen(config.bot.chatlog_max_messages)

    store = agent.memory if agent else config.build_memory_store()
    personality = agent.personality if agent else Personality.load(config.personality_file)
    history = agent.history if agent else History(config.history_dir)

    builder: ApplicationBuilder = (
        Application.builder().bot(bot) if bot is not None else Application.builder().token(token)
    )
    if bot is None:
        # A test-injected Bot was already built with its own request objects;
        # the builder's request settings only apply to a bot built here.
        _apply_network_settings(builder, config)
    # Updates are processed concurrently on purpose: a turn awaits the model for
    # as long as it takes, and the cancel button on its step note has to reach
    # the bot in the meantime. Turns stay one-per-chat (``_chat_lock``), so the
    # only thing this buys is a message or a tap being processed while another
    # update is still in flight.
    application = (
        builder.concurrent_updates(True).post_init(_post_init).post_shutdown(_post_shutdown).build()
    )

    application.bot_data["config"] = config
    application.bot_data["memory"] = store
    application.bot_data["personality"] = personality
    application.bot_data["history"] = history
    application.bot_data["artifacts"] = ArtifactStore(
        config.root,
        max_bytes=max(1, config.bot.max_upload_mb) * 1024 * 1024,
        group_retention_days=config.bot.group_upload_retention_days,
        personal_retention_days=config.bot.personal_upload_retention_days,
    )
    application.bot_data["agent"] = agent or Agent(config, personality, store, history)

    for handler in build_handlers(config):
        application.add_handler(handler)
    application.add_error_handler(_error_handler)

    return application


def stop_signal_handler(
    application: Application, force_exit: Callable[[], None]
) -> Callable[[], None]:
    """The callback installed for SIGINT/SIGTERM: stop cleanly, or die on demand.

    PTB's own stop handling raises ``SystemExit`` inside the event loop. That
    works exactly once: a second press lands mid-cleanup — inside
    ``run_until_complete(updater.stop())`` — and aborts the graceful chain, so
    ``post_shutdown`` never runs and the process leaves a traceback behind. It
    also offers no escape from the wait itself: while a turn is in flight
    (an LLM call retrying through its backoff, a slow search), the first
    ctrl-c looks like the bot ignored it.

    This handler replaces PTB's: the first signal stops the loop cleanly (the
    graceful chain in :meth:`Application.run_polling` then drains whatever is
    in flight), and a second one — the user has said "now" twice — exits the
    process immediately. When the application is not running yet (a signal
    during bootstrap), it raises :exc:`KeyboardInterrupt`, which PTB's
    ``__run`` handles the same as its own ``SystemExit``.
    """
    stopping = False

    def handler() -> None:
        nonlocal stopping
        if application.running:
            if stopping:
                log.warning("second stop signal — exiting immediately")
                force_exit()
                return
            stopping = True
            log.info("stop signal — finishing in-flight work; send it again to stop now")
            application.stop_running()
        else:
            raise KeyboardInterrupt

    return handler


def _install_stop_handlers(application: Application) -> None:
    """Wire :func:`stop_signal_handler` to SIGINT/SIGTERM on the running loop.

    Best effort: an event loop without ``add_signal_handler`` (Windows'
    ProactorEventLoop) keeps PTB's default handling — the KeyboardInterrupt
    path still shuts down gracefully there, just without the force-exit
    escape.
    """
    try:
        loop = asyncio.get_running_loop()
        handler = stop_signal_handler(application, lambda: os._exit(130))
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, handler)
    except (NotImplementedError, RuntimeError):
        log.debug("no signal handler support on this loop; using PTB's default stop handling")


async def _periodic_upload_cleanup(application: Application) -> None:
    """Periodically purge uploads in group/channel and personal folders older than retention limits."""
    while True:
        try:
            await asyncio.sleep(UPLOAD_CLEANUP_INTERVAL)
            config: Config = application.bot_data.get("config")
            store: ArtifactStore = application.bot_data.get("artifacts")
            if (
                config
                and store
                and (
                    config.bot.group_upload_retention_days > 0
                    or config.bot.personal_upload_retention_days > 0
                )
            ):
                deleted = store.cleanup_old_uploads(
                    config.root,
                    group_days=config.bot.group_upload_retention_days,
                    personal_days=config.bot.personal_upload_retention_days,
                )
                if deleted:
                    log.info(
                        "periodic cleanup: auto-deleted %d expired upload(s)",
                        len(deleted),
                    )
        except asyncio.CancelledError:
            break
        except Exception as exc:  # noqa: BLE001
            log.warning("error during periodic upload cleanup: %s", exc)


async def _post_init(application: Application) -> None:
    config: Config = application.bot_data["config"]
    agent: Agent = application.bot_data["agent"]
    _install_stop_handlers(application)
    me = await application.bot.get_me()
    log.info("telegram: @%s (%s) ready", me.username, me.id)
    log.info("model: %s via %s", config.llm.model_of(), _redact_url(config.llm.base_url_of()))
    log.info("tools: %s", ", ".join(agent.registry.names()) or "none")
    log.info("memory: %s", agent.memory.stats())
    if config.bot.startup_chat_id:
        try:
            await application.bot.send_message(
                chat_id=int(config.bot.startup_chat_id),
                text=f"lumi is up on {platform_line()} as @{me.username}.",
            )
        except (TelegramError, ValueError) as exc:
            log.warning("could not send the startup ping: %s", exc)

    # Prune expired group/channel and personal uploads on startup and start periodic cleanup.
    store: ArtifactStore = application.bot_data["artifacts"]
    deleted = store.cleanup_old_uploads(
        config.root,
        group_days=config.bot.group_upload_retention_days,
        personal_days=config.bot.personal_upload_retention_days,
    )
    if deleted:
        log.info("startup cleanup: auto-deleted %d expired upload(s)", len(deleted))

    if config.bot.group_upload_retention_days > 0 or config.bot.personal_upload_retention_days > 0:
        application.bot_data["upload_cleanup_task"] = asyncio.create_task(
            _periodic_upload_cleanup(application)
        )


async def _post_shutdown(application: Application) -> None:
    cleanup_task: asyncio.Task[None] | None = application.bot_data.get("upload_cleanup_task")
    if cleanup_task is not None:
        cleanup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup_task
    agent: Agent | None = application.bot_data.get("agent")
    if agent is not None:
        # Cached HTTP clients (context7) close here rather than being left to
        # the GC; the registry swallows per-tool failures, and shutdown is
        # best-effort on this path anyway.
        await agent.registry.aclose()
    log.info("shutting down")


async def _error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.error("unhandled error while processing an update", exc_info=context.error)


def run(config: Config) -> None:
    """Start long polling. Blocks until interrupted.

    Bootstrap retries follow PTB's contract: the counter counts consecutive
    failures and the loop aborts on the first success, so a bot that got online
    once has no residual budget to lose. ``-1`` means retry startup forever —
    matching the polling loop's own unlimited retries once the bot is up — so
    the process waits out an outage instead of exiting while the owner sleeps.

    Stopping is PTB's graceful chain (drain the polling loop, stop handlers,
    ``post_shutdown``), triggered by the first SIGINT/SIGTERM via the handler
    :func:`_post_init` installs; a second signal exits immediately. No cleanup
    is done here: ``run_polling`` owns the whole shutdown, and an extra
    ``application.shutdown()`` on this side would only ever be a coroutine
    nobody awaited.
    """
    application = build_application(config)
    retries = config.bot.bootstrap_retries
    log.info(
        "polling for updates — ctrl-c to stop (connect timeout %ss, %s bootstrap attempt(s)%s)",
        config.bot.connect_timeout,
        "unlimited" if retries < 0 else f"up to {retries + 1}",
        f" via {config.bot.proxy_url}" if config.bot.proxy_url else "",
    )
    application.run_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
        close_loop=False,
        # PTB's default is 0: one TCP connect failure to api.telegram.org
        # aborts the whole startup. -1 keeps retrying startup forever,
        # matching the polling loop's own unlimited retries once running.
        bootstrap_retries=retries,
    )


__all__ = ["build_application", "build_handlers", "run", "reply", "deliver", "HELP_TEXT"]

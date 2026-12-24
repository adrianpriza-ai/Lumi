"""The Telegram layer, end to end.

A fake Bot records what would have been sent, and the scripted LLM stands in for
the model. That makes it possible to assert on the whole path: a message arrives,
is authorised, reaches the agent, and comes back as Telegram messages — including
the Confirm/Cancel keyboard for a risky command.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
import tomllib
from datetime import UTC, datetime
from typing import Any

import pytest
from conftest import FakeLLM, backdate, make_reply, make_store
from telegram import Bot, Chat, InaccessibleMessage, Message, TextQuote, Update, User
from telegram.error import BadRequest, TelegramError

from lumi import __version__
from lumi.agent import APPROVAL_TTL_SECONDS, Agent
from lumi.bot import (
    CB_CANCEL,
    CB_NO,
    CB_OK,
    StepFeed,
    _quoted_prefix,
    _write_toml,
    build_application,
    build_handlers,
    stop_signal_handler,
)
from lumi.chatlog import CHATLOG, CHATLOG_MAXLEN
from lumi.memory import History
from lumi.personality import Personality
from lumi.tools import build_registry

CHAT = 42
OWNER = 42
STRANGER = 999
#: Two members of a whitelisted group — distinct people, so a test can check
#: that one of them cannot cancel what the other asked for.
MEMBER = 777
OTHER_MEMBER = 888


class _FakeFile:
    """A minimal file object that supports download_as_bytearray."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    async def download_as_bytearray(self, **kwargs: Any) -> bytearray:
        return bytearray(self._data)


class FakeBot(Bot):
    """A real Bot with the network stubbed out, recording what it was asked to send.

    TelegramObject freezes attribute assignment once constructed, so the record
    lists are private with read-only properties in front of them.
    """

    def __init__(self) -> None:
        self._sent: list[dict[str, Any]] = []
        self._edits: list[dict[str, Any]] = []
        self._toasts: list[dict[str, Any]] = []
        self._actions: list[tuple[Any, ...]] = []
        self._markup_edits: list[dict[str, Any]] = []
        super().__init__(token="123456:TESTTOKENFORLUMI")

    @property
    def sent(self) -> list[dict[str, Any]]:
        return self._sent

    @property
    def edits(self) -> list[dict[str, Any]]:
        return self._edits

    @property
    def toasts(self) -> list[dict[str, Any]]:
        """Every callback-query answer, i.e. what the button reported back."""
        return self._toasts

    @property
    def actions(self) -> list[tuple[Any, ...]]:
        return self._actions

    @property
    def markup_edits(self) -> list[dict[str, Any]]:
        """Every keyboard removal — how the step note drops its cancel button."""
        return self._markup_edits

    async def initialize(self) -> Bot:
        # Skip the real get_me round trip that Bot.initialize() performs, but set
        # the same cache it would so `bot.bot` / `bot.id` keep working.
        self._initialized = True
        self._bot_user = await self.get_me()
        return self

    async def get_me(self) -> User:
        return User(id=12345, is_bot=True, first_name="Lumi", username="lumi_test_bot")

    async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
        self._sent.append({"chat_id": chat_id, "text": text, **kwargs})
        # A real Bot returns the sent Message; the step feed needs its id to
        # edit in place, so the stub has to hand one back too.
        message = Message(
            message_id=len(self._sent),
            date=datetime.now(UTC),
            chat=Chat(id=chat_id, type="private"),
            text=text,
        )
        message.set_bot(self)
        return message

    async def edit_message_text(self, text: str, **kwargs: Any) -> Any:
        self._edits.append({"text": text, **kwargs})
        return None

    async def answer_callback_query(self, *args: Any, **kwargs: Any) -> bool:
        self._toasts.append({"args": args, **kwargs})
        return True

    async def edit_message_reply_markup(
        self, chat_id: Any = None, message_id: Any = None, **kwargs: Any
    ) -> bool:
        """Record the keyboard removal; there is no message to hand back."""
        self._markup_edits.append({"chat_id": chat_id, "message_id": message_id, **kwargs})
        return True

    async def send_chat_action(self, chat_id: Any, action: Any, **kwargs: Any) -> bool:
        self._actions.append((chat_id, action))
        return True

    async def get_file(self, file_id: str, **kwargs: Any) -> Any:
        return _FakeFile(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    async def send_document(self, chat_id: Any, document: Any = None, **kwargs: Any) -> Any:
        """Record a document send; read the payload if it is a real file handle."""
        payload = None
        if hasattr(document, "read"):
            payload = document.read()
            document.seek(0) if hasattr(document, "seek") else None
        elif isinstance(document, bytes):
            payload = document
        self._sent.append({"chat_id": chat_id, "document": payload, **kwargs})
        return None

    async def send_photo(self, chat_id: Any, photo: Any = None, **kwargs: Any) -> Any:
        """Record a photo send, the same way send_document records a document."""
        payload = None
        if hasattr(photo, "read"):
            payload = photo.read()
            photo.seek(0) if hasattr(photo, "seek") else None
        elif isinstance(photo, bytes):
            payload = photo
        self._sent.append({"chat_id": chat_id, "photo": payload, **kwargs})
        return None


class StaleToastBot(FakeBot):
    """A FakeBot whose callback toasts always fail the way Telegram's do.

    Telegram expires callback queries quickly, and PTB processes updates
    sequentially, so a tap that queues behind a long agent turn can be answered
    late: ``query.answer()`` then raises ``BadRequest: Query is too old and
    response timeout expired...``. The follow-up (approval resolve, message
    edit) does not depend on the toast, so it must happen anyway.
    """

    async def answer_callback_query(self, *args: Any, **kwargs: Any) -> bool:
        from telegram.error import BadRequest

        raise BadRequest("Query is too old and response timeout expired or query id is invalid")


class FlakySendBot(FakeBot):
    """A FakeBot whose first send of a marked message fails like a transient
    Telegram error, then succeeds — a retryable outage, not a dead chat.

    The regression this exists for: the live ``on_message`` hook swallowed
    ``TelegramError`` inside ``reply()``, so a failed live send disappeared
    before the agent's ``TurnResult.messages`` fallback could see it. With
    strict delivery the failure surfaces, the agent keeps the message, and the
    turn-tail flush retries it.
    """

    def __init__(self, needle: str) -> None:
        super().__init__()
        self._needle = needle
        self._failed = False

    async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
        if not self._failed and self._needle in text:
            self._failed = True
            raise TelegramError("simulate: Telegram hiccup")
        return await super().send_message(chat_id, text, **kwargs)


class DeadBot(FakeBot):
    """A FakeBot where every send fails — the chat is unreachable."""

    async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
        raise TelegramError("chat is gone")


class VanishedMessageBot(FakeBot):
    """A FakeBot that refuses to reply to a message, the way Telegram does once
    it has been deleted — and sends a plain message fine."""

    async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
        if "reply_to_message_id" in kwargs:
            raise BadRequest("Bad Request: message to be replied not found")
        return await super().send_message(chat_id, text, **kwargs)


class HeldEditBot(FakeBot):
    """A FakeBot whose first edit hangs until released — a slow Telegram.

    ``held`` is set once an edit is waiting; setting ``release`` lets it and
    every later edit through.
    """

    def __init__(self) -> None:
        # Before the Bot constructor: TelegramObject freezes public attributes.
        self._held = asyncio.Event()
        self._release = asyncio.Event()
        super().__init__()

    @property
    def held(self) -> asyncio.Event:
        return self._held

    @property
    def release(self) -> asyncio.Event:
        return self._release

    async def edit_message_text(self, text: str, **kwargs: Any) -> Any:
        if not self._held.is_set():
            self._held.set()
            await self._release.wait()
        return await super().edit_message_text(text, **kwargs)


def make_update(
    bot: Bot,
    text: str | None = None,
    *,
    chat_id: int = CHAT,
    user_id: int = OWNER,
    message_id: int = 1,
    chat_type: str = "private",
    chat_username: str = "lab_group",
    entities: list[dict[str, Any]] | None = None,
    reply_to_message: dict[str, Any] | None = None,
) -> Update:
    message: dict[str, Any] = {
        "message_id": message_id,
        "date": int(time.time()),
        "chat": {"id": chat_id, "type": chat_type, "title": "Lab"},
        "from": {"id": user_id, "is_bot": False, "first_name": "Owner", "username": "owner"},
    }
    if text is not None:
        message["text"] = text
        # Real Telegram always sends a bot_command entity alongside the text, and
        # filters.COMMAND keys off the entity, not off the leading slash. Without
        # it every command would fall through to the catch-all text handler.
        if text.startswith("/") and entities is None:
            command = text.split(maxsplit=1)[0]
            message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(command)}]
        if entities is not None:
            message["entities"] = entities
    if reply_to_message is not None:
        message["reply_to_message"] = reply_to_message
    return Update.de_json({"update_id": message_id, "message": message}, bot)


def make_document_update(
    bot: Bot,
    *,
    caption: str | None = None,
    chat_id: int = CHAT,
    chat_type: str = "private",
    user_id: int = OWNER,
    file_name: str = "notes.txt",
    file_size: int = 11,
) -> Update:
    """An update carrying a document message (with or without a caption)."""
    message: dict[str, Any] = {
        "message_id": 5,
        "date": int(time.time()),
        "chat": {"id": chat_id, "type": chat_type, "title": "Lab"},
        "from": {"id": user_id, "is_bot": False, "first_name": "Owner", "username": "owner"},
        "document": {
            "file_id": "doc1",
            "file_unique_id": "du1",
            "file_name": file_name,
            "mime_type": "text/plain",
            "file_size": file_size,
        },
    }
    if caption is not None:
        message["caption"] = caption
    return Update.de_json({"update_id": 5, "message": message}, bot)


def make_callback(
    bot: Bot, data: str, *, chat_id: int = CHAT, user_id: int = OWNER, chat_type: str = "private"
) -> Update:
    """An update for a tapped inline button.

    ``chat_type`` matters for authorisation: ``_is_allowed`` admits *any* member
    of a whitelisted group, but only when the callback's chat really is a group
    — a tap defaulting to "private" would silently never exercise that path.
    """
    return Update.de_json(
        {
            "update_id": 1,
            "callback_query": {
                "id": "q1",
                "from": {"id": user_id, "is_bot": False, "first_name": "Owner"},
                "chat_instance": "ci",
                "data": data,
                "message": {
                    "message_id": 7,
                    "date": int(time.time()),
                    "chat": {"id": chat_id, "type": chat_type},
                    "text": "stub",
                },
            },
        },
        bot,
    )


def build(config, replies, bot: FakeBot | None = None) -> tuple[Any, FakeBot, Agent]:
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM(replies),
    )
    if bot is None:
        bot = FakeBot()
    application = build_application(config, agent, bot=bot)
    return application, bot, agent


async def send(config, replies, text: str, **kwargs) -> tuple[FakeBot, Agent]:
    application, bot, agent = build(config, replies)
    await application.initialize()
    try:
        await application.process_update(make_update(bot, text, **kwargs))
    finally:
        await application.shutdown()
    return bot, agent


def texts(bot: FakeBot) -> str:
    return "\n".join(message["text"] for message in bot.sent if "text" in message)


def approvals(bot: FakeBot) -> list[dict[str, Any]]:
    """The messages carrying an approval card's keyboard.

    The live step note carries a button of its own now (its ✖ cancel), so "the
    keyboard" in an approval test means the card with the lock header — the
    step note is never what those tests are asking about.
    """
    return [
        message
        for message in bot.sent
        if message.get("reply_markup") and "🔐" in message.get("text", "")
    ]


def prompts(agent: Agent) -> str:
    """Every message the agent handed the model, flattened for assertions."""
    return "\n".join(
        str(message.get("content", "")) for call in agent.llm.calls for message in call
    )


def documents(bot: FakeBot) -> list[dict[str, Any]]:
    """Every document the bot tried to send (payload bytes recorded)."""
    return [message for message in bot.sent if "document" in message]


def photos(bot: FakeBot) -> list[dict[str, Any]]:
    """Every photo the bot tried to send (payload bytes recorded)."""
    return [message for message in bot.sent if "photo" in message]


def toast_texts(bot: FakeBot) -> str:
    """Every answer a button tap got. PTB forwards the toast text as a keyword,
    not a positional arg."""
    return " ".join(
        str(toast["args"][0]) if toast["args"] else str(toast.get("text", ""))
        for toast in bot.toasts
    )


def step_notes(bot: FakeBot) -> list[tuple[int, dict[str, Any]]]:
    """Every step note the bot sent, each with the message id it was given.

    An approval card carries buttons too, so the notes are the keyboard
    messages that are not cards. The id is the note's 1-based place in the
    record — the number :class:`FakeBot` stamps on it when sending.
    """
    return [
        (index, message)
        for index, message in enumerate(bot.sent, 1)
        if message.get("reply_markup") and "🔐" not in message.get("text", "")
    ]


def edits_to(bot: FakeBot, message_id: int) -> list[str]:
    """Every text the bot edited into *message_id*, in order."""
    return [edit["text"] for edit in bot.edits if edit.get("message_id") == message_id]


def quotes(message: dict[str, Any]) -> int | None:
    """The message a sent message replies to, in either form the fake records.

    A message the bot threads by hand carries ``reply_to_message_id``; one it
    sends through the library's reply shortcut carries the library's own
    ``reply_parameters`` instead.
    """
    reply_parameters = message.get("reply_parameters")
    if reply_parameters is not None:
        return reply_parameters.message_id
    return message.get("reply_to_message_id")


@pytest.fixture(autouse=True)
def empty_room():
    """The room log is process-wide; every test starts with it empty.

    ``build_application`` also resizes it from ``bot.chatlog_max_messages``, so
    the fixture restores the default size as well — otherwise one test's
    larger log would leak into every test after it.
    """
    CHATLOG.clear()
    CHATLOG.set_maxlen(CHATLOG_MAXLEN)
    yield
    CHATLOG.clear()
    CHATLOG.set_maxlen(CHATLOG_MAXLEN)


# --------------------------------------------------------------------------- #
# owner gating
# --------------------------------------------------------------------------- #


async def test_stranger_is_rejected(config) -> None:
    bot, _ = await send(config, [make_reply("should never be sent")], "hi", user_id=STRANGER)
    assert "not whitelisted" in texts(bot).lower()
    assert "should never be sent" not in texts(bot)


async def test_owner_is_allowed(config) -> None:
    bot, _ = await send(config, [make_reply("hello owner")], "hi", user_id=OWNER)
    assert "hello owner" in texts(bot)


async def test_owner_filter_blocks_before_the_agent(config) -> None:
    """A stranger must not even cost a model call."""
    _, agent = await send(config, [make_reply("nope")], "hi", user_id=STRANGER)
    assert agent.llm.calls == []


async def test_commands_are_invisible_to_strangers(config) -> None:
    bot, _ = await send(config, [], "/status", user_id=STRANGER)
    assert "not whitelisted" in texts(bot).lower()


def test_the_handler_gate_is_a_live_view_of_the_whitelist(config) -> None:
    """The filter in front of every handler must read the *live* config.

    A snapshot of the id list taken when handlers were built kept rejecting a
    user added via ``/whitelist_add_user`` until the process restarted. Every
    handler also re-checks internally, which hides a gate that never runs at
    all — so the gate itself has to be asserted, not inferred from replies.
    """
    from telegram.ext import MessageHandler

    handlers = build_handlers(config)
    text_gate = next(
        h
        for h in handlers
        if isinstance(h, MessageHandler) and getattr(h.callback, "__name__", "") == "on_text"
    )
    stranger_gate = next(
        h
        for h in handlers
        if isinstance(h, MessageHandler) and getattr(h.callback, "__name__", "") == "on_stranger"
    )
    bot = FakeBot()

    # Owner passes, a stranger does not — and the stranger routes to on_stranger.
    assert text_gate.filters.check_update(make_update(bot, "hi", user_id=OWNER))
    assert not text_gate.filters.check_update(make_update(bot, "hi", user_id=STRANGER))
    assert stranger_gate.filters.check_update(make_update(bot, "hi", user_id=STRANGER))
    assert not stranger_gate.filters.check_update(make_update(bot, "hi", user_id=OWNER))

    # A user added *after* the handlers were built must pass without a restart.
    config.bot.whitelisted_users.append("777")
    assert text_gate.filters.check_update(make_update(bot, "hi", user_id=777))
    assert not stranger_gate.filters.check_update(make_update(bot, "hi", user_id=777))


# --------------------------------------------------------------------------- #
# conversation
# --------------------------------------------------------------------------- #


async def test_plain_text_gets_a_reply(config) -> None:
    bot, _ = await send(config, [make_reply("the answer is 42")], "what is the answer?")
    assert "the answer is 42" in texts(bot)


async def test_start_greets_without_the_backend_details(config) -> None:
    """``/start`` is a glance: greeting + commands — no model or tool dump."""
    bot, _ = await send(config, [], "/start")
    body = texts(bot)
    assert "i'm up" in body
    assert "/memory" in body
    assert "test-model" not in body  # the model line is gone
    assert "run_shell" not in body  # so is the tool inventory


async def test_start_lists_the_commands(config) -> None:
    bot, _ = await send(config, [], "/start")
    body = texts(bot)
    for command in ("/memory", "/doctor", "/status"):
        assert command in body
    for gone in ("/run", "/search", "/fetch", "/ask", "/tools", "/help"):
        assert gone not in body
    # Owner commands live behind /own_help, not in the greeting.
    assert "/config" not in body
    assert "/whitelist" not in body
    for owner_only in ("/forget", "/reload", "/reset"):
        assert owner_only not in body


async def test_start_advertises_the_approval_flow(config) -> None:
    bot, _ = await send(config, [], "/start")
    assert "confirmation" in texts(bot).lower()


async def test_help_points_at_start(config) -> None:
    """/help is no longer the list — it redirects instead of erroring."""
    bot, _ = await send(config, [], "/help")
    body = texts(bot)
    assert "/start" in body
    assert "/config" not in body  # it is not the old dump


async def test_long_answer_is_split(config) -> None:
    long_text = "word " * 3000  # comfortably over 4096 characters
    assert len(long_text) > 4096
    bot, _ = await send(config, [make_reply(long_text)], "say a lot")
    assert len(bot.sent) > 1
    assert all(len(message["text"]) <= 4096 for message in bot.sent)


async def test_typing_indicator_is_sent(config) -> None:
    bot, _ = await send(config, [make_reply("done")], "hi")
    assert bot.actions, "the bot should show as typing while the agent works"


# --------------------------------------------------------------------------- #
# removed commands (they fall through to the unknown-command reply)
# --------------------------------------------------------------------------- #


async def test_removed_commands_are_gone(config) -> None:
    """``/run``, ``/search``, ``/fetch``, ``/ask`` and ``/tools`` no longer
    exist: each gets the unknown-command reply pointing at ``/start``, and no
    model call is made along the way."""
    for command in (
        "/run echo hi",
        "/search python",
        "/fetch https://example.com",
        "/ask what is the answer",
        "/tools",
    ):
        bot, agent = await send(config, [], command)
        body = texts(bot)
        assert "don't know" in body, command
        assert "/start" in body, command
        assert agent.llm.calls == [], command


# --------------------------------------------------------------------------- #
# approvals
# --------------------------------------------------------------------------- #


async def test_risky_command_renders_a_keyboard(config) -> None:
    bot, _ = await send(
        config,
        [make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})])],
        "clean up the workspace",
    )
    body = texts(bot)
    assert "needs your approval" in body
    assert "rm -rf workspace/tmp" in body

    keyboards = [m["reply_markup"] for m in approvals(bot)]
    assert keyboards, "an approval prompt must carry inline buttons"
    inline = keyboards[0].inline_keyboard
    assert len(inline[0]) == 2
    labels = [button.text for button in inline[0]]
    assert labels == ["run it", "cancel"]


async def test_approval_button_data_is_well_formed(config) -> None:
    bot, _ = await send(
        config,
        [make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})])],
        "clean up the workspace",
    )
    keyboard = approvals(bot)[0]["reply_markup"]
    approve, cancel = keyboard.inline_keyboard[0]
    assert approve.callback_data.startswith(CB_OK)
    assert cancel.callback_data.startswith(CB_NO)
    assert len(approve.callback_data) <= 64  # Telegram's hard limit
    assert len(cancel.callback_data) <= 64


async def test_several_approvals_share_one_card(config) -> None:
    """Two risky calls in one reply are one question, not two prompts.

    Each pending action used to get its own message — two "needs your
    approval" blocks, two keyboards, reading like two unrelated requests.
    """
    bot, _ = await send(
        config,
        [
            make_reply(
                "",
                [
                    ("c1", "run_shell", {"command": "rm -rf workspace/tmp"}),
                    ("c2", "run_shell", {"command": "chmod -R 700 workspace/out"}),
                ],
            )
        ],
        "clean up and lock down",
    )

    cards = approvals(bot)
    assert len(cards) == 1, "both actions belong on one card"
    body = cards[0]["text"]
    assert "2 actions need your approval" in body
    assert "1." in body and "2." in body
    assert "rm -rf workspace/tmp" in body and "chmod -R 700 workspace/out" in body

    rows = cards[0]["reply_markup"].inline_keyboard
    assert [[button.text for button in row] for row in rows] == [
        ["run 1", "cancel 1"],
        ["run 2", "cancel 2"],
        ["run all", "cancel all"],
    ]


async def test_run_all_approves_the_whole_card_in_one_turn(config) -> None:
    """``run all`` answers every action first, then asks the model once."""
    first = config.shell_cwd / "one.txt"
    second = config.shell_cwd / "two.txt"
    first.write_text("x", encoding="utf-8")
    second.write_text("y", encoding="utf-8")

    application, bot, agent = build(
        config,
        [
            make_reply(
                "",
                [
                    ("c1", "run_shell", {"command": f"rm {first}"}),
                    ("c2", "run_shell", {"command": f"rm {second}"}),
                ],
            ),
            make_reply("both gone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean both up"))
        card = approvals(bot)[0]
        run_all = card["reply_markup"].inline_keyboard[-1][0]
        assert run_all.text == "run all"
        await application.process_update(make_callback(bot, run_all.callback_data))
    finally:
        await application.shutdown()

    assert not agent.conversation(CHAT).pending, "the whole card was answered"
    assert not first.exists() and not second.exists()
    assert "both gone" in texts(bot)


async def test_cancel_all_declines_the_whole_card_at_once(config) -> None:
    """One refusal note, not the same note once per action."""
    first = config.shell_cwd / "one.txt"
    second = config.shell_cwd / "two.txt"
    first.write_text("x", encoding="utf-8")
    second.write_text("y", encoding="utf-8")

    application, bot, agent = build(
        config,
        [
            make_reply(
                "",
                [
                    ("c1", "run_shell", {"command": f"rm {first}"}),
                    ("c2", "run_shell", {"command": f"rm {second}"}),
                ],
            ),
            make_reply("left both alone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean both up"))
        card = approvals(bot)[0]
        cancel_all = card["reply_markup"].inline_keyboard[-1][1]
        assert cancel_all.text == "cancel all"
        await application.process_update(make_callback(bot, cancel_all.callback_data))
    finally:
        await application.shutdown()

    assert not agent.conversation(CHAT).pending
    assert first.exists() and second.exists(), "a declined action must not run"
    notes = [
        message["content"]
        for message in agent.conversation(CHAT).messages
        if message["role"] == "user" and "declined" in message["content"]
    ]
    assert len(notes) == 1, "one card, one refusal note"
    assert "declined all 2" in notes[0]


async def test_tapping_one_action_keeps_the_other_tappable(config) -> None:
    """Answering one of several actions must not erase the rest of the card.

    The tap rewrites the card to ``running…`` while the tool runs; the actions
    still waiting are drawn back onto that same message afterwards.
    """
    application, bot, agent = build(
        config,
        [
            make_reply(
                "",
                [
                    ("c1", "run_shell", {"command": "rm -rf workspace/tmp"}),
                    ("c2", "run_shell", {"command": "chmod -R 700 workspace/out"}),
                ],
            ),
            make_reply("one down"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up and lock down"))
        card = approvals(bot)[0]
        run_first = card["reply_markup"].inline_keyboard[0][0]
        await application.process_update(make_callback(bot, run_first.callback_data))
    finally:
        await application.shutdown()

    assert len(agent.conversation(CHAT).pending) == 1
    redrawn = [edit for edit in bot.edits if "needs your approval" in edit["text"]]
    assert redrawn, "the untouched action must stay on screen with its buttons"
    assert "chmod -R 700 workspace/out" in redrawn[-1]["text"]
    assert "rm -rf workspace/tmp" not in redrawn[-1]["text"]
    assert len(redrawn[-1]["reply_markup"].inline_keyboard) == 1


async def test_a_very_long_preview_still_fits_one_card(config) -> None:
    """The card is shortened, never split: a message without its buttons asks
    nothing. Ten actions with long previews still land in one Telegram message."""
    calls = [
        (f"c{index}", "run_shell", {"command": "rm -rf workspace/" + "a" * 900})
        for index in range(10)
    ]
    bot, _ = await send(config, [make_reply("", calls)], "clean everything")

    cards = approvals(bot)
    assert len(cards) == 1
    assert len(cards[0]["text"]) <= 4096
    rows = cards[0]["reply_markup"].inline_keyboard
    assert len(rows) == 11, "ten actions plus the bulk row"
    assert [button.text for button in rows[-1]] == ["run all", "cancel all"]


async def test_tapping_run_it_actually_runs_the_command(config) -> None:
    """The whole approval flow, through the button rather than plain prose.

    A handler that is defined but never registered is invisible to every other
    test here: the keyboard is drawn and the callback data is well formed, and
    the tap still goes nowhere. Only driving a real callback query catches it.

    Scripted: the first reply is the model asking for the risky run — the turn
    that ends in the keyboard — and the second is its narration *after* the
    approval, because the tool itself runs on the tap, outside any model turn.
    """
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})]),
            make_reply("it printed approved"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace", message_id=101))
        keyboard = approvals(bot)[0]["reply_markup"]
        approve = keyboard.inline_keyboard[0][0]
        await application.process_update(make_callback(bot, approve.callback_data))
    finally:
        await application.shutdown()

    assert "it printed approved" in texts(bot)
    answer = next(m for m in bot.sent if "it printed approved" in m.get("text", ""))
    assert answer["reply_to_message_id"] == 101
    assert not agent.conversation(42).pending  # the queue was drained


async def test_a_repaused_approval_card_replies_to_the_requester(config) -> None:
    """A fresh card drawn when approving one action pauses the turn again is
    threaded to the requester's original message, not to the button tap."""
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})]),
            make_reply("", [("c2", "run_shell", {"command": "rm -rf workspace/out"})]),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace", message_id=101))
        keyboard = approvals(bot)[0]["reply_markup"]
        approve = keyboard.inline_keyboard[0][0]
        bot._sent.clear()
        await application.process_update(make_callback(bot, approve.callback_data))
    finally:
        await application.shutdown()

    cards = approvals(bot)
    assert len(cards) == 1, "the continuation paused again and drew a fresh card"
    assert cards[0]["reply_to_message_id"] == 101


async def test_an_expired_approval_loses_its_reply_origin_on_the_next_turn(config) -> None:
    """An approval the owner never answers expires on the agent's side — the
    TTL cancels it with no tap, so nothing routes through _resolve and nothing
    pops its origin. The next turn reconciles the origins against what is
    actually still waiting, or the chat's map grows until /reset."""
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})]),
            make_reply("just chatting"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace", message_id=101))
        action_id = agent.conversation(CHAT).pending[0].id
        assert application.bot_data["pending_reply_to"][CHAT] == {action_id: 101}
        assert askers_of(application, CHAT) == {action_id: {OWNER}}

        # Expire it the way the agent does: past the TTL, cancelled by the
        # agent's own expiry pass — no tap, no _resolve.
        agent.conversation(CHAT).pending[0].created -= APPROVAL_TTL_SECONDS + 60
        agent._expire_approvals()
        assert not agent.conversation(CHAT).pending
        await application.process_update(make_update(bot, "hello again", message_id=102))
    finally:
        await application.shutdown()

    assert action_id not in application.bot_data.get("pending_reply_to", {}).get(CHAT, {})
    assert action_id not in askers_of(application, CHAT), "its asker goes with it"


async def test_a_still_pending_approval_keeps_its_reply_origin(config) -> None:
    """Reconciling drops only ids that are no longer pending: an action still
    waiting keeps the origin it was raised with, even once another turn started."""
    application, bot, agent = build(
        config,
        [
            make_reply(
                "",
                [
                    ("c1", "run_shell", {"command": "rm -rf workspace/tmp"}),
                    ("c2", "run_shell", {"command": "chmod -R 700 workspace/out"}),
                ],
            ),
            make_reply("noted"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up and lock down", message_id=101))
        pending = list(agent.conversation(CHAT).pending)
        assert len(pending) == 2

        # Only the first action expires; the second stays unanswered.
        pending[0].created -= APPROVAL_TTL_SECONDS + 60
        agent._expire_approvals()
        await application.process_update(make_update(bot, "hello again", message_id=102))
    finally:
        await application.shutdown()

    origins = application.bot_data["pending_reply_to"][CHAT]
    assert pending[0].id not in origins
    assert origins[pending[1].id] == 101, "the survivor keeps its original origin"
    assert askers_of(application, CHAT) == {pending[1].id: {OWNER}}, "and its asker"


async def test_reset_still_clears_the_reply_origins(config) -> None:
    """The per-action maps are not agent state; /reset must empty the chat's
    slice of them directly, pending actions included — the paused note with
    the rest, so a later approval never continues a note of a conversation
    that was cleared."""
    application, bot, agent = build(
        config,
        [make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})])],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace", message_id=101))
        action_id = agent.conversation(CHAT).pending[0].id
        assert application.bot_data["pending_reply_to"][CHAT]
        assert askers_of(application, CHAT)
        assert action_id in application.bot_data["pending_feed"][CHAT]
        await application.process_update(make_update(bot, "/reset", message_id=102))
    finally:
        await application.shutdown()

    assert CHAT not in application.bot_data.get("pending_reply_to", {})
    assert CHAT not in application.bot_data.get("pending_askers", {})
    assert CHAT not in application.bot_data.get("pending_feed", {})


async def test_tapping_cancel_declines_the_command(config) -> None:
    """A refusal runs nothing — the model's next turn only narrates that."""
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})]),
            make_reply("understood, i left it alone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace"))
        keyboard = approvals(bot)[0]["reply_markup"]
        cancel = keyboard.inline_keyboard[0][1]
        await application.process_update(make_callback(bot, cancel.callback_data))
    finally:
        await application.shutdown()

    assert "left it alone" in texts(bot)
    assert agent.llm.index == 2  # one turn asked, one narrated the refusal


async def test_a_stale_approval_tap_still_resolves(config) -> None:
    """A late ``query.answer()`` must not eat the tap.

    Telegram expires callback queries quickly and a tap can queue behind a long
    agent turn, so the toast raises ``BadRequest: Query is too old...``. The
    approval resolution does not depend on the toast — it must still run.
    """
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})]),
            make_reply("it printed approved"),
        ],
        bot=StaleToastBot(),
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace"))
        keyboard = approvals(bot)[0]["reply_markup"]
        approve = keyboard.inline_keyboard[0][0]
        await application.process_update(make_callback(bot, approve.callback_data))
    finally:
        await application.shutdown()

    assert "it printed approved" in texts(bot)
    assert not agent.conversation(CHAT).pending  # the tap still resolved it


async def test_model_asks_for_approval_from_plain_text(config) -> None:
    bot, _ = await send(
        config,
        [make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})])],
        "please clean up the workspace",
    )
    assert "needs your approval" in texts(bot)


# --------------------------------------------------------------------------- #
# approval authority
# --------------------------------------------------------------------------- #
#
# ``_is_allowed`` answers "may this person talk to the bot" — it lets in the
# owner, whitelisted users and every member of a whitelisted group. Running a
# pending action is a separate, owner-reserved decision (lumi/agent.py,
# docs/policy/policy.md), so every way of approving re-checks ``_is_owner``
# itself. Cancelling one is not reserved: whoever asked for it may withdraw
# it, and so may the owner — nobody else. Each button below is driven as the
# asker, as another member, and as the owner.

RISKY_TURN = ("c1", "run_shell", {"command": "rm -rf workspace/tmp"})


def in_group(user_id: int, message_id: int = 1) -> dict[str, Any]:
    """Update kwargs placing a message in the whitelisted group, from *user_id*."""
    return {
        "chat_id": WHITELISTED_GROUP,
        "chat_type": "supergroup",
        "user_id": user_id,
        "message_id": message_id,
    }


def tap(bot: Bot, data: str, user_id: int) -> Update:
    """An inline-button tap by *user_id* in the whitelisted group."""
    return make_callback(
        bot, data, chat_id=WHITELISTED_GROUP, chat_type="supergroup", user_id=user_id
    )


def askers_of(application: Any, chat_id: int | str | None = None) -> dict[str, set[int]]:
    """Who the bot recorded as having asked for each pending action of *chat_id*.

    The whitelisted group by default — resolved in the body because its id is
    defined further down this file.
    """
    chat_id = WHITELISTED_GROUP if chat_id is None else chat_id
    return application.bot_data.get("pending_askers", {}).get(chat_id, {})


async def test_a_group_member_cannot_tap_run_it(config) -> None:
    """A whitelisted room's member taps Confirm: nothing may run.

    The regression this exists for: the button handler checked only
    ``_is_allowed``, so in a whitelisted group any member could approve a
    pending ``run_shell`` that the owner was asked to review.
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("should never narrate an approval")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(
                bot,
                "clean up the workspace",
                chat_id=WHITELISTED_GROUP,
                chat_type="supergroup",
                user_id=STRANGER,
            )
        )
        keyboard = approvals(bot)[0]["reply_markup"]
        approve = keyboard.inline_keyboard[0][0]
        await application.process_update(
            make_callback(
                bot,
                approve.callback_data,
                chat_id=WHITELISTED_GROUP,
                chat_type="supergroup",
                user_id=STRANGER,
            )
        )
    finally:
        await application.shutdown()

    assert agent.conversation(WHITELISTED_GROUP).pending, "the tap must not resolve the action"
    assert "should never narrate an approval" not in texts(bot)
    # PTB forwards the toast text as a keyword, not a positional arg.
    toast = " ".join(str(t["args"][0]) if t["args"] else str(t.get("text", "")) for t in bot.toasts)
    assert "only the owner" in toast


async def test_a_whitelisted_user_cannot_tap_run_it_in_their_own_chat(config) -> None:
    """Same gate for a whitelisted user's private chat, not just groups."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("should never narrate an approval")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(
                bot, "clean up the workspace", chat_id=WHITELISTED_USER, user_id=WHITELISTED_USER
            )
        )
        keyboard = approvals(bot)[0]["reply_markup"]
        approve = keyboard.inline_keyboard[0][0]
        await application.process_update(
            make_callback(
                bot, approve.callback_data, chat_id=WHITELISTED_USER, user_id=WHITELISTED_USER
            )
        )
    finally:
        await application.shutdown()

    assert agent.conversation(WHITELISTED_USER).pending
    assert "should never narrate an approval" not in texts(bot)


@pytest.mark.parametrize("command", ["/approve", "/yes", "/y"])
async def test_a_group_member_cannot_approve_by_command(config, command) -> None:
    """``/approve`` is owner-only, same as the button — for the member who
    raised the action no less than for anyone else in the room."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("should never narrate an approval")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        await application.process_update(
            make_update(bot, command, **in_group(MEMBER, message_id=8))
        )
    finally:
        await application.shutdown()

    assert agent.conversation(WHITELISTED_GROUP).pending
    assert "should never narrate an approval" not in texts(bot)
    assert "only the owner can approve a pending action" in texts(bot)


@pytest.mark.parametrize("command", ["/deny", "/no", "/n"])
async def test_the_asker_can_withdraw_their_own_action_by_command(config, command) -> None:
    """``/deny`` from whoever asked cancels their waiting action.

    Until cancel was opened to the asker, a whitelisted user could raise an
    approval they then had no way to take back: it sat until the owner
    answered or the 12-hour TTL ran out.
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("ok, i left it alone")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        await application.process_update(
            make_update(bot, command, **in_group(MEMBER, message_id=8))
        )
    finally:
        await application.shutdown()

    assert not agent.conversation(WHITELISTED_GROUP).pending
    assert "ok, i left it alone" in texts(bot)
    # The model is told who cancelled. In a room the owner is not the only one
    # who can, and "the owner declined" would be a different event to narrate.
    notes = [
        message["content"]
        for message in agent.conversation(WHITELISTED_GROUP).messages
        if message["role"] == "user" and "withdrew" in message["content"]
    ]
    assert notes == [
        "[The person who asked withdrew this one. Do not run it, and do not retry it in another form.]"
    ]


async def test_another_members_deny_leaves_the_action_waiting(config) -> None:
    """``/deny`` from a member with nothing waiting of their own is refused —
    and says so without naming whose is."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("should never narrate a refusal")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        await application.process_update(
            make_update(bot, "/deny", **in_group(OTHER_MEMBER, message_id=8))
        )
    finally:
        await application.shutdown()

    assert agent.conversation(WHITELISTED_GROUP).pending
    assert "should never narrate a refusal" not in texts(bot)
    assert "nothing of yours is waiting for approval" in texts(bot)


async def test_the_asker_can_cancel_their_own_action_from_the_card(config) -> None:
    """The card's cancel button answers to whoever raised the action, not only
    to the owner."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("understood, i left it alone")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        cancel = approvals(bot)[0]["reply_markup"].inline_keyboard[0][1]
        assert cancel.text == "cancel"
        await application.process_update(tap(bot, cancel.callback_data, MEMBER))
    finally:
        await application.shutdown()

    assert not agent.conversation(WHITELISTED_GROUP).pending
    assert "understood, i left it alone" in texts(bot)


async def test_another_member_cannot_cancel_someone_elses_action(config) -> None:
    """Cancel is the asker's and the owner's — not the room's.

    A whitelisted group opens the bot to every member, so ``_is_allowed`` lets
    this tap through. Stopped there, anyone in the room could withdraw
    anyone's request.
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("should never narrate a refusal")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        cancel = approvals(bot)[0]["reply_markup"].inline_keyboard[0][1]
        await application.process_update(tap(bot, cancel.callback_data, OTHER_MEMBER))
    finally:
        await application.shutdown()

    assert agent.conversation(WHITELISTED_GROUP).pending, "the tap must not resolve the action"
    assert "should never narrate a refusal" not in texts(bot)
    assert "only the person who asked or the owner can cancel" in toast_texts(bot)


async def test_the_owner_can_cancel_a_members_action(config) -> None:
    """Positive control for the other direction: the owner may withdraw what
    somebody else asked for, the same way they may run it."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("the owner said no, so i left it")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        cancel = approvals(bot)[0]["reply_markup"].inline_keyboard[0][1]
        await application.process_update(tap(bot, cancel.callback_data, OWNER))
    finally:
        await application.shutdown()

    assert not agent.conversation(WHITELISTED_GROUP).pending
    assert "the owner said no" in texts(bot)


async def test_cancel_all_from_an_asker_leaves_the_other_members_action(config) -> None:
    """``cancel all`` means all of *yours*. One card holding a request from
    each of two members: a member's bulk cancel takes theirs and leaves the
    other on the card, still answerable by its asker or the owner."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("left yours alone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, message_id=2))
        )
        card = approvals(bot)[-1]
        assert [button.text for row in card["reply_markup"].inline_keyboard for button in row] == [
            "run 1",
            "cancel 1",
            "run 2",
            "cancel 2",
            "run all",
            "cancel all",
        ]
        first, _second = [action.id for action in agent.conversation(WHITELISTED_GROUP).pending]
        cancel_all = card["reply_markup"].inline_keyboard[-1][1]
        await application.process_update(tap(bot, cancel_all.callback_data, OTHER_MEMBER))
    finally:
        await application.shutdown()

    assert [action.id for action in agent.conversation(WHITELISTED_GROUP).pending] == [first], (
        "only the tapper's own action goes"
    )
    assert "cancelled the ones you asked for" in toast_texts(bot)
    # What is left is drawn back onto the card they tapped.
    redrawn = [edit for edit in bot.edits if "needs your approval" in edit["text"]]
    assert "rm -rf workspace/tmp" in redrawn[-1]["text"]
    assert "chmod -R 700 workspace/out" not in redrawn[-1]["text"]


async def test_cancelling_your_own_button_on_a_shared_card_is_just_ok(config) -> None:
    """One button, one action of their own: there is nothing to explain, so
    the tap is answered ``ok`` — not with the note a partial bulk cancel gets."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("left it alone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, message_id=2))
        )
        own_cancel = approvals(bot)[-1]["reply_markup"].inline_keyboard[1][1]
        assert own_cancel.text == "cancel 2"
        await application.process_update(tap(bot, own_cancel.callback_data, OTHER_MEMBER))
    finally:
        await application.shutdown()

    assert [action.tool for action in agent.conversation(WHITELISTED_GROUP).pending] == [
        "run_shell"
    ]
    assert "left it alone" in texts(bot)
    assert toast_texts(bot) == "ok"


async def test_tapping_cancel_on_your_already_answered_button_is_no_refusal(config) -> None:
    """An action settled by command leaves its card's buttons in place. On that
    stale button its own asker is told nothing of theirs is waiting — not
    refused as if only the asker or the owner could cancel, which is an answer
    for somebody else."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("left mine alone"),
            make_reply("should never narrate a stale tap"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        own_cancel = approvals(bot)[0]["reply_markup"].inline_keyboard[0][1]
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, message_id=2))
        )
        # Withdrawn by command, so the card keeps its buttons.
        await application.process_update(
            make_update(bot, "/deny", **in_group(MEMBER, message_id=3))
        )
        assert len(agent.conversation(WHITELISTED_GROUP).pending) == 1, (
            "only the other member's is left"
        )
        bot._toasts.clear()
        await application.process_update(tap(bot, own_cancel.callback_data, MEMBER))
    finally:
        await application.shutdown()

    assert len(agent.conversation(WHITELISTED_GROUP).pending) == 1, (
        "the other member's is untouched"
    )
    assert "nothing of yours is waiting for approval" in texts(bot)
    assert "only the person who asked" not in toast_texts(bot)
    assert agent.llm.index == 3, "a stale tap must not reach the model"


async def test_an_action_raised_by_a_resumed_turn_is_still_the_askers(config) -> None:
    """The owner runs one action and the model, carrying on with the request,
    asks for another. The person who asked has not changed: they can cancel
    the new action, and another member still cannot."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("left the second one alone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        run_it = approvals(bot)[0]["reply_markup"].inline_keyboard[0][0]
        await application.process_update(tap(bot, run_it.callback_data, OWNER))
        cancel = approvals(bot)[-1]["reply_markup"].inline_keyboard[0][1]
        await application.process_update(tap(bot, cancel.callback_data, OTHER_MEMBER))
        assert len(agent.conversation(WHITELISTED_GROUP).pending) == 1
        await application.process_update(tap(bot, cancel.callback_data, MEMBER))
    finally:
        await application.shutdown()

    assert not agent.conversation(WHITELISTED_GROUP).pending
    assert "left the second one alone" in texts(bot)


async def test_a_reused_tool_call_id_belongs_to_its_new_asker(config) -> None:
    """A backend that numbers its tool calls afresh on every reply hands a new
    action the id of an old one.

    Askers are matched by the action object for that reason. Keyed by id
    alone, an action raised after the first expired on its TTL — nothing pops
    an expired action's asker — would inherit it, and the first asker could
    cancel a request they never made while its real asker could not.
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c1", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("left it alone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        # Expired the way the agent does it: past the TTL, cancelled with no tap.
        agent.conversation(WHITELISTED_GROUP).pending[0].created -= APPROVAL_TTL_SECONDS + 60
        agent._expire_approvals()
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, message_id=2))
        )
        reused = agent.conversation(WHITELISTED_GROUP).pending[0].id
        assert reused == RISKY_TURN[0]
        assert askers_of(application) == {reused: {OTHER_MEMBER}}

        cancel = approvals(bot)[-1]["reply_markup"].inline_keyboard[0][1]
        await application.process_update(tap(bot, cancel.callback_data, MEMBER))
        assert agent.conversation(WHITELISTED_GROUP).pending, (
            "the id is no longer the first asker's"
        )
        await application.process_update(tap(bot, cancel.callback_data, OTHER_MEMBER))
    finally:
        await application.shutdown()

    assert not agent.conversation(WHITELISTED_GROUP).pending
    assert "left it alone" in texts(bot)


async def test_deny_withdraws_the_oldest_live_action_of_the_asker(config) -> None:
    """An expired action can still sit in the queue: the agent drops it on its
    own TTL pass, which has not run yet.

    ``/deny`` used to take the oldest of the asker's entries whatever its age,
    so it settled the expired one, answered "that request expired", and left
    the next of theirs waiting — the same command withdrew nothing.
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("left the second one alone"),
            make_reply("should never narrate the expired one"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(MEMBER, message_id=2))
        )
        first, second = agent.conversation(WHITELISTED_GROUP).pending
        assert second.id != first.id
        # Past the TTL, but not yet reaped: the expiry pass has not run.
        first.created -= APPROVAL_TTL_SECONDS + 60
        await application.process_update(make_update(bot, "/deny", **in_group(MEMBER, 3)))
        assert [a.id for a in agent.conversation(WHITELISTED_GROUP).pending] == [first.id]
        assert "left the second one alone" in texts(bot)
        assert "expired" not in texts(bot)
        assert "nothing of yours" not in texts(bot), "there was a live one to withdraw"
        assert agent.llm.index == 3, "the live action was withdrawn, not the expired one"
        # A second /deny has only the expired one left: it refuses rather than
        # settle a request that is waiting on nobody, and never reaches the model.
        bot._sent.clear()
        await application.process_update(make_update(bot, "/deny", **in_group(MEMBER, 4)))
    finally:
        await application.shutdown()

    assert [a.id for a in agent.conversation(WHITELISTED_GROUP).pending] == [first.id]
    assert "nothing of yours is waiting for approval" in texts(bot)
    assert agent.llm.index == 3, "the expired one was not settled"


async def test_the_owner_still_approves_a_pending_action_in_the_group(config) -> None:
    """Positive control: the gate must not be so wide it locks the owner out.

    A member raises the action; the owner resolves it — approval stays a
    review of someone else's request, which is the whole point of the gate.
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("it is gone")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(
                bot,
                "clean up the workspace",
                chat_id=WHITELISTED_GROUP,
                chat_type="supergroup",
                user_id=STRANGER,
            )
        )
        keyboard = approvals(bot)[0]["reply_markup"]
        approve = keyboard.inline_keyboard[0][0]
        await application.process_update(
            make_callback(
                bot,
                approve.callback_data,
                chat_id=WHITELISTED_GROUP,
                chat_type="supergroup",
                user_id=OWNER,
            )
        )
    finally:
        await application.shutdown()

    assert "it is gone" in texts(bot)
    assert not agent.conversation(WHITELISTED_GROUP).pending


# --------------------------------------------------------------------------- #
# memory commands
# --------------------------------------------------------------------------- #


async def test_memory_shows_the_file(config) -> None:
    bot, _ = await send(config, [], "/memory")
    body = texts(bot)
    assert "MEMORY.md" in body
    assert "saved fact" in body


async def test_remember_saves_a_fact(config) -> None:
    bot, _ = await send(config, [], "/remember the owner prefers dark mode")
    assert "remembered" in texts(bot).lower()

    memory = make_store(config).get(CHAT)  # the private chat's own scope
    assert "the owner prefers dark mode" in memory.managed()


async def test_remember_requires_an_argument(config) -> None:
    bot, _ = await send(config, [], "/remember")
    assert "usage" in texts(bot).lower()


async def test_forget_removes_the_newest(config) -> None:
    memory = make_store(config).get(CHAT)
    memory.remember("first fact")
    memory.remember("second fact")

    bot, _ = await send(config, [], "/forget")
    body = texts(bot)
    assert "forgot 1" in body
    assert "second fact" in body
    assert memory.managed() == ["first fact"]


async def test_forget_rejects_a_non_number(config) -> None:
    bot, _ = await send(config, [], "/forget banana")
    assert "usage" in texts(bot).lower()


async def test_forget_with_nothing_to_forget(config) -> None:
    bot, _ = await send(config, [], "/forget")
    assert "nothing to forget" in texts(bot).lower()


async def test_forget_is_owner_only(config) -> None:
    """A whitelisted user may use the bot, but erasing its memory is the
    owner's call — /forget is the human side of the memory tool's asymmetry."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    memory = make_store(config).get(CHAT)
    memory.remember("first fact")

    bot, _ = await send(config, [], "/forget", user_id=WHITELISTED_USER)
    assert "only the owner" in texts(bot).lower()
    assert memory.managed() == ["first fact"]  # nothing was erased


async def test_reset_is_owner_only(config) -> None:
    """Clearing a shared conversation destroys other people's transcript too,
    so it is not a whitelisted user's button to press."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    await send(config, [make_reply("one")], "hello", user_id=WHITELISTED_USER)

    bot, _ = await send(config, [], "/reset", user_id=WHITELISTED_USER, message_id=2)
    assert "only the owner" in texts(bot).lower()
    assert History(config.history_dir).read(CHAT)  # the transcript survives


async def test_reload_is_owner_only(config) -> None:
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [], "/reload", user_id=WHITELISTED_USER)
    assert "only the owner" in texts(bot).lower()


async def test_a_whitelisted_user_can_still_remember(config) -> None:
    """Saving a fact stays open to allowed users — and is stored as what it is,
    a human-typed fact, not fenced as model-authored data."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [], "/remember likes quiet rooms", user_id=WHITELISTED_USER)
    assert "remembered" in texts(bot).lower()

    memory = make_store(config).get(CHAT)
    assert "likes quiet rooms" in memory.managed()
    assert "lumi:model" not in memory.text
    assert "lumi:model-notes" not in memory.for_prompt()


# --------------------------------------------------------------------------- #
# introspection commands
# --------------------------------------------------------------------------- #


async def test_personality_command_sends_the_file(config) -> None:
    """The answer is one attachment, not a wall of chat messages."""
    bot, _ = await send(config, [], "/personality")
    sent = documents(bot)
    assert len(sent) == 1
    assert sent[0]["filename"] == "PERSONALITY.md"
    assert b"You are Lumi" in sent[0]["document"]
    assert "chars" in sent[0]["caption"]
    assert texts(bot) == ""


async def test_personality_command_sends_one_file_even_when_it_is_long(config) -> None:
    """A personality past the 4096-char message cap still arrives in one item."""
    (config.root / "PERSONALITY.md").write_text(
        "You are Lumi.\n" + ("A line of guidance. " * 400), encoding="utf-8"
    )
    bot, _ = await send(config, [], "/personality")
    sent = documents(bot)
    assert len(sent) == 1
    assert len(sent[0]["document"]) > 4096
    assert not [message for message in bot.sent if "text" in message]


async def test_personality_command_falls_back_to_the_path_when_upload_fails(config) -> None:
    class NoDocumentBot(FakeBot):
        async def send_document(self, chat_id: Any, document: Any = None, **kwargs: Any) -> Any:
            raise TelegramError("simulate: document upload refused")

    application, bot, _ = build(config, [], bot=NoDocumentBot())
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "/personality"))
    finally:
        await application.shutdown()
    assert documents(bot) == []
    assert "PERSONALITY.md" in texts(bot)


async def test_status_command(config) -> None:
    bot, _ = await send(config, [], "/status")
    body = texts(bot)
    assert "up " in body  # humanized uptime, never raw seconds
    assert "mode <code>default</code>" in body  # /status and /mode agree on the mode
    assert f"v{__version__}" in body  # version comes from lumi.__version__
    assert "test-model" in body
    assert "run_shell" in body  # tool inventory lives here now that /tools is gone
    assert "tools:" in body  # the on/off count precedes the names
    assert "web: tavily active" in body  # no keys in the fixture, so keyless Tavily answers
    # Every provider gets one line, each as detailed as keenable's: key tier
    # plus the knob that shapes its results, or the reason it is off.
    assert "tavily: keyless (free tier) · basic · general" in body
    assert "contextdev: off (CONTEXT_DEV_API_KEY is not set)" in body
    assert "keenable: keyless (public endpoints as 'Lumi')" in body
    assert "jina: reader keyless" in body
    assert "you: keyless (public MCP endpoint) · free profile" in body


async def test_status_names_off_tools_with_the_reason(config, monkeypatch) -> None:
    """A tool that cannot run says why, not just that it is off.

    The model is named so the key is the only thing missing: with it gone,
    image_gen hides from the model (OpenAI hosted needs one) but stays
    registered — so /status is where the reason shows.
    """
    config.tools.image_gen.model = "gpt-image-2"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    bot, _ = await send(config, [], "/status")
    body = texts(bot)
    assert "image_gen" in body
    assert "OPENAI_API_KEY" in body
    assert "off" in body  # the tools line counts what cannot run


async def test_status_says_when_the_image_model_is_unset(config) -> None:
    """The key alone is not enough: an unconfigured model is a reason of its own."""
    bot, _ = await send(config, [], "/status")
    body = texts(bot)
    assert "image_gen" in body
    assert "tools.image_gen.model is not set" in body


async def test_status_reports_this_chat_and_the_process(config) -> None:
    """The digest covers the chat it was typed in, and the process behind it."""
    bot, _ = await send(config, [], "/status")
    body = texts(bot)
    assert "<b>this chat</b>" in body
    assert "context: " in body
    assert "/ 184,000 tokens" in body  # the fixture's window: 200k minus 16k headroom
    assert "memory: 0 fact(s)" in body  # the fixture's managed region is empty
    assert "transcript" in body
    assert "<b>process</b>" in body
    assert "chats in memory:" in body
    assert "outbox:" in body
    assert "1 key(s)" in body  # the fixture sets exactly one key
    assert "test-key" not in body  # keys are counted, never printed — that is /env's job


async def test_context_command_reports_the_window(config) -> None:
    """A bot that forgets is hard to argue with, so what it is holding has to
    be inspectable rather than a matter of trust."""
    bot, _ = await send(config, [], "/context")
    body = texts(bot)
    assert "window" in body
    assert "in use" in body
    assert "condensed" in body
    assert "transcript" in body


async def test_context_shows_the_record_once_there_is_one(config) -> None:
    history = History(config.history_dir)
    history.append(CHAT, "user", "how do we deploy?")
    history.append(CHAT, "assistant", "through the release script")
    history.append(
        CHAT, "summary", "they work on a service called lumi and deploy it with a script"
    )
    bot, _ = await send(config, [], "/context")
    body = texts(bot)
    assert "condensed record" in body
    assert "deploy it with a script" in body


async def test_doctor_command_runs_checks(config) -> None:
    bot, _ = await send(config, [], "/doctor")
    body = texts(bot)
    assert "project root" in body
    assert "shell policy" in body


async def test_doctor_reports_unset_context7_key(config, monkeypatch) -> None:
    monkeypatch.delenv("CONTEXT7_API_KEY", raising=False)
    bot, _ = await send(config, [], "/doctor")
    body = texts(bot)
    # The env-var line for context7 should be present and flagged as unset.
    assert "CONTEXT7_API_KEY" in body


async def test_doctor_reports_a_set_context7_key(config, monkeypatch) -> None:
    monkeypatch.setenv("CONTEXT7_API_KEY", "ctx7sk-91")
    bot, _ = await send(config, [], "/doctor")
    body = texts(bot)
    assert "CONTEXT7_API_KEY" in body
    assert "set" in body.lower()


# --------------------------------------------------------------------------- #
# /mcp — the configured servers, and whether one answers
# --------------------------------------------------------------------------- #


async def test_mcp_help_lists_the_subcommands(config) -> None:
    bot, _ = await send(config, [], "/mcp help")
    body = texts(bot)
    assert "/mcp list" in body
    assert "/mcp check" in body
    assert "/mcp auth" in body
    # The help says which transports a .mcp.json may declare.
    assert "stdio" in body
    assert "streamable HTTP" in body


# --------------------------------------------------------------------------- #
# /mcp auth — the OAuth browser login
# --------------------------------------------------------------------------- #


def _oauth_server_config(config, *, auth: bool) -> None:
    entry: dict[str, Any] = {"type": "remote", "url": "https://linear.test"}
    if auth:
        entry["auth"] = "oauth"
    (config.root / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": entry}}), encoding="utf-8"
    )


async def test_mcp_auth_reports_an_unknown_server(config) -> None:
    bot, _ = await send(config, [], "/mcp auth ghost")
    body = texts(bot)
    assert "no server named" in body


async def test_mcp_auth_refuses_a_stdio_server(config) -> None:
    (config.root / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"local": {"type": "stdio", "command": "srv"}}}),
        encoding="utf-8",
    )
    bot, _ = await send(config, [], "/mcp auth local")
    assert "local stdio server" in texts(bot)


async def test_mcp_auth_says_when_the_server_does_not_ask_for_oauth(config) -> None:
    _oauth_server_config(config, auth=False)
    bot, _ = await send(config, [], "/mcp auth linear")
    body = texts(bot)
    assert "does not ask for oauth" in body
    assert '"auth": "oauth"' in body  # the remedy names the exact key


async def test_mcp_auth_sends_the_link_and_reports_the_token(config, monkeypatch) -> None:
    """The happy path: the owner gets the link, approves, and the summary is
    reported — with the flow itself stubbed, since no browser lives here."""
    _oauth_server_config(config, auth=True)
    seen_links: list[str] = []

    async def fake_authorize(spec, root, on_redirect, **kwargs):
        await on_redirect("https://auth.linear.test/oauth/authorize?state=abc")
        seen_links.append("sent")
        return {
            "server": spec.name,
            "scopes": "issues:write",
            "expires_in": 3600,
            "refreshable": True,
            "registered": True,
        }

    monkeypatch.setattr("lumi.bot.mcp_authorize_server", fake_authorize)
    bot, _ = await send(config, [], "/mcp auth linear")

    body = texts(bot)
    assert "starting the login" in body
    assert "auth.linear.test" in body  # the link was sent, full URL
    assert "authorized" in body
    assert "issues:write" in body
    assert ".mcp-tokens" in body
    assert seen_links == ["sent"]


async def test_mcp_auth_reports_a_declined_login(config, monkeypatch) -> None:
    _oauth_server_config(config, auth=True)

    async def fake_authorize(spec, root, on_redirect, **kwargs):
        raise RuntimeError("the login was not approved: access_denied")

    monkeypatch.setattr("lumi.bot.mcp_authorize_server", fake_authorize)
    bot, _ = await send(config, [], "/mcp auth linear")

    body = texts(bot)
    assert "did not complete" in body
    assert "access_denied" in body


async def test_mcp_auth_reports_a_timeout_in_its_own_words(config, monkeypatch) -> None:
    """The owner never came back to the browser: asyncio.timeout cancels the
    flow, and the reply must say that — not render the bare exception name."""
    _oauth_server_config(config, auth=True)

    async def fake_authorize(spec, root, on_redirect, **kwargs):
        raise TimeoutError

    monkeypatch.setattr("lumi.bot.mcp_authorize_server", fake_authorize)
    bot, _ = await send(config, [], "/mcp auth linear")

    body = texts(bot)
    assert "timed out" in body
    assert "/mcp auth linear" in body  # the retry, named
    assert "TimeoutError" not in body  # never the raw exception name


async def test_mcp_list_marks_an_oauth_server(config) -> None:
    _oauth_server_config(config, auth=True)
    bot, _ = await send(config, [], "/mcp list")
    assert "oauth" in texts(bot)


async def test_mcp_list_shows_a_stdio_server_without_connecting(config) -> None:
    """The inventory reads the config file only: listing must answer even when
    every server is down, which is what /mcp check is for."""
    (config.root / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "local-tools": {"type": "stdio", "command": "npx", "args": ["-y", "pkg"]}
                }
            }
        ),
        encoding="utf-8",
    )
    bot, _ = await send(config, [], "/mcp list")
    body = texts(bot)
    assert "local-tools" in body
    assert "stdio" in body
    assert "npx -y pkg" in body


async def test_mcp_list_masks_a_token_in_the_url(config) -> None:
    (config.root / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "tavily": {
                        "type": "remote",
                        "url": "https://x.test/mcp/?tavilyApiKey=super-secret-value",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    bot, _ = await send(config, [], "/mcp list")
    body = texts(bot)
    assert "tavily" in body
    assert "super-secret-value" not in body  # it is headed for Telegram's servers


async def test_mcp_list_without_servers_says_where_they_go(config) -> None:
    bot, _ = await send(config, [], "/mcp list")
    body = texts(bot)
    assert "no MCP servers are configured" in body
    assert ".mcp.json" in body


async def test_mcp_check_offers_the_configured_names(config) -> None:
    (config.root / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"linear": {"type": "remote", "url": "https://linear.test"}}}),
        encoding="utf-8",
    )
    bot, _ = await send(config, [], "/mcp check ghost")
    body = texts(bot)
    assert "no server named" in body
    assert "linear" in body


async def test_mcp_check_retries_a_server_that_never_starts(config, monkeypatch) -> None:
    """A stdio server whose command does not exist is refused three times, and
    the chat is told it was retried rather than left to guess."""
    (config.root / ".mcp.json").write_text(
        json.dumps(
            {"mcpServers": {"broken": {"type": "stdio", "command": "lumi-no-such-binary-xyz"}}}
        ),
        encoding="utf-8",
    )
    bot, _ = await send(config, [], "/mcp approve broken")
    assert "is approved to connect" in texts(bot)

    monkeypatch.setattr("lumi.tools.mcp.codemode.CHECK_BACKOFF_SECONDS", 0)
    bot, _ = await send(config, [], "/mcp check broken")
    body = texts(bot)
    assert "mcp check — broken" in body
    assert "stdio" in body
    assert "✗" in body
    assert "attempts: 3" in body


async def test_mcp_approve_lists_pending_then_approves_and_revokes(config) -> None:
    """`/mcp approve` shows what is waiting (so the owner can decide from the
    chat), approving once covers the entry as it stands, and revoke takes it
    back — after which the entry waits again."""
    (config.root / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"srv": {"url": "https://x.test"}}}),
        encoding="utf-8",
    )

    bot, _ = await send(config, [], "/mcp approve")
    body = texts(bot)
    assert "never been approved" in body
    assert "srv" in body

    bot, _ = await send(config, [], "/mcp approve srv")
    body = texts(bot)
    assert "is approved to connect" in body
    assert "https://x.test" in body

    bot, _ = await send(config, [], "/mcp approve srv")
    assert "already approved" in texts(bot)

    bot, _ = await send(config, [], "/mcp revoke srv")
    assert "withdrawn" in texts(bot)

    bot, _ = await send(config, [], "/mcp revoke srv")
    assert "no approval to withdraw" in texts(bot)


async def test_mcp_is_owner_only(config) -> None:
    """Whitelisted users get the bot; the inventory of what it can spawn and
    where it connects is the owner's, like /config and /env."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [], "/mcp list", user_id=WHITELISTED_USER)
    assert "only the owner" in texts(bot).lower()


async def test_reload_command(config) -> None:
    (config.personality_file).write_text("You are a lighthouse keeper.\n", encoding="utf-8")
    bot, _ = await send(config, [], "/reload")
    assert "reloaded" in texts(bot)


async def test_reload_picks_up_the_new_personality(config) -> None:
    await send(config, [], "/reload")
    personality = Personality.load(config.personality_file)
    assert "lighthouse keeper" not in personality.text  # the file was restored by the fixture


async def test_reset_clears_the_transcript(config) -> None:
    bot, agent = await send(config, [make_reply("one")], "hello")
    assert History(config.history_dir).read(CHAT)

    bot, _ = await send(config, [make_reply("two")], "/reset", message_id=2)
    assert "cleared this conversation" in texts(bot)


async def test_unknown_command_is_explained(config) -> None:
    bot, _ = await send(config, [], "/nonsense")
    body = texts(bot)
    assert "don't know" in body
    assert "/start" in body


async def test_stranger_gets_one_clear_sentence(config) -> None:
    """A stranger learns nothing about what this bot can reach."""
    bot, _ = await send(config, [], "/status", user_id=STRANGER)
    body = texts(bot)
    assert "not whitelisted" in body.lower()
    for leak in ("run_shell", "test-model", "workspace", "MEMORY.md"):
        assert leak not in body, f"{leak!r} leaked to a stranger"


async def test_unsupported_media_is_explained(config) -> None:
    """A sticker is neither text nor an image the model can read."""
    application, bot, _ = build(config, [])
    update = Update.de_json(
        {
            "update_id": 7,
            "message": {
                "message_id": 7,
                "date": int(time.time()),
                "chat": {"id": CHAT, "type": "private"},
                "from": {"id": OWNER, "is_bot": False, "first_name": "Owner"},
                "sticker": {
                    "file_id": "abc",
                    "file_unique_id": "u1",
                    "width": 1,
                    "height": 1,
                    "type": "regular",
                    "is_animated": False,
                    "is_video": False,
                },
            },
        },
        bot,
    )
    await application.initialize()
    try:
        await application.process_update(update)
    finally:
        await application.shutdown()
    assert "read text and images only" in texts(bot).lower()


# --------------------------------------------------------------------------- #
# wiring
# --------------------------------------------------------------------------- #


def test_application_sizes_the_room_log_from_config(config) -> None:
    config.bot.chatlog_max_messages = 25
    build_application(config, bot=FakeBot())
    assert CHATLOG.maxlen == 25


def test_application_registers_every_handler(config) -> None:
    application = build_application(config)
    assert application.bot_data["agent"] is not None
    assert application.bot_data["memory"] is not None
    assert application.bot_data["personality"] is not None
    assert application.bot_data["history"] is not None
    # handlers is a dict of {group: [handlers]}
    assert len(application.handlers[0]) >= 20


def test_owner_filter_is_applied_when_an_owner_is_set(config) -> None:
    from telegram.ext import CommandHandler as CH

    application = build_application(config)
    handlers = application.handlers[0]
    # CommandHandler.commands is a frozenset in python-telegram-bot v22.
    names = {next(iter(h.commands)) for h in handlers if isinstance(h, CH) and h.commands}
    assert {"start", "help", "own_help", "memory", "doctor"} <= names
    # The removed direct-invocation commands must not be registered either.
    assert not ({"run", "search", "fetch", "ask", "tools"} & names)


def test_the_gate_filter_admits_allowed_principals_not_just_the_owner(config) -> None:
    """The filter in front of every handler answers "may this person talk to
    the bot?", not "is this person the owner?".

    It used to be called ``OwnerFilter`` while returning ``_is_allowed``,
    which read as a much narrower gate than it was — and is how the owner-only
    checks in this module were easy to miss. The name now says what it does,
    and the behaviour is asserted here so the two cannot drift apart again.
    """
    from telegram.ext import MessageHandler

    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    handlers = build_handlers(config)
    text_gate = next(
        h
        for h in handlers
        if isinstance(h, MessageHandler) and getattr(h.callback, "__name__", "") == "on_text"
    )
    bot = FakeBot()

    # The owner passes.
    assert text_gate.filters.check_update(make_update(bot, "hi", user_id=OWNER))
    # A member of a whitelisted group passes, in that group.
    assert text_gate.filters.check_update(
        make_update(bot, "hi", chat_id=WHITELISTED_GROUP, chat_type="supergroup", user_id=STRANGER)
    )
    # The same stranger in a private chat does not.
    assert not text_gate.filters.check_update(make_update(bot, "hi", user_id=STRANGER))

    # And the filter is not named after a narrower gate than it implements.
    # The filter class is local to build_handlers, so it is found by walking
    # the composed filter tree rather than by importing it.
    def filter_names(f) -> set[str]:
        found = {type(f).__name__}
        for part in getattr(f, "filters", ()) or ():
            found |= filter_names(part)
        return found

    names = set()
    for handler in handlers:
        gate = getattr(handler, "filters", None)
        if gate is not None:
            names |= filter_names(gate)
    assert "AllowedFilter" in names
    assert "OwnerFilter" not in names


def test_the_stranger_handler_is_registered_last(config) -> None:
    """Whoever is not the owner must be handled after every owner handler."""
    from telegram.ext import MessageHandler as MH

    handlers = build_application(config).handlers[0]
    last = handlers[-1]
    assert isinstance(last, MH)
    assert "on_stranger" in repr(last)


def test_builder_needs_a_token(config, monkeypatch) -> None:
    from lumi.config import ConfigError

    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    with pytest.raises(ConfigError, match="TELEGRAM_BOT_TOKEN"):
        build_application(config)


# --------------------------------------------------------------------------- #
# network settings (connect timeout, proxy, bootstrap retries)
# --------------------------------------------------------------------------- #


def _request_kwargs(application) -> list[dict]:
    """The httpx kwargs of both request objects.

    Bot._request is (get_updates_request, regular_request); the getUpdates
    request is what bootstrap and polling go through. Both are configured
    identically, so the tests do not care about the order.
    """
    return [req._client_kwargs for req in application.bot._request]


def test_connect_timeout_is_applied_to_both_requests(config) -> None:
    """PTB's stock 5s connect timeout aborts startup on a slow network."""
    config.bot.connect_timeout = 20.0
    for kwargs in _request_kwargs(build_application(config)):
        assert kwargs["timeout"].connect == 20.0


def test_proxy_is_applied_to_both_requests(config) -> None:
    config.bot.proxy_url = "socks5://127.0.0.1:9050"
    for kwargs in _request_kwargs(build_application(config)):
        assert kwargs["proxy"] == "socks5://127.0.0.1:9050"


def test_no_proxy_by_default(config) -> None:
    for kwargs in _request_kwargs(build_application(config)):
        assert kwargs["proxy"] is None


def test_a_test_injected_bot_keeps_its_own_request_objects(config) -> None:
    """The builder's network settings must not touch an injected Bot."""
    config.bot.connect_timeout = 20.0
    for kwargs in _request_kwargs(build_application(config, bot=FakeBot())):
        assert kwargs["timeout"].connect == 5.0  # PTB default, untouched


# --------------------------------------------------------------------------- #
# group vs private chat routing
# --------------------------------------------------------------------------- #
#
# The bot username comes from ``FakeBot.get_me``: "lumi_test_bot". All the
# group tests use a supergroup with chat id GROUP_CHAT and check whether the
# owner message reaches the agent (or stays silent under mention mode).
GROUP_CHAT = -1001


def _group_text_update(bot: Bot, text: str, **kwargs: Any) -> Update:
    return make_update(bot, text, chat_id=GROUP_CHAT, chat_type="supergroup", **kwargs)


async def test_private_chat_replies_to_every_message(config) -> None:
    """Private chats are unaffected — current behaviour."""
    bot, _ = await send(config, [make_reply("hi back")], "hi")
    assert "hi back" in texts(bot)


async def test_group_chat_silent_without_mention(config) -> None:
    """Group chat, plain text, no mention → the bot does not reply at all."""
    bot, agent = await send(
        config,
        [make_reply("this should never be sent")],
        "hello group",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
    )
    assert bot.sent == []
    # The model was never called — gating happens before the agent loop.
    assert agent.llm.calls == []


async def test_group_chat_replies_when_mentioned(config) -> None:
    """An @botname mention in the text opens the gate."""
    mention_text = "hi @lumi_test_bot what's the weather"
    entities = [
        {"type": "mention", "offset": 3, "length": len("@lumi_test_bot")},
    ]
    bot, agent = await send(
        config,
        [make_reply("sunny")],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=entities,
    )
    assert "sunny" in texts(bot)
    assert agent.llm.calls


async def test_group_chat_replies_to_a_reply_to_the_bot(config) -> None:
    """Replying to a message from the bot is treated as addressing it."""
    reply_to_bot = {
        "message_id": 99,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {
            "id": 12345,
            "is_bot": True,
            "first_name": "Lumi",
            "username": "lumi_test_bot",
        },
        "text": "an earlier bot message",
    }
    bot, _ = await send(
        config,
        [make_reply("got it")],
        "thanks!",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        reply_to_message=reply_to_bot,
    )
    assert "got it" in texts(bot)


async def test_group_chat_does_not_reply_to_a_reply_to_a_human(config) -> None:
    """Replying to a non-bot message is not enough — the bot would spam the group."""
    reply_to_human = {
        "message_id": 99,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {"id": 777, "is_bot": False, "first_name": "Other", "username": "other"},
        "text": "an earlier human message",
    }
    bot, _ = await send(
        config,
        [make_reply("should never fire")],
        "ok",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        reply_to_message=reply_to_human,
    )
    assert bot.sent == []


async def test_a_mentioned_reply_carries_the_quoted_message_to_the_model(config) -> None:
    """``@bot`` under a reply to someone else: the quote must reach the model.

    The mention opens the gate, but the message being replied to never became
    a turn of this conversation — without folding it into the prompt the model
    is handed "try this" with nothing to point at.
    """
    reply_to_human = {
        "message_id": 99,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {"id": 777, "is_bot": False, "first_name": "Other", "username": "other"},
        "text": "the failing test is in tests/test_web.py",
    }
    mention_text = "@lumi_test_bot try to fix this"
    bot, agent = await send(
        config,
        [make_reply("on it")],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=[{"type": "mention", "offset": 0, "length": len("@lumi_test_bot")}],
        reply_to_message=reply_to_human,
    )
    assert "on it" in texts(bot)
    assert "the failing test is in tests/test_web.py" in prompts(agent)
    assert "try to fix this" in prompts(agent)


async def test_a_reply_quoting_a_media_message_says_what_it_quoted(config) -> None:
    """A quote with no text (a photo) is named, not silently dropped."""
    reply_to_photo = {
        "message_id": 98,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {"id": 777, "is_bot": False, "first_name": "Other", "username": "other"},
        "photo": [{"file_id": "p1", "file_unique_id": "pu1", "width": 90, "height": 60}],
    }
    mention_text = "@lumi_test_bot what is in this"
    _, agent = await send(
        config,
        [make_reply("no idea")],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=[{"type": "mention", "offset": 0, "length": len("@lumi_test_bot")}],
        reply_to_message=reply_to_photo,
    )
    assert "photo with no text" in prompts(agent)


def test_an_inaccessible_reply_uses_telegram_quote_excerpt() -> None:
    """A selected quote remains readable when Telegram hides the source message."""
    source = InaccessibleMessage(Chat(id=CHAT, type="private"), message_id=98)
    message = Message(
        message_id=99,
        date=datetime.now(UTC),
        chat=Chat(id=CHAT, type="private"),
        text="please handle this",
        reply_to_message=source,
        quote=TextQuote(text="the important line", position=0, is_manual=True),
    )

    prompt = _quoted_prefix(message)

    assert "the important line" in prompt
    assert "inaccessible" not in prompt


async def test_a_plain_message_gets_no_quote_prefix(config) -> None:
    """Not a reply → the model sees the text exactly as it was sent."""
    _, agent = await send(config, [make_reply("ok")], "just saying hi")
    assert any(message.get("content") == "just saying hi" for message in agent.llm.calls[0])


async def test_a_reply_chain_reaches_the_prompt_oldest_first(config) -> None:
    """A reply to a reply carries every link, in the order they were said.

    "no it isn't" answers the message *above* the quote, so one link is not
    enough — the chain is walked and rendered oldest first.
    """
    oldest = {
        "message_id": 96,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {"id": 777, "is_bot": False, "first_name": "Other", "username": "other"},
        "text": "the deploy token is expired",
    }
    middle = {
        "message_id": 97,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {"id": OWNER, "is_bot": False, "first_name": "Owner", "username": "owner"},
        "text": "which token though",
        "reply_to_message": oldest,
    }
    mention_text = "@lumi_test_bot fix it"
    _, agent = await send(
        config,
        [make_reply("on it")],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=[{"type": "mention", "offset": 0, "length": len("@lumi_test_bot")}],
        reply_to_message=middle,
    )
    prompt = prompts(agent)
    assert "reply chain" in prompt
    assert prompt.index("the deploy token is expired") < prompt.index("which token though")
    assert "fix it" in prompt


async def test_the_reply_chain_stops_at_five_links(config) -> None:
    """Telegram chains are unbounded; the prompt stops at five of them."""
    chat = {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"}
    node: dict[str, Any] | None = None
    for i in range(7):
        node = {
            "message_id": 200 + i,
            "date": int(time.time()),
            "chat": chat,
            "from": {"id": 777, "is_bot": False, "first_name": "Other", "username": "other"},
            "text": f"chain link {i}",
            **({"reply_to_message": node} if node is not None else {}),
        }
    mention_text = "@lumi_test_bot and this"
    _, agent = await send(
        config,
        [make_reply("ok")],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=[{"type": "mention", "offset": 0, "length": len("@lumi_test_bot")}],
        reply_to_message=node,
    )
    prompt = prompts(agent)
    assert "chain link 6" in prompt  # the direct quote
    assert "chain link 2" in prompt  # the fifth link back
    assert "chain link 1" not in prompt
    assert "chain link 0" not in prompt
    assert "chain cut at the cap" in prompt


async def test_an_unaddressed_group_message_is_kept_for_the_model(config) -> None:
    """The bot stays silent, but the room's line goes to the log.

    This is what `more_context` exists for: a dropped message is one the model
    will never see any other way.
    """
    bot, agent = await send(
        config,
        [make_reply("never sent")],
        "the deploy is broken again",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
    )
    assert bot.sent == []
    assert agent.llm.calls == []
    assert [entry.text for entry in CHATLOG.entries(GROUP_CHAT)] == ["the deploy is broken again"]


async def test_a_dropped_group_document_is_logged_with_its_saved_path(config) -> None:
    """A captioned document the bot drops is logged as media, with the path.

    Same as the dropped-photo rule: the attachment is saved under the chat's
    uploads and the log line names it, so `more_context` hands the model
    something it can read instead of a hole.
    """
    application, bot, _ = build(config, [make_reply("never sent")])
    await application.initialize()
    try:
        await application.process_update(
            make_document_update(
                bot,
                caption="see attached",
                chat_id=GROUP_CHAT,
                chat_type="supergroup",
            )
        )
    finally:
        await application.shutdown()
    assert bot.sent == []
    entries = CHATLOG.entries(GROUP_CHAT)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.kind == "document"
    assert entry.text == "see attached"
    assert entry.path.startswith(f"workspace/uploads/{GROUP_CHAT}/")


async def test_a_dropped_group_photo_is_logged_with_its_saved_path(config) -> None:
    """A captioned photo the bot drops is logged as media, with the saved path.

    It used to be logged as nothing at all, which left "as they said above"
    with a hole exactly where someone had sent the thing being talked about.
    """
    application, bot, _ = build(config, [make_reply("never sent")])
    await application.initialize()
    try:
        await application.process_update(
            _make_photo_update(
                bot,
                caption="look at this",
                chat_id=GROUP_CHAT,
                chat_type="supergroup",
            )
        )
    finally:
        await application.shutdown()
    assert bot.sent == []
    entries = CHATLOG.entries(GROUP_CHAT)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.kind == "photo"
    assert entry.text == "look at this"
    assert entry.path.startswith(f"workspace/uploads/{GROUP_CHAT}/photo-")


async def test_a_mentioned_group_message_is_not_logged(config) -> None:
    """An addressed message is already in the conversation — logging it would
    show the model the same line twice."""
    mention_text = "@lumi_test_bot hello"
    await send(
        config,
        [make_reply("hi")],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=[{"type": "mention", "offset": 0, "length": len("@lumi_test_bot")}],
    )
    assert CHATLOG.entries(GROUP_CHAT) == []


async def test_a_strangers_chatter_in_a_group_is_logged(config) -> None:
    """Silent for the stranger, visible in the log: the not-whitelisted path
    records too, so a room the bot refuses still reads as a room."""
    bot, agent = await send(
        config,
        [make_reply("never sent")],
        "anyone seen the release notes?",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        user_id=STRANGER,
    )
    assert bot.sent == []
    assert agent.llm.calls == []
    assert [entry.text for entry in CHATLOG.entries(GROUP_CHAT)] == [
        "anyone seen the release notes?"
    ]
    assert CHATLOG.entries(GROUP_CHAT)[0].author  # a name the model can quote


async def test_a_private_chat_is_not_logged(config) -> None:
    """Every private message becomes a turn, so logging it would only
    duplicate the transcript."""
    bot, _ = await send(config, [make_reply("hi back")], "hello")
    assert "hi back" in texts(bot)
    assert CHATLOG.entries(CHAT) == []


async def test_group_chat_does_not_reply_to_a_reply_to_another_bot(config) -> None:
    """A reply to *another* bot in the room is not a reply to this bot.

    "is a bot" is not enough: the reply has to be one of ours, matched by
    username. Otherwise every bot in a group would answer every reply.
    """
    reply_to_other_bot = {
        "message_id": 99,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {
            "id": 54321,
            "is_bot": True,
            "first_name": "Some Other Bot",
            "username": "some_other_bot",
        },
        "text": "an earlier message from another bot",
    }
    bot, agent = await send(
        config,
        [make_reply("should never fire")],
        "ok",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        reply_to_message=reply_to_other_bot,
    )
    assert bot.sent == []
    assert agent.llm.calls == []


async def test_group_chat_runs_a_command_sent_as_a_reply_to_the_bot(config) -> None:
    """Quoting a command under the bot's own answer addresses the bot.

    Telegram hands a replied-to command to the bot that wrote the message it
    replies to, so the ``@botname`` suffix is not needed here.
    """
    reply_to_bot = {
        "message_id": 99,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {
            "id": 12345,
            "is_bot": True,
            "first_name": "Lumi",
            "username": "lumi_test_bot",
        },
        "text": "an earlier bot message",
    }
    bot, _ = await send(
        config,
        [],
        "/start",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        reply_to_message=reply_to_bot,
    )
    assert "confirmation" in texts(bot).lower()


async def test_a_stranger_replying_to_the_bot_is_told_it_is_private(config) -> None:
    """A reply to the bot counts as addressing it — so it gets the refusal."""
    reply_to_bot = {
        "message_id": 99,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {
            "id": 12345,
            "is_bot": True,
            "first_name": "Lumi",
            "username": "lumi_test_bot",
        },
        "text": "an earlier bot message",
    }
    bot, _ = await send(
        config,
        [],
        "are you there?",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        reply_to_message=reply_to_bot,
        user_id=STRANGER,
    )
    assert "not whitelisted" in texts(bot).lower()


async def test_a_stranger_replying_to_another_stranger_is_ignored(config) -> None:
    """A stranger talking to another stranger never reaches the bot at all."""
    reply_to_stranger = {
        "message_id": 99,
        "date": int(time.time()),
        "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
        "from": {"id": 777, "is_bot": False, "first_name": "Other", "username": "other"},
        "text": "an earlier human message",
    }
    bot, agent = await send(
        config,
        [make_reply("should never fire")],
        "same here",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        reply_to_message=reply_to_stranger,
        user_id=STRANGER,
    )
    assert bot.sent == []
    assert agent.llm.calls == []


async def test_group_chat_slash_command_targeting_the_bot(config) -> None:
    """/start@lumi_test_bot in a group runs the command — it names the bot."""
    bot, _ = await send(
        config, [], "/start@lumi_test_bot", chat_id=GROUP_CHAT, chat_type="supergroup"
    )
    assert "confirmation" in texts(bot).lower()


async def test_group_chat_plain_slash_command_is_silent(config) -> None:
    """Plain /start in a group is dropped — Telegram routes that elsewhere."""
    bot, _ = await send(config, [], "/start", chat_id=GROUP_CHAT, chat_type="supergroup")
    assert bot.sent == []


async def test_group_chat_slash_command_targeting_another_bot_is_silent(config) -> None:
    """/start@some_other_bot must not fire this bot's handlers."""
    bot, _ = await send(
        config, [], "/start@some_other_bot", chat_id=GROUP_CHAT, chat_type="supergroup"
    )
    assert bot.sent == []


async def test_group_chat_unknown_command_without_address_is_silent(config) -> None:
    """Unknown slash commands in a group are dropped too."""
    bot, _ = await send(config, [], "/random_typo", chat_id=GROUP_CHAT, chat_type="supergroup")
    assert bot.sent == []


async def test_group_chat_always_mode_replies_without_mention(config) -> None:
    """With ``group_reply_mode = \"always\"`` every owner message goes through."""
    config.bot.group_reply_mode = "always"
    bot, _ = await send(
        config,
        [make_reply("always on")],
        "hi group",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
    )
    assert "always on" in texts(bot)


async def test_group_chat_off_mode_is_silent_even_with_mention(config) -> None:
    """With ``group_reply_mode = \"off\"`` nothing reaches the bot, ever."""
    config.bot.group_reply_mode = "off"
    mention_text = "hi @lumi_test_bot"
    entities = [{"type": "mention", "offset": 3, "length": len("@lumi_test_bot")}]
    bot, _ = await send(
        config,
        [make_reply("should not fire")],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=entities,
    )
    assert bot.sent == []


async def test_always_reply_chats_overrides_the_mode(config) -> None:
    """A chat listed in ``always_reply_chats`` answers even under ``off`` mode."""
    config.bot.group_reply_mode = "off"
    config.bot.always_reply_chats = [str(GROUP_CHAT)]
    bot, _ = await send(
        config,
        [make_reply("lab here")],
        "hi",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
    )
    assert "lab here" in texts(bot)


async def test_private_chat_ignores_always_reply_chats(config) -> None:
    """Private chats always reply, with or without the whitelist."""
    config.bot.group_reply_mode = "off"
    config.bot.always_reply_chats = ["-1009999"]  # not this chat
    bot, _ = await send(config, [make_reply("private reply")], "hi")
    assert "private reply" in texts(bot)


async def test_unknown_command_in_private_chat_still_works(config) -> None:
    """The gating must not break existing behaviour in private chats."""
    bot, _ = await send(config, [], "/typo_here")
    assert "i don't know" in texts(bot).lower()


async def test_non_text_in_group_is_silent(config) -> None:
    """A photo in a group without a mention does not even trigger 'i read text only'."""
    bot, _ = await send_photo_in_group(config)
    assert bot.sent == []


async def test_photo_in_group_with_mention_reaches_the_agent(config) -> None:
    """A captioned photo that mentions the bot is sent to the model."""
    bot, agent = await send_photo_in_group(config, mention_text="@lumi_test_bot")
    assert agent.llm.calls, "a mentioned photo in a group should reach the model"


async def test_a_stranger_in_a_group_is_ignored_until_they_address_the_bot(config) -> None:
    """An unaddressed group message from a stranger gets no answer at all.

    Answering every stranger would make the bot announce itself in every
    conversation the room happens to have — the opposite of "only reply when
    mentioned".
    """
    bot, agent = await send(
        config,
        [make_reply("should never be sent")],
        "just chatting",
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        user_id=STRANGER,
    )
    assert bot.sent == []
    assert agent.llm.calls == []


async def test_a_stranger_who_mentions_the_bot_is_told_it_is_private(config) -> None:
    """Addressing the bot does get an answer — the refusal, not silence."""
    mention_text = "hi @lumi_test_bot"
    entities = [{"type": "mention", "offset": 3, "length": len("@lumi_test_bot")}]
    bot, _ = await send(
        config,
        [],
        mention_text,
        chat_id=GROUP_CHAT,
        chat_type="supergroup",
        entities=entities,
        user_id=STRANGER,
    )
    assert "not whitelisted" in texts(bot).lower()


# --------------------------------------------------------------------------- #
# arriving in a group
# --------------------------------------------------------------------------- #


async def test_the_bot_is_silent_when_it_is_added_to_a_group(config) -> None:
    """Telegram announces the bot's arrival as a service message.

    There is nothing to answer there: the bot must not reply "i read text and
    images only" to its own arrival, and must not greet the room either.
    """
    application, bot, agent = build(config, [make_reply("should never be sent")])
    await application.initialize()
    update = Update.de_json(
        {
            "update_id": 11,
            "message": {
                "message_id": 12,
                "date": int(time.time()),
                "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
                "from": {"id": OWNER, "is_bot": False, "first_name": "Owner", "username": "owner"},
                # The Bot API's newer name for the same service message.
                "new_chat_participants": [
                    {
                        "id": 12345,
                        "is_bot": True,
                        "first_name": "Lumi",
                        "username": "lumi_test_bot",
                    }
                ],
            },
        },
        bot,
    )
    try:
        await application.process_update(update)
    finally:
        await application.shutdown()

    assert bot.sent == []
    assert agent.llm.calls == []


async def test_the_membership_update_itself_is_silent(config) -> None:
    """The ``my_chat_member`` event is logged, never answered."""
    application, bot, agent = build(config, [make_reply("should never be sent")])
    await application.initialize()
    update = Update.de_json(
        {
            "update_id": 13,
            "my_chat_member": {
                "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
                "from": {"id": OWNER, "is_bot": False, "first_name": "Owner", "username": "owner"},
                "date": int(time.time()),
                "old_chat_member": {
                    "user": {
                        "id": 12345,
                        "is_bot": True,
                        "first_name": "Lumi",
                        "username": "lumi_test_bot",
                    },
                    "status": "left",
                },
                "new_chat_member": {
                    "user": {
                        "id": 12345,
                        "is_bot": True,
                        "first_name": "Lumi",
                        "username": "lumi_test_bot",
                    },
                    "status": "member",
                },
            },
        },
        bot,
    )
    try:
        await application.process_update(update)
    finally:
        await application.shutdown()

    assert bot.sent == []
    assert agent.llm.calls == []


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


async def send_photo_in_group(config, *, mention_text: str | None = None) -> tuple[Any, Agent]:
    """Send a non-text (photo) message into the group chat.

    ``mention_text`` is set as the photo's caption and a matching ``mention``
    entity is added — that is how a real photo-with-caption arrives when
    someone tags the bot.
    """
    application, bot, agent = build(config, [make_reply("a photo of something")])
    await application.initialize()
    caption = mention_text or ""
    caption_entities = (
        [{"type": "mention", "offset": 0, "length": len(caption)}] if caption else None
    )
    update = Update.de_json(
        {
            "update_id": 1,
            "message": {
                "message_id": 1,
                "date": int(time.time()),
                "chat": {"id": GROUP_CHAT, "type": "supergroup", "title": "Lab"},
                "from": {"id": OWNER, "is_bot": False, "first_name": "Owner", "username": "owner"},
                "photo": [{"file_id": "p1", "file_unique_id": "u1", "width": 1, "height": 1}],
                "caption": caption or None,
                "caption_entities": caption_entities,
            },
        },
        bot,
    )
    try:
        await application.process_update(update)
    finally:
        await application.shutdown()
    return bot, agent


# --------------------------------------------------------------------------- #
# whitelist system
# --------------------------------------------------------------------------- #

WHITELISTED_USER = 555
WHITELISTED_GROUP = -2002


async def test_whitelisted_user_can_use_the_bot(config) -> None:
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [make_reply("hello friend")], "hi", user_id=WHITELISTED_USER)
    assert "hello friend" in texts(bot)


async def test_whitelisted_user_cannot_manage_whitelist(config) -> None:
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [], "/whitelist", user_id=WHITELISTED_USER)
    assert "only the owner" in texts(bot).lower()


async def test_non_whitelisted_user_is_still_rejected(config) -> None:
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [make_reply("should never be sent")], "hi", user_id=STRANGER)
    assert "not whitelisted" in texts(bot).lower()
    assert "should never be sent" not in texts(bot)


async def test_whitelisted_group_still_requires_a_mention(config) -> None:
    """A whitelisted group is still a group: no mention, no answer.

    The whitelist says *who* the bot talks to, never *when* — a whitelisted
    room is still answered only when the bot is addressed.
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    bot, agent = await send(
        config,
        [make_reply("should not fire")],
        "hello group",
        chat_id=WHITELISTED_GROUP,
        chat_type="supergroup",
    )
    assert bot.sent == []
    assert agent.llm.calls == []


async def test_whitelisted_group_answers_any_member_that_mentions_the_bot(config) -> None:
    """In a whitelisted group the bot answers the room, not just the owner."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    mention_text = "hi @lumi_test_bot"
    entities = [{"type": "mention", "offset": 3, "length": len("@lumi_test_bot")}]
    bot, agent = await send(
        config,
        [make_reply("hello stranger")],
        mention_text,
        chat_id=WHITELISTED_GROUP,
        chat_type="supergroup",
        entities=entities,
        user_id=STRANGER,
    )
    assert "hello stranger" in texts(bot)
    assert agent.llm.calls


async def test_non_whitelisted_group_still_requires_mention(config) -> None:
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    bot, agent = await send(
        config,
        [make_reply("should not fire")],
        "hello group",
        chat_id=-9999,
        chat_type="supergroup",
    )
    assert bot.sent == []
    assert agent.llm.calls == []


async def test_owner_can_add_user_to_whitelist(config) -> None:
    bot, _ = await send(config, [], "/whitelist_add_user 777")
    assert "added" in texts(bot).lower()
    assert "777" in texts(bot)


async def test_owner_can_remove_user_from_whitelist(config) -> None:
    config.bot.whitelisted_users = ["777"]
    bot, _ = await send(config, [], "/whitelist_remove_user 777")
    assert "removed" in texts(bot).lower()


async def test_owner_can_add_group_to_whitelist(config) -> None:
    bot, _ = await send(config, [], "/whitelist_add_group -100123")
    assert "added" in texts(bot).lower()
    assert "-100123" in texts(bot)


async def test_owner_can_remove_group_from_whitelist(config) -> None:
    config.bot.whitelisted_groups = ["-100123"]
    bot, _ = await send(config, [], "/whitelist_remove_group -100123")
    assert "removed" in texts(bot).lower()


async def test_whitelist_command_shows_current_lists(config) -> None:
    config.bot.whitelisted_users = ["555"]
    config.bot.whitelisted_groups = ["-2002"]
    bot, _ = await send(config, [], "/whitelist")
    body = texts(bot)
    assert "whitelist" in body.lower()
    assert "555" in body
    assert "-2002" in body


async def test_whitelist_add_user_requires_id(config) -> None:
    bot, _ = await send(config, [], "/whitelist_add_user")
    assert "usage" in texts(bot).lower()


async def test_whitelist_add_group_requires_id(config) -> None:
    bot, _ = await send(config, [], "/whitelist_add_group")
    assert "usage" in texts(bot).lower()


async def test_whitelist_add_user_rejects_non_integer(config) -> None:
    bot, _ = await send(config, [], "/whitelist_add_user abc")
    assert "not a valid id" in texts(bot).lower()


async def test_whitelist_add_group_rejects_non_integer(config) -> None:
    bot, _ = await send(config, [], "/whitelist_add_group xyz")
    assert "not a valid id" in texts(bot).lower()


async def test_a_new_user_is_allowed_without_a_restart(config) -> None:
    """``/whitelist_add_user`` must take effect on the *running* application.

    The authorisation filter used to be a snapshot of the id list taken once
    when handlers were built, so the command reported "added" while the very
    next message from that user still fell through to "this bot is private" —
    until the process was restarted.
    """
    application, bot, agent = build(config, [make_reply("hello new user")])
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "/whitelist_add_user 777"))
        assert "added" in texts(bot).lower()
        # Same application, no restart — the new id must pass the filter now.
        await application.process_update(make_update(bot, "hi lumi", user_id=777))
    finally:
        await application.shutdown()

    assert "not whitelisted" not in texts(bot).lower()
    assert "hello new user" in texts(bot)
    assert agent.llm.calls, "the newly whitelisted user should reach the model"


async def test_an_added_whitelist_entry_survives_a_restart(config) -> None:
    """The whitelist must be persisted where the next process reads it back.

    A fresh process has none of the in-memory state, so the add is only real
    if ``build_handlers`` repopulates the config from disk.
    """
    application, bot, _ = build(config, [])
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "/whitelist_add_user 777"))
    finally:
        await application.shutdown()
    assert "added" in texts(bot).lower()

    # Simulate the restart: no in-memory whitelist, fresh handlers.
    config.bot.whitelisted_users = []
    application, bot, agent = build(config, [make_reply("hello again")])
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "hi again", user_id=777))
    finally:
        await application.shutdown()

    assert "not whitelisted" not in texts(bot).lower()
    assert "hello again" in texts(bot)


async def test_saving_the_whitelist_leaves_config_local_toml_alone(config) -> None:
    """Persisting the whitelist must not rewrite the user's config.

    It used to round-trip ``config.local.toml`` through a hand-rolled TOML
    writer that cannot escape newlines: one multi-line value became invalid
    TOML, and the next boot refused to start with a configuration error.
    """
    from lumi.config import load_config

    local = config.root / "config.local.toml"
    local.write_text(
        '[bot]\nstartup_chat_id = """\n42\n"""\n[llm]\ncontext_window = 128000\n',
        encoding="utf-8",
    )
    before = local.read_bytes()

    application, bot, _ = build(config, [])
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "/whitelist_add_user 777"))
    finally:
        await application.shutdown()

    assert "added" in texts(bot).lower()
    assert local.read_bytes() == before, "config.local.toml must be left alone"
    saved = json.loads((config.root / "data" / "whitelist.json").read_text(encoding="utf-8"))
    assert "777" in saved["whitelisted_users"]
    # The file still parses — a ConfigError here means boot is broken.
    assert load_config(config.root).llm.context_window == 128_000


# --------------------------------------------------------------------------- #
# vision support
# --------------------------------------------------------------------------- #


class _FakeFile:
    """A minimal file object that supports download_as_bytearray."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    async def download_as_bytearray(self, **kwargs: Any) -> bytearray:
        return bytearray(self._data)


class FakePhotoBot(FakeBot):
    """A FakeBot that can serve a real image for photo downloads."""

    def __init__(self, image_bytes: bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100) -> None:
        super().__init__()
        self._image_bytes = image_bytes

    async def get_file(self, file_id: str, **kwargs: Any) -> Any:
        return _FakeFile(self._image_bytes)


def _make_photo_update(
    bot: Bot,
    *,
    caption: str | None = None,
    chat_id: int = CHAT,
    chat_type: str = "private",
    user_id: int = OWNER,
    message_id: int = 1,
) -> Update:
    message: dict[str, Any] = {
        "message_id": message_id,
        "date": int(time.time()),
        "chat": {"id": chat_id, "type": chat_type, "title": "Lab"},
        "from": {"id": user_id, "is_bot": False, "first_name": "Owner", "username": "owner"},
        "photo": [
            {"file_id": "small", "file_unique_id": "s1", "width": 90, "height": 90},
            {"file_id": "large", "file_unique_id": "l1", "width": 800, "height": 600},
        ],
    }
    if caption is not None:
        message["caption"] = caption
        # Real Telegram sends a `mention` entity alongside the @handle in the
        # caption; group routing keys off the entity, not the raw text.
        if caption.startswith("@"):
            handle = caption.split(maxsplit=1)[0]
            message["caption_entities"] = [{"type": "mention", "offset": 0, "length": len(handle)}]
    return Update.de_json({"update_id": message_id, "message": message}, bot)


async def test_photo_is_sent_to_the_model_as_base64(config) -> None:
    """A photo message triggers a multimodal LLM call with the image embedded."""
    image_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    )
    bot = FakePhotoBot(image_bytes)
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("i see a cat")]),
    )
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(_make_photo_update(bot, caption="what is this?"))
    finally:
        await application.shutdown()

    assert "i see a cat" in texts(bot)
    # The LLM should have received a multimodal message with image content.
    assert agent.llm.calls, "the model should have been called"
    user_messages = [m for m in agent.llm.calls[0] if m.get("role") == "user"]
    assert user_messages, "there should be a user message"
    last_user = user_messages[-1]
    content = last_user["content"]
    assert isinstance(content, list), "content should be a multimodal array"
    types = [part["type"] for part in content]
    assert "text" in types
    assert "image_url" in types
    image_part = next(p for p in content if p["type"] == "image_url")
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")


async def test_photo_without_caption_gets_default_prompt(config) -> None:
    """A photo with no caption gets a default 'what's in this image?' prompt."""
    image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
    bot = FakePhotoBot(image_bytes)
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("looks like a diagram")]),
    )
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(_make_photo_update(bot))
    finally:
        await application.shutdown()

    assert "looks like a diagram" in texts(bot)
    user_messages = [m for m in agent.llm.calls[0] if m.get("role") == "user"]
    last_user = user_messages[-1]
    content = last_user["content"]
    text_part = next(p for p in content if p["type"] == "text")
    assert "what" in text_part["text"].lower()


async def test_photo_caption_reaches_the_model(config) -> None:
    """The caption *is* the question (README: "The caption becomes your question").

    A photo has ``text = None``, so it never matches the text filter and lands
    in the non-text handler — a caption handled only in the text path is
    silently dropped and the model gets the canned default instead.
    """
    bot = FakePhotoBot(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("it is a stack trace")]),
    )
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(
            _make_photo_update(bot, caption="what does this error mean?")
        )
    finally:
        await application.shutdown()

    assert "it is a stack trace" in texts(bot)
    user_messages = [m for m in agent.llm.calls[0] if m.get("role") == "user"]
    content = user_messages[-1]["content"]
    text_part = next(p for p in content if p["type"] == "text")
    assert "what does this error mean?" in text_part["text"], "caption never reached the model"
    assert "what's in this image?" not in text_part["text"]


async def test_photo_download_failure_gracefully(config) -> None:
    """If the photo download fails, the bot says so instead of crashing."""

    class FailingPhotoBot(FakePhotoBot):
        async def get_file(self, file_id: str, **kwargs: Any) -> Any:
            from telegram.error import TelegramError

            raise TelegramError("file unavailable")

    bot = FailingPhotoBot()
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("should never be sent")]),
    )
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(_make_photo_update(bot, caption="what is this?"))
    finally:
        await application.shutdown()

    assert "couldn't download" in texts(bot).lower()
    assert agent.llm.calls == [], "the model should not have been called"


async def test_photo_in_group_with_mention_replies(config) -> None:
    """A photo with a mention in a group triggers a vision reply."""
    image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
    bot = FakePhotoBot(image_bytes)
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("that's a screenshot of code")]),
    )
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(
            _make_photo_update(
                bot,
                caption="@lumi_test_bot what is this?",
                chat_id=GROUP_CHAT,
                chat_type="supergroup",
            )
        )
    finally:
        await application.shutdown()

    assert "screenshot" in texts(bot)


async def test_photo_in_group_without_mention_is_silent(config) -> None:
    """A photo without a mention in a group is ignored (mention mode)."""
    image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
    bot = FakePhotoBot(image_bytes)
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("should not fire")]),
    )
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(
            _make_photo_update(
                bot, caption="what is this?", chat_id=GROUP_CHAT, chat_type="supergroup"
            )
        )
    finally:
        await application.shutdown()

    assert bot.sent == []
    assert agent.llm.calls == []


# --------------------------------------------------------------------------- #
# file delivery and document intake
# --------------------------------------------------------------------------- #


async def test_a_model_written_file_is_delivered_as_a_document(config, monkeypatch) -> None:
    """The full out path: the model writes with upload:true, the chat gets a file."""
    # Pre-existing and empty, so the session-freshness gate (finding 3b) is not
    # what this test is exercising — it would stop the turn for an owner tap.
    # ctime cannot be backdated, so shift the gate instead (see test_tools.predate_session).
    monkeypatch.setattr("lumi.tools.files.SESSION_START", time.time() + 60)
    report = config.shell_cwd / "report.md"
    report.write_text("", encoding="utf-8")
    backdate(report)
    application, bot, agent = build(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "c1",
                        "files",
                        {
                            "action": "write",
                            "path": "workspace/report.md",
                            "content": "# Report\n\ncontents here",
                            "upload": True,
                        },
                    )
                ],
            ),
            make_reply("here is the report"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "make me a report"))
    finally:
        await application.shutdown()

    assert "here is the report" in texts(bot)
    docs = documents(bot)
    assert len(docs) == 1
    assert docs[0]["document"] == b"# Report\n\ncontents here"
    assert "report.md" in docs[0]["caption"]


async def test_an_upload_action_result_is_delivered(config) -> None:
    """The files.upload action, driven by the model, reaches the chat."""
    (config.shell_cwd / "shell-made.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    application, bot, agent = build(
        config,
        [
            make_reply(
                "", [("c1", "files", {"action": "upload", "path": "workspace/shell-made.csv"})]
            ),
            make_reply("sent it"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "send me that csv"))
    finally:
        await application.shutdown()

    docs = documents(bot)
    assert len(docs) == 1
    assert docs[0]["document"] == b"a,b\n1,2\n"


async def test_a_plain_turn_sends_no_document(config) -> None:
    bot, _ = await send(config, [make_reply("just words")], "hi")
    assert documents(bot) == []


async def test_the_document_caption_is_plain_and_identifies_the_file(config) -> None:
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "files", {"action": "upload", "path": "workspace/notes.md"})]),
            make_reply("ok"),
        ],
    )
    (config.shell_cwd / "notes.md").write_text("note", encoding="utf-8")
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "send notes"))
    finally:
        await application.shutdown()

    docs = documents(bot)
    assert docs, "the file must be delivered"
    caption = docs[0]["caption"]
    assert "notes.md" in caption
    assert "from files" in caption, "the origin names the tool that produced it"


# A 1x1 transparent PNG: enough for Telegram's photo path, small for the repo.
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c626001000000ffff03000006000557bfabd40000000049454e44ae426082"
)


async def test_an_uploaded_image_is_delivered_as_a_photo(config) -> None:
    """A picture travels as a photo so it displays inline, not as an attachment."""
    application, bot, _ = build(
        config,
        [
            make_reply("", [("c1", "files", {"action": "upload", "path": "workspace/pic.png"})]),
            make_reply("here it is"),
        ],
    )
    (config.shell_cwd / "pic.png").write_bytes(PNG_BYTES)
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "send the picture"))
    finally:
        await application.shutdown()

    pics = photos(bot)
    assert len(pics) == 1, "the png must go out as a photo"
    assert pics[0]["photo"] == PNG_BYTES
    assert documents(bot) == [], "a delivered photo must not be doubled as a document"


async def test_a_rejected_photo_falls_back_to_a_document(config) -> None:
    """If the photo send fails, the file still reaches the owner as a document."""

    class NoPhotoBot(FakeBot):
        async def send_photo(self, chat_id: Any, photo: Any = None, **kwargs: Any) -> Any:
            from telegram.error import BadRequest

            raise BadRequest("photo rejected")

    application, bot, _ = build(
        config,
        [
            make_reply("", [("c1", "files", {"action": "upload", "path": "workspace/pic.png"})]),
            make_reply("here it is"),
        ],
        bot=NoPhotoBot(),
    )
    (config.shell_cwd / "pic.png").write_bytes(PNG_BYTES)
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "send the picture"))
    finally:
        await application.shutdown()

    docs = documents(bot)
    assert docs, "the fallback must still deliver the file"
    assert docs[0]["document"] == PNG_BYTES


async def test_a_failed_delivery_degrades_to_a_path(config, monkeypatch) -> None:
    """If reply_document fails, the owner still learns where the file lives."""
    from telegram.error import TelegramError

    class NoSendBot(FakeBot):
        async def send_document(self, chat_id: Any, document: Any = None, **kwargs: Any) -> Any:
            raise TelegramError("attachment rejected")

    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM(
            [
                make_reply(
                    "", [("c1", "files", {"action": "upload", "path": "workspace/doomed.md"})]
                ),
                make_reply("here you go"),
            ]
        ),
    )
    bot = NoSendBot()
    application = build_application(config, agent, bot=bot)
    (config.shell_cwd / "doomed.md").write_text("x", encoding="utf-8")
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "send it"))
    finally:
        await application.shutdown()

    body = texts(bot)
    assert "couldn't attach" in body
    assert "workspace/doomed.md" in body
    assert "here you go" in body, "the turn itself still succeeded"


class FakeDocBot(FakeBot):
    """A FakeBot whose get_file serves real text bytes for document downloads."""

    def __init__(self, data: bytes = b"hello world") -> None:
        super().__init__()
        self._data = data

    async def get_file(self, file_id: str, **kwargs: Any) -> Any:
        return _FakeFile(self._data)


async def test_a_document_message_is_stored_and_announced(config) -> None:
    """The in path: an owner uploads a file, it lands in workspace/uploads/."""
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("it's a shopping list")]),
    )
    bot = FakeDocBot(b"hello world")
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(
            make_document_update(bot, caption="what did i write here?")
        )
    finally:
        await application.shutdown()

    body = texts(bot)
    assert "workspace/uploads/42/notes.txt" in body
    assert "11 bytes" in body

    stored = config.root / "workspace" / "uploads" / "42" / "notes.txt"
    assert stored.is_file()
    assert stored.read_bytes() == b"hello world"

    # The model got a prompt naming the file and the caption.
    assert agent.llm.calls, "the model should be asked about the document"
    last_user = [m for m in agent.llm.calls[0] if m["role"] == "user"][-1]
    prompt = last_user["content"]
    assert isinstance(prompt, str)
    assert "workspace/uploads/42/notes.txt" in prompt
    assert "what did i write here?" in prompt


async def test_a_document_without_a_caption_gets_a_default_prompt(config) -> None:
    memory = make_store(config)
    agent = Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=FakeLLM([make_reply("it's a list")]),
    )
    bot = FakeDocBot()
    application = build_application(config, agent, bot=bot)
    await application.initialize()
    try:
        await application.process_update(make_document_update(bot))
    finally:
        await application.shutdown()

    last_user = [m for m in agent.llm.calls[0] if m["role"] == "user"][-1]
    assert "what is this file" in last_user["content"].lower()


async def test_a_disallowed_document_is_refused_politely(config) -> None:
    application, bot, agent = build(config, [make_reply("never")])
    await application.initialize()
    try:
        await application.process_update(make_document_update(bot, file_name="program.exe"))
    finally:
        await application.shutdown()

    assert "can't take that file" in texts(bot)
    assert agent.llm.calls == []


async def test_a_document_download_failure_explains_itself(config) -> None:
    from telegram.error import TelegramError

    application, bot, agent = build(config, [make_reply("never")])
    await application.initialize()
    try:

        async def fail_get_file(self, file_id: str, **kwargs: Any) -> Any:
            raise TelegramError("file gone")

        original = FakeBot.get_file
        FakeBot.get_file = fail_get_file
        try:
            await application.process_update(make_document_update(bot))
        finally:
            FakeBot.get_file = original
    finally:
        await application.shutdown()

    assert "couldn't download that file" in texts(bot)
    assert agent.llm.calls == []


async def test_document_intake_in_a_group_without_mention_is_silent(config) -> None:
    """Group rules apply to documents exactly as to text and photos."""
    application, bot, agent = build(config, [make_reply("never")])
    await application.initialize()
    try:
        await application.process_update(
            make_document_update(bot, chat_id=GROUP_CHAT, chat_type="supergroup")
        )
    finally:
        await application.shutdown()

    assert bot.sent == []
    assert agent.llm.calls == []


async def test_document_intake_respects_the_whitelist(config) -> None:
    application, bot, agent = build(config, [make_reply("never")])
    await application.initialize()
    try:
        await application.process_update(make_document_update(bot, user_id=STRANGER))
    finally:
        await application.shutdown()

    assert "not whitelisted" in texts(bot).lower()
    assert agent.llm.calls == []
    stored = config.root / "workspace" / "uploads"
    assert not stored.exists(), "a stranger's file must not be stored"


# --------------------------------------------------------------------------- #
# reasoning / the step feed
# --------------------------------------------------------------------------- #


THINKING = "first I checked the spelling, then the plural, so four"


async def test_the_thinking_trace_is_never_spelled_out_in_the_chat(config) -> None:
    """The trace stays internal — not shown, not behind a button. What the
    chat sees is the answer and, on tool turns, the step list."""
    bot, _ = await send(config, [make_reply("four", reasoning=THINKING)], "how many r's?")
    assert THINKING not in texts(bot)
    assert "four" in texts(bot)


async def test_a_tool_turn_shows_the_steps_it_took(config) -> None:
    """The live note reads like a receipt of the turn: thinking, then each
    tool — and it sits above the answer, in the order it happened."""
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("it said hi"),
        ],
        "run echo hi",
    )
    body = texts(bot)
    step_message = next(m for m in bot.sent if "Run Bash" in m["text"])
    assert step_message["text"].splitlines() == ["🧠 Thinking", "💻 Run Bash"]
    assert body.index("Run Bash") < body.index("it said hi")


async def test_the_step_list_is_edited_in_place(config) -> None:
    """One message that grows, not a new message per step: a chat scrolled
    back to an old turn must not fill with progress chatter."""
    application, bot, _ = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("it said hi"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "run echo hi"))
    finally:
        await application.shutdown()

    step_messages = [m for m in bot.sent if "Thinking" in m["text"]]
    assert len(step_messages) == 1
    assert bot.edits, "subsequent steps must edit that message, not re-send"
    assert "🧠 Thinking" in bot.edits[0]["text"]
    assert "💻 Run Bash" in bot.edits[0]["text"]


async def test_a_turn_without_tools_posts_no_step_message(config) -> None:
    """A plain answer is just the answer — the step note earns its place by
    reporting work, not by being there."""
    bot, _ = await send(config, [make_reply("four")], "how many r's?")
    assert "🧠" not in texts(bot)
    assert not [m for m in bot.sent if m.get("reply_markup")]


async def test_repeated_model_calls_do_not_stack_thinking_lines(config) -> None:
    """Every iteration starts with a model call; the header belongs on screen
    once."""
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})], reasoning="run it"),
            make_reply("it said hi", reasoning="it worked"),
        ],
        "run echo hi",
    )
    assert texts(bot).count("🧠 Thinking") == 1


async def test_steps_can_be_turned_off(config) -> None:
    config.llm.show_reasoning = False
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("it said hi"),
        ],
        "run echo hi",
    )
    assert "🧠" not in texts(bot)
    assert "it said hi" in texts(bot)


async def test_a_long_step_run_folds_into_a_summary_and_one_tap() -> None:
    """Past three steps the feed is one line plus a collapsed quote that still
    carries every step — no "… earlier" marker, so nothing is cut off."""
    bot = FakeBot()
    feed = StepFeed(bot, CHAT)

    for _ in range(4):
        await feed.step("thinking")
        await feed.step("tool", "read_file")

    rendered = bot.edits[-1]["text"]
    assert rendered.startswith("▸ 8 steps\n<blockquote expandable>")
    assert rendered.endswith("</blockquote>")
    assert rendered.count("🧠 Thinking") == 4  # the steps themselves, no recap
    assert "earlier" not in rendered

    # A pause closes the note without pretending the wait was a step.
    await feed.paused()
    folded = bot.edits[-1]["text"]
    assert folded.splitlines()[0] == "▸ 8 steps"
    assert folded.splitlines()[-1] == "⏸ Waiting for your approval</blockquote>"


async def test_every_step_kind_folds_the_same_way() -> None:
    """Not only thinking/bash/read: web search and fetch, MCP, grep and a tool
    the feed has never heard of all count into the same one-line fold, and the
    fold carries the labels and nothing else."""
    bot = FakeBot()
    feed = StepFeed(bot, CHAT)

    labels = [
        ("thinking", ""),
        ("tool", "web.search"),
        ("tool", "web.fetch"),
        ("tool", "mcp.execute"),
        ("tool", "grep"),
        ("tool", "brand_new_tool"),
    ]
    for kind, detail in labels:
        await feed.step(kind, detail)

    rendered = bot.edits[-1]["text"]
    summary, quoted = rendered.split("\n", 1)
    assert summary == "▸ 6 steps"
    assert quoted == (
        "<blockquote expandable>🧠 Thinking\n🌐 Web Search\n🌐 Web Fetch\n"
        "🔌 MCP Code\n🔍 Search\n🔧 brand_new_tool</blockquote>"
    )


async def test_a_short_step_run_stays_plain_unfolded_lines() -> None:
    """A normal turn looks exactly as it did: the label per step, no chrome."""
    bot = FakeBot()
    feed = StepFeed(bot, CHAT)

    await feed.step("thinking")
    await feed.step("tool", "run_shell")
    await feed.step("tool", "read_file")

    rendered = bot.edits[-1]["text"]
    assert rendered.splitlines() == ["🧠 Thinking", "💻 Run Bash", "📖 Read File"]
    assert "<blockquote" not in rendered and "steps ·" not in rendered


async def test_a_step_note_quotes_the_message_it_is_pointed_at() -> None:
    """The note goes out as a reply to the asker's message. The answer under it
    already quoted the request; the note was the one bot message in a group
    that did not say whose it was."""
    bot = FakeBot()
    feed = StepFeed(bot, CHAT, reply_to=101)

    await feed.step("thinking")
    await feed.step("tool", "run_shell")

    assert bot.sent[0]["reply_to_message_id"] == 101
    # One note, edited from there: the quote stays on it, and no later step
    # starts a second message that would not carry it.
    await feed.step("tool", "read_file")
    assert len(bot.sent) == 1
    assert bot.edits[-1]["text"].splitlines()[-1] == "📖 Read File"


async def test_a_step_note_with_nobody_to_quote_quotes_nothing() -> None:
    bot = FakeBot()
    feed = StepFeed(bot, CHAT)

    await feed.step("thinking")
    await feed.step("tool", "run_shell")

    assert "reply_to_message_id" not in bot.sent[0]


async def test_a_step_note_survives_a_deleted_asker_message() -> None:
    """Telegram refuses to reply to a message deleted while the turn ran. The
    note must still go out, and still carry its ✖ button."""
    bot = VanishedMessageBot()
    feed = StepFeed(bot, CHAT, reply_to=101)

    await feed.step("thinking")
    await feed.step("tool", "run_shell")

    assert len(bot.sent) == 1
    assert "reply_to_message_id" not in bot.sent[0]
    assert [button.text for button in bot.sent[0]["reply_markup"].inline_keyboard[0]] == [
        "✖ cancel"
    ]


def test_step_labels_read_the_way_the_owner_sees_them() -> None:
    """The feed names capabilities, not internals: a content search is a
    Search, and the web step says which action ran."""
    from lumi.bot import step_label

    assert step_label("tool", "grep") == "🔍 Search"
    assert step_label("tool", "web.search") == "🌐 Web Search"
    assert step_label("tool", "web.fetch") == "🌐 Web Fetch"
    assert step_label("tool", "web") == "🌐 Web"  # action unknown
    assert step_label("tool", "subagent") == "🤖 Subagent"
    assert step_label("tool", "subagent.explore find it") == "🤖 Subagent explore find it"
    assert step_label("tool", "spawn_agents") == "🐝 Swarm"
    assert step_label("tool", "spawn_agents explore, research") == "🐝 Swarm explore, research"
    assert step_label("tool", "brand_new_tool") == "🔧 brand_new_tool"
    assert step_label("thinking") == "🧠 Thinking"


def test_step_labels_carry_the_budget_and_what_was_sent() -> None:
    """The owner sees the meter the model sees — how many round trips are
    left, the wrap-up — and a ``send`` step says what was sent rather than
    just that something was."""
    from lumi.bot import step_label

    assert step_label("budget", "3") == "⏳ 3 tool round trips left"
    assert step_label("budget", "1") == "⏳ 1 tool round trip left"
    assert step_label("wrap_up") == "📝 Tool limit reached, wrapping up"
    # SendTool.step_detail is "send <first words>"; a bare name still works.
    assert step_label("tool", "send phase one done") == "✉️ Send phase one done"
    assert step_label("tool", "send") == "✉️ Send"
    # Another tool whose name merely *starts* with send is not mislabelled.
    assert step_label("tool", "sendmail") == "🔧 sendmail"


def test_a_files_step_says_the_action_and_the_file() -> None:
    """A bare "📁 Files" line said nothing about what happened; the feed reads
    the action and the path it touched, and falls back when either is missing."""
    from lumi.bot import step_label

    assert step_label("tool", "files.write workspace/notes.md") == "📝 Write workspace/notes.md"
    assert step_label("tool", "files.edit lumi/bot.py") == "✏️ Edit lumi/bot.py"
    assert step_label("tool", "files.upload out/report.pdf +2") == "📤 Upload out/report.pdf +2"
    assert step_label("tool", "files.write") == "📝 Write"
    # The plain name still reads as before, and an unknown action is not eaten.
    assert step_label("tool", "files") == "📁 Files"
    assert step_label("tool", "files.archive x") == "🔧 files.archive x"


async def test_the_step_message_offers_only_the_cancel_button(config) -> None:
    """The live note's one control is ✖ cancel, and it is gone once the turn
    is over — a finished note must not offer to stop anything."""
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("it said hi"),
        ],
        "run echo hi",
    )
    keyboards = [m["reply_markup"] for m in bot.sent if m.get("reply_markup")]
    assert len(keyboards) == 1
    assert [
        (button.text, button.callback_data)
        for row in keyboards[0].inline_keyboard
        for button in row
    ] == [("✖ cancel", CB_CANCEL)]
    assert bot.markup_edits, "the finished turn must drop the cancel button"


async def test_each_step_note_replies_to_its_own_asker_in_a_group(config) -> None:
    """Two members asking one after the other: each note quotes the message
    that started its turn. Both notes used to land as bare messages, with
    nothing in the room to say which request each one belonged to."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, _ = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("first answer"),
            make_reply("", [("c2", "run_shell", {"command": "echo ho"})]),
            make_reply("second answer"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "run echo hi", **in_group(MEMBER, 201)))
        await application.process_update(
            make_update(bot, "run echo ho", **in_group(OTHER_MEMBER, 202))
        )
    finally:
        await application.shutdown()

    notes = [message for message in bot.sent if message.get("reply_markup")]
    assert [message["reply_to_message_id"] for message in notes] == [201, 202]


async def test_a_private_step_note_quotes_nothing(config) -> None:
    """One person is talking in a private chat, and a quote on every note
    would be chrome: the note keeps the plain look it always had."""
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("it said hi"),
        ],
        "run echo hi",
        message_id=301,
    )
    note = next(message for message in bot.sent if message.get("reply_markup"))
    assert "reply_to_message_id" not in note


async def test_a_note_started_by_an_approval_quotes_the_request(config) -> None:
    """The owner's tap carries no message of its own to hang a note on. When
    an approval has to start a fresh one — the request ran with the step list
    off — it replies to the requester's message: the thread its answers go out
    on."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    config.llm.show_reasoning = False
    application, bot, _ = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("all done")],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER, 401))
        )
        assert step_notes(bot) == [], "no step list, no note"
        config.llm.show_reasoning = True
        run_it = approvals(bot)[0]["reply_markup"].inline_keyboard[0][0]
        await application.process_update(tap(bot, run_it.callback_data, OWNER))
    finally:
        await application.shutdown()

    ((_, note),) = step_notes(bot)
    assert note["reply_to_message_id"] == 401


async def test_an_approval_is_written_on_its_own_requests_note(config) -> None:
    """Two members each pause on an approval, and the owner answers them one
    at a time: each decision lands on the note of the request it answers.

    The paused note used to be stashed once per chat, so the second member's
    pause replaced the first one's. Her "(approved)" — and the steps of her
    continuation — then landed on his note, under his quote, while hers went on
    saying "Waiting for your approval".
    """
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, _ = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("first one done"),
            make_reply("second one done"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER, 501))
        )
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, 502))
        )
        ((first_id, first), (second_id, second)) = step_notes(bot)
        assert [first["reply_to_message_id"], second["reply_to_message_id"]] == [501, 502]

        first_card, second_card = approvals(bot)
        run_first = first_card["reply_markup"].inline_keyboard[0][0]
        await application.process_update(tap(bot, run_first.callback_data, OWNER))
        # Four steps now, so her note has folded into its summary; the step
        # lines are still there, one per line inside the quote.
        assert "💻 Run Bash (approved)" in edits_to(bot, first_id)[-1].splitlines()
        assert "(approved)" not in "\n".join(edits_to(bot, second_id)), (
            "her decision is not written on his note"
        )
        assert edits_to(bot, second_id)[-1].splitlines()[-1] == "⏸ Waiting for your approval"

        run_second = second_card["reply_markup"].inline_keyboard[1][0]
        await application.process_update(tap(bot, run_second.callback_data, OWNER))
    finally:
        await application.shutdown()

    assert "💻 Run Bash (approved)" in edits_to(bot, second_id)[-1].splitlines()
    assert "first one done" in texts(bot) and "second one done" in texts(bot)


async def test_run_all_annotates_every_requests_note(config) -> None:
    """``run all`` answers a card holding two members' requests at once. Both
    notes say so, each for its own request; the one continuation that follows
    is written under the first."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, _ = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("both done"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER, 501))
        )
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, 502))
        )
        ((first_id, _first), (second_id, _second)) = step_notes(bot)
        run_all = approvals(bot)[-1]["reply_markup"].inline_keyboard[-1][0]
        await application.process_update(tap(bot, run_all.callback_data, OWNER))
    finally:
        await application.shutdown()

    # Her note: the two steps it paused on, the decision on its own line, and
    # the continuation's — a tool step and a model call — folded under a count.
    assert edits_to(bot, first_id)[-1] == (
        "▸ 4 steps\n<blockquote expandable>🧠 Thinking\n💻 Run Bash (approved)\n"
        "💻 Run Bash\n🧠 Thinking</blockquote>"
    )
    # His: only the decision, for the request it answers. (The second run is
    # not a second line: identical neighbours collapse, as they always have.)
    assert edits_to(bot, second_id)[-1].splitlines() == [
        "🧠 Thinking",
        "💻 Run Bash (approved)",
    ]
    assert "both done" in texts(bot)


async def test_an_approval_still_finds_its_note_after_another_turn(config) -> None:
    """A plain turn in between — nothing paused, nothing answered — must not
    make the waiting request lose its note. It used to: any turn that ended
    without pausing dropped the stash, so the approval opened a second note and
    left the first saying "Waiting for your approval" for good."""
    application, bot, _ = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("just chatting"), make_reply("it is gone")],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace"))
        ((note_id, _note),) = step_notes(bot)
        await application.process_update(make_update(bot, "hello again", message_id=2))
        assert len(step_notes(bot)) == 1, "a turn that touches no tool opens no note"

        run_it = approvals(bot)[0]["reply_markup"].inline_keyboard[0][0]
        bot._sent.clear()
        await application.process_update(make_callback(bot, run_it.callback_data))
    finally:
        await application.shutdown()

    assert step_notes(bot) == [], "the approval must continue the request's own note"
    assert "💻 Run Bash (approved)" in edits_to(bot, note_id)[-1]
    assert "it is gone" in texts(bot)


async def test_an_approval_draws_no_steps_once_the_step_list_is_off(config) -> None:
    """``/reasoning off`` while a request waits, then the approval: nothing
    more is drawn into the old note. The continuation used to go on adding
    steps to it — and offering its ✖ button — whatever the owner had set."""
    application, bot, _ = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("it is gone")],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace"))
        ((note_id, _note),) = step_notes(bot)
        config.llm.show_reasoning = False
        edits, removals = len(bot.edits), len(bot.markup_edits)
        await application.process_update(make_update(bot, "/approve", message_id=2))
    finally:
        await application.shutdown()

    assert bot.edits[edits:] == [], "the paused note is left as it was"
    assert bot.markup_edits[removals:] == [], "and no button was put back on it"
    assert "it is gone" in texts(bot)
    assert edits_to(bot, note_id)[-1].splitlines()[-1] == "⏸ Waiting for your approval"


async def test_a_request_raised_while_another_was_queued_keeps_its_asker(config) -> None:
    """Bob's message arrives while Alice's turn is still running, before it
    pauses on an approval. Her action is not his.

    What was already waiting used to be snapshotted the moment his message
    was accepted — before her turn had raised anything — so his own turn then
    filed her action under his name: he could withdraw a request he never
    made, she could not withdraw her own, and its approval was written on his
    note."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
            make_reply("hers is carried on"),
        ],
    )
    # Her very first model call is held, so her turn is running and has asked
    # for nothing yet when his message lands.
    agent.llm = GatedLLM(list(agent.llm.replies), hold_from=0)
    await application.initialize()
    try:
        hers = asyncio.create_task(
            application.process_update(
                make_update(bot, "clean up the workspace", **in_group(MEMBER))
            )
        )
        await asyncio.wait_for(agent.llm.reached.wait(), timeout=5)
        his = asyncio.create_task(
            application.process_update(
                make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, 2))
            )
        )
        await asyncio.sleep(0.05)  # his message is accepted, and queues behind her turn
        agent.llm.gate.set()
        await asyncio.wait_for(asyncio.gather(hers, his), timeout=5)

        alices, bobs = agent.conversation(WHITELISTED_GROUP).pending
        assert askers_of(application) == {alices.id: {MEMBER}, bobs.id: {OTHER_MEMBER}}
        ((hers_id, _), (his_id, _)) = step_notes(bot)
        assert [note["reply_to_message_id"] for _, note in step_notes(bot)] == [1, 2]

        run_hers = approvals(bot)[0]["reply_markup"].inline_keyboard[0][0]
        await application.process_update(tap(bot, run_hers.callback_data, OWNER))
    finally:
        agent.llm.gate.set()
        await application.shutdown()

    assert "💻 Run Bash (approved)" in edits_to(bot, hers_id)[-1].splitlines()
    assert "(approved)" not in "\n".join(edits_to(bot, his_id)), "her approval, not on his note"
    assert "hers is carried on" in texts(bot)


async def test_a_slow_turn_end_does_not_rethread_someone_elses_request(config) -> None:
    """A turn's tail — closing its note, posting its card — runs after it has
    let go of the chat, so it can still be under way when the next request's
    turn is over. Bob's turn must not thread Alice's waiting action to his own
    message meanwhile: her card and her continuation would then quote his
    request."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    bot = HeldEditBot()
    application, bot, agent = build(
        config,
        [
            make_reply("", [RISKY_TURN]),
            make_reply("", [("c2", "run_shell", {"command": "chmod -R 700 workspace/out"})]),
        ],
        bot=bot,
    )
    await application.initialize()
    try:
        hers = asyncio.create_task(
            application.process_update(
                make_update(bot, "clean up the workspace", **in_group(MEMBER))
            )
        )
        await asyncio.wait_for(bot.held.wait(), timeout=5)  # her turn is over; her tail is not
        await application.process_update(
            make_update(bot, "lock down the build", **in_group(OTHER_MEMBER, 2))
        )
        bot.release.set()
        await asyncio.wait_for(hers, timeout=5)
    finally:
        bot.release.set()
        await application.shutdown()

    alices, bobs = agent.conversation(WHITELISTED_GROUP).pending
    assert application.bot_data["pending_reply_to"][WHITELISTED_GROUP] == {alices.id: 1, bobs.id: 2}
    assert askers_of(application) == {alices.id: {MEMBER}, bobs.id: {OTHER_MEMBER}}
    # Her card was posted by her (slow) tail, with her action alone; his turn's
    # card carries both.
    hers_card = next(card for card in approvals(bot) if "chmod" not in card["text"])
    his_card = next(card for card in approvals(bot) if "chmod" in card["text"])
    assert (quotes(hers_card), quotes(his_card)) == (1, 2), (
        "each request's card quotes its own message"
    )


async def test_an_action_is_filed_before_its_note_closes(config) -> None:
    """Closing the note and posting its card take two round trips to Telegram,
    and a turn used to file its action only after them. A ``/deny`` typed in
    that gap — the note already says the turn is waiting — found nothing of
    the asker's. The action is filed the moment the turn is over."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    bot = HeldEditBot()
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("ok, i left it")],
        bot=bot,
    )
    await application.initialize()
    try:
        hers = asyncio.create_task(
            application.process_update(
                make_update(bot, "clean up the workspace", **in_group(MEMBER))
            )
        )
        await asyncio.wait_for(bot.held.wait(), timeout=5)  # the turn is over; its note is closing
        await application.process_update(make_update(bot, "/deny", **in_group(MEMBER, 2)))
        bot.release.set()
        await asyncio.wait_for(hers, timeout=5)
    finally:
        bot.release.set()
        await application.shutdown()

    assert not agent.conversation(WHITELISTED_GROUP).pending
    assert "ok, i left it" in texts(bot)
    assert "nothing of yours" not in texts(bot)


class GatedLLM(FakeLLM):
    """A scripted client that holds a model call open, so the turn is still running.

    Every call from ``hold_from`` on is parked (the second by default — the
    one after a tool has run). ``reached`` is set once the turn is waiting on
    the gate, ``stopped`` once the call was cancelled there; setting ``gate``
    lets the calls finish.
    """

    def __init__(self, replies: list, hold_from: int = 1) -> None:
        super().__init__(replies)
        self.hold_from = hold_from
        self.gate = asyncio.Event()
        self.reached = asyncio.Event()
        self.stopped = asyncio.Event()

    async def complete(self, messages, *, tools=None, on_delta=None):
        if self.index >= self.hold_from:
            self.reached.set()
            try:
                await self.gate.wait()
            except asyncio.CancelledError:
                self.stopped.set()
                raise
        return await super().complete(messages, tools=tools, on_delta=on_delta)


async def start_slow_turn(
    config, replies: list, **update_kwargs: Any
) -> tuple[Any, FakeBot, Agent, asyncio.Task]:
    """A turn parked on its second model call — what a slow request looks like.

    Returns ``(application, bot, agent, turn)``. ``turn`` is the task processing
    the message: let the call finish with ``agent.llm.gate.set()`` and await it
    before shutting the application down.
    """
    application, bot, agent = build(config, replies)
    agent.llm = GatedLLM(list(agent.llm.replies))
    await application.initialize()
    turn = asyncio.create_task(
        application.process_update(make_update(bot, "run echo hi", **update_kwargs))
    )
    await asyncio.wait_for(agent.llm.reached.wait(), timeout=5)
    return application, bot, agent, turn


def note_cancel_button(bot: FakeBot) -> Any:
    """The ✖ button on the live step note (an approval card has buttons too)."""
    return next(
        message["reply_markup"].inline_keyboard[0][0]
        for message in bot.sent
        if message.get("reply_markup")
        and message["reply_markup"].inline_keyboard[0][0].callback_data == CB_CANCEL
    )


@pytest.mark.parametrize("via", ["button", "command"])
async def test_the_cancel_spellings_stop_the_running_turn(config, via) -> None:
    """The tap on ✖ cancel and its /cancel spelling both stop the turn the note
    reports: the model call in flight is cancelled, nothing more is delivered,
    and the chat is told."""
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("never sent"),
        ],
    )
    agent.llm = GatedLLM(list(agent.llm.replies))
    await application.initialize()
    try:
        turn = asyncio.create_task(application.process_update(make_update(bot, "run echo hi")))
        await asyncio.wait_for(agent.llm.reached.wait(), timeout=5)
        if via == "button":
            cancel = next(
                message["reply_markup"].inline_keyboard[0][0]
                for message in bot.sent
                if message.get("reply_markup")
            )
            await application.process_update(make_callback(bot, cancel.callback_data))
        else:
            await application.process_update(make_update(bot, "/cancel", message_id=2))
        await asyncio.wait_for(turn, timeout=5)
    finally:
        agent.llm.gate.set()
        await application.shutdown()

    assert "cancelled" in texts(bot).lower()
    assert "never sent" not in texts(bot)
    assert any("✖ Cancelled" in edit.get("text", "") for edit in bot.edits)
    assert bot.markup_edits, "a cancelled note must drop its cancel button"
    # The model call itself has to stop, not just the delivery of its answer:
    # a turn that is abandoned mid-await keeps running — and running tools —
    # behind a chat that has already been told the request was cancelled.
    assert agent.llm.stopped.is_set(), "the in-flight model call was left running"


@pytest.mark.parametrize("via", ["button", "command"])
async def test_the_sender_can_stop_their_own_running_turn(config, via) -> None:
    """✖ cancel and /cancel answer to whoever sent the message, not only to the
    owner. In a whitelisted group a member could only watch their own request
    run, with the button on its note refusing them."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent, turn = await start_slow_turn(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("never sent"),
        ],
        **in_group(MEMBER),
    )
    try:
        if via == "button":
            await application.process_update(
                tap(bot, note_cancel_button(bot).callback_data, MEMBER)
            )
        else:
            await application.process_update(make_update(bot, "/cancel", **in_group(MEMBER, 2)))
        await asyncio.wait_for(turn, timeout=5)
    finally:
        agent.llm.gate.set()
        await application.shutdown()

    assert "✖ cancelled" in texts(bot)
    assert "never sent" not in texts(bot)
    assert agent.llm.stopped.is_set(), "the in-flight model call was left running"


@pytest.mark.parametrize("via", ["button", "command"])
async def test_another_member_cannot_stop_someone_elses_turn(config, via) -> None:
    """A member with no hand in the turn — neither its sender nor the owner —
    cannot stop it. The refusal names the rule, and the turn runs to its end."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent, turn = await start_slow_turn(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("all done"),
        ],
        **in_group(MEMBER),
    )
    try:
        if via == "button":
            await application.process_update(
                tap(bot, note_cancel_button(bot).callback_data, OTHER_MEMBER)
            )
        else:
            await application.process_update(
                make_update(bot, "/cancel", **in_group(OTHER_MEMBER, 2))
            )
        assert not turn.done(), "a refused cancel must leave the turn running"
        agent.llm.gate.set()
        await asyncio.wait_for(turn, timeout=5)
    finally:
        agent.llm.gate.set()
        await application.shutdown()

    assert "all done" in texts(bot), "the turn must have run to its end"
    assert "✖ cancelled" not in texts(bot)
    refused_by = toast_texts(bot) if via == "button" else texts(bot)
    assert "only the person who asked or the owner can cancel a running request" in refused_by


async def test_the_owner_can_stop_a_members_turn(config) -> None:
    """Positive control: opening ✖ cancel to the sender did not close it to
    the owner, who may stop anyone's request."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent, turn = await start_slow_turn(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("never sent"),
        ],
        **in_group(MEMBER),
    )
    try:
        await application.process_update(tap(bot, note_cancel_button(bot).callback_data, OWNER))
        await asyncio.wait_for(turn, timeout=5)
    finally:
        agent.llm.gate.set()
        await application.shutdown()

    assert "✖ cancelled" in texts(bot)
    assert "never sent" not in texts(bot)
    assert agent.llm.stopped.is_set()


@pytest.mark.parametrize("via", ["button", "command"])
async def test_the_asker_can_still_stop_a_turn_the_owner_resumed(config, via) -> None:
    """The owner runs the first action and the model carries on with the
    request. It is still the asker's request: they can stop it."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, agent = build(
        config,
        [make_reply("", [RISKY_TURN]), make_reply("never sent")],
    )
    # The continuation the owner's tap starts is the second model call.
    agent.llm = GatedLLM(list(agent.llm.replies))
    await application.initialize()
    try:
        await application.process_update(
            make_update(bot, "clean up the workspace", **in_group(MEMBER))
        )
        run_it = approvals(bot)[0]["reply_markup"].inline_keyboard[0][0]
        resuming = asyncio.create_task(
            application.process_update(tap(bot, run_it.callback_data, OWNER))
        )
        await asyncio.wait_for(agent.llm.reached.wait(), timeout=5)
        if via == "button":
            await application.process_update(
                tap(bot, note_cancel_button(bot).callback_data, MEMBER)
            )
        else:
            await application.process_update(make_update(bot, "/cancel", **in_group(MEMBER, 2)))
        await asyncio.wait_for(resuming, timeout=5)
    finally:
        agent.llm.gate.set()
        await application.shutdown()

    assert "✖ cancelled" in texts(bot)
    assert "never sent" not in texts(bot)
    assert agent.llm.stopped.is_set(), "the model call the owner resumed was left running"


@pytest.mark.parametrize("via", ["button", "command"])
async def test_a_members_cancel_on_an_idle_chat_says_so(config, via) -> None:
    """With nothing running there is nothing to refuse: a member is told the
    chat is idle — the owner's answer — not that they lack the standing."""
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    config.bot.always_reply_chats = [str(WHITELISTED_GROUP)]
    application, bot, _ = build(config, [])
    await application.initialize()
    try:
        if via == "button":
            await application.process_update(tap(bot, CB_CANCEL, MEMBER))
        else:
            await application.process_update(make_update(bot, "/cancel", **in_group(MEMBER)))
    finally:
        await application.shutdown()

    if via == "button":
        assert "nothing is running here" in toast_texts(bot)
    else:
        assert "nothing is running here" in texts(bot)


@pytest.mark.parametrize("via", ["button", "command"])
async def test_cancelling_an_idle_chat_says_so(config, via) -> None:
    """Both spellings report an idle chat instead of reaching into a later one."""
    application, bot, _ = build(config, [])
    await application.initialize()
    try:
        if via == "button":
            await application.process_update(make_callback(bot, CB_CANCEL))
        else:
            await application.process_update(make_update(bot, "/cancel"))
    finally:
        await application.shutdown()

    if via == "button":
        assert "nothing is running here" in str(bot.toasts)
    else:
        assert "nothing is running here" in texts(bot)


async def test_a_turn_paused_for_approval_keeps_its_step_list(config) -> None:
    bot, _ = await send(
        config,
        [
            make_reply(
                "",
                [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})],
            )
        ],
        "clean up",
    )
    assert "needs your approval" in texts(bot)
    assert "🧠 Thinking" in texts(bot)
    # The note says why it stopped. Without the line it just ends at the tool
    # that needed approval, which reads as the step list being cut off.
    assert bot.edits[-1]["text"].splitlines()[-1] == "⏸ Waiting for your approval"
    # Two keyboards, two jobs: the note's ✖ cancel for the turn that was
    # running, and the approval card's run/cancel pair for what comes next.
    approval = next(m for m in bot.sent if "needs your approval" in m.get("text", ""))
    assert [b.text for b in approval["reply_markup"].inline_keyboard[0]] == ["run it", "cancel"]
    # A paused turn is not running, so its note stops offering to cancel it.
    assert bot.markup_edits, "the paused note must drop its cancel button"


async def test_a_finished_turn_never_claims_to_be_waiting(config) -> None:
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "echo hi"})]),
            make_reply("it said hi"),
        ],
        "run echo hi",
    )
    rendered = texts(bot) + "\n" + "\n".join(edit["text"] for edit in bot.edits)
    assert "Waiting for your approval" not in rendered


async def test_the_send_tool_delivers_before_the_final_answer(config) -> None:
    """One turn, several messages: the mid-turn one arrives while the turn is
    still running, and the final answer still lands after it."""
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "send", {"message": "phase 1 done"})]),
            make_reply("all done"),
        ],
        "do the whole thing",
    )
    body = texts(bot)
    assert "phase 1 done" in body
    assert body.index("phase 1 done") < body.index("all done")
    # The tool's own receipt is for the model, not the chat.
    assert "Sent to the owner" not in body


async def test_the_send_step_shows_up_in_the_step_list(config) -> None:
    bot, _ = await send(
        config,
        [
            make_reply("", [("c1", "send", {"message": "halfway"})]),
            make_reply("done"),
        ],
        "go",
    )
    assert "✉️ Send" in texts(bot)


async def test_a_failed_live_send_is_flushed_after_the_turn(config) -> None:
    """A transient Telegram failure on a mid-turn send must not swallow the
    message. The live hook surfaces the error, the agent keeps the message on
    the result, and the turn-tail flush delivers it — before the final answer.
    """
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "send", {"message": "phase 1 done"})]),
            make_reply("all done"),
        ],
        bot=FlakySendBot("phase 1 done"),
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "do the whole thing"))
    finally:
        await application.shutdown()

    assert bot._failed, "the live send must actually have failed once"
    body = texts(bot)
    assert "phase 1 done" in body, "the failed live send must not vanish"
    assert body.index("phase 1 done") < body.index("all done")


async def test_a_permanently_dead_chat_still_finishes_the_turn(config) -> None:
    """When even the flush cannot deliver, the turn must still complete: the
    message is lost to the log, but the final answer is not."""
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "send", {"message": "into the void"})]),
            make_reply("all done"),
        ],
        bot=DeadBot(),
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "do the whole thing"))
    finally:
        await application.shutdown()

    # DeadBot rejects every send, so nothing lands in the chat — the point is
    # the update was processed without raising: the model still got its send
    # receipt and produced the final answer.
    conv = agent.conversation(CHAT)
    assert any(
        m.get("role") == "tool" and "Sent to the owner" in str(m.get("content", ""))
        for m in conv.messages
    ), "the turn must continue past a dead delivery channel"
    assert conv.messages[-1]["role"] == "assistant"  # the answer was produced


async def test_reply_strict_raises_when_no_target_available() -> None:
    """When an update has no message and no chat, strict delivery raises."""
    from telegram import Update
    from telegram.error import TelegramError

    from lumi.bot import reply

    update = Update(update_id=1)
    with pytest.raises(TelegramError, match="effective_message and effective_chat are None"):
        await reply(update, "important message", strict=True)


async def test_reply_falls_back_to_bot_send_message_when_effective_message_is_none() -> None:
    """When effective_message is missing, reply sends directly to effective_chat."""
    from telegram import Chat, Update

    from lumi.bot import reply

    bot = FakeBot()
    update = Update(update_id=1)
    update.set_bot(bot)
    object.__setattr__(update, "_effective_chat", Chat(id=42, type="private"))

    await reply(update, "sent to chat directly", strict=True)
    assert len(bot.sent) == 1
    assert bot.sent[0]["chat_id"] == 42
    assert bot.sent[0]["text"] == "sent to chat directly"


async def test_reply_falls_back_to_bot_send_message_when_message_reply_raises_bad_request() -> None:
    """When replying to a deleted message raises BadRequest, reply falls back to direct chat send."""
    from telegram.error import BadRequest

    from lumi.bot import reply

    class DeletedMessageBot(FakeBot):
        async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
            if kwargs.get("reply_to_message_id") is not None:
                raise BadRequest("Message to be replied not found")
            return await super().send_message(chat_id, text, **kwargs)

    bot = DeletedMessageBot()
    update = make_update(bot, "hello")

    await reply(update, "still delivered to chat", strict=True, reply_to_message_id=101)
    assert len(bot.sent) == 1
    assert bot.sent[0]["text"] == "still delivered to chat"


async def test_reply_delivers_to_chat_when_reply_target_is_gone_without_effective_message() -> None:
    """When the update has no effective_message and the stale reply target rejects
    both attempts, the chunk still lands via a direct chat send."""
    from telegram import Chat, Update
    from telegram.error import BadRequest

    from lumi.bot import reply

    class DeletedMessageBot(FakeBot):
        async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
            if kwargs.get("reply_to_message_id") is not None:
                raise BadRequest("Message to be replied not found")
            return await super().send_message(chat_id, text, **kwargs)

    bot = DeletedMessageBot()
    update = Update(update_id=1)
    update.set_bot(bot)
    object.__setattr__(update, "_effective_chat", Chat(id=42, type="private"))

    await reply(update, "still delivered to chat", reply_to_message_id=101, strict=True)
    assert len(bot.sent) == 1
    assert bot.sent[0]["chat_id"] == 42
    assert bot.sent[0]["text"] == "still delivered to chat"
    assert "reply_to_message_id" not in bot.sent[0]


async def test_reply_html_falls_back_to_bot_send_message_when_reply_target_is_gone() -> None:
    """When the reply target is gone (deleted message, expired approval), the
    card still lands in the chat — without the reply header, sent once."""
    from telegram.error import BadRequest

    from lumi.bot import reply_html

    class DeletedMessageBot(FakeBot):
        async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
            if kwargs.get("reply_to_message_id") is not None:
                raise BadRequest("Message to be replied not found")
            return await super().send_message(chat_id, text, **kwargs)

    bot = DeletedMessageBot()
    update = make_update(bot, "hello")

    await reply_html(update, "<b>still delivered to chat</b>", reply_to_message_id=101)
    assert len(bot.sent) == 1, "the fallback delivers once, not twice"
    assert bot.sent[0]["text"] == "&lt;b&gt;still delivered to chat&lt;/b&gt;"
    assert "reply_to_message_id" not in bot.sent[0]


async def test_reply_html_delivers_to_chat_when_reply_target_is_gone_without_effective_message() -> (
    None
):
    """When the update has no effective_message and the stale reply target rejects
    both attempts, the card still lands in the chat via a direct chat send."""
    from telegram import Chat, Update
    from telegram.error import BadRequest

    from lumi.bot import reply_html

    class DeletedMessageBot(FakeBot):
        async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
            if kwargs.get("reply_to_message_id") is not None:
                raise BadRequest("Message to be replied not found")
            return await super().send_message(chat_id, text, **kwargs)

    bot = DeletedMessageBot()
    update = Update(update_id=1)
    update.set_bot(bot)
    object.__setattr__(update, "_effective_chat", Chat(id=42, type="private"))

    await reply_html(update, "<b>still delivered to chat</b>", reply_to_message_id=101)
    assert len(bot.sent) == 1, "the fallback delivers once, not twice"
    assert bot.sent[0]["text"] == "&lt;b&gt;still delivered to chat&lt;/b&gt;"
    assert "reply_to_message_id" not in bot.sent[0]


async def test_reply_html_retries_with_escaped_text_on_transient_telegram_error() -> None:
    """A transient generic TelegramError on the formatted attempt still gets the
    escaped-text retry — one hiccup must not silently drop the chunk."""
    from telegram.error import TelegramError

    from lumi.bot import reply_html

    class TransientErrorBot(FakeBot):
        def __init__(self) -> None:
            super().__init__()
            self._failed = False

        async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
            if not self._failed and kwargs.get("parse_mode") is not None:
                self._failed = True
                raise TelegramError("simulate: transient Telegram hiccup")
            return await super().send_message(chat_id, text, **kwargs)

    bot = TransientErrorBot()
    update = make_update(bot, "hello")

    await reply_html(update, "<b>keeps going</b>", reply_to_message_id=101)
    assert len(bot.sent) == 1
    assert bot.sent[0]["text"] == "&lt;b&gt;keeps going&lt;/b&gt;"
    assert bot.sent[0]["parse_mode"] is None


async def test_reply_html_does_not_retry_after_oserror(caplog) -> None:
    """OSError on the formatted attempt is not retried — the escaped-text retry is
    reserved for Telegram errors — so the failure is logged and nothing is sent."""
    from lumi.bot import reply_html

    class UnreachableBot(FakeBot):
        async def send_message(self, chat_id: Any, text: str, **kwargs: Any) -> Any:
            if kwargs.get("parse_mode") is not None:
                raise OSError("network unreachable")
            return await super().send_message(chat_id, text, **kwargs)

    bot = UnreachableBot()
    update = make_update(bot, "hello")

    await reply_html(update, "<b>never retried</b>", reply_to_message_id=101)
    assert bot.sent == []
    assert "could not deliver a chunk" in caplog.text


async def test_reply_html_threads_to_a_live_reply_target() -> None:
    """With the reply target still around, nothing changes: the send carries
    reply_to_message_id and stays formatted."""
    from telegram.constants import ParseMode

    from lumi.bot import reply_html

    bot = FakeBot()
    update = make_update(bot, "hello")

    await reply_html(update, "<b>waiting on you</b>", reply_to_message_id=101)
    assert len(bot.sent) == 1
    assert bot.sent[0]["reply_to_message_id"] == 101
    assert bot.sent[0]["parse_mode"] == ParseMode.HTML


async def test_an_approved_run_shows_up_in_the_step_list(config) -> None:
    """The tap on "run it" runs the tool — the step feed from the paused turn
    is reused and annotated with (approved) in-place via edits, so the step
    label shows in bot.edits rather than bot.sent after the clear."""
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})]),
            make_reply("it is gone"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace"))
        keyboard = approvals(bot)[0]["reply_markup"]
        approve = keyboard.inline_keyboard[0][0]
        bot._sent.clear()
        bot._edits.clear()
        await application.process_update(make_callback(bot, approve.callback_data))
    finally:
        await application.shutdown()

    # The step feed is reused from the paused turn: mark_outcome edits the
    # existing message in-place, so "💻 Run Bash (approved)" shows up in
    # bot.edits.  The final answer arrives as a fresh send.
    edited_body = "\n".join(e.get("text", "") for e in bot.edits)
    assert "💻 Run Bash" in edited_body
    assert "it is gone" in texts(bot)


async def test_slash_approve_command_shows_up_in_the_step_list(config) -> None:
    """Approving via `/approve` text command executes the pending action and
    annotates the existing step feed via edits rather than a fresh message."""
    application, bot, agent = build(
        config,
        [
            make_reply("", [("c1", "run_shell", {"command": "rm -rf workspace/tmp"})]),
            make_reply("cleaned up"),
        ],
    )
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "clean up the workspace", message_id=101))
        bot._sent.clear()
        bot._edits.clear()
        await application.process_update(make_update(bot, "/approve", message_id=102))
    finally:
        await application.shutdown()

    edited_body = "\n".join(e.get("text", "") for e in bot.edits)
    assert "💻 Run Bash" in edited_body
    assert "cleaned up" in texts(bot)
    answer = next(m for m in bot.sent if "cleaned up" in m.get("text", ""))
    assert answer["reply_to_message_id"] == 101


async def test_double_asterisk_bold_renders_as_bold(config) -> None:
    """Markdown **bold** is not formatting in Telegram's HTML mode — it used
    to show up as literal asterisks. Now it always renders."""
    bot, _ = await send(config, [make_reply("this is **bold** text")], "hi")
    answer = next(m for m in bot.sent if "bold" in m.get("text", ""))
    assert "<b>bold</b>" in answer["text"]
    assert "**" not in answer["text"]


async def test_bold_conversion_leaves_code_alone(config) -> None:
    """Inside <code>/<pre>, asterisks are frequently real (globs, pointers) —
    the bold pass must not touch them."""
    bot, _ = await send(config, [make_reply("run `ls **/*.py` first")], "hi")
    answer = next(m for m in bot.sent if "ls" in m.get("text", ""))
    assert "<code>ls **/*.py</code>" in answer["text"]


# --------------------------------------------------------------------------- #
# /reasoning
# --------------------------------------------------------------------------- #


async def test_reasoning_reports_the_setup(config) -> None:
    bot, _ = await send(config, [], "/reasoning")
    body = texts(bot)
    assert "reasoning" in body
    assert "off" in body


async def test_reasoning_off_hides_the_step_list(config) -> None:
    bot, _ = await send(config, [], "/reasoning off")
    assert "live steps in chat: off" in texts(bot)

    bot, _ = await send(
        config,
        [make_reply("", [("c1", "run_shell", {"command": "echo hi"})]), make_reply("four")],
        "how many r's?",
    )
    assert "🧠" not in texts(bot)


async def test_reasoning_on_brings_the_step_list_back(config) -> None:
    application, bot, _ = build(config, [])
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "/reasoning off"))
        bot._sent.clear()
        await application.process_update(make_update(bot, "/reasoning on"))
    finally:
        await application.shutdown()

    assert "live steps in chat: on" in texts(bot)


async def test_reasoning_rejects_nonsense(config) -> None:
    bot, _ = await send(config, [], "/reasoning maybe")
    assert "usage" in texts(bot).lower()


async def test_mode_reports_the_current_mode(config) -> None:
    bot, _ = await send(config, [], "/mode")
    body = texts(bot)
    assert "<code>default</code>" in body
    assert "accept-edits" in body  # the switch list names the alternatives


async def test_mode_switches_and_reports(config) -> None:
    bot, _ = await send(config, [], "/mode accept-edits")
    assert "<code>accept-edits</code>" in texts(bot)
    assert config.tools.mode == "accept-edits"

    # And back down again — the dial moves both ways.
    bot, _ = await send(config, [], "/mode default")
    assert "<code>default</code>" in texts(bot)


async def test_mode_rejects_an_unknown_name(config) -> None:
    bot, _ = await send(config, [], "/mode sudo-everything")
    body = texts(bot)
    assert "unknown mode" in body
    assert config.tools.mode == "default"


async def test_status_mentions_reasoning(config) -> None:
    bot, _ = await send(config, [], "/status")
    assert "reasoning: off" in texts(bot)


async def test_start_mentions_the_step_list(config) -> None:
    bot, _ = await send(config, [], "/start")
    assert "/reasoning" in texts(bot)
    assert "live note" in texts(bot)


# --------------------------------------------------------------------------- #
# /config and /env (owner-only introspection)
# --------------------------------------------------------------------------- #


async def test_config_shows_the_resolved_settings(config) -> None:
    bot, _ = await send(config, [], "/config")
    body = texts(bot)
    assert "test-model" in body
    assert "firecrawl → exa → tavily → contextdev → keenable → jina → you" in body
    assert "group mode: mention" in body
    assert "upload retention: 7d groups / 30d personal" in body
    assert "workspace" in body
    assert "content filter fallback: on" in body


async def test_config_reflects_live_toggles(config) -> None:
    """The view reads the same config object the handlers mutate."""
    config.llm.show_reasoning = False
    config.llm.content_filter_fallback = False
    config.bot.group_reply_mode = "always"
    bot, _ = await send(config, [], "/config")
    body = texts(bot)
    assert "live steps in chat: off" in body
    assert "group mode: always" in body
    assert "content filter fallback: off" in body


async def test_config_memory_cap_is_the_limit_the_agent_uses(config) -> None:
    """The displayed memory cap must be ``Agent.memory_limit()``, verbatim.

    Re-deriving it in the renderer let display and behaviour drift (it used to
    show 3/8 of the window while the prompt applied an eighth of the budget
    times chars_per_token).
    """
    bot, agent = await send(config, [], "/config")
    assert f"{agent.memory_limit():,} chars" in texts(bot)


async def test_env_masks_long_keys(config, monkeypatch) -> None:
    secret = "sk-proj-abcdef1234567890abcdef"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    bot, _ = await send(config, [], "/env")
    body = texts(bot)
    assert "sk…cdef" in body
    assert secret not in body
    assert "OPENAI_API_KEY" in body


async def test_env_describes_short_keys_by_length(config) -> None:
    """A short key must not be half-revealed by the mask."""
    bot, _ = await send(config, [], "/env")
    body = texts(bot)
    assert "(len 8)" in body  # conftest sets OPENAI_API_KEY=test-key
    assert "test-key" not in body


async def test_env_reports_a_key_pool(config, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "key-one, key-two, key-three")
    bot, _ = await send(config, [], "/env")
    body = texts(bot)
    assert "3 keys" in body
    assert "fallback" in body
    assert "key-two" not in body


async def test_env_reports_unset_variables_honestly(config, monkeypatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    bot, _ = await send(config, [], "/env")
    body = texts(bot)
    assert "TAVILY_API_KEY</code> — unset" in body
    assert "keyless" in body  # unset tavily is normal, not an error
    assert "EXA_API_KEY</code> — unset" in body


async def test_env_lists_lumi_overrides(config, monkeypatch) -> None:
    """The override name is shown plainly; its value is masked like any other
    credential — an override such as a proxy URL carries a password in it."""
    value = "http://dummy-user:dummy-pass@proxy.example:3128"
    monkeypatch.setenv("LUMI__BOT__PROXY_URL", value)
    bot, _ = await send(config, [], "/env")
    body = texts(bot)
    assert "LUMI__BOT__PROXY_URL" in body
    assert "dummy-pass" not in body  # headed for Telegram's servers
    assert value not in body


def test_redact_url_masks_userinfo_credentials() -> None:
    from lumi.bot import _redact_url

    shown = _redact_url("https://user:secretpw@host/x")
    assert "secretpw" not in shown
    assert shown.startswith("https://")
    assert "@host/x" in shown
    # Without userinfo and without secret query params the URL passes through.
    assert _redact_url("https://host/x") == "https://host/x"


async def test_env_says_keys_need_a_restart(config) -> None:
    bot, _ = await send(config, [], "/env")
    assert "restart" in texts(bot).lower()


async def test_own_help_lists_the_owner_introspection_commands(config) -> None:
    bot, _ = await send(config, [], "/own_help")
    body = texts(bot)
    assert "/config" in body
    assert "/env" in body
    assert "masked" in body
    # Memory- and conversation-changing commands are the owner's alone.
    assert "/forget" in body
    assert "/reload" in body
    assert "/reset" in body
    # The keyboard answer to a card: registered commands, so they are listed
    # with the rest of the owner's rather than left for the buttons alone.
    assert "/approve" in body
    assert "/deny" in body


async def test_own_help_accepts_the_hyphen_spelling(config) -> None:
    """Telegram clients only autocomplete ``/own_help``, but ``/own-help`` is
    the spelling from the docs — it must work when typed too."""
    bot, _ = await send(config, [], "/own-help")
    assert "/config" in texts(bot)


async def test_own_help_is_owner_only(config) -> None:
    """Whitelisted users may use the bot, but not the owner's inventory."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [], "/own_help", user_id=WHITELISTED_USER)
    body = texts(bot)
    assert "only the owner can see that" in body.lower()
    assert "/config" not in body


async def test_env_and_config_are_owner_only(config) -> None:
    """A whitelisted user is allowed the bot but not the backend view."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [], "/config", user_id=WHITELISTED_USER)
    assert "only the owner can see that" in texts(bot).lower()

    bot, _ = await send(config, [], "/env", user_id=WHITELISTED_USER, message_id=2)
    assert "only the owner can see that" in texts(bot).lower()


async def test_env_leaks_nothing_to_a_stranger(config) -> None:
    bot, _ = await send(config, [], "/env", user_id=STRANGER)
    body = texts(bot)
    assert "not whitelisted" in body.lower()
    for leak in ("OPENAI_API_KEY", "test-key", "sk…"):
        assert leak not in body, f"{leak!r} leaked to a stranger"


# --------------------------------------------------------------------------- #
# config writing (_write_toml)
# --------------------------------------------------------------------------- #


def test_write_toml_round_trips_dotted_keys() -> None:
    """A key containing a dot must stay one key. Written bare, TOML reads it
    as a nested table, so every rewrite would restructure the file."""
    data = {
        "a.b": 1,
        "plain": True,
        "bot": {"motd": "hi", "sub": {"x": 2}},
    }
    buf = io.StringIO()
    _write_toml(buf, data)
    text = buf.getvalue()

    assert tomllib.loads(text) == data
    # Quoted, not bare — `a.b = 1` would have parsed as nesting.
    assert '"a.b" = 1' in text


def test_write_toml_puts_top_level_keys_before_any_table() -> None:
    """After a [table] header a bare key belongs to that table, so the scalar
    pass must always come first — at every nesting level."""
    buf = io.StringIO()
    _write_toml(buf, {"z": 1, "a": {"y": 2, "b": {"x": 3}}})
    text = buf.getvalue()

    assert text.index("z = 1") < text.index("[a]")
    assert text.index("y = 2") < text.index("[a.b]")
    assert tomllib.loads(text) == {"z": 1, "a": {"y": 2, "b": {"x": 3}}}


# --------------------------------------------------------------------------- #
# stop-signal handling
# --------------------------------------------------------------------------- #


class _StopApp:
    """The slice of Application the stop handler touches."""

    def __init__(self) -> None:
        self.running = False
        self.stopped = False

    def stop_running(self) -> None:
        self.stopped = True


def test_first_stop_signal_stops_the_application_gracefully() -> None:
    app = _StopApp()
    app.running = True
    exits: list[int] = []
    handler = stop_signal_handler(app, lambda: exits.append(130))

    handler()

    assert app.stopped
    assert exits == []


def test_second_stop_signal_force_exits() -> None:
    """A second press means 'now': no more waiting on an in-flight turn."""
    app = _StopApp()
    app.running = True
    exits: list[int] = []
    handler = stop_signal_handler(app, lambda: exits.append(130))

    handler()
    handler()

    assert exits == [130]


def test_stop_signal_during_bootstrap_interrupts_cleanly() -> None:
    """Before the application is running (e.g. an endless bootstrap retry),
    a signal must abort the wait the same way PTB's own handler did."""
    app = _StopApp()
    handler = stop_signal_handler(app, lambda: None)

    with pytest.raises(KeyboardInterrupt):
        handler()


def test_install_stop_handlers_wires_a_real_signal() -> None:
    """A real SIGINT on the running loop reaches the handler: the application
    is asked to stop, and nothing exits the process."""
    import asyncio
    import os
    import signal as signal_module

    from lumi.bot import _install_stop_handlers

    async def scenario() -> None:
        app = _StopApp()
        app.running = True
        _install_stop_handlers(app)
        await asyncio.sleep(0)
        os.kill(os.getpid(), signal_module.SIGINT)
        await asyncio.sleep(0.1)  # let the loop run the handler callback
        assert app.stopped

    asyncio.run(scenario())


async def test_startup_cleans_expired_group_uploads(config) -> None:
    """When the bot boots, expired uploads for groups and channels are pruned."""
    import os
    import time

    from lumi.bot import _post_init, _post_shutdown

    now = time.time()
    group_dir = config.root / "workspace" / "uploads" / "-100777"
    group_dir.mkdir(parents=True, exist_ok=True)
    old_file = group_dir / "old.png"
    old_file.write_bytes(b"content")
    os.utime(old_file, (now - 10 * 86400, now - 10 * 86400))

    application, bot, agent = build(config, [make_reply("hello")])
    await application.initialize()
    try:
        await _post_init(application)
        assert not old_file.exists()
        assert not group_dir.exists()
    finally:
        await _post_shutdown(application)
        await application.shutdown()


async def test_startup_cleans_expired_personal_uploads(config) -> None:
    """When the bot boots, personal uploads older than 30 days are pruned."""
    import os
    import time

    from lumi.bot import _post_init, _post_shutdown

    now = time.time()
    personal_dir = config.root / "workspace" / "uploads" / "123456"
    personal_dir.mkdir(parents=True, exist_ok=True)
    old_file = personal_dir / "old_personal.png"
    old_file.write_bytes(b"content")
    os.utime(old_file, (now - 31 * 86400, now - 31 * 86400))

    new_file = personal_dir / "recent_personal.png"
    new_file.write_bytes(b"content")
    os.utime(new_file, (now - 10 * 86400, now - 10 * 86400))

    application, bot, agent = build(config, [make_reply("hello")])
    await application.initialize()
    try:
        await _post_init(application)
        assert not old_file.exists()
        assert new_file.exists()
        assert personal_dir.exists()
    finally:
        await _post_shutdown(application)
        await application.shutdown()


def test_another_bot_account_is_never_a_member(config) -> None:
    """Bots receive other bots' group messages, so a third-party bot added to a
    whitelisted room could otherwise @mention this one and drive the agent
    loop. `_record_room` already skips bot lines; the handler gate does too."""
    from types import SimpleNamespace

    from lumi.bot import _is_allowed

    chat = SimpleNamespace(id=WHITELISTED_GROUP, type="supergroup")
    config.bot.whitelisted_groups = [str(WHITELISTED_GROUP)]
    human = SimpleNamespace(id=999, is_bot=False)
    robot = SimpleNamespace(id=888, is_bot=True)
    assert _is_allowed(human, config, chat), "a human member still gets in"
    assert not _is_allowed(robot, config, chat), "another bot account never does"


# --------------------------------------------------------------------------- #
# /model (the multi-provider catalog)
# --------------------------------------------------------------------------- #


CATALOG = json.dumps(
    {
        "provider": {
            "Zen": {
                "id": "zen",
                "options": {"baseURL": "https://zen.example/v1"},
                "models": {
                    "mini": {"name": "Mini", "limit": {"context": 100000}},
                    "vision": {"name": "Vision", "limit": {"context": 200000}},
                },
            }
        }
    }
)


def write_catalog(config) -> None:
    """The catalog must exist before the Agent is built — every send() builds a
    fresh one, which is when ModelCatalog.load() reads the files."""
    (config.root / ".models.json").write_text(CATALOG, encoding="utf-8")


async def test_model_reports_the_configured_model_without_a_catalog(config) -> None:
    bot, _ = await send(config, [], "/model")
    body = texts(bot)
    assert "test-model" in body
    assert "/model list" in body  # the report names the other verbs


async def test_model_list_without_a_catalog_says_where_to_put_one(config) -> None:
    """The empty case is an instruction, not an error: the catalog is optional."""
    bot, _ = await send(config, [], "/model list")
    body = texts(bot)
    assert "no model catalog" in body
    assert "models.json" in body


async def test_model_switches_and_persists_the_choice(config) -> None:
    write_catalog(config)
    bot, agent = await send(config, [], "/model zen/mini")
    body = texts(bot)
    assert "Mini" in body  # the display name, not just the id
    assert "zen/mini" in body
    assert "zen.example" in body  # the endpoint moved with the model
    assert agent.model_selections.get(CHAT) == "zen/mini"
    saved = json.loads((config.root / "data" / "chat-models.json").read_text(encoding="utf-8"))
    assert saved == {str(CHAT): "zen/mini"}


async def test_model_rejects_an_unknown_id(config) -> None:
    """A typo must name the ids the catalog actually has, or the owner is
    left guessing at the spelling."""
    write_catalog(config)
    bot, _ = await send(config, [], "/model nope")
    body = texts(bot)
    assert "no model named" in body
    assert "zen/mini" in body  # the suggestion list comes from the catalog


async def test_model_default_returns_to_the_configured_model(config) -> None:
    """Reset must undo both the live switch and the persisted file — verified
    within one application, since a fresh build() would mask whether the
    state actually moved."""
    write_catalog(config)
    application, bot, agent = build(config, [])
    await application.initialize()
    try:
        await application.process_update(make_update(bot, "/model zen/mini"))
        await application.process_update(make_update(bot, "/model default", message_id=2))
    finally:
        await application.shutdown()
    body = texts(bot)
    assert "test-model" in body
    assert "back to the configured default" in body
    assert agent.model_selections.get(CHAT) == ""
    saved = json.loads((config.root / "data" / "chat-models.json").read_text(encoding="utf-8"))
    assert saved == {}


async def test_model_is_owner_only(config) -> None:
    """A switch points the chat at another endpoint and key pool — which keys
    get spent is not a room's decision, the same gate /mode sits behind."""
    config.bot.whitelisted_users = [str(WHITELISTED_USER)]
    bot, _ = await send(config, [], "/model", user_id=WHITELISTED_USER)
    assert "only the owner can see that" in texts(bot).lower()

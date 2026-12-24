"""Tool abstractions.

A tool is anything the model can call. Each one declares a name, a description,
and a JSON Schema for its arguments; that is the entire contract with the LLM.

To add your own, subclass :class:`Tool`, put it in ``lumi/tools/``, and register
it in :func:`lumi.tools.build_registry`. Nothing else in the codebase needs to
change.
"""

from __future__ import annotations

import abc
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..artifacts import Artifact
from ..util.text import truncate


class ToolError(RuntimeError):
    """A tool failed in a way the model should hear about and can act on."""


class NeedsApproval(Exception):
    """Raised by a tool that wants the owner to confirm before it acts.

    Carries everything the UI needs to render a Confirm/Cancel prompt and, later,
    to re-run the call for real.
    """

    def __init__(
        self, tool: str, arguments: dict[str, Any], reason: str, preview: str = ""
    ) -> None:
        super().__init__(reason)
        self.tool = tool
        self.arguments = arguments
        self.reason = reason
        self.preview = preview


@dataclass(slots=True)
class ToolContext:
    """Per-invocation state that is not part of the model's arguments."""

    #: True when the owner has explicitly approved this specific call.
    confirmed: bool = False
    #: Working directory for shell-like tools.
    cwd: Path = field(default_factory=lambda: Path.cwd())
    #: Who asked: "model", "chat", or "cli".
    source: str = "model"
    chat_id: int | str | None = None
    #: Delivery channel for mid-turn chat messages (the ``send`` tool). Set by
    #: the presentation layer — the Telegram bot sends, the CLI prints — and
    #: ``None`` when there is no live channel, in which case the agent loop
    #: collects the messages on the TurnResult instead. Tools never talk to
    #: Telegram directly; they declare, the loop delivers.
    emit: Callable[[str], Awaitable[None]] | None = None

    def approve(self) -> ToolContext:
        return ToolContext(
            confirmed=True,
            cwd=self.cwd,
            source=self.source,
            chat_id=self.chat_id,
            emit=self.emit,
        )


@dataclass(slots=True)
class ToolResult:
    """What a tool hands back to the agent loop."""

    text: str
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)
    #: Short line echoed into the transcript so the log shows what was used.
    summary: str = ""
    #: Files this call produced that the chat should receive. The agent loop
    #: collects these into :attr:`lumi.agent.TurnResult.artifacts`; the
    #: presentation layer (Telegram as documents, the CLI as paths) decides how
    #: to deliver them. Tools never talk to Telegram directly.
    artifacts: list[Artifact] = field(default_factory=list)
    #: Chat messages the model asked to deliver *now*, mid-turn, instead of
    #: waiting for the final answer. The agent loop sends each one through
    #: :attr:`ToolContext.emit` the moment it arrives — that is what makes the
    #: owner see progress while the turn is still running — and falls back to
    #: :attr:`lumi.agent.TurnResult.messages` when no live channel is wired.
    messages: list[str] = field(default_factory=list)
    #: Images the model should *look at*, as ``(mime, base64)`` pairs. The agent
    #: loop turns each into an ``image_url`` part of the tool message, and the
    #: LLM client routes that request to the configured vision model — the same
    #: rule that shows a chat photo to the model. Never put anything in here
    #: the model could not also be told in *text*: the transcript store and the
    #: elider keep text only, so an image is the one part of a tool result that
    #: does not survive into the long record.
    images: list[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def failure(cls, text: str, **data: Any) -> ToolResult:
        return cls(text=text, ok=False, data=data, summary=text[:120])

    def for_model(self, max_chars: int = 0) -> str:
        """The tool's output as the model sees it.

        No cap by default (``max_chars=0``). Cutting here used to mean every
        tool result was truncated whether the conversation had room or not —
        the model then re-ran the same command with a redirect to see the rest,
        which is slower and costs more than the full output would have. The
        context window is the right place to decide what fits; see
        :mod:`lumi.context`, which elides old results when the window fills.
        """
        return truncate(self.text, max_chars)


def tool_message_content(tool_result: ToolResult) -> str | list[dict[str, Any]]:
    """The ``role: "tool"`` message body for *tool_result*.

    Plain text for the ordinary result. When the tool attached images the
    body becomes a multimodal content array — text first, then the images —
    which the LLM client routes to the configured vision model, exactly the
    shape and path an owner-sent photo already takes. Tools are told to keep
    :attr:`ToolResult.images` for things the model must *look at*; everything
    else belongs in the text.
    """
    if not tool_result.images:
        return tool_result.for_model()
    content: list[dict[str, Any]] = [{"type": "text", "text": tool_result.for_model()}]
    content.extend(
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}
        for mime, data in tool_result.images
    )
    return content


class Tool(abc.ABC):
    """Base class for every capability exposed to the model."""

    #: Must match the tool-function name sent to the LLM.
    name: str = ""
    #: Written for the model, not for humans. Say when to use it and when not to.
    description: str = ""
    #: JSON Schema object (with "properties" and "required").
    parameters: dict[str, Any] = {}

    def available(self) -> tuple[bool, str]:
        """Whether this tool can run right now, plus a reason for the log."""
        return True, ""

    @abc.abstractmethod
    async def invoke(self, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Do the work. Raise :class:`ToolError` or :class:`NeedsApproval`."""

    def spec(self) -> dict[str, Any]:
        """The OpenAI function-calling envelope for this tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description.strip(),
                "parameters": self.parameters
                or {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }

    def summary_line(self) -> str:
        return f"`{self.name}`"

    def step_detail(self, arguments: dict[str, Any]) -> str:
        """The detail key for this call in the live progress feed.

        The tool name by default. A tool with distinct actions can name the
        one it is about to run — ``web`` returns ``web.search`` / ``web.fetch``
        so the chat reads "Web Search" or "Web Fetch" rather than just "Web".
        Presentation only: nothing functional depends on it, and a bad value
        degrades to the tool name, never to an error in the turn.
        """
        return self.name

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<Tool {self.name}>"

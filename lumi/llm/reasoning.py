"""What a reasoning model does differently, in one place.

A reasoning model spends tokens before it answers, and that phase breaks three
conventions the rest of this program relies on:

1. **It rejects sampling parameters.** ``temperature`` is the one that bites
   hardest: o-series, gpt-5, DeepSeek's reasoner and gpt-oss all answer 400 to
   anything but their own default. ``llm.reasoning = true`` therefore omits it
   rather than asking the owner to remember which models are fussy.
2. **The thinking is billed as output.** It draws from the same ceiling as the
   answer, so a 2000-token budget with a long trace leaves nothing to say the
   answer in. ``llm.reasoning_tokens`` adds headroom on top of
   ``llm.max_tokens`` for exactly this.
3. **The trace comes back in a field nobody standardised.** There is no
   ``reasoning`` member on OpenAI's ``ChatCompletionMessage``, so every provider
   invented one and the SDK keeps it as an untyped extra. :func:`trace_of`
   probes the names in use.

The one thing they all agree on is that the trace does not belong in
``content`` — with the exception of the models that ignore that convention
entirely and inline ``<think>`` tags, which :func:`split_think` catches. Missing
those is how a chat ends up rendering raw XML to a human.
"""

from __future__ import annotations

import re
from typing import Any

#: Response fields that have carried a thinking trace, in probe order.
#:
#: ``reasoning_content`` is DeepSeek's and what vLLM and SGLang emit for Qwen and
#: R1 derivatives; ``reasoning`` is OpenRouter's and what Ollama's
#: OpenAI-compatible endpoint returns; ``thinking`` is Ollama's own name, which
#: some proxies pass through untranslated. Non-string values (OpenRouter also
#: offers a structured ``reasoning_details`` list) are ignored rather than
#: stringified, because a repr of a list is worse than no trace at all.
TRACE_FIELDS = ("reasoning_content", "reasoning", "thinking")

#: Tag names the open-weight chat templates use when a model inlines its
#: thinking instead of using a separate field.
_THINK_TAGS = ("think", "thinking", "reasoning")

_CLOSED_THINK_RE = re.compile(rf"</({'|'.join(_THINK_TAGS)})\s*>", re.IGNORECASE)
_OPEN_THINK_RE = re.compile(rf"<({'|'.join(_THINK_TAGS)})(\s[^>]*)?>", re.IGNORECASE)

#: Phrasings that mean "I have never heard of that field", as opposed to "that
#: field holds a bad value". Only the first kind is worth retrying without the
#: parameter; the second is a real error the owner has to fix.
_PARAM_REJECTION_HINTS = (
    "unsupported parameter",
    "unsupported_parameter",
    "unrecognized request argument",
    "unknown parameter",
    "unexpected keyword argument",
    "not supported with this model",
    "is not supported with this model",
)


def trace_of(message: Any) -> str:
    """The thinking trace attached to *message*, or ``""`` if there is none.

    Accepts either an SDK model object or a plain dict, because that is what the
    two ways of reaching a provider hand back.
    """
    for name in TRACE_FIELDS:
        value = message.get(name) if isinstance(message, dict) else getattr(message, name, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def split_think(text: str) -> tuple[str, str]:
    """Pull an inline thinking trace out of *text*. Returns ``(answer, trace)``.

    Handles both closed ``<think>…</think>`` blocks anywhere in the reply and a
    trailing unclosed one, which is what a model produces when it runs out of
    tokens mid-thought. Text with no tags comes back unchanged with an empty
    trace, so this is safe to run on every single reply.
    """
    if not text or "<" not in text:
        return text, ""

    traces: list[str] = []
    remainder = text

    while True:
        opening = _OPEN_THINK_RE.search(remainder)
        if opening is None:
            break
        closing = _CLOSED_THINK_RE.search(remainder, opening.end())
        if closing is None:
            # Unclosed: everything from the tag onwards was thinking, and the
            # model never got to an answer.
            traces.append(remainder[opening.end() :])
            remainder = remainder[: opening.start()]
            break
        traces.append(remainder[opening.end() : closing.start()])
        remainder = remainder[: opening.start()] + remainder[closing.end() :]

    if not traces:
        return text, ""

    trace = "\n\n".join(t.strip() for t in traces if t.strip())
    return remainder.strip(), trace


def completion_ceiling(max_tokens: int, reasoning_tokens: int) -> int:
    """How many output tokens to ask for, thinking included.

    Reasoning tokens come out of the same budget as the answer, so a limit set
    for a non-reasoning model silently truncates the *answer* rather than the
    thinking when a trace is long.

    Returns 0 — "send no ceiling at all" — when both values are unset, which is
    the default. The provider's own output limit is a better answer than a
    number picked here, and adding headroom to nothing is still nothing.
    Negative values are floored at zero rather than propagated, because a
    negative ceiling is rejected by every provider.
    """
    return max(0, max_tokens) + max(0, reasoning_tokens)


def rejects_param(exc: BaseException) -> bool:
    """Whether *exc* reads as "this endpoint does not accept that parameter".

    Deliberately narrow: a 400 complaining about the *value* of a parameter is a
    real problem and retrying without it would only bury the message. Duck-typed
    for the same reason :func:`lumi.llm.keypool.is_retryable` is — the SDK's
    exception classes are not imported here, so this works for any HTTP client
    an adapter might use and stays testable without a network.
    """
    message = str(exc).lower()
    if not any(word in message for word in ("parameter", "argument", "keyword", "support")):
        return False
    return any(hint in message for hint in _PARAM_REJECTION_HINTS)


#: How each of the providers we meet phrases "your prompt did not fit". Every one
#: of them also names the model's real limit, which is the useful part.
_CONTEXT_OVERFLOW_HINTS = (
    "prompt is too long",
    "maximum context length",
    "context_length_exceeded",
    "context window",
    "too many tokens",
    "reduce the length of the messages",
    "input is too long",
)

#: The limit is always quoted just after one of these, never before: the number
#: in front of them is the length of what you sent, which is the problem rather
#: than the answer. Parenthesis and prose both appear ("maximum context length:
#: 262144", "maximum output tokens (65536)"), so the gap is allowed to be
#: anything that is not a digit.
_QUOTED_LIMIT_RE = re.compile(
    r"(?:max(?:imum)?[\s_-]*(?:context|output|input)[\s_-]*(?:length|tokens?|size)?"
    r"|context[\s_-]*(?:length|window))"
    r"[^0-9]{0,24}([0-9][0-9_]{2,})",
    re.IGNORECASE,
)


def is_context_overflow(exc: BaseException) -> bool:
    """Whether *exc* means the request outgrew the model's context window.

    Worth telling apart from every other 400, because this one has an exact
    fix — the number the provider just printed — and because the failure is
    otherwise invisible until it happens: nothing in the conversation looks
    wrong, the model simply starts refusing.
    """
    message = str(exc).lower()
    return any(hint in message for hint in _CONTEXT_OVERFLOW_HINTS)


def reported_context_limit(exc: BaseException) -> int:
    """The limit *exc* quoted, in tokens, or 0 when it did not quote one.

    Read from the number that follows the phrase naming it, not the first number
    in the message: an overflow error usually leads with how long your prompt
    was, and that number is the thing that went wrong, not the ceiling. Only a
    phrase that actually names a limit counts, so a message that merely says
    "too many tokens" reports nothing rather than a number that is not a limit.
    """
    match = _QUOTED_LIMIT_RE.search(str(exc))
    return int(match.group(1).replace("_", "")) if match else 0


#: Substrings and codes that mean an upstream provider rejected the request
#: due to content moderation, sensitive words, or safety policy (such as
#: SenseNova / MiniMax code 18, OpenAI content_policy_violation, etc.).
#:
#: The bare "security reasons" is kept for recall — providers also flag with
#: it ("flagged for security reasons", "blocked for security reasons",
#: "denied for security reasons") — but it is the one ambiguous entry: the
#: same phrase closes account and credential failures ("your account was
#: locked for security reasons"). Those are excluded by the account-wording
#: guard in :func:`_matches_security_hint` rather than by dropping the
#: phrase, which would let real moderation rejections skip the sanitization
#: ladder and safe mode entirely.
_SECURITY_REJECTION_HINTS = (
    "inappropriate input/output rejected",
    "rejected for security reasons",
    "content_filter",
    "content filter",
    "content_policy_violation",
    "content policy",
    "sensitive content",
    "safety policy",
    "safety filter",
    "flagged by moderation",
    "moderation system",
    "risk control",
    "'code': '18'",
    "'code': 18",
    '"code": "18"',
    '"code": 18',
    "security reasons",
)

#: Words that mark the *account* half of "… for security reasons": a message
#: pairing the ambiguous phrase with one of these describes a credential,
#: sign-in or billing failure, not moderation. Matched on word boundaries — a
#: plain substring would let "locked" fire inside "blocked" and veto a real
#: moderation phrasing like "request blocked for security reasons". Only
#: bites when "security reasons" is the sole hint that matched — an
#: unambiguous one (a content_filter code, "risk control", …) always wins.
_ACCOUNT_CONTEXT_RE = re.compile(
    r"\b(?:account|locked|sign-in|sign in|password|api[ _-]?key|credentials"
    r"|subscription|billing)\b"
)


def _matches_security_hint(message: str) -> bool:
    """Whether a lowercased error message names a moderation rejection.

    Substring net over :data:`_SECURITY_REJECTION_HINTS`, with one negative
    guard: when the bare "security reasons" is the only hint that matched and
    the message also carries account or authentication wording, the message
    means what it says about the account — not moderation.
    """
    matched = [hint for hint in _SECURITY_REJECTION_HINTS if hint in message]
    if matched != ["security reasons"]:
        # Empty, or an unambiguous hint decided it.
        return bool(matched)
    # The bare ambiguous phrase is the only match: account or credential
    # wording in the same message means this is not moderation.
    return not _ACCOUNT_CONTEXT_RE.search(message)


def is_security_rejection(exc: BaseException) -> bool:
    """Whether *exc* looks like an upstream content moderation or safety rejection.

    Matches SenseNova / MiniMax code 18 ('Inappropriate input/output rejected
    for security reasons'), OpenAI content_policy_violation, and similar
    provider-level safety/moderation filters. The bare "security reasons"
    phrasing counts too — providers flag with it ("flagged for security
    reasons") — but not when the message pairs it with account or credential
    wording ("your account was locked for security reasons"), which is an
    ordinary failure no fallback ladder should run for.
    """
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or "")
            if code == "18" or "content_filter" in code or "policy" in code:
                return True
            msg = str(err.get("message") or "").lower()
            if _matches_security_hint(msg):
                return True

    code = getattr(exc, "code", None)
    if code is not None and str(code) in ("18", "content_filter"):
        return True

    message = str(exc).lower()
    return _matches_security_hint(message)


__all__ = [
    "TRACE_FIELDS",
    "completion_ceiling",
    "is_context_overflow",
    "is_security_rejection",
    "rejects_param",
    "reported_context_limit",
    "split_think",
    "trace_of",
]

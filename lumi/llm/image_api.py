"""The image-generation client: an OpenAI-style ``POST /images/generations``.

Not a chat model: a prompt goes in, image bytes come back. That is a different
conversation than chat completions, so it gets its own client rather than a
prompt — the same reasoning as :mod:`lumi.llm.ocr_api`. The wire format is the
OpenAI Images API; any compatible service works by pointing
``tools.image_gen.base_url`` at it.

.. code-block:: bash

    curl https://api.openai.com/v1/images/generations \\
      -H "Authorization: Bearer $OPENAI_API_KEY" \\
      -d '{"model": "gpt-image-2", "prompt": "a red cube", "n": 1}'

A provider answers with ``data[0].b64_json`` (the GPT image models, and most
compatible servers) or ``data[0].url`` (the retired dall-e models' default) —
both are accepted here, so switching model or endpoint is a config edit, not
a tool change.
"""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from ..config import ImageGenConfig
from ..util.log import get_logger
from ..util.net import validate_fetch_url
from ..util.text import format_error, truncate
from .base import LLMError
from .keypool import KEY_STATUSES

log = get_logger(__name__)

#: Characters of a failed response body quoted back to the model. Enough to
#: name the problem ("content policy violation", "model not found"), short
#: enough to not eat the context.
ERROR_BODY_CHARS = 400

#: Ceiling on a downloaded image (URL responses). The artifact layer has its
#: own cap; this one stops the download itself from pulling something huge.
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024


def _key_failure(status: int) -> bool:
    """Whether *status* means "try the next key" rather than "fix the prompt".

    The same rule chat's key pool applies: :data:`~lumi.llm.keypool.KEY_STATUSES`
    is this key's problem, a 5xx may be the host's, and anything else — a 400 on
    the prompt, a retired model — fails at once because every key answers alike.
    """
    return status in KEY_STATUSES or status >= 500


class ImageGenClient:
    """One HTTP call: prompt in, image bytes out.

    Deliberately not built on the OpenAI SDK — this is not chat completions,
    and pretending it is would mean bending someone else's retry policy around
    a different endpoint. One request, one clear failure; the tool above it
    decides what to say.
    """

    def __init__(self, config: ImageGenConfig) -> None:
        self.config = config

    @property
    def endpoint(self) -> str:
        """The full URL: ``<base_url>/images/generations``, whatever the slash state."""
        if problem := self.config.config_problem():
            raise LLMError(problem)
        return self.config.base_url_of() + "/images/generations"

    def describe(self) -> str:
        return f"{self.config.model_of()} via {self.endpoint}"

    async def generate(self, prompt: str, size: str = "") -> tuple[str, bytes]:
        """Generate one image. Returns ``(mime, bytes)``.

        Raises :class:`LLMError` with the endpoint, status and a snippet of
        the provider's own response body — an image API fails in specific
        ways (content policy, unknown size) and the owner needs the exact
        words, not a guess.
        """
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - openai always pulls httpx in
            raise LLMError("the httpx package is not installed") from exc

        keys = self.config.api_keys()
        # A key is mandatory only where the config says the endpoint cannot
        # work without one (the hosted API). A keyless custom endpoint is a
        # real configuration — a LAN server, a local queue — so no header
        # rather than a refusal; if that endpoint does want auth, its own 401
        # names the problem better than a guess here.
        if not keys and self.config.needs_key():
            raise LLMError(
                f"{self.config.api_key_env} is not set — the image endpoint needs it in .env."
            )

        payload: dict[str, Any] = {
            "model": self.config.model_of(),
            "prompt": prompt,
            "n": 1,
        }
        if size := size.strip() or self.config.size.strip():
            payload["size"] = size

        # A comma-separated ``api_key_env`` is a rotation pool everywhere else
        # in Lumi, so it is walked here too: one revoked key must not turn
        # every generation into a 401 while chat, which rotates, keeps working.
        attempts: list[str | None] = list(keys) or [None]
        for index, key in enumerate(attempts):
            try:
                response = await self._post(httpx, key, payload)
            except httpx.HTTPError as exc:
                raise LLMError(f"could not reach {self.endpoint}: {format_error(exc)}") from exc
            if index + 1 == len(attempts) or not _key_failure(response.status_code):
                break
            log.warning(
                "%s: key %d/%d failed (HTTP %d); trying the next",
                self.endpoint,
                index + 1,
                len(attempts),
                response.status_code,
            )

        if response.status_code >= 400:
            detail = (
                f"{self.endpoint} returned HTTP {response.status_code}: "
                f"{truncate(response.text, ERROR_BODY_CHARS)}"
            )
            if response.status_code in (401, 403):
                detail = f"{detail}\n{self._auth_hint(keys)}"
            raise LLMError(detail)

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError(f"{self.endpoint} returned a non-JSON body") from exc

        items = data.get("data") or []
        if not items:
            raise LLMError(f"{self.endpoint} returned no images")
        first = items[0]
        if b64 := first.get("b64_json"):
            return "image/png", base64.b64decode(b64)
        if url := first.get("url"):
            return await self._download(str(url))
        raise LLMError(
            f"{self.endpoint} returned an image with neither b64_json nor url: "
            f"{truncate(str(first), ERROR_BODY_CHARS)}"
        )

    async def _post(self, httpx: Any, key: str | None, payload: dict[str, Any]) -> Any:
        """One POST with one key — or with no header at all, keyless."""
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        async with httpx.AsyncClient(
            timeout=self.config.timeout_seconds,
            headers=headers,
        ) as http:
            return await http.post(self.endpoint, json=payload)

    def _auth_hint(self, keys: list[str]) -> str:
        """The line that turns a bare 401 into something the owner can fix.

        A custom ``base_url`` is called keyless by default, so the likeliest
        cause of a 401 on a provider that does want a key is that no
        ``Authorization`` header left the process at all — say that, and name
        the knob, instead of echoing the provider's own words.
        """
        env = self.config.api_key_env
        if not keys:
            return (
                "No Authorization header was sent: a custom base_url is called "
                f"keyless until tools.image_gen.api_key_env names its key — it names "
                f'{env!r} now. Set it, e.g. api_key_env = "SENSENOVA_API_KEY", or in '
                ".env LUMI__TOOLS__IMAGE_GEN__API_KEY_ENV=SENSENOVA_API_KEY."
            )
        who = f"all {len(keys)} keys in {env}" if len(keys) > 1 else f"the key in {env}"
        return f"The endpoint rejected {who}: revoked, issued for another host, or out of credit."

    async def _download(self, url: str) -> tuple[str, bytes]:
        """Fetch an image the provider hosted at a URL instead of inlining.

        The URL comes from the provider's response body — attacker-shaped if
        the endpoint is — so it is guarded like a web fetch: refused when the
        guard names a reason, and re-checked on the final URL in case the
        redirect chain ended somewhere the start did not."""
        if reason := await asyncio.to_thread(validate_fetch_url, url):
            raise LLMError(f"the image host was refused: {reason} ({url})")
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - openai always pulls httpx in
            raise LLMError("the httpx package is not installed") from exc

        try:
            async with httpx.AsyncClient(
                timeout=self.config.timeout_seconds, follow_redirects=True
            ) as http:
                # Streamed and cut off as soon as the cap is passed. Reading
                # the whole body first (httpx buffers by default) would let a
                # hostile host stream gigabytes before the check ran — the cap
                # would bound nothing but the allocation it already made.
                chunks: list[bytes] = []
                total = 0
                async with http.stream("GET", url) as response:
                    # follow_redirects=True means response.url is where the
                    # chain ended — re-run the guard on it, exactly as web
                    # fetch does for its providers.
                    final = str(response.url)
                    if final != url and (
                        reason := await asyncio.to_thread(validate_fetch_url, final)
                    ):
                        raise LLMError(
                            f"the image host was refused after redirecting: {reason} ({final})"
                        )
                    if response.status_code >= 400:
                        raise LLMError(
                            f"the image host returned HTTP {response.status_code} "
                            "for the generated image"
                        )
                    mime = response.headers.get("content-type", "image/png").split(";")[0].strip()
                    if not mime.startswith("image/"):
                        raise LLMError(f"the image host returned {mime!r}, not an image")
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > MAX_DOWNLOAD_BYTES:
                            raise LLMError(
                                "the generated image is over the "
                                f"{MAX_DOWNLOAD_BYTES / (1024 * 1024):.0f} MB download cap"
                            )
                        chunks.append(chunk)
        except httpx.HTTPError as exc:
            raise LLMError(
                f"could not download the generated image from {url}: {format_error(exc)}"
            ) from exc
        return mime, b"".join(chunks)


__all__ = ["ImageGenClient", "MAX_DOWNLOAD_BYTES"]

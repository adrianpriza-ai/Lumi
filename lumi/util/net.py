"""URL validation for the tools that fetch remote content.

``web.fetch`` hands an arbitrary model-supplied URL to a provider to read, and
``ocr`` can hand one to an OCR API. Before either dispatch, the URL is checked
here so the process (or whatever fetches on its behalf) is not pointed at a
loopback, link-local, metadata or RFC1918 address — the SSRF shapes that reach
host-local services, the cloud metadata endpoint (169.254.169.254) or the rest
of a private network.

The check is deliberately a property of the URL's *host*, so nothing here needs
to know which provider answers. ``validate_fetch_url`` returns ``None`` when the
URL is acceptable and a human-readable reason when it is not; callers turn the
reason into a ``ToolError`` / failed result of their own.

Two caveats the model of the deployment should keep in mind, noted in the audit:

* Firecrawl, Exa, Tavily and You.com fetch on *their* infrastructure, so a
  blocked URL would have been requested by someone else's box. Blocking it
  still prevents the metadata-steal and saves their eg&nbsp;/&nbsp;billing blast
  radius, but the SSRF target is not Lumi's own host when those providers
  answer.
* A local MCP server (``npx -y some-server``) fetches inside the deployment.
  Hostname resolution here is a best-effort hint only: DNS may be answered
  differently by the fetcher, so the authoritative guard for that path is the
  address check on literal IPs and the hostname blocklist below.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlsplit

#: Hostnames that always mean "somewhere on this machine or the local subnet",
#: matched case-insensitively; ``*.local`` is mDNS, ``*.localhost`` and
#: ``*.localdomain`` resolve on most Unix systems.
PRIVATE_HOSTLETS = (
    "localhost",
    "localdomain",
    "local",
    "internal",
)

#: Public hosts that are never fetching a document — see the module docstring.
_RESERVED_HOSTNAMES = frozenset({"0.0.0.0"})


def _host_reason(host: str) -> str | None:
    """A reason *host* is refused, else ``None``.

    *host* may be a literal IP or a name. Names are checked against the
    blocklist and, as a best-effort hint, resolved and rejected when every
    address answers to a non-globally-routable IP.
    """
    lowered = host.lower().strip("[]").rstrip(".")
    if lowered in _RESERVED_HOSTNAMES:
        return "unspecified address"
    for suffix in PRIVATE_HOSTLETS:
        if lowered == suffix or lowered.endswith("." + suffix):
            return "loopback/local hostname"

    # A literal IP gets the authoritative check: refuse unless globally reachable.
    try:
        ip = ipaddress.ip_address(lowered)
    except ValueError:
        pass
    else:
        return None if ip.is_global else f"non-routable address ({ip})"

    # A name resolves inside our process, not inside the fetcher; treat a
    # rejection here as a warning-grade guard rather than proof.
    try:
        addrs = socket.getaddrinfo(lowered, None)
    except (OSError, UnicodeError):
        return None  # unresolvable here does not mean malformed
    within = [a[4][0] for a in addrs]
    for text in within:
        try:
            ip = ipaddress.ip_address(text.split("%")[0])
        except ValueError:
            continue
        if not ip.is_global:
            return f"resolves to non-routable address ({text})"
    return None


def validate_fetch_url(url: str) -> str | None:
    """Check an http(s) URL before it is dispatched to a fetcher.

    Returns ``None`` if *url* is fine to fetch, otherwise a short human
    reason. Only ``http``/``https`` are considered: anything else is left to
    the caller's scheme check (the tools enforce the prefix before this).
    """
    try:
        parts = urlsplit(url)
    except ValueError as exc:  # pragma: no cover - urlsplit is lenient
        return f"malformed URL: {exc}"
    scheme = (parts.scheme or "").lower()
    if scheme not in ("http", "https"):
        return f"unsupported scheme {scheme or '(none)'!r}"
    host = parts.hostname
    if not host:
        return "missing hostname"
    # Internationalised hosts are checked as the punycode the fetcher will
    # actually resolve. Mapping here (uts46-style) would turn '127。0。0。1'
    # into the loopback literal it is, and a resolver without IDN support
    # (musl has none) would otherwise get a host the checks never saw — so
    # anything still non-ASCII is refused rather than guessed at. Backslashes
    # are refused for the same reason: a WHATWG fetcher reads
    # 'http://127.0.0.1\\@example.com/' as host 127.0.0.1 while urlsplit
    # reports example.com, and a parser differential here is a bypass.
    if "\\" in parts.netloc or "\\" in host:
        return "backslash in the authority"
    # Percent escapes in the hostname are the same differential one more way:
    # a WHATWG fetcher canonicalises '127%2e0%2e0%2e1' to the loopback literal,
    # while urlsplit's hostname still reads as the escaped text, so the
    # literal-IP check never sees an address at all. A percent in the *path*
    # is ordinary URL encoding and stays allowed.
    if "%" in parts.netloc or "%" in host:
        return "percent-escape in the hostname"
    if not host.isascii():
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return f"non-ASCII hostname {host!r} (send international domains as punycode)"
    return _host_reason(host)


__all__ = ["PRIVATE_HOSTLETS", "validate_fetch_url"]

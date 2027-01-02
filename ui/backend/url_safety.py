"""Validation for user-supplied AI provider base URLs.

The AI proxy endpoints forward requests to a provider base URL supplied in the
request body. To prevent server-side request forgery, only HTTP(S) URLs whose
host resolves exclusively to public IP addresses are accepted, and callers must
disable redirects on outbound requests.

Self-hosted endpoints (for example a local Ollama server) can be enabled
explicitly by listing their hostnames in the comma-separated
``ULTRARAG_AI_ALLOWED_PRIVATE_HOSTS`` environment variable. Only the resolved
address check is relaxed for those exact hostnames; scheme, credentials, and
hostname checks still apply.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlsplit

PRIVATE_HOST_ALLOWLIST_ENV = "ULTRARAG_AI_ALLOWED_PRIVATE_HOSTS"
_IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


class BaseUrlValidationError(ValueError):
    """Raised when an AI provider base URL is unsafe or malformed."""


def _allowed_private_hosts() -> set[str]:
    raw = os.getenv(PRIVATE_HOST_ALLOWLIST_ENV, "")
    return {_normalize_host(item) for item in raw.split(",") if item.strip()}


def _normalize_host(host: str) -> str:
    return host.strip().strip("[]").rstrip(".").lower()


def _is_global_ip(ip: _IPAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return _is_global_ip(ip.ipv4_mapped)
        if ip.sixtofour is not None and not _is_global_ip(ip.sixtofour):
            return False
        if ip.teredo is not None and not all(_is_global_ip(item) for item in ip.teredo):
            return False
        if getattr(ip, "scope_id", None):
            return False
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_unspecified
        and not ip.is_reserved
    )


def _resolve_addresses(host: str, port: int) -> list[_IPAddress]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, OSError, UnicodeError) as exc:
        raise BaseUrlValidationError("baseUrl host could not be resolved") from exc

    addresses: list[_IPAddress] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        raw_address = str(sockaddr[0]).split("%", 1)[0]
        try:
            addresses.append(ipaddress.ip_address(raw_address))
        except ValueError as exc:
            raise BaseUrlValidationError(
                "baseUrl host resolved to an invalid address"
            ) from exc
    if not addresses:
        raise BaseUrlValidationError("baseUrl host could not be resolved")
    return addresses


def validate_ai_base_url(raw_base_url: object) -> str:
    """Validate and normalize a model provider base URL.

    Returns the base URL without trailing slashes. Raises
    ``BaseUrlValidationError`` for malformed URLs, non-HTTP(S) schemes,
    embedded credentials, query/fragment components, unresolvable hosts, or
    hosts that resolve to any non-public address (unless explicitly allowlisted).
    """
    if not isinstance(raw_base_url, str) or not raw_base_url.strip():
        raise BaseUrlValidationError("baseUrl is required")
    base_url = raw_base_url.strip()
    if any(
        ord(char) < 0x20 or ord(char) == 0x7F or char.isspace() for char in base_url
    ):
        raise BaseUrlValidationError("baseUrl contains invalid characters")
    base_url = base_url.rstrip("/")
    if not base_url:
        raise BaseUrlValidationError("baseUrl is required")

    try:
        parsed = urlsplit(base_url)
    except ValueError as exc:
        raise BaseUrlValidationError("baseUrl is invalid") from exc

    if parsed.scheme.lower() not in {"http", "https"}:
        raise BaseUrlValidationError("baseUrl must use http or https")
    if parsed.query or parsed.fragment:
        raise BaseUrlValidationError("baseUrl must not include a query or fragment")
    if "@" in parsed.netloc:
        raise BaseUrlValidationError("baseUrl must not include credentials")
    if "\\" in parsed.netloc:
        raise BaseUrlValidationError("baseUrl is invalid")

    host = parsed.hostname
    if not host:
        raise BaseUrlValidationError("baseUrl must include a host")
    if "%" in host:
        raise BaseUrlValidationError("baseUrl host is invalid")
    try:
        port = parsed.port
    except ValueError as exc:
        raise BaseUrlValidationError("baseUrl has an invalid port") from exc
    if port is None:
        port = 443 if parsed.scheme.lower() == "https" else 80
    if not 1 <= port <= 65535:
        raise BaseUrlValidationError("baseUrl has an invalid port")

    normalized_host = _normalize_host(host)
    if not normalized_host:
        raise BaseUrlValidationError("baseUrl must include a host")
    try:
        literal_ip: _IPAddress | None = ipaddress.ip_address(normalized_host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        addresses = [literal_ip]
    else:
        addresses = _resolve_addresses(normalized_host, port)

    if normalized_host not in _allowed_private_hosts() and not all(
        _is_global_ip(address) for address in addresses
    ):
        raise BaseUrlValidationError(
            "baseUrl host must resolve to a public address; set "
            f"{PRIVATE_HOST_ALLOWLIST_ENV} to allow a trusted local host"
        )
    return base_url

"""Owner access boundary for the personal API.

The app is a single-owner installation. Personal data is not protected by a
login; it is protected by one bearer token. The token comes from ``OWNER_TOKEN``
when set, otherwise it is generated once next to the DuckDB file. The local UI
receives the token from ``/api/ui-config``; that endpoint answers a loopback
Host and a loopback TCP peer, or a configured trusted proxy. A remote client
can paste the token into the Preferences panel; ``static/api-auth.js``
keeps it in sessionStorage for that tab and sends the bearer header.

Handoff also checks a matching Origin and a same-origin browser fetch. A DNS
name that resolves to 127.0.0.1 is refused.

Routes that read or write personal signals depend on ``require_owner``. Shared
map, catalog and server-status routes do not. The progress stream stays open
because it writes nothing personal and EventSource cannot send a header.
"""

from __future__ import annotations

import hmac
import ipaddress
import logging
import os
import secrets
import socket
import subprocess
import threading
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["app"])

_lock = threading.Lock()
_cached_token: str | None = None
_cached_key: tuple[str, str] | None = None


def _token_path() -> Path:
    return Path(settings.duckdb_path).parent / ".owner_token"


def _windows_principal() -> str:
    """The current Windows account in ``DOMAIN\\user`` form."""
    user = (os.environ.get("USERNAME") or "").strip()
    domain = (os.environ.get("USERDOMAIN") or "").strip()
    if not user:
        raise OSError("cannot determine the current Windows user")
    return f"{domain}\\{user}" if domain and "\\" not in user else user


def _restrict_token_file(path: Path) -> None:
    """Make the token file owner-only.  Raise OSError when that cannot be guaranteed.

    ``Path.chmod(0o600)`` is effective on POSIX.  On Windows it only changes the
    read-only flag, so an inherited ACL can still let other local users read the
    token.  ``icacls`` replaces the inherited ACL with one explicit grant to the
    current account.  A file that cannot be restricted is removed by the caller,
    so a readable token is never kept on disk.
    """
    if os.name != "nt":
        path.chmod(0o600)
        return
    principal = _windows_principal()
    commands = (("/reset",), ("/inheritance:r", "/grant:r", f"{principal}:F"))
    for command in commands:
        try:
            result = subprocess.run(
                ["icacls", str(path), *command],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise OSError(f"icacls could not run for {path}: {exc}") from exc
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip()
            raise OSError(f"icacls could not restrict {path}: {detail[:300]}")


def _save_token(path: Path, token: str) -> None:
    """Persist a token only after its ACL is restricted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    _restrict_token_file(path)
    path.write_text(token, encoding="utf-8")


def _retire_unused_token_file(path: Path) -> None:
    """Remove a leftover token file when ``OWNER_TOKEN`` supplies the token.

    The file is not used in that mode, but it can still contain an old secret.  Delete it, or at
    least restrict it when deletion is not allowed.
    """
    if not path.exists():
        return
    try:
        path.unlink()
        return
    except OSError:
        pass
    try:
        _restrict_token_file(path)
    except OSError:
        logger.warning("stale owner token file could not be removed or restricted: %s", path, exc_info=True)


def owner_token() -> str:
    """Return the single owner token, generating and saving one if needed."""
    global _cached_token, _cached_key
    configured = str(getattr(settings, "owner_token", "") or "").strip()
    path = _token_path()
    key = (configured, str(path))
    if _cached_token and _cached_key == key:
        return _cached_token
    with _lock:
        if _cached_token and _cached_key == key:
            return _cached_token
        if configured:
            _retire_unused_token_file(path)
        token = configured
        if not token:
            try:
                token = path.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("owner token file could not be read: %s", path, exc_info=True)
            if token:
                try:
                    _restrict_token_file(path)
                except OSError:
                    logger.warning(
                        "owner token file ACL could not be restricted; replacing it with a process-only token",
                        exc_info=True,
                    )
                    try:
                        path.unlink()
                    except OSError:
                        pass
                    token = ""
        if not token:
            token = secrets.token_urlsafe(32)
            try:
                _save_token(path, token)
            except OSError:
                logger.warning(
                    "owner token could not be saved with owner-only access; it is valid for this process only",
                    exc_info=True,
                )
                try:
                    path.unlink()
                except OSError:
                    pass
        _cached_token, _cached_key = token, key
        return token


def _is_loopback(host: str) -> bool:
    host = (host or "").strip()
    if not host:
        return False
    if host.startswith("::ffff:"):
        host = host[7:]
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _trusted_proxy_peers() -> set[str]:
    """Resolve configured trusted proxy names to their TCP addresses."""
    names = [name.strip() for name in str(getattr(settings, "owner_trusted_proxy_hosts", "") or "").split(",")]
    peers: set[str] = set()
    for name in names:
        if not name:
            continue
        try:
            peers.update(info[4][0] for info in socket.getaddrinfo(name, None, proto=socket.IPPROTO_TCP))
        except OSError:
            logger.debug("owner proxy host could not be resolved: %s", name, exc_info=True)
    return peers


def _hostname(value: str) -> str:
    """Normalise a Host or Origin host name for comparison."""
    return (value or "").strip().lower().rstrip(".")


def _is_local_host(request: Request) -> bool:
    """A DNS name that happens to resolve to 127.0.0.1 is not a local host."""
    return _is_loopback(_hostname(request.url.hostname or ""))


def _is_same_origin(request: Request) -> bool:
    """Accept a missing Origin, or one that matches this loopback Host and port."""
    origin = request.headers.get("origin")
    if not origin:
        return True
    try:
        parsed = urlsplit(origin)
        origin_host = _hostname(parsed.hostname or "")
        origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return False
    try:
        request_host = _hostname(request.url.hostname or "")
        request_port = request.url.port or (443 if request.url.scheme == "https" else 80)
    except ValueError:
        return False
    return (
        bool(origin_host) and _is_loopback(origin_host) and origin_host == request_host and origin_port == request_port
    )


def _is_same_origin_fetch(request: Request) -> bool:
    """Reject a browser fetch that says it came from another site."""
    site = request.headers.get("sec-fetch-site", "").strip().lower()
    return site in ("", "same-origin", "none")


def is_local_request(request: Request) -> bool:
    """True only for a loopback TCP peer or a configured trusted proxy.

    The Host check stops DNS rebinding: a hostile name that resolves to
    127.0.0.1 is still rejected. The Origin and Sec-Fetch-Site checks reject
    a hostile page that reaches the app from another browser origin. The
    trusted proxy is identified by its TCP address; X-Real-IP and other
    forwarded address headers are not trusted.
    """
    if not _is_local_host(request):
        return False
    if not _is_same_origin(request) or not _is_same_origin_fetch(request):
        return False
    peer = request.client.host if request.client else ""
    return _is_loopback(peer) or (bool(peer) and peer in _trusted_proxy_peers())


def require_owner(request: Request) -> None:
    """Reject a personal request that does not carry the owner bearer token."""
    scheme, _, supplied = request.headers.get("authorization", "").partition(" ")
    expected = owner_token()
    valid = (
        bool(supplied)
        and scheme.lower() == "bearer"
        and hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))
    )
    if not valid:
        raise HTTPException(
            status_code=401,
            detail="owner token required",
            headers={"WWW-Authenticate": "Bearer"},
        )


@router.get("/ui-config")
def ui_config(request: Request):
    """Give the local browser the owner token; remote clients get no token."""
    if not is_local_request(request):
        raise HTTPException(status_code=403, detail="Local access only")
    return JSONResponse(
        {"ownerToken": owner_token()},
        headers={"Cache-Control": "no-store"},
    )

"""
Signed access tokens for student routes.

Signup and login return an `access_token`. Every request to
/students/{student_id}/... (and POST /submit_attempt) must then send
`Authorization: Bearer <token>` for that same student, otherwise the API
answers 401. This closes the gap where anyone who knew (or guessed) a
student ID could read or write that student's data.

Token format: v1.<student_id base64url>.<expiry unix seconds>.<HMAC-SHA256>
No extra dependency is needed (standard library only).

Configuration (environment variables):
    KLASSED_AUTH_SECRET    signing secret; set this in production.
                           If unset, a random secret is created once and
                           kept in backend/.klassed_auth_secret (gitignored).
    KLASSED_REQUIRE_AUTH   "1" (default) enforces tokens; "0" turns the
                           check off (used by the legacy test suites).
    KLASSED_TOKEN_TTL_DAYS token lifetime, default 30.
"""
import base64
import hashlib
import hmac
import os
import secrets
import time
from functools import lru_cache
from pathlib import Path

SECRET_FILE = Path(__file__).resolve().parents[1] / ".klassed_auth_secret"
TOKEN_VERSION = "v1"


def auth_required() -> bool:
    return os.environ.get("KLASSED_REQUIRE_AUTH", "1") != "0"


@lru_cache(maxsize=1)
def _secret() -> bytes:
    env = os.environ.get("KLASSED_AUTH_SECRET")
    if env:
        return env.encode("utf-8")
    if not SECRET_FILE.exists():
        SECRET_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
    return SECRET_FILE.read_text(encoding="utf-8").strip().encode("utf-8")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: str) -> str:
    return _b64(hmac.new(_secret(), payload.encode("utf-8"), hashlib.sha256).digest())


def issue_token(student_id: str, ttl_days: float | None = None) -> str:
    days = ttl_days if ttl_days is not None else float(os.environ.get("KLASSED_TOKEN_TTL_DAYS", "30"))
    expiry = int(time.time() + days * 86400)
    payload = f"{TOKEN_VERSION}.{_b64(student_id.encode('utf-8'))}.{expiry}"
    return f"{payload}.{_sign(payload)}"


def student_from_token(token: str | None) -> str | None:
    if not token:
        return None
    parts = token.split(".")
    if len(parts) != 4 or parts[0] != TOKEN_VERSION:
        return None
    payload = ".".join(parts[:3])
    if not hmac.compare_digest(_sign(payload), parts[3]):
        return None
    try:
        if int(parts[2]) < time.time():
            return None
        return _unb64(parts[1]).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return None


def bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, value = authorization.partition(" ")
    return value.strip() if scheme.lower() == "bearer" and value.strip() else None


def is_allowed(student_id: str, authorization: str | None) -> bool:
    if not auth_required():
        return True
    return student_from_token(bearer(authorization)) == student_id

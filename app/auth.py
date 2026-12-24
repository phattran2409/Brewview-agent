"""Login is required for the chatbot.

The agent does not hold Core's JWT secret (with HS256 that would let it forge tokens). It asks Core
who the token belongs to (GET /api/auth/me); Core's answer is the identity. The token's own claims are
only read to reject refresh/expired tokens early and to bound the cache. Results are cached briefly so
each chat turn does not cost a Core call.
"""

import base64
import hashlib
import hmac
import json
import logging
import time
from dataclasses import dataclass

from fastapi import Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core_client import CoreClient, CoreUnavailable
from app.errors import AppError

log = logging.getLogger(__name__)

# A security scheme, not a plain `Header()`: Swagger UI never sends a header *parameter* named Authorization
# (OpenAPI reserves it), so /docs showed an "authorization" field whose value was silently dropped. With this the
# docs get an "Authorize" button that sends `Authorization: Bearer <token>`.
bearer_scheme = HTTPBearer(auto_error=False, scheme_name="CoreAccessToken",
                           description="Access token from Brewview Core POST /api/auth/login (paste the token only)")


@dataclass(frozen=True)
class CurrentUser:
    username: str
    role: str
    access_token: str
    user_id: str | None = None


def _unauthorized(message: str = "Login required") -> AppError:
    return AppError(401, "UNAUTHORIZED", message)


def decode_claims(token: str) -> dict:
    """Reads a JWT payload without checking its signature: only for early rejection, never as identity."""
    parts = token.split(".")
    if len(parts) != 3:
        raise _unauthorized("Invalid token")
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload))
    except (ValueError, json.JSONDecodeError) as exc:
        raise _unauthorized("Invalid token") from exc
    if not isinstance(claims, dict):
        raise _unauthorized("Invalid token")
    return claims


class TokenVerifier:
    _MAX_CACHE = 2000

    def __init__(self, core: CoreClient, check_path: str, cache_seconds: int, clock=time.time):
        self._core = core
        self._check_path = check_path
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._cache: dict[str, tuple[CurrentUser, float]] = {}

    async def verify(self, token: str) -> CurrentUser:
        now = self._clock()
        key = hashlib.sha256(token.encode()).hexdigest()
        cached = self._cache.get(key)
        if cached and cached[1] > now:
            return cached[0]

        claims = decode_claims(token)
        if claims.get("token_use") == "refresh":
            raise _unauthorized("Use an access token")
        exp = claims.get("exp")
        if isinstance(exp, (int, float)) and exp <= now:
            raise _unauthorized("Token expired")

        try:
            identity = await self._core.current_user(self._check_path, token)
        except CoreUnavailable as exc:
            raise AppError(503, "CORE_UNAVAILABLE", "Brewview service is unavailable, please retry") from exc
        if identity is None:
            raise _unauthorized("Invalid or expired token")
        username, role = identity.get("username"), identity.get("role")
        if not isinstance(username, str) or not username or not isinstance(role, str) or not role:
            # Core accepted the token (2xx), so the token is fine: the check path does not return an identity.
            # Answering 401 here would send users chasing a token problem that does not exist.
            log.error("CORE_AUTH_CHECK_PATH=%s returned no {username, role}; it must point to Core's GET /api/auth/me",
                      self._check_path)
            raise AppError(503, "AUTH_CHECK_MISCONFIGURED",
                           "The assistant's login check is misconfigured (CORE_AUTH_CHECK_PATH must be /api/auth/me)")

        user = CurrentUser(username=username, role=role, access_token=token,
                           user_id=str(identity["id"]) if identity.get("id") else None)
        ttl = self._cache_seconds if not isinstance(exp, (int, float)) else min(self._cache_seconds, exp - now)
        if len(self._cache) >= self._MAX_CACHE:
            self._cache = {k: v for k, v in self._cache.items() if v[1] > now}
            if len(self._cache) >= self._MAX_CACHE:
                self._cache.clear()
        self._cache[key] = (user, now + ttl)
        return user


def require_roles(*roles: str):
    """Dependency: the signed-in user must have one of these Core roles (Core enforces them again)."""
    allowed = {r.upper() for r in roles}

    async def dependency(user: "CurrentUser" = Depends(current_user)) -> CurrentUser:
        if user.role.upper() not in allowed:
            raise AppError(403, "FORBIDDEN", "You do not have access to this assistant")
        return user

    return dependency


async def current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_agent_service_key: str | None = Header(default=None),
) -> CurrentUser:
    settings = request.app.state.settings
    if settings.agent_service_key and not hmac.compare_digest(
        (x_agent_service_key or "").encode(), settings.agent_service_key.encode()
    ):
        raise _unauthorized("Missing service credentials")
    token = credentials.credentials.strip() if credentials else ""
    if not token:
        raise _unauthorized("Login required: send header 'Authorization: Bearer <access token>'")
    return await request.app.state.verifier.verify(token)

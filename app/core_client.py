"""HTTP client for Brewview Core. The agent reads business data only through Core's REST API."""

from typing import Any

import httpx


class CoreUnavailable(Exception):
    """Core could not be reached or failed with a 5xx."""


class CoreError(Exception):
    """Core answered with a 4xx."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class CoreClient:
    def __init__(self, base_url: str, timeout: float, transport: httpx.AsyncBaseTransport | None = None):
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def get(self, path: str, params: dict[str, Any] | None = None, token: str | None = None) -> dict:
        """Returns Core's ApiResponse envelope ({success, message, data, pagination})."""
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        clean = {k: v for k, v in (params or {}).items() if v is not None}
        try:
            response = await self._http.get(path, params=clean, headers=headers)
        except httpx.HTTPError as exc:
            raise CoreUnavailable(str(exc)) from exc
        if response.status_code >= 500:
            raise CoreUnavailable(f"Core returned {response.status_code}")
        body = _json(response)
        if response.status_code >= 400:
            raise CoreError(response.status_code, str(body.get("message") or "Request rejected"))
        return body

    async def put(self, path: str, body: dict, token: str) -> dict:
        """The single write the agent makes: an admin-triggered, advisory field (moderation risk score)."""
        headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
        try:
            response = await self._http.put(path, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise CoreUnavailable(str(exc)) from exc
        if response.status_code >= 500:
            raise CoreUnavailable(f"Core returned {response.status_code}")
        payload = _json(response)
        if response.status_code >= 400:
            raise CoreError(response.status_code, str(payload.get("message") or "Request rejected"))
        return payload

    async def current_user(self, path: str, token: str) -> dict | None:
        """The `data` of Core's GET /api/auth/me for this token, or None when Core rejects the token.

        A 2xx answer whose `data` is not an object comes back as {}: Core accepted the token but the path did not
        return an identity, which is a configuration problem and not a bad token.
        """
        try:
            response = await self._http.get(path, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        except httpx.HTTPError as exc:
            raise CoreUnavailable(str(exc)) from exc
        if response.status_code in (401, 403):
            return None
        if response.status_code >= 400:
            raise CoreUnavailable(f"Core auth check returned {response.status_code}")
        data = _json(response).get("data")
        return data if isinstance(data, dict) else {}


def _json(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}

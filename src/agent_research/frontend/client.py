"""Call the research API as the signed-in person."""

from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import Any
from urllib.parse import urlsplit

import httpx

# A direct answer can take 20 seconds before the API replies.
TIMEOUT = httpx.Timeout(40, connect=5)
UNREACHABLE = "The research service did not answer. Try again in a moment."
UNEXPECTED = "The research service sent an unexpected reply. Try again in a moment."


class ApiError(Exception):
    """A problem that is safe to show."""

    def __init__(self, message: str, *, status: int | None = None, code: str | None = None,
                 request_id: str | None = None):
        super().__init__(message)
        self.status, self.code, self.request_id = status, code, request_id


class SignInNeeded(ApiError):
    pass


def create_http_client(base_url: str, *, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password:
        raise ValueError("AGENT_RESEARCH_API_URL must be an http or https address without a password")
    # People share this client, so it must never keep a cookie or follow a redirect with a token.
    return httpx.Client(base_url=base_url, timeout=TIMEOUT, transport=transport, trust_env=False,
                        follow_redirects=False, cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])))


def _problem(reply: httpx.Response) -> ApiError:
    try:
        body = reply.json()
        error = body["error"]
        message, code, request_id = str(error["message"]), str(error["code"]), str(body.get("request_id"))
    except (ValueError, KeyError, TypeError):
        return ApiError(UNEXPECTED, status=reply.status_code)
    if reply.status_code == 404:
        message = "This research was not found."
    return ApiError(message, status=reply.status_code, code=code, request_id=request_id)


class Api:
    def __init__(self, http: httpx.Client, token: str):
        self._http, self._headers = http, {"Authorization": f"Bearer {token}"}

    def _read(self, reply: httpx.Response) -> dict[str, Any]:
        if reply.status_code == 401:
            raise SignInNeeded("Sign in again to continue.", status=401)
        if not reply.is_success:
            raise _problem(reply)
        try:
            body = reply.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise ApiError(UNEXPECTED, status=reply.status_code)
        return body

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            reply = self._http.get(path, params=params, headers=self._headers)
        except httpx.HTTPError:
            raise ApiError(UNREACHABLE) from None
        return self._read(reply)

    def _post(self, path: str, body: dict[str, Any] | None = None, *, key: str | None = None) -> dict[str, Any]:
        headers = self._headers | ({"Idempotency-Key": key} if key else {})
        try:
            reply = self._http.post(path, json=body, headers=headers)
        except httpx.HTTPError:
            raise ApiError(UNREACHABLE) from None
        return self._read(reply)

    def me(self) -> dict[str, Any]:
        return self._get("/api/v1/me")

    def question(self, body: dict[str, Any], *, key: str) -> dict[str, Any]:
        return self._post("/api/v1/questions", body, key=key)

    def research(self, body: dict[str, Any], *, key: str) -> dict[str, Any]:
        return self._post("/api/v1/research", body, key=key)

    def jobs(self, *, page: int = 1, status: str | None = None) -> dict[str, Any]:
        return self._get("/api/v1/research", {"page": page} | ({"status": status} if status else {}))

    def job(self, job_id: str) -> dict[str, Any]:
        return self._get(f"/api/v1/research/{job_id}")

    def report(self, job_id: str) -> dict[str, Any]:
        return self._get(f"/api/v1/research/{job_id}/report")

    def draft(self, job_id: str) -> dict[str, Any]:
        return self._get(f"/api/v1/research/{job_id}/draft")

    def review(self, job_id: str, version: int, decision: str, notes: str | None = None) -> dict[str, Any]:
        body = {"draft_version": version, "decision": decision} | ({"notes": notes} if notes else {})
        return self._post(f"/api/v1/research/{job_id}/review", body)

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._post(f"/api/v1/research/{job_id}/cancel")

    def overview(self) -> dict[str, Any]:
        return self._get("/api/v1/admin/overview")

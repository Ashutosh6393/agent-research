import re

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

RESEARCH_BODY_BYTES = 64 * 1024
SUBMISSION_PATHS = {"/research/jobs", "/api/v1/research", "/api/v1/questions"}
REVIEW_PATH = re.compile(r"/(api/v1/research|research/jobs)/[^/]+/review")


class ResearchBodyLimit:
    def __init__(self, app: ASGIApp, *, max_bytes: int = RESEARCH_BODY_BYTES):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        root = scope.get("root_path", "").rstrip("/")
        if root and path.startswith(f"{root}/"):
            path = path[len(root):]
        path = path.rstrip("/")
        if path not in SUBMISSION_PATHS and not REVIEW_PATH.fullmatch(path):
            await self.app(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                payload = {"error": {"code": "request_too_large", "message": "The research request is too large."},
                           "request_id": scope.get("state", {}).get("request_id")}
                await JSONResponse(payload, status_code=413)(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        sent = False

        async def replay() -> Message:
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)

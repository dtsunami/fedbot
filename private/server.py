"""Local web app. Listens only on this PC and holds photos and chat in memory only."""

from __future__ import annotations

import hmac
import json
import secrets
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from taxkit.values import TaxTable

from .agent import chat_turn
from .documents import FORMS, DocumentError, clean_photo, confirm_fields, extraction_messages, parse_extraction
from .draft import STATUSES, TAX_YEAR, describe, empty_draft, summarize
from .transport import TransportError
from .vault import PLACEHOLDER, Vault, VaultError
from .worker import WorkerError

WEB = Path(__file__).parent / "web"
COOKIE = "fedbot_session"
IDLE_LOCK_SECONDS = 15 * 60
MAX_UPLOAD = 20 * 1024 * 1024
MAX_PHOTOS = 20
HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}


class Session:
    def __init__(self, vault: Vault, worker: Any, table: TaxTable | None, launch_code: str) -> None:
        self.vault, self.worker, self.table = vault, worker, table
        self.launch_code, self.token = launch_code, secrets.token_urlsafe(32)
        self.photos: dict[str, bytes] = {}
        self.history: list[dict[str, Any]] = []
        self.last_used = time.monotonic()

    def lock(self) -> None:
        self.vault.lock()
        self.photos.clear()
        self.history.clear()

    def draft(self) -> dict[str, Any]:
        try:
            return self.vault.load_draft(TAX_YEAR)
        except VaultError:
            if not self.vault.unlocked:
                raise
            return empty_draft()

    def photo(self, doc_id: str) -> bytes:
        self.require_open()
        if doc_id not in self.photos:
            raise HTTPException(404, "That photo is no longer in memory.")
        return self.photos[doc_id]

    def require_open(self) -> None:
        if not self.vault.unlocked:
            raise VaultError("Unlock the vault first.")


def create_app(vault: Vault, worker: Any, table: TaxTable | None, launch_code: str, port: int, demo: bool = False) -> FastAPI:
    s = Session(vault, worker, table, launch_code)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {"http://" + h for h in hosts}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        s.lock()
        await run_in_threadpool(worker.stop)

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.session = s

    def refusal(request: Request) -> tuple[int, str] | None:
        host = request.headers.get("host", "")
        if host not in hosts:  # Stops other sites from reaching us through DNS tricks.
            return 403, "Unknown host."
        if request.method not in ("GET", "HEAD") and request.headers.get("origin") not in origins:
            return 403, "Request came from another site."
        if request.url.path.startswith("/api/") and not hmac.compare_digest(request.cookies.get(COOKIE, ""), s.token):
            return 401, "Open the app from the terminal again."
        return None

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        if refused := refusal(request):
            response: Response = JSONResponse({"detail": refused[1]}, refused[0])
        else:
            if request.url.path.startswith("/api/"):
                now = time.monotonic()
                if vault.unlocked and now - s.last_used > IDLE_LOCK_SECONDS:
                    s.lock()
                if request.url.path != "/api/state":  # Background polling must not keep the vault open.
                    s.last_used = now
            response = await call_next(request)
        response.headers.update(HEADERS)
        return response

    @app.exception_handler(VaultError)
    async def on_vault_error(_: Request, e: VaultError) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 400 if vault.unlocked else 423)

    @app.exception_handler(DocumentError)
    async def on_document_error(_: Request, e: DocumentError) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 400)

    @app.exception_handler(WorkerError)
    @app.exception_handler(TransportError)
    async def on_worker_error(_: Request, e: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 502)

    @app.get("/")
    def index(code: str = "") -> Response:
        if code:
            if not s.launch_code or not hmac.compare_digest(code.encode(), s.launch_code.encode()):
                return JSONResponse({"detail": "That launch link was already used."}, 403)
            s.launch_code = ""
            response = RedirectResponse("/", 303)
            response.set_cookie(COOKIE, s.token, httponly=True, samesite="strict")
            return response
        return FileResponse(WEB / "index.html")

    @app.get("/app.js")
    def script() -> FileResponse:
        return FileResponse(WEB / "app.js", media_type="text/javascript")

    @app.get("/app.css")
    def styles() -> FileResponse:
        return FileResponse(WEB / "app.css", media_type="text/css")

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        return {
            "vault": "open" if vault.unlocked else "locked" if vault.path.exists() else "missing",
            "worker": worker.status(),
            "photos": list(s.photos),
            "forms": FORMS,
            "statuses": STATUSES,
            "year": TAX_YEAR,
            "demo": demo,
        }

    @app.post("/api/vault/{action}")
    def vault_action(action: str, body: dict[str, Any]) -> dict[str, bool]:
        passphrase = str(body.get("passphrase") or "")
        if action == "create":
            vault.create(passphrase)
        elif action == "unlock":
            vault.unlock(passphrase)
        elif action == "lock":
            s.lock()
        else:
            raise HTTPException(404)
        return {"ok": True}

    @app.post("/api/worker/{action}")
    def worker_action(action: str) -> dict[str, Any]:
        s.require_open()
        if action not in ("start", "stop"):
            raise HTTPException(404)
        getattr(worker, action)()
        return worker.status()

    @app.post("/api/docs")
    async def upload(request: Request) -> dict[str, str]:
        s.require_open()
        if len(s.photos) >= MAX_PHOTOS:
            raise DocumentError("Confirm or discard a photo first.")
        # Read the raw body: multipart uploads would be written to a temporary file on disk.
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "Photos must be under 20 MB.")
        photo = await run_in_threadpool(clean_photo, bytes(data))
        s.require_open()
        doc_id = secrets.token_hex(8)
        s.photos[doc_id] = photo
        return {"id": doc_id}

    @app.get("/api/docs/{doc_id}/image")
    def image(doc_id: str) -> Response:
        return Response(s.photo(doc_id), media_type="image/jpeg")

    @app.delete("/api/docs/{doc_id}")
    def discard(doc_id: str) -> dict[str, bool]:
        s.photo(doc_id)
        s.photos.pop(doc_id, None)
        return {"ok": True}

    @app.post("/api/docs/{doc_id}/extract")
    def extract(doc_id: str) -> dict[str, Any]:
        events = worker.chat(extraction_messages(s.photo(doc_id)), max_tokens=8192, reasoning_effort="low", temperature=0)
        return parse_extraction("".join(e["delta"] for e in events if e["t"] == "text"))

    @app.post("/api/docs/{doc_id}/confirm")
    def confirm(doc_id: str, body: dict[str, Any]) -> dict[str, bool]:
        s.photo(doc_id)
        form, given = str(body.get("form") or ""), body.get("fields")
        fields = confirm_fields(form, str(body.get("year") or ""), given if isinstance(given, dict) else {}, vault)
        draft = s.draft()
        draft["docs"].append({"id": doc_id, "form": form, "fields": fields})
        vault.save_draft(TAX_YEAR, draft)
        s.photos.pop(doc_id, None)
        return {"ok": True}

    @app.get("/api/draft")
    def get_draft() -> dict[str, Any]:
        draft = s.draft()

        id_keys = {k for fields in FORMS.values() for k, _, kind in fields if kind in ("ssn", "ein")}

        def shown(key: str, value: str) -> str:
            return f"ending {vault.fill(value)[-4:]}" if key in id_keys and PLACEHOLDER.fullmatch(value) else value

        docs = [{**d, "fields": {k: shown(k, v) for k, v in d["fields"].items()}} for d in draft["docs"]]
        summary = summarize(draft, table)
        return {"status": draft["status"], "docs": docs, "notes": summary["notes"],
                "lines": [[label, f"{amount:.2f}"] for label, amount in summary["lines"]]}

    @app.post("/api/draft/status")
    def set_status(body: dict[str, Any]) -> dict[str, bool]:
        if body.get("status") not in STATUSES:
            raise DocumentError("Choose a filing status.")
        vault.save_draft(TAX_YEAR, {**s.draft(), "status": body["status"]})
        return {"ok": True}

    @app.delete("/api/draft/docs/{doc_id}")
    def remove_doc(doc_id: str) -> dict[str, bool]:
        draft = s.draft()
        vault.save_draft(TAX_YEAR, {**draft, "docs": [d for d in draft["docs"] if d["id"] != doc_id]})
        return {"ok": True}

    @app.post("/api/chat")
    def chat(body: dict[str, Any]) -> StreamingResponse:
        s.require_open()
        text = str(body.get("text") or "").strip()
        if not text or len(text) > 8000:
            raise DocumentError("Enter a message of up to 8,000 characters.")
        if worker.state != "ready":
            raise WorkerError("Start the private worker first.")
        messages = [*s.history, {"role": "user", "content": vault.scrub(text)}]
        context = describe(s.draft(), table)

        def stream() -> Iterator[str]:
            try:
                for event in chat_turn(worker, messages, context, table):
                    yield json.dumps(event, default=str) + "\n"
            except (WorkerError, TransportError) as e:
                yield json.dumps({"t": "error", "message": str(e)}) + "\n"
                return
            if vault.unlocked:
                s.history[:] = messages[-20:]

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    return app
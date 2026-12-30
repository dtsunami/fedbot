"""Start, talk to, and stop the private Modal worker."""

from __future__ import annotations

import base64
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from taxkit.calc import FENCE, format_ops
from taxkit.teacher import BAFFLE, stop_app

from .transport import TransportError, check_worker_url, open_event, seal_request

SCRIPT = Path(__file__).resolve().parents[1] / "modal_worker.py"
USD_PER_HOUR = 7.49


class WorkerError(Exception):
    """The worker is not running or could not answer."""


DEFAULT_LORA = "muse_glimmer_30b_fedbot_v1"


class ModalWorker:
    def __init__(self, lora: str = DEFAULT_LORA) -> None:
        self.lora = lora
        self.state, self.detail = "stopped", ""
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._auth = self._url = self._app = ""
        self._key = b""
        self._started = 0.0

    def status(self) -> dict[str, Any]:
        minutes = (time.monotonic() - self._started) / 60 if self.state != "stopped" else 0
        return {"state": self.state, "detail": self.detail, "usd": round(minutes / 60 * USD_PER_HOUR, 2)}

    def start(self) -> None:
        with self._lock:
            if self.state != "stopped":
                return
            self._auth, self._app = secrets.token_urlsafe(32), ""
            env = {
                **os.environ,
                # Passed by environment so it does not appear in the process list.
                "FEDBOT_SESSION_AUTH": self._auth,
                "FEDBOT_LORA": self.lora,
                "PYTHONPATH": str(BAFFLE),
                "PYTHONUTF8": "1",
            }
            self._proc = subprocess.Popen(
                [sys.executable, "-W", "ignore", "-m", "modal", "run", str(SCRIPT)],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            )
            self.state, self.detail, self._started = "starting", "", time.monotonic()
            threading.Thread(target=self._follow, args=(self._proc,), daemon=True).start()

    def _follow(self, proc: subprocess.Popen[str]) -> None:
        last = ""
        for line in proc.stdout:
            line = line.strip()
            last = line or last
            if not self._app and (m := re.search(r"\bap-[A-Za-z0-9]{12,}\b", line)):
                self._app = m.group()
            if line.startswith("BAFFLE_MODAL_READY ") and proc is self._proc:
                try:
                    info = json.loads(line.split(" ", 1)[1])
                    self._url, self._key = check_worker_url(info["url"]), base64.b64decode(info["pubkey"])
                    self.state = "ready"
                except (ValueError, KeyError, TransportError) as e:
                    last = f"unexpected worker address: {e}"
                    proc.kill()
        proc.wait()
        proc.stdout.close()
        if proc is self._proc:
            if self.state == "starting":
                self.detail = f"Worker failed to start: {last[:300]}"
            self._proc, self.state = None, "stopped"

    def chat(self, messages: list[dict[str, Any]], **options: Any) -> Iterator[dict[str, Any]]:
        if self.state != "ready":
            raise WorkerError("The private worker is not running.")
        envelope, reply_key = seal_request(messages, self._key, self._auth, **options)
        try:
            with httpx.stream("POST", f"{self._url}/e2ee/chat/stream", json=envelope, timeout=httpx.Timeout(30, read=300)) as r:
                if r.status_code != 200:
                    raise WorkerError(f"The worker refused the request (HTTP {r.status_code}).")
                finished = False
                for seq, line in enumerate(filter(None, r.iter_lines())):
                    event = open_event(line, reply_key, seq)
                    if event.get("t") == "error":
                        raise WorkerError("The model could not answer. Try again.")
                    finished = finished or event.get("t") == "stop"
                    yield event
                if not finished:
                    raise WorkerError("The reply was cut off. Try again.")
        except httpx.HTTPError as e:
            raise WorkerError(f"Could not reach the worker ({type(e).__name__}).") from e

    def stop(self) -> None:
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is None:
                return
            if self.state == "ready":
                try:
                    envelope, _ = seal_request([], self._key, self._auth)
                    httpx.post(f"{self._url}/e2ee/shutdown", json=envelope, timeout=5)
                except httpx.HTTPError:
                    pass  # Stopping the app below is what counts.
            stop_app(self._app)
            proc.kill()
            self.state, self.detail = "stopped", ""


class DemoWorker:
    """Canned replies for trying the interface without a GPU. Reads nothing from the photo."""

    def __init__(self) -> None:
        self.state = "stopped"

    def status(self) -> dict[str, Any]:
        return {"state": self.state, "detail": "", "usd": 0}

    def start(self) -> None:
        self.state = "ready"

    def stop(self) -> None:
        self.state = "stopped"

    def chat(self, messages: list[dict[str, Any]], **_options: Any) -> Iterator[dict[str, Any]]:
        last = messages[-1]["content"]
        if isinstance(last, list):
            values = {"employer": "Example Bakery LLC", "employer_ein": "00-1234567", "employee_ssn": "000-12-3456",
                      "wages": "52000.00", "federal_withheld": "5100.00"}
            text = json.dumps({"form": "W-2", "year": "2025", "fields": {
                k: {"value": v, "sure": k != "federal_withheld"} for k, v in values.items()}})
        elif f"{FENCE}fb_results" in last:
            text = "Demo reply: the calculator ran on this PC and its result is shown above."
        else:
            text = "Demo reply. Adding two sample numbers:\n" + format_ops(
                [{"id": "sum", "fn": "total", "args": {"values": [100, 250]}}])
        yield {"t": "text", "delta": text}
        yield {"t": "stop", "reason": "end_turn"}
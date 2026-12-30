"""Run the app: `python -m private` (add `--demo` to try it with no GPU and a throwaway vault)."""

from __future__ import annotations

import argparse
import secrets
import socket
import tempfile
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .draft import load_official
from .server import create_app
from .vault import Vault
from .worker import DEFAULT_LORA, DemoWorker, ModalWorker


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m private")
    ap.add_argument("--port", type=int, default=7890)
    ap.add_argument("--lora", default=DEFAULT_LORA, help="Modal Forge adapter/merged slug ('' for stock base)")
    ap.add_argument("--demo", action="store_true", help="canned replies, no GPU, temporary vault")
    args = ap.parse_args()

    # Bind before opening the browser, so the launch code never goes to another program on this port.
    with socket.socket() as sock, tempfile.TemporaryDirectory() as tmp:
        sock.bind(("127.0.0.1", args.port))
        port = sock.getsockname()[1]
        vault = Vault(Path(tmp) / "vault.enc") if args.demo else Vault()
        code = secrets.token_urlsafe(32)
        app = create_app(vault, DemoWorker() if args.demo else ModalWorker(args.lora), load_official(), code, port, args.demo)
        url = f"http://127.0.0.1:{port}/?code={code}"
        print(f"Fedbot is running. One-time link: {url}\nPress Ctrl+C to stop.", flush=True)
        threading.Timer(1, webbrowser.open, (url,)).start()
        uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning")).run(sockets=[sock])


if __name__ == "__main__":
    main()
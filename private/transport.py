"""Seal chat requests to one Modal worker and open its encrypted replies.

The envelope and stream format match Baffle's `/e2ee/chat/stream`, plus an `auth` secret the worker must
check. There is deliberately no other provider and no plaintext path.
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any
from urllib.parse import urlsplit

from nacl.bindings import crypto_aead_xchacha20poly1305_ietf_decrypt as aead_open
from nacl.exceptions import CryptoError
from nacl.public import PublicKey, SealedBox
from nacl.utils import random as random_bytes

MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_MAGIC = {"image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG\r\n\x1a\n"}


class TransportError(Exception):
    """A request is unsafe to send, or a reply failed verification."""


def check_worker_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or not (parts.hostname or "").endswith(".modal.host") or parts.username:
        raise TransportError("worker URL must be an https Modal tunnel")
    return url.rstrip("/")


def image_part(data: bytes, media_type: str) -> dict[str, Any]:
    magic = IMAGE_MAGIC.get(media_type)
    if magic is None or not data.startswith(magic):
        raise TransportError("images must be real JPEG or PNG files")
    if len(data) > MAX_IMAGE_BYTES:
        raise TransportError("image is larger than 10 MB")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"}}


def check_messages(messages: list[dict[str, Any]]) -> None:
    """Allow only text and embedded images, so the worker never fetches a link."""
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            continue
        if not isinstance(content, list):
            raise TransportError("message content must be text or a list of parts")
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                continue
            if kind != "image_url":
                raise TransportError(f"unsupported message part: {kind!r}")
            try:
                head, data = part["image_url"]["url"].split(";base64,", 1)
                raw = base64.b64decode(data, validate=True)
            except (KeyError, TypeError, AttributeError, ValueError, binascii.Error):
                raise TransportError("images must be embedded, not linked") from None
            image_part(raw, head.removeprefix("data:"))


def seal_request(messages: list[dict[str, Any]], worker_key: bytes, auth: str, **options: Any) -> tuple[dict[str, str], bytes]:
    """Return the sealed envelope and the one-time key that decrypts the reply."""
    if len(auth) < 32:
        raise TransportError("session secret is missing or too short")
    check_messages(messages)
    reply_key = random_bytes(32)
    inner = {**options, "messages": messages, "auth": auth, "replyKey": base64.b64encode(reply_key).decode("ascii")}
    sealed = SealedBox(PublicKey(worker_key)).encrypt(json.dumps(inner).encode("utf-8"))
    return {"scheme": "libsodium-seal", "payload": base64.b64encode(sealed).decode("ascii")}, reply_key


def open_event(line: bytes | str, reply_key: bytes, seq: int) -> dict[str, Any]:
    """Decrypt one stream line, rejecting reordered, replayed, or altered events."""
    try:
        env = json.loads(line)
        if env["seq"] != seq or env["cipher"] != "xchacha20-poly1305":
            raise TransportError("reply arrived out of order or in an unknown format")
        plain = aead_open(
            base64.b64decode(env["ciphertext"]), f"baffle-stream-seq:{seq}".encode("ascii"),
            base64.b64decode(env["nonce"]), reply_key,
        )
        return json.loads(plain)
    except (CryptoError, KeyError, TypeError, ValueError) as e:
        raise TransportError("reply failed verification") from e
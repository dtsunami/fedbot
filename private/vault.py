"""Encrypted local store for taxpayer IDs and draft returns.

Saved text holds placeholders like `@id:ssn_1`; the real values exist only in the vault file (encrypted) and
in this process's memory while unlocked. Python cannot reliably erase memory, so locking drops references
but does not guarantee the bytes are gone.
"""

from __future__ import annotations

import base64
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from nacl.bindings import (
    crypto_aead_xchacha20poly1305_ietf_decrypt as aead_open,
    crypto_aead_xchacha20poly1305_ietf_encrypt as aead_seal,
)
from nacl.exceptions import CryptoError
from nacl.pwhash import argon2id
from nacl.utils import random as random_bytes

DEFAULT_PATH = Path.home() / ".fedbot" / "vault.enc"
AAD = b"fedbot-vault-v1"
MIN_PASSPHRASE = 12
PLACEHOLDER = re.compile(r"@id:([a-z]+_\d+)")

# Order matters: labelled account numbers first, then specific formats, then any bare nine digits.
ID_PATTERNS = (
    ("acct", re.compile(r"\b(?:account|acct|routing)\b[^\d\n@$]{0,20}(\d(?:[ -]?\d){5,19})(?!\d)", re.IGNORECASE)),
    ("ssn", re.compile(r"(?<![\d$.,-])(\d{3}[- ]\d{2}[- ]\d{4})(?![\d-])")),
    ("ein", re.compile(r"(?<![\d$.,-])(\d{2}-\d{7})(?![\d-])")),
    ("tin", re.compile(r"(?<![\d$.,-])(\d{9})(?![\d-])")),
)


class VaultError(Exception):
    """The vault is locked, damaged, or was given a wrong passphrase."""


class Vault:
    def __init__(self, path: Path = DEFAULT_PATH, *, opslimit: int = argon2id.OPSLIMIT_MODERATE,
                 memlimit: int = argon2id.MEMLIMIT_MODERATE) -> None:
        self.path = path
        self._limits = (opslimit, memlimit)
        self._lock = threading.RLock()
        self._salt = b""
        self._key: bytes | None = None
        self._data: dict[str, dict[str, Any]] = {}

    @property
    def unlocked(self) -> bool:
        return self._key is not None

    def create(self, passphrase: str) -> None:
        if self.path.exists():
            raise VaultError("a vault already exists here")
        if len(passphrase) < MIN_PASSPHRASE:
            raise VaultError(f"use a passphrase of at least {MIN_PASSPHRASE} characters")
        self._salt = random_bytes(argon2id.SALTBYTES)
        self._key = self._derive(passphrase)
        self._data = {"ids": {}, "drafts": {}}
        self._save()

    def unlock(self, passphrase: str) -> None:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            self._limits = (int(doc["opslimit"]), int(doc["memlimit"]))
            self._salt = base64.b64decode(doc["salt"])
            nonce, box = base64.b64decode(doc["nonce"]), base64.b64decode(doc["box"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise VaultError("vault file is missing or damaged") from e
        key = self._derive(passphrase)
        try:
            self._data = json.loads(aead_open(box, AAD, nonce, key))
        except CryptoError:
            raise VaultError("wrong passphrase or damaged vault") from None
        self._key = key

    def lock(self) -> None:
        with self._lock:
            self._key, self._data = None, {}

    def scrub(self, text: str) -> str:
        """Replace taxpayer IDs and account numbers with placeholders, storing new ones."""
        ids, before = self._section("ids"), len(self._section("ids"))
        for kind, pattern in ID_PATTERNS:
            text = pattern.sub(
                lambda m, kind=kind: m.group()[: m.start(1) - m.start()] + self._placeholder(kind, m.group(1)), text
            )
        if len(ids) != before:
            self._save()
        return text

    def fill(self, text: str) -> str:
        """Put real values back. Use only for output that stays on this machine."""
        ids = self._section("ids")

        def value(m: re.Match[str]) -> str:
            if m.group(1) not in ids:
                raise VaultError(f"unknown placeholder {m.group()}")
            return ids[m.group(1)]

        return PLACEHOLDER.sub(value, text)

    def save_draft(self, name: str, draft: Any) -> None:
        with self._lock:
            self._section("drafts")[name] = draft
            self._save()

    def load_draft(self, name: str) -> Any:
        with self._lock:
            try:
                return json.loads(json.dumps(self._section("drafts")[name]))
            except KeyError:
                raise VaultError(f"no draft named {name}") from None

    def _section(self, name: str) -> dict[str, Any]:
        if self._key is None:
            raise VaultError("vault is locked")
        return self._data[name]

    def _placeholder(self, kind: str, value: str) -> str:
        ids, digits = self._section("ids"), re.sub(r"\D", "", value)
        for name, known in ids.items():
            # A bare nine-digit number has no known type, so it may match an SSN or EIN. Known types never mix.
            same_type = kind == name.rsplit("_", 1)[0] or (kind == "tin" and not name.startswith("acct_"))
            if same_type and re.sub(r"\D", "", known) == digits:
                return f"@id:{name}"
        name = f"{kind}_{sum(k.startswith(kind + '_') for k in ids) + 1}"
        ids[name] = value
        return f"@id:{name}"

    def _derive(self, passphrase: str) -> bytes:
        ops, mem = self._limits
        return argon2id.kdf(32, passphrase.encode("utf-8"), self._salt, opslimit=ops, memlimit=mem)

    def _save(self) -> None:
        nonce = random_bytes(24)
        box = aead_seal(json.dumps(self._data).encode("utf-8"), AAD, nonce, self._key)
        doc = {
            "version": 1,
            "opslimit": self._limits[0],
            "memlimit": self._limits[1],
            **{k: base64.b64encode(v).decode("ascii") for k, v in (("salt", self._salt), ("nonce", nonce), ("box", box))},
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(doc, f)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
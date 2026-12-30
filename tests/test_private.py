import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nacl.bindings import crypto_aead_xchacha20poly1305_ietf_encrypt as aead_seal
from nacl.public import PrivateKey, SealedBox
from nacl.pwhash import argon2id

from private.transport import TransportError, check_worker_url, image_part, open_event, seal_request
from private.vault import Vault, VaultError

PASS = "correct horse battery"
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


class VaultTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "vault.enc"
        self.vault = self.open()
        self.vault.create(PASS)

    def open(self):
        return Vault(self.path, opslimit=argon2id.OPSLIMIT_MIN, memlimit=argon2id.MEMLIMIT_MIN)

    def test_scrub_and_fill(self):
        text = "SSN 123-45-6789, again 123456789. EIN 12-3456789. Account no. 0012 3456 78. Wages $123456789."
        clean = self.vault.scrub(text)
        self.assertEqual(
            clean, "SSN @id:ssn_1, again @id:ssn_1. EIN @id:ein_1. Account no. @id:acct_1. Wages $123456789."
        )
        self.assertIn("SSN 123-45-6789", self.vault.fill(clean))
        with self.assertRaises(VaultError):
            self.vault.fill("@id:ssn_9")

    def test_same_digits_in_different_id_types_stay_separate(self):
        text = "EIN 98-7654321, account 987654321, bare 987654321."
        clean = self.vault.scrub(text)
        self.assertEqual(clean, "EIN @id:ein_1, account @id:acct_1, bare @id:ein_1.")
        self.assertIn("EIN 98-7654321, account 987654321", self.vault.fill(clean))

    def test_ordinary_tax_text_is_unchanged(self):
        text = "In 2025 my account earned $1,200 on 12/31/2025 under 26 U.S.C. § 1091."
        self.assertEqual(self.vault.scrub(text), text)

    def test_file_is_encrypted_and_reopens(self):
        self.vault.scrub("123-45-6789")
        self.vault.save_draft("2025", {"wages": "50000"})
        raw = self.path.read_text(encoding="utf-8")
        self.assertNotIn("6789", raw)
        self.assertNotIn("wages", raw)
        again = self.open()
        again.unlock(PASS)
        self.assertEqual(again.load_draft("2025"), {"wages": "50000"})
        self.assertEqual(again.fill("@id:ssn_1"), "123-45-6789")

    def test_wrong_passphrase_tampering_and_lock(self):
        with self.assertRaisesRegex(VaultError, "wrong passphrase"):
            self.open().unlock("not the passphrase")
        self.vault.lock()
        with self.assertRaisesRegex(VaultError, "locked"):
            self.vault.scrub("hello")
        with self.assertRaisesRegex(VaultError, "already exists"):
            self.open().create(PASS)
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        box = bytearray(base64.b64decode(doc["box"]))
        box[0] ^= 1
        doc["box"] = base64.b64encode(box).decode()
        self.path.write_text(json.dumps(doc), encoding="utf-8")
        with self.assertRaises(VaultError):
            self.open().unlock(PASS)


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.worker = PrivateKey.generate()
        self.auth = "s" * 43

    def seal(self, content):
        return seal_request([{"role": "user", "content": content}], bytes(self.worker.public_key), self.auth, max_tokens=5)

    def test_only_the_worker_can_read_a_request(self):
        envelope, reply_key = self.seal([{"type": "text", "text": "my W-2"}, image_part(PNG, "image/png")])
        self.assertNotIn("W-2", json.dumps(envelope))
        inner = json.loads(SealedBox(self.worker).decrypt(base64.b64decode(envelope["payload"])))
        self.assertEqual((inner["auth"], inner["max_tokens"]), (self.auth, 5))
        self.assertEqual(base64.b64decode(inner["replyKey"]), reply_key)

    def test_links_and_fake_images_are_refused(self):
        for url in ("https://example.com/w2.png", "file:///w2.png", "data:image/png;base64,AAAA"):
            with self.assertRaises(TransportError):
                self.seal([{"type": "image_url", "image_url": {"url": url}}])
        with self.assertRaises(TransportError):
            self.seal([{"type": "video_url", "video_url": {"url": "x"}}])

    def test_only_modal_tunnels_are_allowed(self):
        self.assertEqual(check_worker_url("https://abc.r5.modal.host/"), "https://abc.r5.modal.host")
        for url in ("http://abc.modal.host", "https://modal.host.evil.com", "https://api.example.com"):
            with self.assertRaises(TransportError):
                check_worker_url(url)

    def test_replies_must_be_in_order_and_unaltered(self):
        key, nonce = b"k" * 32, b"n" * 24
        ct = aead_seal(b'{"t":"text","delta":"hi"}', b"baffle-stream-seq:0", nonce, key)
        env = {"seq": 0, "cipher": "xchacha20-poly1305", "nonce": base64.b64encode(nonce).decode(),
               "ciphertext": base64.b64encode(ct).decode()}
        self.assertEqual(open_event(json.dumps(env), key, 0)["delta"], "hi")
        for line, k, seq in ((env, key, 1), ({**env, "seq": 1}, key, 1), (env, b"x" * 32, 0)):
            with self.assertRaises(TransportError):
                open_event(json.dumps(line), k, seq)


if __name__ == "__main__":
    unittest.main()
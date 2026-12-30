import io
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "baffle")]

try:
    from fastapi.testclient import TestClient
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("app dependencies are not installed; use fedbot/.venv") from None

from nacl.pwhash import argon2id

from private.documents import DocumentError, clean_photo, parse_extraction
from private.draft import describe, summarize
from private.sample_w2 import draw
from private.server import IDLE_LOCK_SECONDS, create_app
from private.transport import seal_request
from private.vault import Vault
from private.worker import DemoWorker
from taxkit.items import synthetic_table

BASE = "http://127.0.0.1:7890"
PASS = {"passphrase": "correct horse battery"}


def photo(**save):
    out = io.BytesIO()
    draw().save(out, "JPEG", **save)
    return out.getvalue()


class AppTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.vault = Vault(Path(tmp.name) / "vault.enc", opslimit=argon2id.OPSLIMIT_MIN, memlimit=argon2id.MEMLIMIT_MIN)
        self.app = create_app(self.vault, DemoWorker(), None, "launch", 7890)
        self.client = self.browser()
        self.assertEqual(self.client.get("/?code=launch").status_code, 200)

    def browser(self, base=BASE, origin=BASE):
        return TestClient(self.app, base_url=base, headers={"origin": origin})

    def ok(self, method, path, **kw):
        r = self.client.request(method, path, **kw)
        self.assertEqual(r.status_code, 200, r.text)
        return r

    def add_w2(self):
        self.ok("POST", "/api/vault/create", json=PASS)
        self.ok("POST", "/api/worker/start")
        doc = self.ok("POST", "/api/docs", content=photo()).json()["id"]
        found = self.ok("POST", f"/api/docs/{doc}/extract").json()
        self.assertTrue(found["fields"]["federal_withheld"]["check"])
        self.assertFalse(found["fields"]["wages"]["check"])
        fields = {k: f["value"] for k, f in found["fields"].items()}
        self.ok("POST", f"/api/docs/{doc}/confirm", json={**found, "fields": fields})
        return doc

    def test_access_is_limited_to_the_launched_browser(self):
        self.assertEqual(self.client.get("/api/state").status_code, 200)
        self.assertEqual(self.browser().get("/api/state").status_code, 401)
        self.assertEqual(self.browser().get("/?code=launch").status_code, 403)
        self.assertEqual(self.browser(base="http://evil.example:7890").get("/").status_code, 403)
        r = self.client.post("/api/vault/create", json=PASS, headers={"origin": "http://evil.example"})
        self.assertEqual(r.status_code, 403)
        page = self.client.get("/")
        self.assertIn("default-src 'none'", page.headers["content-security-policy"])
        self.assertEqual(page.headers["cache-control"], "no-store")

    def test_w2_from_photo_to_encrypted_draft(self):
        doc = self.add_w2()
        self.assertEqual(self.client.get(f"/api/docs/{doc}/image").status_code, 404)
        draft = self.ok("GET", "/api/draft").json()
        self.assertEqual(draft["docs"][0]["fields"]["employee_ssn"], "ending 3456")
        self.assertIn(["Wages", "52000.00"], draft["lines"])
        saved = self.vault.load_draft("2025")
        self.assertEqual(saved["docs"][0]["fields"]["employee_ssn"], "@id:ssn_1")
        raw = self.vault.path.read_text(encoding="utf-8")
        for secret in ("3456", "Bakery", "52000"):
            self.assertNotIn(secret, raw)
        self.assertNotIn("@id:", describe(saved, None))

    def test_chat_runs_calculations_locally_and_scrubs_ids(self):
        self.add_w2()
        r = self.ok("POST", "/api/chat", json={"text": "My SSN is 000-12-3456. Options?"})
        events = [json.loads(line) for line in r.text.splitlines()]
        self.assertIn({"t": "calc", "results": {"sum": "350"}}, events)
        history = self.app.state.session.history
        self.assertEqual(history[0]["content"], "My SSN is @id:ssn_1. Options?")
        self.assertNotIn("000-12-3456", json.dumps(history))

    def test_locked_vault_blocks_everything_and_idle_time_locks(self):
        self.assertEqual(self.client.post("/api/docs", content=photo()).status_code, 423)
        self.ok("POST", "/api/vault/create", json=PASS)
        self.ok("POST", "/api/docs", content=photo())
        session = self.app.state.session
        session.last_used -= IDLE_LOCK_SECONDS + 1
        self.assertEqual(self.ok("GET", "/api/state").json()["vault"], "locked")
        self.assertEqual(session.photos, {})
        self.assertEqual(self.client.get("/api/draft").status_code, 423)
        self.assertEqual(self.client.post("/api/vault/unlock", json={"passphrase": "nope"}).status_code, 423)

    def test_bad_values_are_refused(self):
        self.ok("POST", "/api/vault/create", json=PASS)
        doc = self.ok("POST", "/api/docs", content=photo()).json()["id"]
        good = {"form": "W-2", "year": "2025", "fields": {"wages": "1"}}
        for change in ({"year": "2024"}, {"form": "K-1"}, {"fields": {"wages": "lots"}}, {"fields": {"employee_ssn": "123"}}):
            r = self.client.post(f"/api/docs/{doc}/confirm", json={**good, **change})
            self.assertEqual(r.status_code, 400, change)


class DocumentTest(unittest.TestCase):
    def test_photo_metadata_is_removed(self):
        exif = Image.Exif()
        exif[0x010E] = "taken at home"
        data = photo(exif=exif, comment=b"private note")
        self.assertIn(b"taken at home", data)
        clean = clean_photo(data)
        self.assertNotIn(b"taken at home", clean)
        self.assertNotIn(b"private note", clean)
        with self.assertRaises(DocumentError):
            clean_photo(b"%PDF-1.7")

    def test_unreadable_values_are_flagged_not_kept(self):
        reply = {"form": "W-2", "year": "2025", "fields": {"wages": {"value": "5?000", "sure": True}, "employer": "x"}}
        fields = parse_extraction(f"Here: {json.dumps(reply)}")["fields"]
        self.assertEqual(fields["wages"], {"value": "", "check": True})
        for text in ("no json", '{"form": "unsupported", "fields": {}}'):
            with self.assertRaises(DocumentError):
                parse_extraction(text)


class DraftTest(unittest.TestCase):
    def doc(self, form, **fields):
        from private.documents import FORMS

        return {"id": form, "form": form, "fields": {k: fields.get(k, "") for k, _, _ in FORMS[form]}}

    def test_tax_uses_the_loaded_table(self):
        t = synthetic_table(1)
        draft = {"status": "single", "docs": [self.doc("W-2", wages="52000.00", federal_withheld="5100.00")]}
        lines = dict(summarize(draft, t)["lines"])
        self.assertEqual(lines["Taxable income"], Decimal("52000.00") - t.get("standard_deduction.single"))
        self.assertIn("Income tax before credits", lines)

    def test_unsupported_cases_do_not_produce_a_tax_figure(self):
        for doc in (self.doc("1099-NEC", compensation="9000.00"), self.doc("1099-DIV", qualified_dividends="50.00")):
            result = summarize({"status": "single", "docs": [doc]}, synthetic_table(1))
            self.assertNotIn("Income tax before credits", dict(result["lines"]))
            self.assertIn("not supported yet", result["notes"][0])


class WorkerAuthTest(unittest.TestCase):
    def test_worker_requires_the_session_secret(self):
        from baffle_modal.ephemeral_vllm import build_post_restore_ephemeral_keypair, create_e2ee_fastapi_app
        from baffle_modal.model_specs import get_model_family_spec

        model, secret = "meta-models/Muse-Glimmer-1.5-30B", "s" * 43
        private_key, _, box = build_post_restore_ephemeral_keypair()

        def status(path, auth, activity, **kw):
            app = create_e2ee_fastapi_app(
                unseal_box=box, model_repo=model, family_spec=get_model_family_spec(model), serving_merged=False,
                effective_max_len=65536, last_activity=activity, **kw,
            )
            envelope, _ = seal_request([], bytes(private_key.public_key), auth)
            return TestClient(app).post(path, json=envelope).status_code

        self.assertEqual(status("/e2ee/heartbeat", secret, [0.0], session_auth=secret), 200)
        self.assertEqual(status("/e2ee/heartbeat", "x" * 43, [0.0]), 200)  # Baffle's own workers set no secret.
        for path in ("heartbeat", "chat/stream", "chat/boost", "abort", "shutdown", "telemetry", "spec_control"):
            idle = [0.0]
            self.assertEqual(status(f"/e2ee/{path}", "x" * 43, idle, session_auth=secret), 403, path)
            self.assertEqual(idle, [0.0], path)


if __name__ == "__main__":
    unittest.main()
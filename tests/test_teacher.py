import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taxkit.calc import FUNCTIONS
from taxkit.items import make_items, reference_response, synthetic_table
from taxkit.teacher import (
    BAFFLE, EFFORT, FUNCTION_DOCS, MODEL, build_messages, check_prompts, request_errors, review, run_capped, select,
    stray_dollars,
)

APP = "ap-abcdefghijklmnop"


class PromptTest(unittest.TestCase):
    def test_prompt_has_rules_but_not_the_answer(self):
        for item in make_items("train", 3, 1):
            refs = {*item["required_citations"], *item["allowed_citations"]}
            sources = {r: {"heading": "H", "text": "line\n" * 5000} for r in refs}
            system, user = (m["content"] for m in build_messages(item, sources))
            self.assertIn(item["question"], user)
            self.assertIn("\\boxed{...}", system)
            self.assertIn("`" * 3 + 'fb_ops\n{"ops": [{"op": "calc"', system)
            self.assertIn("[excerpt ends here]", system)
            self.assertNotIn(item["gold"]["answer"], system + user)

    def test_every_calculator_is_documented(self):
        self.assertEqual({line.split("(")[0] for line in FUNCTION_DOCS.splitlines()}, set(FUNCTIONS))

    def test_selection_is_balanced_and_rejects_test_items(self):
        self.assertEqual(len({i["topic"] for i in select(make_items("train", 5, 1), 8)}), 4)
        with self.assertRaisesRegex(ValueError, "not a training item"):
            select(make_items("test", 5, 1), 8)


class RequestTest(unittest.TestCase):
    def test_deepseek_template_renders_our_request(self):
        """Covers the template only. The server applies further checks, such as `check_prompts`."""
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError:
            self.skipTest("jinja2 is not installed")
        sys.path.append(str(BAFFLE))
        from baffle_modal.model_specs import BAFFLE_DEEPSEEK_V41_TEMPLATE, get_model_family_spec
        from baffle_modal.vllm_runtime import build_vllm_chat_payload

        def refuse(message):
            raise ValueError(message)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.globals["raise_exception"] = refuse
        template = env.from_string(BAFFLE_DEEPSEEK_V41_TEMPLATE)

        def render(effort):
            messages = [{"role": "system", "content": "RULES"}, {"role": "user", "content": "QUESTION"}]
            payload = build_vllm_chat_payload(
                model=MODEL, messages=messages, family_spec=get_model_family_spec(MODEL),
                max_tokens=8192, reasoning_effort=effort, mode="batch",
            )
            return template.render(
                messages=payload["messages"], add_generation_prompt=True, **payload["chat_template_kwargs"]
            )

        text = render(EFFORT)
        self.assertIn("RULES", text)
        self.assertIn("QUESTION", text)

    def test_unsupported_effort_is_refused_before_launch(self):
        check_prompts([{"reasoning_effort": EFFORT}])
        for bad in ([{"reasoning_effort": "medium"}], [{}], []):
            with self.assertRaises(SystemExit):
                check_prompts(bad)
    def test_request_errors_are_counted(self):
        replies = [{"candidates": [{"finishReason": "http_400:x"}, {"finishReason": "stop"}, {"finishReason": "err:y"}]}]
        self.assertEqual(request_errors(replies).total(), 2)


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.item = make_items("train", 1, 1)[0]
        self.index = {*self.item["required_citations"], *self.item["allowed_citations"]}

    def verdict(self, **changes):
        cand = {"text": reference_response(self.item), "thinking": "Use the calculators.", "finishReason": "stop"}
        return review({**cand, **changes}, self.item, [synthetic_table(1), synthetic_table(2)], self.index)

    def test_verdicts(self):
        self.assertEqual(self.verdict(), "ok")
        self.assertEqual(self.verdict(finishReason="length"), "incomplete")
        self.assertEqual(self.verdict(finishReason="http_400:bad effort"), "request_failed")
        self.assertEqual(self.verdict(thinking=""), "no_reasoning")
        self.assertEqual(self.verdict(text="The tax is $5."), "format")
        self.assertEqual(self.verdict(thinking="", text="<think>Use calc.</think>\n" + reference_response(self.item)), "ok")
        self.assertEqual(self.verdict(thinking="Statute prints $3,000, so use @tax:capital_loss.limit."), "ok")

    def test_sums_of_question_amounts_are_allowed(self):
        question = "Wages $50,000 and interest $2,000."
        self.assertEqual(stray_dollars("Income is $52,000.", question), [])
        self.assertEqual(stray_dollars("Deduct $15,000.", question), ["15000"])
        quoted = (
            "<issue>Exclusion.</issue>"
            "<authority>26 U.S.C. § 121(b)(1) caps the exclusion at $250,000.</authority>"
            "<calculation>Use @tax:home_sale.limit.single.</calculation>"
            "<answer>\\boxed{@calc:sale.taxable}</answer>"
        )
        self.assertEqual(stray_dollars(quoted, question), [])


class RunCappedTest(unittest.TestCase):
    def run_script(self, script, seconds, grace=20):
        stopped = []
        with contextlib.redirect_stdout(io.StringIO()):
            status = run_capped([sys.executable, "-c", script], Path("."), seconds, stopped.append, grace)
        return status, stopped

    def test_cap_stops_the_app(self):
        script = f"import time; print('BAFFLE_MODAL_APP_ID {APP}', flush=True); time.sleep(60)"
        self.assertEqual(self.run_script(script, 3), ("cost cap reached", [APP]))

    def test_failure_stops_and_success_does_not(self):
        self.assertEqual(self.run_script(f"print('{APP}'); raise SystemExit(3)", 30), ("exit code 3", [APP]))
        self.assertEqual(self.run_script("print('done')", 30), ("ok", []))

    def test_hang_after_output_counts_as_success(self):
        script = f"import time; print('{APP}\\nBAFFLE_DISTILL_OUTPUT_WRITTEN 1', flush=True); time.sleep(60)"
        self.assertEqual(self.run_script(script, 30, grace=0.5), ("ok", [APP]))


if __name__ == "__main__":
    unittest.main()
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taxkit.eval import grade_eval, paired_delta
from taxkit.items import make_items, reference_response
from taxkit.mix import build_mix
from taxkit.teacher import write_jsonl


class MixAndEvalTest(unittest.TestCase):
    def test_mix_stratifies_interleaves_and_blocks_test_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            train_items = make_items("train", 3, 1)
            test_items = make_items("test", 2, 1)
            write_jsonl(d / "test.jsonl", test_items)
            sft_rows = [
                {
                    "id": it["id"],
                    "tags": ["fedbot", f"topic:{it['topic']}"],
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": it["question"]},
                        {"role": "assistant", "reasoning_content": "plan", "content": reference_response(it)},
                    ],
                }
                for it in train_items
            ]
            write_jsonl(d / "teacher.jsonl", sft_rows)
            write_jsonl(
                d / "replay.jsonl",
                [{"messages": [{"role": "user", "content": "ls"}, {"role": "assistant", "reasoning_content": "r", "content": "ok"}]}] * 4,
            )
            rep = build_mix(
                d / "teacher.jsonl",
                d / "sft_glimmer_fedbot_test.jsonl",
                replay_path=d / "replay.jsonl",
                max_replay_ratio=0.15,
                test_items_path=d / "test.jsonl",
                det75_path=d / "missing_det75.jsonl",
            )
            self.assertEqual(rep["fedbot_rows"], 12)
            self.assertEqual(rep["replay_rows"], 2)

            # Contaminating teacher rows with a held-out test item must raise!
            leaked = [*sft_rows, {**sft_rows[0], "id": test_items[0]["id"]}]
            write_jsonl(d / "leaked.jsonl", leaked)
            with self.assertRaisesRegex(ValueError, "Held-out test ID leaked"):
                build_mix(
                    d / "leaked.jsonl",
                    d / "sft_glimmer_bad.jsonl",
                    replay_path=None,
                    test_items_path=d / "test.jsonl",
                )

    def test_paired_eval_grading_and_ci(self):
        delta = paired_delta(
            {f"q{i}": (i < 50) for i in range(100)},
            {f"q{i}": (i < 75) for i in range(100)},
        )
        self.assertEqual(delta["delta_pct"], 25.0)
        self.assertGreater(delta["ci95_pct"][0], 15.0)
        self.assertEqual((delta["gained"], delta["lost"]), (25, 0))

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            items = make_items("test", 1, 1)
            replies_base = [
                {"seedId": it["id"], "candidates": [{"text": "wrong", "thinking": "t", "finishReason": "stop"}]}
                for it in items
            ]
            replies_ft = [
                {"seedId": it["id"], "candidates": [{"text": reference_response(it), "thinking": "t", "finishReason": "stop"}]}
                for it in items
            ]
            write_jsonl(d / "test.jsonl", items)
            write_jsonl(d / "replies_base.jsonl", replies_base)
            write_jsonl(d / "replies_ft.jsonl", replies_ft)
            idx = {c for it in items for c in (*it["required_citations"], *it["allowed_citations"])}
            r_base = grade_eval(d, "base", items_path=d / "test.jsonl", index=idx)
            r_ft = grade_eval(d, "ft", baseline_tag="base", items_path=d / "test.jsonl", index=idx)
            self.assertEqual(r_base["overall"]["strict_pass_pct"], 0.0)
            self.assertEqual(r_ft["overall"]["strict_pass_pct"], 100.0)
            self.assertEqual(r_ft["vs_baseline"]["delta_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
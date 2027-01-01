import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taxkit.taxbench import (
    classify_scope,
    grade_taxbench,
    normalize_rows,
    parse_judge_score,
    prepare_judge,
    prepare_prompts,
    pull_taxbench,
    run_judge_multi,
)
from taxkit.teacher import read_jsonl, write_jsonl


SAMPLE_ROWS = [
    {
        "id": "indiv-1",
        "question": "A married couple filing jointly earned $150,000 in W-2 wages and $25,000 in qualified dividends.",
        "answer_rubric": "[+0.50] Includes W-2 wages in AGI [+0.50] Applies § 1(h) rates to qualified dividends",
    },
    {
        "id": "indiv-2",
        "question": "Single filer bought gold eagle coins for $10,000 and sold them for $20,000.",
        "answer_rubric": "[+.50] Collectibles under IRC § 408(m)(3) [+.50] Wash sale under § 1091 does not apply",
    },
    {
        "id": "corp-1",
        "question": "Sunset Manufacturing Inc. undergoes a Type D reorganization under IRC § 368(a)(1)(D).",
        "answer_rubric": "[+1.0] Carryover basis under § 362(a)",
    },
    {
        "id": "scorp-1",
        "question": "ABC Technologies, Inc., an S corporation with three equal shareholders, reported $900,000.",
        "answer_rubric": "[+1.0] Pro-rata allocation under § 1377",
    },
    {
        "id": "state-1",
        "question": "A healthcare provider operates in three New Mexico municipalities reporting receipts.",
        "answer_rubric": "[+1.0] Deductible under 7-9-77.1 NMSA gross receipts tax",
    },
    {
        "id": "vat-1",
        "question": "XYZ Group operates across EU jurisdictions and purchased machinery for €500,000 (plus 19% VAT).",
        "answer_rubric": "[+1.0] Calculates €95,000 input VAT recovery",
    },
]


class TaxBenchTest(unittest.TestCase):
    def test_scope_classifier_separates_individual_from_entity_state_and_vat(self):
        self.assertEqual(classify_scope(SAMPLE_ROWS[0]["question"], SAMPLE_ROWS[0]["answer_rubric"]), "individual")
        self.assertEqual(classify_scope(SAMPLE_ROWS[1]["question"], SAMPLE_ROWS[1]["answer_rubric"]), "individual")
        self.assertEqual(classify_scope(SAMPLE_ROWS[2]["question"], SAMPLE_ROWS[2]["answer_rubric"]), "entity_corp_reorg")
        self.assertEqual(classify_scope(SAMPLE_ROWS[3]["question"], SAMPLE_ROWS[3]["answer_rubric"]), "passthrough_entity")
        self.assertEqual(classify_scope(SAMPLE_ROWS[4]["question"], SAMPLE_ROWS[4]["answer_rubric"]), "state_local")
        self.assertEqual(classify_scope(SAMPLE_ROWS[5]["question"], SAMPLE_ROWS[5]["answer_rubric"]), "foreign_vat_crossborder")

    def test_pull_uses_hf_load_dataset_and_writes_filtered_splits(self):
        fake_mod = type("FakeDatasets", (), {"load_dataset": staticmethod(lambda repo, split="train": SAMPLE_ROWS)})
        with tempfile.TemporaryDirectory() as td, patch.dict(sys.modules, {"datasets": fake_mod}):
            d = Path(td)
            summary = pull_taxbench(d)
            self.assertEqual(summary["total_rows"], 6)
            self.assertEqual(summary["individual_rows"], 2)
            self.assertEqual(len(read_jsonl(d / "all.jsonl")), 6)
            self.assertEqual([r["id"] for r in read_jsonl(d / "individual.jsonl")], ["indiv-1", "indiv-2"])

            prep = prepare_prompts(d, scope="individual")
            self.assertEqual(prep["prompts"], 2)

    def test_grading_flags_hallucinated_citations_and_computes_paired_rubric_delta(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rows, _ = normalize_rows(SAMPLE_ROWS[:2])
            write_jsonl(d / "all.jsonl", rows)
            write_jsonl(d / "individual.jsonl", rows)

            # Stock hallucinates 26 U.S.C. § 9999; fedbot cites real provisions only.
            write_jsonl(
                d / "replies_stock.jsonl",
                [
                    {
                        "seedId": "indiv-1",
                        "candidates": [{
                            "finishReason": "stop",
                            "thinking": "t",
                            "text": "<issue>i</issue><authority>26 U.S.C. § 9999</authority><calculation>c</calculation><answer>a</answer>",
                        }],
                    },
                    {
                        "seedId": "indiv-2",
                        "candidates": [{
                            "finishReason": "stop",
                            "thinking": "t",
                            "text": "<issue>i</issue><authority>26 U.S.C. § 408(m)(3)</authority><calculation>c</calculation><answer>a</answer>",
                        }],
                    },
                ],
            )
            write_jsonl(
                d / "replies_ft.jsonl",
                [
                    {
                        "seedId": "indiv-1",
                        "candidates": [{
                            "finishReason": "stop",
                            "thinking": "t",
                            "text": "<issue>i</issue><authority>26 U.S.C. § 1(h)</authority><calculation>c</calculation><answer>a</answer>",
                        }],
                    },
                    {
                        "seedId": "indiv-2",
                        "candidates": [{
                            "finishReason": "stop",
                            "thinking": "t",
                            "text": "<issue>i</issue><authority>26 U.S.C. § 408(m)(3); 26 U.S.C. § 1091</authority><calculation>c</calculation><answer>a</answer>",
                        }],
                    },
                ],
            )

            jprep = prepare_judge(d, "ft")
            self.assertEqual(jprep["judge_prompts"], 2)

            write_jsonl(
                d / "judge_replies_stock.jsonl",
                [
                    {"seedId": "indiv-1", "candidates": [{"finishReason": "stop", "text": '{"score": 0.4, "missed": ["rates"]}'}]},
                    {"seedId": "indiv-2", "candidates": [{"finishReason": "stop", "text": '{"earned_points": 0.5, "max_points": 1.0}'}]},
                ],
            )
            write_jsonl(
                d / "judge_replies_ft.jsonl",
                [
                    {"seedId": "indiv-1", "candidates": [{"finishReason": "stop", "text": '{"score": 0.9, "missed": []}'}]},
                    {"seedId": "indiv-2", "candidates": [{"finishReason": "stop", "text": '{"score": 1.0, "missed": []}'}]},
                ],
            )

            index = {"/us/usc/t26/s1/h", "/us/usc/t26/s408/m/3", "/us/usc/t26/s1091"}
            r_stock = grade_taxbench(d, "stock", index=index)
            r_ft = grade_taxbench(d, "ft", baseline_tag="stock", index=index)

            self.assertEqual(r_stock["overall"]["invalid_cite_items_pct"], 50.0)
            self.assertEqual(r_stock["overall"]["mean_rubric_pct"], 45.0)
            self.assertEqual(r_ft["overall"]["invalid_cite_items_pct"], 0.0)
            self.assertEqual(r_ft["overall"]["mean_rubric_pct"], 95.0)
            self.assertEqual(r_ft["vs_baseline"]["delta_pct"], 50.0)

    def test_parse_judge_score_clamps_and_handles_bad_json(self):
        self.assertEqual(parse_judge_score("Result:\n{\"score\": 1.4}")["score"], 1.0)
        self.assertFalse(parse_judge_score("no json here")["ok"])


if __name__ == "__main__":
    unittest.main()
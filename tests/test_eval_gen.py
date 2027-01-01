import json
import sys
import tempfile
import unittest
from decimal import Decimal as D
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "baffle")]

from taxkit.eval_gen import (
    POLICYENGINE_IRS_SUBPATH,
    binned_kl_and_js_divergence,
    build_hybrid_dataset,
    canonicalize_form_name,
    fetch_track2_policyengine_yaml,
    generate_cliff_households,
    generate_soi_households,
    grade_hybrid_eval,
    load_2025_eval_table,
    parse_irs_soi_distributions,
    parse_track1_vita_text,
    prepare_hybrid_prompts,
    simulate_2025_return,
    wasserstein_1d,
)
from taxkit.grade import load_index
from taxkit.mix import build_mix
from taxkit.search import format_citation as fmt_cite
from taxkit.teacher import read_jsonl, write_jsonl


SAMPLE_VITA_TEXT = """
Form 6744 (2025-2026) Volunteer Assistor's Test/Retest

Basic Scenario 1: Jordan Rivera
Jordan Rivera (age 31, single, U.S. citizen with a valid SSN) worked as a dental hygienist in 2025 and received a Form W-2 reporting $38,400 in Box 1 wages and $2,950 in federal income tax withheld. Jordan also received $120 of bank interest on Form 1099-INT and contributed $1,500 to a Roth IRA. Jordan is not a full-time student and has no dependents.

Test Questions
1. Which credit can Jordan claim on Schedule 3?
a. Child Tax Credit
b. Retirement Savings Contributions Credit (Form 8880)

Advanced Scenario 2: Marcus and Elena Vance
Marcus (age 42) and Elena (age 40) are married filing jointly with two qualifying children ages 7 and 10. Marcus earned $84,000 in W-2 wages, and Elena operated a sole-proprietorship graphic design studio with $32,000 of net profit after expenses on Schedule C. They paid $9,500 in state income taxes and $8,000 in home mortgage interest.

Test Questions
3. Must Elena attach Schedule SE and Form 8995 to their joint Form 1040?
"""

SAMPLE_SOI_CSV = """STATEFIPS,STATE,zipcode,agi_stub,N1,MARS1,MARS2,MARS4,N00200,A00200,N00900,A00900,N01000,N04470,A04470,N07225,A07225,N59660,A59660,N07240
06,CA,00000,1,1000,700,120,180,750,10500,200,1600,60,20,380,150,230,350,875,80
06,CA,94107,1,100,70,12,18,75,1050,20,160,6,2,38,15,23,35,88,8
06,CA,00000,6,500,100,385,15,440,145200,130,12480,290,240,16800,160,560,0,0,0
48,TX,00000,1,1000,680,140,180,760,10640,180,1440,50,15,270,170,260,370,925,70
"""


def _oracle_reply(item: dict) -> str:
    if item["track"] == "1_unstructured_form_prep":
        gt = item["ground_truth"]
        cites = "; ".join(fmt_cite(c) for c in gt.get("required_citations", ["/us/usc/t26/s1"]))
        payload = {
            "filing_status": gt["filing_status"],
            "required_forms": gt["required_forms"],
            "form_1040_lines": gt["form_1040_lines"],
            "eligibility_confidence": 1.0 if gt.get("primary_eligible", True) else 0.0,
        }
        return (
            f"<issue>Determine 2025 Form 1040 lines and required schedules for {item['eval_id']}.</issue>"
            f"<authority>{cites}</authority>"
            "<calculation>Computed exact 2025 Form 1040 lines via fb_ops.</calculation>"
            f"<answer>{json.dumps(payload)}</answer>"
        )
    payload = {"outputs": item["ground_truth_outputs"]}
    return (
        f"<issue>Statutory calculation for {item['eval_id']}.</issue>"
        "<authority>26 U.S.C. § 1; 26 U.S.C. § 32</authority>"
        "<calculation>Evaluated statutory outputs.</calculation>"
        f"<answer>{json.dumps(payload)}</answer>"
    )


class EvalGenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = load_2025_eval_table()
        clean_dir = ROOT / "data" / "clean"
        cls.index = load_index(clean_dir) if clean_dir.is_dir() else set()

    def test_vita_6744_parser_splits_scenarios_strips_questions_and_maps_keys(self) -> None:
        rows = parse_track1_vita_text(SAMPLE_VITA_TEXT)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["eval_id"], "track1_vita_000")
        self.assertIn("Basic Scenario 1", rows[0]["title"])
        self.assertIn("$38,400", rows[0]["prompt_context"])
        self.assertNotIn("Which credit can Jordan claim", rows[0]["prompt_context"])
        self.assertIn("Which credit can Jordan claim", rows[0]["vita_questions"])
        self.assertTrue(rows[0]["ground_truth"]["needs_key_mapping"])

        with tempfile.TemporaryDirectory() as td:
            key_path = Path(td) / "key.json"
            key_path.write_text(
                json.dumps(
                    {
                        "track1_vita_000": {
                            "filing_status": "single",
                            "required_forms": ["Form 1040", "Schedule 3", "Form 8880"],
                            "form_1040_lines": {"11_agi": 38520.0, "net_tax_liability": 2528.0},
                        }
                    }
                ),
                encoding="utf-8",
            )
            mapped = parse_track1_vita_text(SAMPLE_VITA_TEXT, answer_key_path=key_path)
            self.assertEqual(mapped[0]["ground_truth"]["filing_status"], "single")
            self.assertTrue(mapped[1]["ground_truth"]["needs_key_mapping"])

        # Real Form 6744 layout: TOC lines, answer sheets, separate `: Test/Retest Questions` headers, & Foreign Student
        real_layout = (
            "Basic Scenario 1: Retest Questions .....18\n"
            "Basic Scenario 1\n1.\n2.\nTotal Answers Correct: ––––\nTest Answer Sheet\n"
            "Basic Scenario 1: Jacob Rogers\nInterview Notes\n"
            + ("Jacob is 40 years old, single, and earned $42,000 in W-2 wages while supporting his sister. " * 3)
            + "\nBasic Scenario 1: Test Questions\n1. What is Jacob's filing status?\n"
            "Basic Scenario 1: Jacob Rogers\nInterview Notes\n"
            + ("Jacob is 40 years old, single, and earned $42,000 in W-2 wages. " * 3)
            + "\nBasic Scenario 1: Retest Questions\n1. Jacob's filing status is Head of Household.\n"
            "Scenario 1: Gabriel Alvarez\nUse the following information to prepare Form 8843.\n"
            + ("Gabriel arrived in the United States on August 1, 2023 in F-1 student visa status at Stanford. " * 3)
            + "\nScenario 1: Gabriel Alvarez Test Questions\n14. What should Gabriel enter on Line 1a?\n"
        )
        deduped = parse_track1_vita_text(real_layout)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["title"], "Basic Scenario 1: Jacob Rogers")
        self.assertIn("What is Jacob's filing status?", deduped[0]["vita_questions"])
        self.assertIn("Head of Household", deduped[0]["vita_retest_questions"])
        self.assertEqual(deduped[1]["title"], "Foreign Student Scenario 1: Gabriel Alvarez")
        self.assertIn("Line 1a", deduped[1]["vita_questions"])

    def test_soi_csv_parser_avoids_zip_double_counting_and_converts_thousands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_p = Path(td) / "22zpallagi.csv"
            csv_p.write_text(SAMPLE_SOI_CSV.strip() + "\n", encoding="utf-8")

            all_p = parse_irs_soi_distributions(csv_p)
            # CA stub 1 (1,000) + TX stub 1 (1,000) = 2,000 returns; ZIP 94107 (100) must NOT be double-counted!
            stub1 = all_p["by_agi_stub"]["1"]
            self.assertEqual(stub1["n_returns"], 2000.0)
            self.assertAlmostEqual(stub1["p_eitc"], (350 + 370) / 2000.0, places=4)
            # A00900 is in $1,000s: (1600 + 1440)*1000 / (200 + 180) = 3,040,000 / 380 = $8,000.00
            self.assertEqual(stub1["mean_schedule_c"], 8000.0)

            ca_only = parse_irs_soi_distributions(csv_p, state_filter="CA")
            self.assertEqual(ca_only["by_agi_stub"]["1"]["n_returns"], 1000.0)
            self.assertAlmostEqual(ca_only["by_agi_stub"]["6"]["p_itemized"], 240 / 500.0, places=4)

    def test_policyengine_yaml_miner_flattens_nested_periods(self) -> None:
        fake_yaml_obj = [
            {
                "name": "EITC phase-in single 1 child",
                "period": 2025,
                "absolute_error_margin": 2,
                "input": {"employment_income": 12000, "is_tax_unit_head": True},
                "output": {"eitc": {2025: 4080}, "income_tax": 0},
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "policyengine-us"
            irs_dir = repo / Path(POLICYENGINE_IRS_SUBPATH) / "credits" / "eitc"
            irs_dir.mkdir(parents=True)
            yf = irs_dir / "phase_in.yaml"
            yf.write_text("- name: stub\n", encoding="utf-8")

            fake_yaml_mod = type("FakeYaml", (), {"safe_load": staticmethod(lambda _txt: fake_yaml_obj)})
            with patch.dict(sys.modules, {"yaml": fake_yaml_mod}):
                cases = fetch_track2_policyengine_yaml(repo, max_cases=10)

            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0]["track"], "2_statutory_calculation")
            self.assertEqual(cases[0]["period"], "2025")
            self.assertEqual(cases[0]["error_margin"], 2.0)
            self.assertEqual(cases[0]["ground_truth_outputs"], {"eitc": 4080, "income_tax": 0})

    def test_simulator_cliffs_form_routing_and_clean_corpus_citations(self) -> None:
        # 1. Schedule SE $400 net-earnings threshold ($433.14 Schedule C net profit * 0.9235 = $400.00)
        below_se = simulate_2025_return(
            {"filing_status": "single", "w2_wages": 40000, "has_schedule_c": True, "schedule_c_net_profit": 420},
            self.table,
        )
        above_se = simulate_2025_return(
            {"filing_status": "single", "w2_wages": 40000, "has_schedule_c": True, "schedule_c_net_profit": 450},
            self.table,
        )
        self.assertIn("Schedule C", below_se["required_forms"])
        self.assertNotIn("Schedule SE", below_se["required_forms"])
        self.assertNotIn("Schedule 2", below_se["required_forms"])
        self.assertIn("Schedule SE", above_se["required_forms"])
        self.assertIn("Schedule 2", above_se["required_forms"])

        # 2. Saver's Credit 50% -> 20% sharp cliff at $23,750 single (+$100 wage jump -> +$610 net tax, EMTR = 610%!)
        sav_lo = simulate_2025_return(
            {"filing_status": "single", "primary_age": 34, "w2_wages": 23710, "roth_ira_contribution": 2000},
            self.table,
        )
        sav_hi = simulate_2025_return(
            {"filing_status": "single", "primary_age": 34, "w2_wages": 23810, "roth_ira_contribution": 2000},
            self.table,
        )
        self.assertEqual(sav_lo["form_1040_lines"]["20_schedule3_credits"], 796.0)  # capped by $796 regular tax
        self.assertEqual(sav_hi["form_1040_lines"]["20_schedule3_credits"], 400.0)  # 20% of $2,000 = $400
        self.assertGreater(
            sav_hi["form_1040_lines"]["net_tax_liability"] - sav_lo["form_1040_lines"]["net_tax_liability"],
            400.0,
        )

        # 3. Childless EITC uses Form 1040 line 27 WITHOUT Schedule EIC; 1-child EITC triggers Schedule EIC
        childless_eitc = simulate_2025_return(
            {"filing_status": "single", "primary_age": 30, "qualifying_children": 0, "w2_wages": 11000},
            self.table,
        )
        child_eitc = simulate_2025_return(
            {"filing_status": "hoh", "primary_age": 30, "qualifying_children": 1, "w2_wages": 18000},
            self.table,
        )
        self.assertGreater(childless_eitc["form_1040_lines"]["27_eitc"], 0.0)
        self.assertNotIn("Schedule EIC", childless_eitc["required_forms"])
        self.assertGreater(child_eitc["form_1040_lines"]["27_eitc"], 0.0)
        self.assertIn("Schedule EIC", child_eitc["required_forms"])
        self.assertIn("Schedule 8812", child_eitc["required_forms"])

        # 4. Every required citation across generated SOI & cliff cohorts must exist in data/clean/*.jsonl
        priors = parse_irs_soi_distributions(None)
        sample_items = [
            *generate_soi_households(priors, count=18, seed=11, table=self.table),
            *generate_cliff_households(count_per_cliff=2, seed=12, table=self.table),
        ]
        if self.index:
            for it in sample_items:
                missing = set(it["ground_truth"]["required_citations"]) - self.index
                self.assertEqual(missing, set(), f"Missing citations in {it['eval_id']}: {missing}")

    def test_end_to_end_grading_isolates_routing_from_math_and_measures_drift_brier_emtr(self) -> None:
        self.assertEqual(canonicalize_form_name("Form 1040 Schedule SE"), "Schedule SE")
        self.assertEqual(wasserstein_1d([100.0, 200.0, 300.0], [100.0, 200.0, 300.0]), 0.0)
        self.assertAlmostEqual(wasserstein_1d([100.0, 200.0], [200.0, 300.0]), 100.0, places=4)
        self.assertEqual(binned_kl_and_js_divergence([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])["js_divergence"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            summary = build_hybrid_dataset(d, soi_cases=12, cliff_cases_per_type=2, seed=99)
            self.assertGreater(summary["total_rows"], 30)
            self.assertGreater(summary["emtr_pairs"], 10)

            # Append one Track 2 statutory item to exercise unified Track 1 + Track 2 grading
            rows = read_jsonl(d / "hybrid_tax_eval.jsonl")
            rows.append(
                {
                    "eval_id": "track2_pe_eitc_000",
                    "track": "2_statutory_calculation",
                    "cohort": "policyengine_irs_yaml",
                    "name": "eitc_max_1_child",
                    "period": "2025",
                    "error_margin": 1.0,
                    "structured_inputs": {"employment_income": 12730},
                    "ground_truth_outputs": {"eitc": 4328},
                }
            )
            write_jsonl(d / "hybrid_tax_eval.jsonl", rows)

            prep = prepare_hybrid_prompts(d, mode="tools")
            self.assertEqual(prep["prompts"], len(rows))

            # Candidate A (`oracle`): 100% exact routing, 100% exact math, 0.0 Brier, 0.0 EMTR error, 0.0 Wasserstein
            oracle_replies = [
                {
                    "seedId": r["eval_id"],
                    "candidates": [{"finishReason": "stop", "thinking": "verified", "text": _oracle_reply(r)}],
                }
                for r in rows
            ]
            write_jsonl(d / "replies_oracle.jsonl", oracle_replies)

            # Candidate B (`flawed`): hallucinates Schedule A + 26 U.S.C. § 9999 on odd items and shifts net tax by +$500
            flawed_replies = []
            for idx, r in enumerate(rows):
                if r["track"] == "1_unstructured_form_prep":
                    gt = r["ground_truth"]
                    bad_forms = sorted(set(gt["required_forms"]) ^ {"Schedule A"}) if idx % 2 == 1 else gt["required_forms"]
                    bad_lines = dict(gt["form_1040_lines"])
                    if idx % 2 == 1:
                        bad_lines["net_tax_liability"] = bad_lines["net_tax_liability"] + 500.0
                        bad_lines["24_total_tax"] = bad_lines["24_total_tax"] + 500.0
                    cites = "26 U.S.C. § 9999" if idx == 1 else "26 U.S.C. § 1; 26 U.S.C. § 63"
                    payload = {
                        "filing_status": gt["filing_status"],
                        "required_forms": bad_forms,
                        "form_1040_lines": bad_lines,
                        "eligibility_confidence": 0.5,
                    }
                    txt = f"<issue>i</issue><authority>{cites}</authority><calculation>c</calculation><answer>{json.dumps(payload)}</answer>"
                else:
                    txt = '<issue>i</issue><authority>26 U.S.C. § 32</authority><calculation>c</calculation><answer>{"outputs": {"eitc": 4000}}</answer>'
                flawed_replies.append(
                    {"seedId": r["eval_id"], "candidates": [{"finishReason": "stop", "thinking": "t", "text": txt}]}
                )
            write_jsonl(d / "replies_flawed.jsonl", flawed_replies)

            idx_set = self.index or {"/us/usc/t26/s1", "/us/usc/t26/s63", "/us/usc/t26/s32", "/us/usc/t26/s24", "/us/usc/t26/s25B", "/us/usc/t26/s164", "/us/usc/t26/s199A", "/us/usc/t26/s1211", "/us/usc/t26/s1401", "/us/usc/t26/s1402", "/us/usc/t26/s1411"}
            rep_flawed = grade_hybrid_eval(d, "flawed", index=idx_set)
            rep_oracle = grade_hybrid_eval(d, "oracle", baseline_tag="flawed", index=idx_set)

            self.assertEqual(rep_oracle["overall"]["invalid_citation_count"], 0)
            self.assertEqual(rep_oracle["form_routing"]["exact_form_set_match_pct"], 100.0)
            self.assertEqual(rep_oracle["form_routing"]["micro_f1_pct"], 100.0)
            self.assertEqual(rep_oracle["form_routing"]["line_item_accuracy"]["all_items"]["exact_all_lines_pct"], 100.0)
            self.assertEqual(rep_oracle["statistical_benefits"]["distribution_drift"]["wasserstein_1_usd"], 0.0)
            self.assertEqual(rep_oracle["cliff_and_emtr"]["cliff_brier_score"], 0.0)
            self.assertEqual(rep_oracle["cliff_and_emtr"]["emtr_mae_pct_points"], 0.0)
            self.assertEqual(rep_oracle["track2_statutory"]["exact_case_match_pct"], 100.0)

            self.assertGreater(rep_flawed["overall"]["invalid_citation_count"], 0)
            self.assertLess(rep_flawed["form_routing"]["exact_form_set_match_pct"], 100.0)
            # Conditioning line accuracy on exact routing isolates clean items (100%) from misrouted items (<100%)!
            self.assertEqual(
                rep_flawed["form_routing"]["line_item_accuracy"]["conditional_on_exact_routing"]["exact_all_lines_pct"],
                100.0,
            )
            self.assertLess(
                rep_flawed["form_routing"]["line_item_accuracy"]["misrouted_items"]["exact_all_lines_pct"],
                100.0,
            )
            self.assertGreater(rep_flawed["statistical_benefits"]["distribution_drift"]["wasserstein_1_usd"], 0.0)
            self.assertAlmostEqual(rep_flawed["cliff_and_emtr"]["cliff_brier_score"], 0.25, places=4)
            self.assertGreater(rep_oracle["vs_baseline"]["delta_pct"], 10.0)

            # Verify `taxkit.mix` blocks any SFT contamination from `hybrid_tax_eval.jsonl`
            leaked_sft = d / "leaked_sft.jsonl"
            write_jsonl(
                leaked_sft,
                [
                    {
                        "id": "sft-row-1",
                        "tags": ["fedbot", "topic:ordinary_tax"],
                        "messages": [
                            {"role": "user", "content": rows[0]["prompt_context"]},
                            {"role": "assistant", "reasoning_content": "plan", "content": "ok"},
                        ],
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "Held-out test question leaked"):
                build_mix(
                    leaked_sft,
                    d / "sft_glimmer_bad.jsonl",
                    replay_path=None,
                    test_items_path=d / "none.jsonl",
                    extra_test_paths=(d / "hybrid_tax_eval.jsonl",),
                    det75_path=d / "none2.jsonl",
                )


if __name__ == "__main__":
    unittest.main()
import json
import sys
import tempfile
import unittest
from decimal import Decimal as D
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "baffle")]

from taxkit.calc import CalcError, evaluate, format_ops
from taxkit.grade import citations
from taxkit.harness import run_episode_sync
from taxkit.mix import build_mix
from taxkit.search import TaxCorpus, normalize_cite_ref
from taxkit.taxbench import JUDGE_MAX_TOKENS, build_candidate_system, grade_taxbench, prepare_prompts
from taxkit.teacher import write_jsonl
from taxkit.tools import execute_fb_ops
from taxkit.v3 import HELD_OUT_V3_TOPIC, make_items_v3, synthetic_table_v3, verify_v3_candidate
from taxkit.values import load_table


SAMPLE_CORPUS_ROWS = [
    {
        "id": "/us/usc/t26/s453",
        "source": "26_USC",
        "section": "453",
        "heading": "Installment method",
        "scope": "core",
        "provisions": ["/us/usc/t26/s453", "/us/usc/t26/s453/b", "/us/usc/t26/s453/e", "/us/usc/t26/s453/i"],
        "refs": ["/us/usc/t26/s1245", "/us/usc/t26/s1250"],
        "text": "(a) General rule\nIncome from an installment sale.\n(e) Second dispositions by related persons\nIf any person disposes of property to a related person.\n(i) Recognition of recapture income in year of disposition\nIn the case of any installment sale of property to which subsection (a) applies, any recapture income shall be recognized in the year of the disposition.",
    },
    {
        "id": "26cfr:15a.453-1",
        "source": "26_CFR",
        "section": "15a.453-1",
        "heading": "§ 15a.453-1 Installment method reporting for sales of real property and casual sales of personal property.",
        "scope": "core",
        "provisions": ["26cfr:15a.453-1"],
        "text": "(a) General. Gross profit ratio rules for installment obligations.",
    },
    {
        "id": "26cfr:1.1015-4",
        "source": "26_CFR",
        "section": "1.1015-4",
        "heading": "§ 1.1015-4 Transfers in part a gift and in part a sale.",
        "scope": "core",
        "provisions": ["26cfr:1.1015-4"],
        "text": "(a) General rule. Unadjusted basis is the sum of the greater of the amount paid by the transferee or the transferor's adjusted basis.",
    },
    {
        "id": "/us/usc/t26/s1401",
        "source": "26_USC",
        "section": "1401",
        "heading": "Rate of tax on self-employment income",
        "scope": "core",
        "provisions": ["/us/usc/t26/s1401", "/us/usc/t26/s1401/a", "/us/usc/t26/s1401/b"],
        "text": "(a) Old-age, survivors, and disability insurance. 12.4 percent.\n(b) Hospital insurance. 2.9 percent.",
    },
    {
        "id": "/us/usc/t26/s1402",
        "source": "26_USC",
        "section": "1402",
        "heading": "Definitions",
        "scope": "core",
        "provisions": ["/us/usc/t26/s1402", "/us/usc/t26/s1402/a/12"],
        "text": "(a)(12) Deduction equal to 7.65 percent (92.35% net earnings factor).",
    },
]


class V3ToolsAndPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.corpus = TaxCorpus(SAMPLE_CORPUS_ROWS)
        self.t1 = synthetic_table_v3(1)
        self.t2 = synthetic_table_v3(2)

    def test_2025_official_table_loads_expanded_keys(self) -> None:
        tbl = load_table(ROOT / "data" / "values" / "2025.json")
        self.assertEqual(tbl.year, 2025)
        for key in (
            "standard_deduction.single",
            "additional_deduction.mfj",
            "ltcg_brackets.single",
            "niit.threshold.mfj",
            "se_tax.wage_base",
            "qbi.threshold.single",
        ):
            self.assertIsNotNone(tbl.get(key))

    def test_cfr_part_15a_and_search_read_law(self) -> None:
        self.assertIn("26cfr:15a.453-1", citations("See 26 C.F.R. § 15a.453-1 and 26 U.S.C. § 453(i)."))
        self.assertEqual(normalize_cite_ref("26 U.S.C. § 453(i)"), ("/us/usc/t26/s453", ["i"]))
        self.assertEqual(normalize_cite_ref("Reg. § 15a.453-1"), ("26cfr:15a.453-1", []))

        hits = self.corpus.search("installment sale recapture income year of disposition", k=3)
        self.assertEqual(hits[0]["id"], "/us/usc/t26/s453")

        sub = self.corpus.get("26 U.S.C. § 453(i)")
        self.assertTrue(sub["found"])
        self.assertTrue(sub["exact_provision_verified"])
        self.assertIn("recapture income shall be recognized", sub["text"])

    def test_decimal_expr_and_new_calculators(self) -> None:
        steps = [
            {"id": "ratio", "expr": "cents(390000 / 420000 * 42000)"},
            {"id": "basis", "expr": "max(600000, 350000) + @calc:ratio"},
            {
                "id": "se",
                "fn": "self_employment_tax",
                "args": {"net_profit": 100000, "wage_base": "@tax:se_tax.wage_base", "w2_wages": 0},
            },
            {"id": "ws_safe", "fn": "wash_sale", "args": {"loss": 5000, "shares_sold": 100, "replacement_shares": 100, "days_between": 35}},
        ]
        res = evaluate(steps, self.t1)
        self.assertEqual(res["ratio"], D("39000.00"))
        self.assertEqual(res["basis"], D("639000.00"))
        self.assertGreater(res["se"]["se_tax"], D(0))
        self.assertEqual(res["ws_safe"]["disallowed"], D("0.00"))

        with self.assertRaises(CalcError):
            evaluate([{"id": "bad", "expr": "__import__('os')"}], self.t1)

    def test_multi_turn_episode_harness_and_dual_table_v3_verifier(self) -> None:
        item = {
            "id": "train-v3-se_tax-0001",
            "split": "train",
            "topic": "se_tax",
            "regime": "tools_numeric",
            "question": "A sole proprietor has $100,000 of Schedule C net profit and no W-2 wages. Compute total self-employment tax.",
            "uses_tax_table": True,
            "gold": {
                "steps": [
                    {
                        "id": "se",
                        "fn": "self_employment_tax",
                        "args": {
                            "net_profit": 100000,
                            "wage_base": "@tax:se_tax.wage_base",
                            "w2_wages": 0,
                        },
                    }
                ],
                "answer": "@calc:se.se_tax",
            },
            "required_citations": ["/us/usc/t26/s1401", "/us/usc/t26/s1402"],
            "allowed_citations": [],
        }

        def fake_model(messages: list[dict], turn_idx: int) -> dict:
            if turn_idx == 0:
                ops = format_ops(
                    [
                        {"op": "read_law", "cite": "26 U.S.C. § 1401"},
                        {
                            "op": "calc",
                            "id": "se",
                            "fn": "self_employment_tax",
                            "args": {"net_profit": 100000, "wage_base": "@tax:se_tax.wage_base", "w2_wages": 0},
                        },
                    ]
                )
                return {"thinking": "Look up § 1401 and compute SE tax.", "text": ops, "finishReason": "stop"}
            obs = json.loads(messages[-1]["content"].split("\n")[1])
            val = obs["results"]["se"]["se_tax"]
            final = (
                "<issue>Self-employment tax on $100,000 net profit.</issue>"
                "<authority>26 U.S.C. § 1401(a) and (b) impose OASDI and Medicare tax; 26 U.S.C. § 1402(a)(12) applies the 92.35% factor.</authority>"
                f"<calculation>Computed SE tax via fb_ops: ${val}.</calculation>"
                f"<answer>\\boxed{{{val}}}</answer>"
            )
            return {"thinking": "Verified § 1401 and got exact Decimal SE tax.", "text": final, "finishReason": "stop"}

        ep = run_episode_sync(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": item["question"]}],
            fake_model,
            table=self.t1,
            corpus=self.corpus,
            max_turns=4,
        )
        self.assertEqual(ep["turns"], 2)
        self.assertEqual(ep["toolCalls"], 1)
        self.assertEqual(verify_v3_candidate(ep, item, self.t1, self.t2, self.corpus.provisions), "ok")

        # Hardcoding t1's wage_base instead of `@tax:se_tax.wage_base` must fail dual-table verification!
        bad_ep = {
            **ep,
            "calcSteps": [
                {
                    "op": "calc",
                    "id": "se",
                    "fn": "self_employment_tax",
                    "args": {"net_profit": 200000, "wage_base": int(self.t1.get("se_tax.wage_base")), "w2_wages": 0},
                }
            ],
        }
        high_item = {
            **item,
            "question": "A sole proprietor has $200,000 of Schedule C net profit and no W-2 wages. Compute total self-employment tax.",
            "gold": {
                "steps": [{"id": "se", "fn": "self_employment_tax", "args": {"net_profit": 200000, "wage_base": "@tax:se_tax.wage_base", "w2_wages": 0}}],
                "answer": "@calc:se.se_tax",
            },
        }
        self.assertNotEqual(verify_v3_candidate(bad_ep, high_item, self.t1, self.t2, self.corpus.provisions), "ok")

    def test_taxbench_excludes_judge_truncation_from_scores_and_supports_tools_mode(self) -> None:
        self.assertEqual(JUDGE_MAX_TOKENS, 16384)
        self.assertIn("read_law", build_candidate_system("tools"))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            write_jsonl(
                d / "all.jsonl",
                [
                    {"id": "q1", "scope": "individual", "question": "Q1", "answer_rubric": "[+1.0] R1"},
                    {"id": "q2", "scope": "individual", "question": "Q2", "answer_rubric": "[+1.0] R2"},
                ],
            )
            write_jsonl(d / "individual.jsonl", json.loads((d / "all.jsonl").read_text("utf-8").splitlines()[0]) and [
                {"id": "q1", "scope": "individual", "question": "Q1", "answer_rubric": "[+1.0] R1"},
                {"id": "q2", "scope": "individual", "question": "Q2", "answer_rubric": "[+1.0] R2"},
            ])
            prep_t = prepare_prompts(d, scope="individual", mode="tools")
            self.assertTrue(prep_t["path"].endswith("prompts_tools.jsonl"))

            reply_ok = "<issue>i</issue><authority>26 U.S.C. § 453(i)</authority><calculation>c</calculation><answer>a</answer>"
            write_jsonl(
                d / "replies_cand.jsonl",
                [
                    {"seedId": "q1", "candidates": [{"finishReason": "stop", "text": reply_ok, "turns": 2, "toolCalls": 1}]},
                    {"seedId": "q2", "candidates": [{"finishReason": "stop", "text": reply_ok, "turns": 2, "toolCalls": 1}]},
                ],
            )
            # q2 judge truncated (`no json`), q1 scored 0.8 -> mean_rubric_pct must be 80.0 (NOT 40.0!) and judge_error_count == 1
            write_jsonl(
                d / "judge_replies_cand.jsonl",
                [
                    {"seedId": "q1", "candidates": [{"finishReason": "stop", "text": '{"score": 0.8, "missed": []}'}]},
                    {"seedId": "q2", "candidates": [{"finishReason": "length", "text": "truncated without closing json"}]},
                ],
            )
            rep = grade_taxbench(d, "cand", index=self.corpus.provisions)
            self.assertEqual(rep["overall"]["judged_n"], 1)
            self.assertEqual(rep["overall"]["judge_error_count"], 1)
            self.assertEqual(rep["overall"]["mean_rubric_pct"], 80.0)
            self.assertEqual(rep["overall"]["invalid_citation_count"], 0)

    def test_v3_items_hold_out_niit_and_mix_blocks_taxbench_leakage(self) -> None:
        train = make_items_v3("train", per_topic=3, memo_tools_count=4, memo_bare_count=4, seed=3)
        test = make_items_v3("test", per_topic=2, memo_tools_count=0, memo_bare_count=0, seed=3)
        self.assertNotIn(HELD_OUT_V3_TOPIC, {i["topic"] for i in train})
        self.assertIn(HELD_OUT_V3_TOPIC, {i["topic"] for i in test})

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tb_file = d / "taxbench.jsonl"
            write_jsonl(tb_file, [{"id": "tb-1", "question": "Alexandra moved to the United States on an L-1A visa on March 1, 2024."}])
            bad_sft = d / "bad.jsonl"
            write_jsonl(
                bad_sft,
                [
                    {
                        "id": "s1",
                        "tags": ["fedbot", "topic:ordinary_tax"],
                        "messages": [
                            {"role": "user", "content": "Alexandra moved to the United States on an L-1A visa on March 1, 2024."},
                            {"role": "assistant", "reasoning_content": "t", "content": "a"},
                        ],
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "Held-out test question leaked"):
                build_mix(
                    bad_sft,
                    d / "sft_glimmer_bad.jsonl",
                    replay_path=None,
                    test_items_path=d / "none.jsonl",
                    extra_test_paths=(tb_file,),
                    det75_path=d / "none2.jsonl",
                )

    def test_rollout_effort_and_nested_decimal_json_safe(self) -> None:
        from taxkit.harness import _json_safe, resolve_rollout_effort
        from baffle_modal.forge_sft_data import _find_rejected_assistant_turn_indices

        self.assertEqual(resolve_rollout_effort("meta-models/Muse-Glimmer-1.5-30B", "low"), "xhigh")
        self.assertEqual(resolve_rollout_effort("deepseek-ai/DeepSeek-V4.1-Flash-1214", "low"), "low")
        self.assertEqual(resolve_rollout_effort("meta-models/Muse-Glimmer-1.5-30B", "low", "high"), "high")

        nested = {"op": "calc", "id": "x", "args": [[D("10.50"), D("0.12")], {"k": D("99")}]}
        self.assertEqual(json.loads(json.dumps(_json_safe(nested)))["args"][0], ["10.50", "0.12"])

        row_with_fb_err = {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": "t1", "content": "bad fb_ops"},
                {"role": "user", "content": '```fb_results\n{"errors": ["bad step"]}\n```'},
                {"role": "assistant", "reasoning_content": "t2", "content": "good final"},
            ]
        }
        self.assertEqual(_find_rejected_assistant_turn_indices(row_with_fb_err), {0})

    def test_deepseek_inline_think_and_latex_boxed_normalization(self) -> None:
        from taxkit.v3 import _extract_boxed_value, normalize_trajectory_messages

        self.assertEqual(
            _extract_boxed_value("<issue>i</issue><authority>a</authority><calculation>c</calculation><answer>\\boxed{\\$58{,}525.50}</answer>"),
            D("58525.50"),
        )
        self.assertIs(
            _extract_boxed_value("<issue>i</issue><authority>a</authority><calculation>c</calculation><answer>\\boxed{\\text{Yes.}}</answer>"),
            True,
        )

        raw_msgs = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "Plan ops.</think>\n```fb_ops\n{\"ops\": [{\"op\": \"read_law\", \"cite\": \"26 U.S.C. § 1401\"}]}\n```"},
            {"role": "user", "content": "```fb_results\n{}\n```"},
            {
                "role": "assistant",
                "content": "<think>Draft final.</think>\n<issue>i</issue><authority>26 U.S.C. § 1401</authority><calculation>c</calculation><answer>\\boxed{\\$100}</answer>",
            },
        ]
        norm = normalize_trajectory_messages(raw_msgs)
        self.assertEqual(norm[1]["reasoning_content"], "Plan ops.")
        self.assertTrue(norm[1]["content"].startswith("```fb_ops"))
        self.assertEqual(norm[3]["reasoning_content"], "Draft final.")
        self.assertNotIn("</think>", norm[3]["content"])

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p1, p2 = d / "primary.jsonl", d / "fallback.jsonl"
            m_ok = [{"role": "user", "content": "q1"}, {"role": "assistant", "reasoning_content": "r", "content": "a"}]
            m_stall = [
                {"role": "user", "content": "q2"},
                {"role": "assistant", "reasoning_content": "r1", "content": "op"},
                {"role": "user", "content": "You have reached the tool-step budget."},
                {"role": "assistant", "reasoning_content": "r2", "content": "a2"},
            ]
            write_jsonl(p1, [{"id": "i1", "tags": ["topic:t1"], "messages": m_ok}])
            write_jsonl(
                p2,
                [
                    {"id": "i1", "tags": ["topic:t1"], "messages": m_ok},
                    {"id": "i2", "tags": ["topic:t1"], "messages": m_stall},
                    {"id": "i3", "tags": ["topic:t1"], "messages": [{"role": "user", "content": "q3"}, *m_ok[1:]]},
                ],
            )
            rep = build_mix(
                [p1, p2],
                d / "sft_glimmer_out.jsonl",
                replay_path=None,
                drop_budget_exhausted=True,
                test_items_path=d / "none.jsonl",
                extra_test_paths=(),
                det75_path=d / "none2.jsonl",
            )
            self.assertEqual(rep["fedbot_rows"], 2)

    def test_harness_hardening_subsection_slicing_ltcg_guard_and_bounces(self) -> None:
        from taxkit.harness import detect_cot_loop, trim_looping_cot
        from taxkit.v3 import _extract_boxed_value, build_v3_prompt_messages

        # 1. Hyphenated CFR subsection ranges (`31 C.F.R. § 1010.350(a)-(b)`) and multi-paren CFR IDs (`1.401(a)(4)-1`)
        cites = citations("See 31 C.F.R. § 1010.350(a)-(b), 26 C.F.R. § 1.1(h)-1, and 26 C.F.R. § 1.401(a)(4)-1(b).")
        self.assertIn("31cfr:1010.350", cites)
        self.assertIn("26cfr:1.1(h)-1", cites)
        self.assertIn("26cfr:1.401(a)(4)-1", cites)

        # 2. Roman-numeral clause `(i)` inside § 453(e) must NOT shadow top-level subsection `(i)`
        roman_corpus = TaxCorpus(
            [
                {
                    **SAMPLE_CORPUS_ROWS[0],
                    "text": (
                        "(a) General rule\nIncome from an installment sale.\n"
                        "(e) Second dispositions by related persons\nSubstantially diminished by—\n"
                        "(i) the holding of a put with respect to such property,\n"
                        "(ii) the holding by another person of a right to acquire the property.\n"
                        "(h) Liquidations\nIn general.\n"
                        "(i) Recognition of recapture income in year of disposition\n"
                        "(1) In general\nAny recapture income shall be recognized in the year of the disposition.\n"
                        "(j) Regulations\nThe Secretary shall prescribe regulations."
                    ),
                },
                {**SAMPLE_CORPUS_ROWS[2], "statute": "/us/usc/t26/s1015"},
                {
                    "id": "/us/usc/t26/s1015",
                    "source": "26_USC",
                    "section": "1015",
                    "heading": "Basis of property acquired by gifts and transfers in trust",
                    "scope": "core",
                    "provisions": ["/us/usc/t26/s1015"],
                    "text": "(a) Gifts after December 31, 1920.",
                },
            ]
        )
        got_453i = roman_corpus.get("26 U.S.C. § 453(i)")
        self.assertTrue(got_453i["text"].startswith("(i) Recognition of recapture income"))
        self.assertNotIn("holding of a put", got_453i["text"])
        self.assertIn("26 U.S.C. § 1015", roman_corpus.get("26 C.F.R. § 1.1015-4")["cross_refs"])

        # 3. `stacked_ltcg_tax` rejects ordinary 4-tier `@tax:brackets.*`, and `capital_gains` exposes `carry_total`
        with self.assertRaisesRegex(CalcError, "ltcg_brackets"):
            evaluate(
                [{"id": "bad", "fn": "stacked_ltcg_tax", "args": {"ordinary_taxable": 50000, "preferential_gain": 20000, "brackets": "@tax:brackets.single"}}],
                self.t1,
            )
        cg = evaluate(
            [{"id": "cg", "fn": "capital_gains", "args": {"short": -10000, "long": -8000, "loss_limit": "@tax:capital_loss.limit"}}],
            self.t1,
        )["cg"]
        self.assertEqual(cg["carry_total"], cg["carry_short"] + cg["carry_long"])

        # 4. Active table tax year (`2091`) in user message & first-box extraction on multi-box prose
        msgs = build_v3_prompt_messages({"regime": "tools_numeric", "question": "Compute tax."}, self.t1)
        self.assertIn(f"Tax year: {self.t1.year}", msgs[1]["content"])
        self.assertEqual(
            _extract_boxed_value(
                "<issue>i</issue><authority>a</authority><calculation>c</calculation>"
                "<answer>Disallowed is \\boxed{\\$0} (full \\boxed{\\$16,900} allowed).</answer>"
            ),
            D("0"),
        )

        # 5. CoT loop detector + trimmer + pre-final bounce recovery (invalid citation / companion authority)
        loop_cot = "We verified § 1015 and computed basis = 420000. " + ("Let's read 1(j) and 63 maybe. But final answer can be after. " * 40)
        self.assertTrue(detect_cot_loop(loop_cot))
        trimmed = trim_looping_cot(loop_cot)
        self.assertLess(len(trimmed), 400)
        self.assertIn("verified § 1015", trimmed)

        def bouncing_model(history: list[dict], turn_idx: int) -> dict:
            if turn_idx == 0:
                return {
                    "thinking": "Compute donee basis.",
                    "text": format_ops([{"op": "calc", "id": "b", "expr": "max(420000, 230000)"}]),
                    "finishReason": "stop",
                }
            if turn_idx == 1:
                # Cites 26 C.F.R. § 1.1015-4 without companion 26 U.S.C. § 1015 -> harness bounces once!
                return {
                    "thinking": "Draft final.",
                    "text": "<issue>i</issue><authority>26 C.F.R. § 1.1015-4 governs part-gift part-sale.</authority><calculation>420000</calculation><answer>\\boxed{420000}</answer>",
                    "finishReason": "stop",
                }
            return {
                "thinking": "Include companion 26 U.S.C. § 1015.",
                "text": "<issue>i</issue><authority>26 U.S.C. § 1015 and 26 C.F.R. § 1.1015-4 govern part-gift part-sale.</authority><calculation>420000</calculation><answer>\\boxed{420000}</answer>",
                "finishReason": "stop",
            }

        ep = run_episode_sync(
            [{"role": "system", "content": msgs[0]["content"]}, {"role": "user", "content": "Part-gift part-sale basis?"}],
            bouncing_model,
            table=self.t1,
            corpus=roman_corpus,
            max_turns=5,
        )
        self.assertEqual(ep["turns"], 3)
        self.assertIn("26 U.S.C. § 1015", ep["text"])


if __name__ == "__main__":
    unittest.main()
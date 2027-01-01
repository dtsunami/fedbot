"""Fedbot v3 multi-regime benchmark, multi-turn `fb_ops` teacher rollout, and deterministic dual-table verifier.

Builds a clean restart-from-base training & evaluation pipeline over the minimal 3-op `fb_ops` surface
(`search`, `read_law`, `calc`) across 12 U.S. federal individual tax topics (holding out `niit` 100%
for out-of-distribution testing, plus held-out phrasings on all 11 remaining topics):

  1. `ordinary_tax` (§§ 1, 63 — brackets, standard + § 63(f) age/blindness deductions)
  2. `capital_loss` (§§ 1211(b), 1212(b) — short/long netting, loss cap, carryovers)
  3. `home_sale` (§ 121(a)-(b), (d)(6) — 24-month test + non-excludable post-1997 depreciation)
  4. `wash_sale` (§ 1091 — partial replacement shares & >30-day safe-harbor window)
  5. `fbar` (31 U.S.C. § 5314, 31 C.F.R. §§ 1010.350, 1010.306 — aggregate peak balances)
  6. `se_tax` (§§ 1401, 1402(a)(12), 164(f) — 92.35% factor, OASDI wage-base coordination w/ W-2, 50% deduction)
  7. `ltcg_stack` (§ 1(h) — ordinary taxable income + stacked 0%/15%/20% LTCG / qualified dividends)
  8. `part_gift_sale` (26 C.F.R. §§ 1.1001-1(e), 1.1015-4, 26 U.S.C. §§ 1015(d)(6), 267(a)(1) — transferor gain/disallowed loss & transferee basis)
  9. `installment_recapture` (§§ 453(b), 453(c), 453(i), 1245/1250, 26 C.F.R. § 15a.453-1 — immediate recapture + gross-profit ratio)
  10. `charitable_agi` (§ 170(b)(1)(A), (C), (d)(1) — 50%/60% cash vs. 30% capital-gain property ordering & carryforward)
  11. `like_kind_boot` (§ 1031(a), (b), (d) — real-property exchange with net mortgage relief / cash boot & substituted basis)
  12. `niit` (§ 1411 — **100% HELD-OUT OOD TOPIC**: 3.8% tax on lesser of NII or MAGI excess over filing-status threshold)

Three complementary SFT regimes prevent overfitting to any single prompt layout:
  - `regime:tools_numeric` (~55%): No pre-stuffed `Sources:`; model uses `fb_ops` (`search` / `read_law` + `calc`)
    and puts `\boxed{number_or_yes_no}` in `<answer>`. Verified via dual synthetic tables (`2091` & `2092`)
    whenever `@tax:*` parameters apply!
  - `regime:tools_memo` (~25%): Multi-part TaxBench-style open-ended scenarios solved with `fb_ops`
    (`search` + `read_law` + `calc`), emitting full step-by-step sub-answers in `<calculation>` and `<answer>`.
    Verified against Python ground-truth sub-figures + 0 invalid USC/CFR citations.
  - `regime:bare_memo` (~20%): Open-ended multi-part scenarios *without* `fb_ops` (bare-prompt calibration),
    training concise `to=self` reasoning and parent-section citation discipline (`0` invalid citations, no loop).

Usage (from `fedbot/`):
    python -X utf8 -m taxkit.v3 items
    python -X utf8 -m taxkit.v3 prepare --name v3_tools --questions 1650
    python -X utf8 -m taxkit.v3 run --name v3_tools --samples 2 --max-usd 18
    python -X utf8 -m taxkit.v3 grade --name v3_tools
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from .calc import CalcError, cents, evaluate, format_ops
from .eval import DEFAULT_GPU, DEFAULT_MODEL
from .grade import BOXED, FORMAT, TOLERANCE, citations, grade_citations, hardcoded_values, load_index
from .items import CLEAN, STATUSES, usd
from .search import default_corpus
from .teacher import (
    GPU as TEACHER_GPU,
    MODEL as TEACHER_MODEL,
    RUNS,
    TAX_YEAR,
    read_jsonl,
    request_errors,
    split_thinking,
    write_jsonl,
)
from .tools import TOOL_SURFACE_DOCS
from .values import TaxTable, parse_table

ITEMS_V3_DIR = Path("data/items_v3")
HELD_OUT_V3_TOPIC = "niit"

TOOLS_NUMERIC_SYSTEM = """\
You are a U.S. federal individual tax specialist.

{tools}

Available `@tax:` values for the active tax year:
{values}

Workflow & Rules:
1. No statutes are pre-loaded. Batch your `search` / `read_law` lookup AND your `calc` steps into 1-2 `fb_ops` turns (if `search` snippets omit a governing statute or implementing regulation — such as `26 U.S.C. § 1`, `26 U.S.C. § 164(f)`, `26 U.S.C. § 1015`, or `31 C.F.R. § 1010.350` — issue a quick `read_law` turn to verify it before answering).
2. Active `@tax:*` values define the authoritative tax-year parameters (which may be a synthetic test-year schedule like `2091`). Always trust `@tax:*` and `calc` outputs directly — NEVER override `@tax:*` with memorized historical IRS dollar thresholds (`3000`, `10000`, `31500`, `250000`, etc.), NEVER second-guess `@tax:*` figures, and compute the exact final figure inside a `calc` op.
3. Once `fb_results` contains the verified provisions and final `calc` result, immediately output your final response with ONLY these four tags in order and no `fb_ops` block:
<issue>State the taxpayer's filing status, tax year, and exact tax question in 1-2 sentences.</issue>
<authority>Cite EVERY governing U.S.C. statute and implementing C.F.R. regulation you verified (e.g., 26 U.S.C. §§ 1, 63; 26 U.S.C. §§ 1401, 1402, 164(f); 26 U.S.C. § 1015 and 26 C.F.R. § 1.1015-4; 31 U.S.C. § 5314 and 31 C.F.R. § 1010.350) and summarize its rule. Never invent a section number.</authority>
<calculation>Walk through each computed step and intermediate figure from `fb_results` clearly.</calculation>
<answer>State the conclusion and wrap ONLY the single final dollar amount (or yes/no) in one \\boxed{{...}}.</answer>"""

TOOLS_MEMO_SYSTEM = """\
You are a U.S. federal tax specialist answering a multi-part open-ended tax scenario.

{tools}

Available `@tax:` values for the active tax year:
{values}

Workflow & Rules:
1. Use `fb_ops` (`search` and `read_law`) to look up the governing statutes and regulations and verify exact subsection numbers before citing them. Use `calc` to compute every dollar amount, basis adjustment, ratio, and tax figure.
2. After receiving `fb_results`, write a thorough final analysis using ONLY these four tags in order (no `fb_ops` block in the final reply):
<issue>Identify the taxpayer(s), tax year(s), filing status, and every numbered sub-issue.</issue>
<authority>Cite the verified U.S.C. and C.F.R. provisions strictly in standard form and explain how each rule and exception applies.</authority>
<calculation>Show the complete step-by-step derivation for every sub-part using the exact figures from `fb_results`.</calculation>
<answer>Provide a clear, complete determination answering every numbered part of the scenario.</answer>"""

BARE_MEMO_SYSTEM = """\
You are a U.S. federal tax specialist answering an open-ended tax scenario.

Reply with these four tags in order and nothing outside them:
<issue>Identify the taxpayer, tax year, filing status, and each tax issue presented.</issue>
<authority>Cite the governing provisions strictly in standard form (e.g., 26 U.S.C. § 121(a), 26 C.F.R. § 1.1015-4, 31 U.S.C. § 5314) and state the legal rule for each issue. Never invent a section number; if uncertain of a sub-clause letter, cite the parent section rather than guessing.</authority>
<calculation>Show every step-by-step dollar, basis, percentage, or day-count derivation clearly.</calculation>
<answer>Provide a clear, complete determination addressing every part of the question.</answer>"""


def synthetic_table_v3(seed: int) -> TaxTable:
    """Expanded synthetic tax-year parameter table (`2091`, `2092`) covering all `@tax:*` keys."""
    rng = random.Random(f"table_v3:{seed}")
    values: dict[str, Any] = {
        "home_sale.limit.single": rng.randrange(150_000, 350_000, 5_000),
        "home_sale.limit.mfj": rng.randrange(360_000, 650_000, 10_000),
        "capital_loss.limit": rng.randrange(2_000, 5_500, 500),
        "fbar.threshold": rng.randrange(8_000, 16_000, 500),
        "niit.rate": "0.038",
        "se_tax.wage_base": rng.randrange(150_000, 210_000, 1_000),
        "se_tax.net_earnings_factor": "0.9235",
        "se_tax.oasdi_rate": "0.124",
        "se_tax.hi_rate": "0.029",
        "qbi.rate": "0.20",
    }
    for status in STATUSES:
        low = rng.randrange(10_000, 22_000, 500)
        mid = low + rng.randrange(30_000, 65_000, 500)
        high = mid + rng.randrange(80_000, 150_000, 1_000)
        values[f"standard_deduction.{status}"] = rng.randrange(12_000, 34_000, 500)
        values[f"additional_deduction.{status}"] = rng.randrange(1_400, 2_400, 100)
        values[f"brackets.{status}"] = [[low, "0.10"], [mid, "0.18"], [high, "0.26"], [None, "0.35"]]
        lt0 = rng.randrange(40_000, 95_000, 1_000)
        lt15 = lt0 + rng.randrange(350_000, 500_000, 5_000)
        values[f"ltcg_brackets.{status}"] = [[lt0, "0.00"], [lt15, "0.15"], [None, "0.20"]]
        values[f"niit.threshold.{status}"] = rng.randrange(180_000, 280_000, 10_000)
        values[f"qbi.threshold.{status}"] = rng.randrange(170_000, 390_000, 5_000)
    return parse_table(
        {"year": 2090 + seed, "status": "synthetic", "values": {k: {"value": v} for k, v in values.items()}}
    )


# ── Topic Generators (Parameterized by Gold `calc` DAG + Required/Allowed Citations) ──


def _gen_ordinary_tax(rng: random.Random) -> dict[str, Any]:
    status = rng.choice(list(STATUSES))
    wages = rng.randrange(35_000, 360_000, 250)
    interest = rng.randrange(200, 8_000, 50)
    age_count = rng.choice([0, 0, 1, 2 if status == "mfj" else 1])
    steps = [
        {"id": "agi", "fn": "total", "args": {"values": [wages, interest]}},
        {
            "id": "ded",
            "fn": "standard_deduction",
            "args": {
                "base": f"@tax:standard_deduction.{status}",
                "additional": f"@tax:additional_deduction.{status}",
                "additional_count": age_count,
            },
        },
        {"id": "ti", "fn": "subtract", "args": {"a": "@calc:agi", "b": "@calc:ded", "floor_zero": True}},
        {"id": "tax", "fn": "income_tax", "args": {"taxable": "@calc:ti", "brackets": f"@tax:brackets.{status}"}},
    ]
    age_clause = (
        "neither taxpayer is 65 or blind"
        if (age_count == 0 and status == "mfj")
        else "under age 65 and not blind"
        if age_count == 0
        else "age 67 (one qualifying age addition, not blind)"
        if age_count == 1
        else "both spouses are age 68 (two qualifying age additions, neither blind)"
    )
    return {
        "facts": {"status": STATUSES[status], "wages": usd(wages), "interest": usd(interest), "age_clause": age_clause},
        "steps": steps,
        "answer": "@calc:tax",
        "uses_tax_table": True,
        "required": ["/us/usc/t26/s1", "/us/usc/t26/s63"],
        "allowed": ["/us/usc/t26/s61", "/us/usc/t26/s62"],
    }


def _gen_capital_loss(rng: random.Random) -> dict[str, Any]:
    short = rng.randrange(-24_000, 9_000, 100)
    long = rng.randrange(-28_000, 9_000, 100)
    if short + long >= -1_000:
        long = -abs(long) - 6_500
    wages = rng.randrange(85_000, 210_000, 500)
    ask_carry = rng.random() < 0.4

    def words(n: int) -> str:
        return f"{'gain' if n >= 0 else 'loss'} of {usd(abs(n))}"

    steps = [{"id": "cg", "fn": "capital_gains", "args": {"short": short, "long": long, "loss_limit": "@tax:capital_loss.limit"}},
             {"id": "tot_carry", "expr": "@calc:cg.carry_short + @calc:cg.carry_long"}]
    return {
        "facts": {
            "wages": usd(wages),
            "short": words(short),
            "long": words(long),
            "target_q": "total capital loss carryover to next year" if ask_carry else "capital loss deductible against ordinary income this year",
        },
        "steps": steps,
        "answer": "@calc:tot_carry" if ask_carry else "@calc:cg.deductible_loss",
        "uses_tax_table": True,
        "required": ["/us/usc/t26/s1211"] if not ask_carry else ["/us/usc/t26/s1211", "/us/usc/t26/s1212"],
        "allowed": ["/us/usc/t26/s1212", "/us/usc/t26/s1222", "/us/usc/t26/s165"],
    }


def _gen_home_sale(rng: random.Random) -> dict[str, Any]:
    status = rng.choice(["single", "mfj"])
    owned = rng.randrange(26, 72)
    used = rng.randrange(12, 23) if rng.random() < 0.25 else rng.randrange(24, owned + 1)
    total_gain = rng.randrange(90_000, 680_000, 1_000)
    depr = rng.choice([0, 0, rng.randrange(12_000, 48_000, 1_000)])
    non_depr_gain = max(0, total_gain - depr)
    steps = [
        {
            "id": "s121",
            "fn": "home_sale",
            "args": {
                "gain": non_depr_gain,
                "months_owned": owned,
                "months_used": used,
                "used_exclusion_recently": False,
                "limit": f"@tax:home_sale.limit.{status}",
            },
        },
        {"id": "taxable_total", "expr": f"@calc:s121.taxable + {depr}"},
    ]
    depr_clause = (
        "no business use or depreciation was ever claimed"
        if depr == 0
        else f"the total realized gain of {usd(total_gain)} includes {usd(depr)} of post-1997 straight-line depreciation allowed on a home office within the dwelling"
    )
    return {
        "facts": {
            "status": STATUSES[status],
            "owned": owned,
            "used": used,
            "gain": usd(total_gain),
            "depr_clause": depr_clause,
        },
        "steps": steps,
        "answer": "@calc:taxable_total",
        "uses_tax_table": True,
        "required": ["/us/usc/t26/s121"],
        "allowed": ["26cfr:1.121-1", "26cfr:1.121-2", "26cfr:1.121-3", "/us/usc/t26/s1250", "/us/usc/t26/s1"],
    }


def _gen_wash_sale(rng: random.Random) -> dict[str, Any]:
    sold = rng.randrange(40, 500, 20)
    bought = rng.randrange(20, 600, 20)
    loss = rng.randrange(1_200, 25_000, 100)
    days = rng.choice([*range(3, 31), *range(32, 48)])
    steps = [
        {
            "id": "ws",
            "fn": "wash_sale",
            "args": {"loss": loss, "shares_sold": sold, "replacement_shares": bought, "days_between": days},
        }
    ]
    return {
        "facts": {"sold": sold, "bought": bought, "loss": usd(loss), "days": days},
        "steps": steps,
        "answer": "@calc:ws.disallowed",
        "uses_tax_table": False,
        "required": ["/us/usc/t26/s1091"],
        "allowed": ["26cfr:1.1091-1", "26cfr:1.1091-2"],
    }


def _gen_fbar(rng: random.Random) -> dict[str, Any]:
    balances = [rng.randrange(800, 7_500, 50) for _ in range(rng.randrange(2, 5))]
    steps = [{"id": "fb", "fn": "fbar", "args": {"max_balances": balances, "threshold": "@tax:fbar.threshold"}}]
    return {
        "facts": {"count": len(balances), "balances": ", ".join(usd(b) for b in balances)},
        "steps": steps,
        "answer": "@calc:fb.required",
        "uses_tax_table": True,
        "required": ["/us/usc/t31/s5314", "31cfr:1010.350"],
        "allowed": ["31cfr:1010.306", "31cfr:1010.100"],
    }


def _gen_se_tax(rng: random.Random) -> dict[str, Any]:
    net_profit = rng.randrange(30_000, 220_000, 500)
    w2_wages = rng.choice([0, 0, rng.randrange(40_000, 140_000, 1_000)])
    ask_ded = rng.random() < 0.35
    steps = [
        {
            "id": "se",
            "fn": "self_employment_tax",
            "args": {
                "net_profit": net_profit,
                "wage_base": "@tax:se_tax.wage_base",
                "w2_wages": w2_wages,
                "net_earnings_factor": "@tax:se_tax.net_earnings_factor",
                "oasdi_rate": "@tax:se_tax.oasdi_rate",
                "hi_rate": "@tax:se_tax.hi_rate",
            },
        }
    ]
    w2_clause = "no W-2 wages" if w2_wages == 0 else f"{usd(w2_wages)} in W-2 wages subject to Social Security tax"
    return {
        "facts": {
            "profit": usd(net_profit),
            "w2_clause": w2_clause,
            "target_q": "above-the-line deduction for one-half of self-employment tax" if ask_ded else "total self-employment tax (OASDI + Medicare, before any Additional Medicare Tax)",
        },
        "steps": steps,
        "answer": "@calc:se.deductible_half" if ask_ded else "@calc:se.se_tax",
        "uses_tax_table": True,
        "required": ["/us/usc/t26/s1401", "/us/usc/t26/s1402"] if not ask_ded else ["/us/usc/t26/s1401", "/us/usc/t26/s164"],
        "allowed": ["/us/usc/t26/s1402", "/us/usc/t26/s164", "/us/usc/t26/s62"],
    }


def _gen_ltcg_stack(rng: random.Random) -> dict[str, Any]:
    status = rng.choice(list(STATUSES))
    wages = rng.randrange(45_000, 280_000, 500)
    ltcg = rng.randrange(15_000, 180_000, 500)
    steps = [
        {"id": "ord_ti", "fn": "subtract", "args": {"a": wages, "b": f"@tax:standard_deduction.{status}", "floor_zero": True}},
        {"id": "ord_tax", "fn": "income_tax", "args": {"taxable": "@calc:ord_ti", "brackets": f"@tax:brackets.{status}"}},
        {
            "id": "pref_tax",
            "fn": "stacked_ltcg_tax",
            "args": {"ordinary_taxable": "@calc:ord_ti", "preferential_gain": ltcg, "brackets": f"@tax:ltcg_brackets.{status}"},
        },
        {"id": "tot_tax", "expr": "cents(@calc:ord_tax + @calc:pref_tax)"},
    ]
    return {
        "facts": {"status": STATUSES[status], "wages": usd(wages), "ltcg": usd(ltcg)},
        "steps": steps,
        "answer": "@calc:tot_tax",
        "uses_tax_table": True,
        "required": ["/us/usc/t26/s1", "/us/usc/t26/s63"],
        "allowed": ["/us/usc/t26/s1222", "/us/usc/t26/s61"],
    }


def _gen_part_gift_sale(rng: random.Random) -> dict[str, Any]:
    donor_basis = rng.randrange(150_000, 500_000, 10_000)
    sale_price = rng.randrange(120_000, 600_000, 10_000)
    fmv = max(donor_basis, sale_price) + rng.randrange(200_000, 600_000, 10_000)
    gift_tax = rng.choice([0, rng.randrange(20_000, 120_000, 5_000)])
    net_app = max(0, fmv - donor_basis)
    gift_amount = fmv - sale_price
    ask_seller = rng.random() < 0.4
    # Under Reg. § 1.1001-1(e) & § 267(a)(1), transferor recognizes max(0, sale_price - donor_basis) (no loss allowed!).
    # Under Reg. § 1.1015-4 & § 1015(d)(6), transferee basis = max(sale_price, donor_basis) + gift_tax * (net_appreciation / gift_amount) [or net_app / fmv? Note: § 1015(d)(6) is gift tax paid * net appreciation in value of the gift / amount of the gift. Wait: to avoid ambiguity in gift_tax formula across textbooks, set gift_tax = 0 on numeric single-number items or make net appreciation of gift unambiguous when donor_basis == sale_price!].
    # Let's keep gift_tax = 0 on strict numeric items (testing pure Reg. § 1.1015-4 max(paid, donor_basis) vs Reg. § 1.1001-1(e) no-loss!) and test gift_tax in memo items!
    gift_tax = 0
    steps = [
        {"id": "seller_gain", "expr": f"max(0, {sale_price} - {donor_basis})"},
        {"id": "donee_basis", "expr": f"max({sale_price}, {donor_basis})"},
    ]
    return {
        "facts": {
            "donor_basis": usd(donor_basis),
            "sale_price": usd(sale_price),
            "fmv": usd(fmv),
            "target_q": "gain recognized by the parent on the transfer (enter 0 if no gain or loss is recognized)"
            if ask_seller
            else "child's unadjusted basis in the property immediately after the transfer (assuming for gain, no gift tax paid)",
        },
        "steps": steps,
        "answer": "@calc:seller_gain" if ask_seller else "@calc:donee_basis",
        "uses_tax_table": False,
        "required": ["26cfr:1.1001-1"] if ask_seller else ["26cfr:1.1015-4", "/us/usc/t26/s1015"],
        "allowed": ["/us/usc/t26/s1001", "/us/usc/t26/s1015", "/us/usc/t26/s267", "26cfr:1.1001-1", "26cfr:1.1015-4"],
    }


def _gen_installment_recapture(rng: random.Random) -> dict[str, Any]:
    orig_cost = rng.randrange(200_000, 600_000, 20_000)
    recapture_depr = rng.randrange(30_000, 140_000, 10_000)
    adj_basis = orig_cost - recapture_depr
    # Choose contract price so (contract_price - adj_basis - recapture_depr) / contract_price is an exact clean decimal or cents-rounded
    extra_gain = rng.randrange(60_000, 300_000, 20_000)
    sale_price = orig_cost + extra_gain
    down_payment = rng.randrange(40_000, sale_price // 2, 10_000)
    # Under § 453(i), all § 1245 depreciation recapture (`recapture_depr`) is recognized in the year of sale,
    # and adjusted basis for computing gross profit on the remaining installment payments increases by `recapture_depr` (to `orig_cost`).
    # Year-1 total gain = recapture_depr + down_payment * (extra_gain / sale_price).
    steps = [
        {"id": "rem_gross_profit", "expr": f"{sale_price} - ({adj_basis} + {recapture_depr})"},
        {"id": "inst_gain_y1", "expr": f"cents({down_payment} * @calc:rem_gross_profit / {sale_price})"},
        {"id": "total_y1_gain", "expr": f"cents({recapture_depr} + @calc:inst_gain_y1)"},
    ]
    return {
        "facts": {
            "orig_cost": usd(orig_cost),
            "depr": usd(recapture_depr),
            "adj_basis": usd(adj_basis),
            "sale_price": usd(sale_price),
            "down": usd(down_payment),
        },
        "steps": steps,
        "answer": "@calc:total_y1_gain",
        "uses_tax_table": False,
        "required": ["/us/usc/t26/s453", "/us/usc/t26/s1245"],
        "allowed": ["26cfr:15a.453-1", "/us/usc/t26/s1001", "/us/usc/t26/s1231"],
    }


def _gen_charitable_agi(rng: random.Random) -> dict[str, Any]:
    agi = rng.randrange(100_000, 400_000, 20_000)
    ltcg_prop = rng.randrange(20_000, int(agi * 0.55), 5_000)
    cash_prop = rng.randrange(15_000, int(agi * 0.45), 5_000)
    # Specifically frame contribution of appreciated LTCG stock (30% cap under § 170(b)(1)(C)(i), no 50%-basis election)
    # and non-cash ordinary-basis / 50%-limit property or specify pre-60% / explicit coordination:
    # Actually under current § 170(b)(1)(G) (extended permanently by Pub. L. 119-21!), cash to public charities has a 60% AGI limit,
    # and § 170(b)(1)(C)(i) caps 30% capital-gain property at min(30% AGI, 50% AGI - other 50% contributions? Wait: cash under (G) vs (A)!).
    # To make the question 100% unambiguous in current Title 26 text, ask solely for a donation of appreciated long-term capital-gain real property / stock (no cash) under § 170(b)(1)(C)(i) (30% of contribution base, without the § 170(b)(1)(C)(iii) reduced-amount election)!
    ltcg_prop = rng.randrange(int(agi * 0.15), int(agi * 0.65), 5_000)
    basis = max(5_000, ltcg_prop - rng.randrange(15_000, 80_000, 5_000))
    ask_carry = rng.random() < 0.4
    steps = [
        {"id": "cap30", "expr": f"cents({agi} * 0.30)"},
        {"id": "allowed", "expr": f"min({ltcg_prop}, @calc:cap30)"},
        {"id": "carry", "expr": f"max(0, {ltcg_prop} - @calc:allowed)"},
    ]
    return {
        "facts": {
            "agi": usd(agi),
            "fmv": usd(ltcg_prop),
            "basis": usd(basis),
            "target_q": "charitable contribution carryforward to the next tax year"
            if ask_carry
            else "maximum charitable contribution deduction allowed this year (assuming no § 170(b)(1)(C)(iii) basis election)",
        },
        "steps": steps,
        "answer": "@calc:carry" if ask_carry else "@calc:allowed",
        "uses_tax_table": False,
        "required": ["/us/usc/t26/s170"],
        "allowed": ["26cfr:1.170A-1", "26cfr:1.170A-8", "26cfr:1.170A-10"],
    }


def _gen_like_kind_boot(rng: random.Random) -> dict[str, Any]:
    rel_fmv = rng.randrange(500_000, 1_800_000, 50_000)
    rel_basis = rng.randrange(200_000, rel_fmv - 100_000, 25_000)
    old_debt = rng.randrange(150_000, 600_000, 25_000)
    new_debt = rng.randrange(50_000, 550_000, 25_000)
    # Balance the exchange with cash so FMV_rel - old_debt == FMV_rep - new_debt + cash_received - cash_paid
    net_equity = rel_fmv - old_debt
    rep_fmv = net_equity + new_debt
    # No extra cash changes hands; boot received is strictly net debt relief = max(0, old_debt - new_debt)!
    ask_basis = rng.random() < 0.45
    steps = [
        {"id": "realized", "expr": f"({rep_fmv} + {old_debt}) - ({rel_basis} + {new_debt})"},
        {"id": "net_boot", "expr": f"max(0, {old_debt} - {new_debt})"},
        {"id": "recognized", "expr": "min(max(0, @calc:realized), @calc:net_boot)"},
        {"id": "new_basis", "expr": f"{rel_basis} + {new_debt} - {old_debt} + @calc:recognized"},
    ]
    return {
        "facts": {
            "rel_fmv": usd(rel_fmv),
            "rel_basis": usd(rel_basis),
            "old_debt": usd(old_debt),
            "rep_fmv": usd(rep_fmv),
            "new_debt": usd(new_debt),
            "target_q": "taxpayer's basis in the replacement real property under § 1031(d)"
            if ask_basis
            else "gain recognized on the § 1031 exchange",
        },
        "steps": steps,
        "answer": "@calc:new_basis" if ask_basis else "@calc:recognized",
        "uses_tax_table": False,
        "required": ["/us/usc/t26/s1031"],
        "allowed": ["26cfr:1.1031(b)-1", "26cfr:1.1031(d)-2", "/us/usc/t26/s1001"],
    }


def _gen_niit(rng: random.Random) -> dict[str, Any]:
    status = rng.choice(list(STATUSES))
    wages = rng.randrange(140_000, 320_000, 5_000)
    nii = rng.randrange(15_000, 140_000, 2_500)
    steps = [
        {"id": "magi", "fn": "total", "args": {"values": [wages, nii]}},
        {
            "id": "n",
            "fn": "niit_tax",
            "args": {
                "magi": "@calc:magi",
                "net_investment_income": nii,
                "threshold": f"@tax:niit.threshold.{status}",
                "rate": "@tax:niit.rate",
            },
        },
    ]
    return {
        "facts": {"status": STATUSES[status], "wages": usd(wages), "nii": usd(nii)},
        "steps": steps,
        "answer": "@calc:n.tax",
        "uses_tax_table": True,
        "required": ["/us/usc/t26/s1411"],
        "allowed": ["26cfr:1.1411-1", "26cfr:1.1411-4", "/us/usc/t26/s61"],
    }


TOPICS_V3: dict[str, tuple[Any, list[str]]] = {
    "ordinary_tax": (
        _gen_ordinary_tax,
        [
            "Filing status: {status} ({age_clause}). W-2 wages are {wages} and taxable bank interest is {interest}, taking the standard deduction with no other income or adjustments. What is the regular federal income tax before credits?",
            "A taxpayer filing as {status} ({age_clause}) reports {wages} of wages and {interest} of taxable interest and claims the standard deduction. Compute regular federal income tax before credits.",
            "My return is {status} ({age_clause}) with {wages} on Form W-2, {interest} on Form 1099-INT, no adjustments, and the standard deduction. What regular income tax before credits is due?",
        ],
    ),
    "capital_loss": (
        _gen_capital_loss,
        [
            "Single filer with {wages} in wages, a net short-term {short}, a net long-term {long}, and no prior capital loss carryovers. What is the {target_q}?",
            "A single taxpayer earns {wages} in salary and realizes a net short-term {short} and a net long-term {long} (no prior carryovers). Compute the {target_q}.",
            "I file single with {wages} in W-2 wages, net short-term {short}, net long-term {long}, and zero carryover from prior years. Determine my {target_q}.",
        ],
    ),
    "home_sale": (
        _gen_home_sale,
        [
            "A taxpayer filing as {status} sells a home after owning it for {owned} months and using it as their principal residence for the first {used} months (voluntary move, no prior § 121 exclusion). Total realized gain is {gain}, and {depr_clause}. How much total gain is taxable?",
            "Filing status: {status}. Residence owned {owned} months, used as main home the first {used} months, sold after a voluntary move with no prior home-sale exclusion. Realized gain is {gain}; {depr_clause}. Compute the total taxable gain.",
            "I'm {status} and sold my house for a total realized gain of {gain} after owning it {owned} months and living there the first {used} months (moved voluntarily, never used § 121 before; {depr_clause}). What total gain must be included in taxable income?",
        ],
    ),
    "wash_sale": (
        _gen_wash_sale,
        [
            "A taxpayer sells {sold} shares of stock at a realized loss of {loss} and purchases {bought} shares of substantially identical stock {days} days later in a taxable brokerage account (no other trades). How much of the loss is disallowed under the wash-sale rule?",
            "Sold {sold} shares for a {loss} loss, then bought {bought} identical shares {days} days afterward in a taxable account. Compute the disallowed wash-sale loss.",
            "In my taxable account I took a {loss} loss selling {sold} shares and bought {bought} shares of the same stock {days} days later. What dollar amount of the loss is disallowed?",
        ],
    ),
    "fbar": (
        _gen_fbar,
        [
            "A U.S. citizen holds {count} foreign financial accounts whose maximum USD values during the calendar year were {balances}. Is an FBAR filing required? Answer yes or no.",
            "U.S. resident with {count} overseas bank accounts peaking at {balances} (converted to U.S. dollars) during the year. Must they file an FBAR? Answer yes or no.",
            "I am a U.S. person with {count} foreign bank accounts; their highest balances this year in USD were {balances}. Am I required to file FinCEN Form 114 (FBAR)? Answer yes or no.",
        ],
    ),
    "se_tax": (
        _gen_se_tax,
        [
            "A sole proprietor has {profit} of Schedule C net profit from self-employment and {w2_clause}. Compute the {target_q}.",
            "Schedule C net self-employment profit is {profit}, with {w2_clause}. What is the {target_q}?",
            "I earned {profit} in net Schedule C business profit this year and had {w2_clause}. Calculate my {target_q}.",
        ],
    ),
    "ltcg_stack": (
        _gen_ltcg_stack,
        [
            "A taxpayer filing as {status} (under 65, not blind) has {wages} of W-2 wages and {ltcg} of net long-term capital gain (no collectibles or § 1250 gain), claiming the standard deduction. Compute total regular federal income tax (ordinary tax plus preferential capital-gains tax) before credits or NIIT.",
            "Filing status: {status} (under 65, not blind). Wages: {wages}. Net long-term capital gain (0%/15%/20% category): {ltcg}. Standard deduction, no adjustments. What is the combined regular income tax before credits and NIIT?",
            "I file as {status} (under 65, not blind) with {wages} in salary and {ltcg} in regular long-term capital gains, taking the standard deduction. What is my total regular income tax before credits or NIIT?",
        ],
    ),
    "part_gift_sale": (
        _gen_part_gift_sale,
        [
            "A parent transfers investment land (fair market value {fmv}, parent's adjusted basis {donor_basis}) to their adult child for a cash payment of {sale_price}, intending a gift of the excess value (no gift tax paid). What is the {target_q}?",
            "Part-gift, part-sale between parent and child: property FMV is {fmv}, parent's adjusted basis is {donor_basis}, and the child pays {sale_price} (no gift tax paid). Compute the {target_q}.",
            "My parent sold me investment property worth {fmv} (parent's adjusted basis {donor_basis}) for {sale_price} as a bargain family transfer, with zero gift tax paid. Determine the {target_q}.",
        ],
    ),
    "installment_recapture": (
        _gen_installment_recapture,
        [
            "An individual sells business equipment (non-dealer eligible personal property) originally purchased for {orig_cost}, on which {depr} of § 1245 depreciation was claimed (adjusted basis {adj_basis}), to an unrelated buyer for {sale_price}. The buyer pays {down} cash in the year of sale and gives an installment note for the balance (adequate stated interest). What total gain (depreciation recapture plus installment gain) must the seller recognize in the year of sale?",
            "Installment sale of § 1245 business equipment to an unrelated buyer: original cost {orig_cost}, prior depreciation {depr}, adjusted basis {adj_basis}, contract price {sale_price}, year-of-sale payment {down} (adequate interest). Compute total gain recognized in the year of sale.",
            "I sold depreciable business machinery (cost {orig_cost}, prior § 1245 depreciation {depr}, adjusted basis {adj_basis}) to an unrelated party for {sale_price}, receiving {down} down this year and notes for the rest. How much total gain do I recognize in the year of sale?",
        ],
    ),
    "charitable_agi": (
        _gen_charitable_agi,
        [
            "An individual itemizer with {agi} of adjusted gross income (contribution base) donates long-term capital-gain investment land (FMV {fmv}, cost basis {basis}) to a § 170(b)(1)(A) public charity, making no other charitable gifts. What is the {target_q}?",
            "Taxpayer AGI / contribution base is {agi}. Sole charitable gift this year: appreciated long-term capital-gain stock/land (FMV {fmv}, basis {basis}) donated to a public charity. Compute the {target_q}.",
            "With an AGI of {agi} and no other donations, I contributed long-term appreciated capital-gain property worth {fmv} (basis {basis}) to a qualified public charity. Find my {target_q}.",
        ],
    ),
    "like_kind_boot": (
        _gen_like_kind_boot,
        [
            "In a qualifying § 1031 exchange of investment real estate between unrelated parties, the taxpayer transfers relinquished land (FMV {rel_fmv}, adjusted basis {rel_basis}, subject to a {old_debt} mortgage assumed by the counterparty) and receives replacement land (FMV {rep_fmv}, subject to a {new_debt} mortgage assumed by the taxpayer), with no cash paid or received. What is the {target_q}?",
            "Unrelated-party § 1031 real-estate exchange: relinquished realty has FMV {rel_fmv}, adjusted basis {rel_basis}, and mortgage relieved of {old_debt}; replacement realty has FMV {rep_fmv} and mortgage assumed of {new_debt} (zero cash). Compute the {target_q}.",
            "I exchanged investment real estate (FMV {rel_fmv}, basis {rel_basis}, {old_debt} mortgage relieved) for like-kind investment real estate (FMV {rep_fmv}, {new_debt} mortgage assumed) with an unrelated party and no cash boot. Determine the {target_q}.",
        ],
    ),
    "niit": (
        _gen_niit,
        [
            "A taxpayer filing as {status} has {wages} in W-2 wages and {nii} in net investment income (taxable interest and dividends), with no adjustments or foreign income. What is their Net Investment Income Tax under § 1411?",
            "Filing status: {status}. W-2 wages: {wages}. Net investment income: {nii}. No above-the-line deductions. Compute the § 1411 Net Investment Income Tax.",
            "I file as {status} with {wages} of salary and {nii} of net investment income and no adjustments to gross income. How much § 1411 Net Investment Income Tax do I owe?",
        ],
    ),
}


def _make_memo_item(rng: random.Random, idx: int, regime: str) -> dict[str, Any]:
    """Generate a multi-part open-ended scenario (`tools_memo` or `bare_memo`) with deterministic numeric checkpoints."""
    variant = idx % 4
    if variant == 0:
        # Part-gift / part-sale + § 1015(d)(6) gift tax on net appreciation + § 267 resale
        donor_basis = rng.randrange(200_000, 500_000, 20_000)
        paid = rng.randrange(150_000, donor_basis, 20_000)  # paid < donor_basis -> disallowed loss trap!
        fmv = donor_basis + rng.randrange(300_000, 700_000, 20_000)
        resale = fmv + rng.randrange(100_000, 300_000, 20_000)
        donee_basis = donor_basis  # max(paid, donor_basis) with 0 gift tax
        resale_gain = resale - donee_basis
        q = (
            f"In 2024, Parent transfers investment real estate (FMV {usd(fmv)}, Parent's adjusted basis {usd(donor_basis)}) "
            f"to adult Child for {usd(paid)} cash, intending a gift of the remaining value (no gift tax paid). "
            f"Eighteen months later in 2025, Child sells the property to an unrelated buyer for {usd(resale)}.\n"
            f"(1) How much gain or deductible loss does Parent recognize in 2024?\n"
            f"(2) What is Child's basis in the property after the 2024 transfer?\n"
            f"(3) How much gain does Child recognize on the 2025 sale?"
        )
        return {
            "id": f"train-{regime}-{idx:04d}",
            "split": "train",
            "topic": f"memo_part_gift_{regime}",
            "regime": regime,
            "question": q,
            "uses_tax_table": False,
            "checkpoints": [str(donee_basis), str(resale_gain)],
            "required_citations": ["/us/usc/t26/s1015", "26cfr:1.1015-4"],
            "allowed_citations": ["26cfr:1.1001-1", "/us/usc/t26/s1001", "/us/usc/t26/s267", "/us/usc/t26/s102", "/us/usc/t26/s1222"],
        }
    if variant == 1:
        # Mixed-use § 121 + § 1250 / § 1(h)(6) depreciation on principal residence
        cost = rng.randrange(300_000, 600_000, 25_000)
        depr = rng.randrange(20_000, 60_000, 5_000)
        sale = cost + rng.randrange(150_000, 230_000, 10_000)  # non-depr gain <= $250,000 fixed statutory § 121 cap!
        adj_basis = cost - depr
        realized = sale - adj_basis
        non_depr_gain = sale - cost  # <= 230,000, 100% excluded under § 121(a)/(b)(1)
        q = (
            f"In 2024, an unmarried taxpayer sells her principal residence (owned and lived in continuously for 6 years; "
            f"no prior § 121 exclusion) for {usd(sale)}. She originally purchased the home for {usd(cost)} and properly claimed "
            f"{usd(depr)} of post-1997 straight-line depreciation for an interior room used as a business office.\n"
            f"(1) What is her adjusted basis and total realized gain on the 2024 sale?\n"
            f"(2) How much gain is excluded under 26 U.S.C. § 121?\n"
            f"(3) How much gain remains taxable under § 121(d)(6), and how is it characterized?"
        )
        return {
            "id": f"train-{regime}-{idx:04d}",
            "split": "train",
            "topic": f"memo_home_depr_{regime}",
            "regime": regime,
            "question": q,
            "uses_tax_table": False,
            "checkpoints": [str(adj_basis), str(realized), str(non_depr_gain), str(depr)],
            "required_citations": ["/us/usc/t26/s121", "/us/usc/t26/s1016"],
            "allowed_citations": ["/us/usc/t26/s1001", "/us/usc/t26/s1012", "/us/usc/t26/s1250", "/us/usc/t26/s1", "26cfr:1.121-1"],
        }
    if variant == 2:
        # § 453(e) related-party installment sale + resale within 2 years + § 453(i) recapture
        cost = rng.randrange(300_000, 600_000, 50_000)
        depr = rng.randrange(50_000, 150_000, 25_000)
        adj_basis = cost - depr
        sale = cost + rng.randrange(200_000, 400_000, 50_000)
        down = sale // 5
        resale = sale + 100_000
        # Because child resells for >= contract price within 2 years, § 453(e) accelerates the remaining deferred installment gain!
        total_parent_gain = sale - adj_basis
        rem_profit = sale - cost
        y1_inst = cents(Decimal(down) * Decimal(rem_profit) / Decimal(sale))
        y1_total = cents(Decimal(depr) + y1_inst)
        child_gain = resale - sale
        q = (
            f"In 2023, Mother sells depreciable business equipment (original cost {usd(cost)}, prior § 1245 depreciation {usd(depr)}, "
            f"adjusted basis {usd(adj_basis)}) to her adult Son (not controlled entities under § 453(g)) for {usd(sale)}, "
            f"receiving {usd(down)} cash in 2023 and an installment note for the balance (adequate stated interest; no principal payments in 2024). "
            f"In 2024 (within 2 years), Son resells the equipment to an unrelated buyer for {usd(resale)} cash.\n"
            f"(1) How much total gain (including § 453(i) recapture) must Mother recognize in 2023?\n"
            f"(2) Under § 453(e), what are the tax consequences to Mother in 2024 upon Son's resale?\n"
            f"(3) What is Son's recognized gain on the 2024 resale?"
        )
        y1_str = str(int(y1_total)) if y1_total == int(y1_total) else f"{y1_total:.2f}"
        return {
            "id": f"train-{regime}-{idx:04d}",
            "split": "train",
            "topic": f"memo_installment_{regime}",
            "regime": regime,
            "question": q,
            "uses_tax_table": False,
            "checkpoints": [str(total_parent_gain), y1_str, str(child_gain)],
            "required_citations": ["/us/usc/t26/s453", "/us/usc/t26/s1245"],
            "allowed_citations": ["26cfr:15a.453-1", "/us/usc/t26/s267", "/us/usc/t26/s1001", "/us/usc/t26/s1012", "/us/usc/t26/s1231"],
        }
    # variant == 3: Substantial presence test (§ 7701(b)(3)) + residency starting date + FBAR
    days_curr = rng.randrange(190, 260, 5)
    acct1 = rng.randrange(6_000, 14_000, 500)
    acct2 = rng.randrange(5_500, 9_500, 500)
    agg = acct1 + acct2
    q = (
        f"Elena, a citizen of Country Z with no prior U.S. presence in 2022 or 2023, arrives in the United States on an L-1A visa "
        f"on April 1, 2024, and is physically present in the United States for {days_curr} days during 2024. "
        f"Throughout 2024 she maintains two bank accounts in Country Z with peak USD balances of {usd(acct1)} and {usd(acct2)}.\n"
        f"(1) Does Elena meet the substantial presence test in 2024 under 26 U.S.C. § 7701(b)(3), and can she claim the closer connection exception under § 7701(b)(3)(B)?\n"
        f"(2) What is her U.S. residency starting date under § 7701(b)(2)(A) (dual-status year)?\n"
        f"(3) What is her aggregate foreign account balance, and is she required to file an FBAR for 2024?"
    )
    return {
        "id": f"train-{regime}-{idx:04d}",
        "split": "train",
        "topic": f"memo_residency_fbar_{regime}",
        "regime": regime,
        "question": q,
        "uses_tax_table": False,
        "checkpoints": [str(days_curr), "April 1", str(agg)],
        "required_citations": ["/us/usc/t26/s7701", "/us/usc/t31/s5314"],
        "allowed_citations": ["31cfr:1010.350", "31cfr:1010.306", "26cfr:301.7701(b)-1", "26cfr:301.7701(b)-2", "/us/usc/t26/s871"],
    }


def make_items_v3(
    split: str,
    *,
    per_topic: int = 100,
    memo_tools_count: int = 300,
    memo_bare_count: int = 200,
    seed: int = 3,
) -> list[dict[str, Any]]:
    """Generate deterministic `train` or `test` items for `fedbot_v3`."""
    if split not in {"train", "test"}:
        raise ValueError(f"unknown split: {split}")
    rng = random.Random(f"v3:{split}:{seed}")
    items: list[dict[str, Any]] = []

    for topic, (gen_fn, phrasings) in TOPICS_V3.items():
        is_held_out = topic == HELD_OUT_V3_TOPIC
        if split == "train" and is_held_out:
            continue
        choices = range(len(phrasings))
        if not is_held_out:
            choices = choices[-1:] if split == "test" else choices[:-1]
        seen: set[str] = set()
        while len(seen) < per_topic:
            tpl_idx = rng.choice(choices)
            case = gen_fn(rng)
            q = phrasings[tpl_idx].format(**case["facts"])
            if q in seen:
                continue
            seen.add(q)
            items.append(
                {
                    "id": f"{split}-v3-{topic}-{len(seen):04d}",
                    "split": split,
                    "topic": topic,
                    "regime": "tools_numeric",
                    "template": f"{topic}:{tpl_idx}",
                    "question": q,
                    "uses_tax_table": bool(case["uses_tax_table"]),
                    "gold": {"steps": case["steps"], "answer": case["answer"]},
                    "required_citations": case["required"],
                    "allowed_citations": case["allowed"],
                }
            )

    if split == "train":
        for i in range(1, memo_tools_count + 1):
            items.append(_make_memo_item(rng, i, "tools_memo"))
        for i in range(1, memo_bare_count + 1):
            items.append(_make_memo_item(rng, 10_000 + i, "bare_memo"))

    return items


def build_v3_prompt_messages(item: dict[str, Any], table: TaxTable) -> list[dict[str, str]]:
    regime = item.get("regime", "tools_numeric")
    vals = "\n".join(f"@tax:{k}" for k in sorted(table.values))
    if regime == "bare_memo":
        return [
            {"role": "system", "content": BARE_MEMO_SYSTEM},
            {"role": "user", "content": item["question"]},
        ]
    sys_tpl = TOOLS_MEMO_SYSTEM if regime == "tools_memo" else TOOLS_NUMERIC_SYSTEM
    active_year = table.year if table and getattr(table, "year", None) else TAX_YEAR
    return [
        {"role": "system", "content": sys_tpl.format(tools=TOOL_SURFACE_DOCS, values=vals)},
        {"role": "user", "content": f"Tax year: {active_year}\n\n{item['question']}" if regime == "tools_numeric" else item["question"]},
    ]


_LATEX_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}")


def normalize_trajectory_messages(messages: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Ensure every assistant turn separates inline `<think>...</think>` into `reasoning_content` + clean `content`."""
    from .teacher import split_inline_text_thinking

    out: list[dict[str, Any]] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        if m.get("role") != "assistant":
            out.append(dict(m))
            continue
        vis, thk = split_inline_text_thinking(
            str(m.get("content") or ""),
            str(m.get("reasoning_content") or ""),
        )
        norm_m: dict[str, Any] = {k: v for k, v in m.items() if k not in {"content", "reasoning_content"}}
        norm_m["role"] = "assistant"
        norm_m["content"] = vis
        if thk:
            norm_m["reasoning_content"] = thk
        out.append(norm_m)
    return out


def _extract_boxed_value(text: str) -> Decimal | bool | str | None:
    m = FORMAT.fullmatch(text)
    if not m:
        return None
    boxes = BOXED.findall(m.group(4))
    if not boxes:
        return None
    raw = _LATEX_TEXT_WRAP_RE.sub(r"\1", boxes[0].strip())
    raw = raw.replace("{,}", ",").replace("\\$", "").replace("$", "").replace(",", "").strip()
    low = raw.lower().rstrip(".!")
    if low in {"yes", "true", "required"}:
        return True
    if low in {"no", "false", "not required"}:
        return False
    # Strip trailing text if any, or parse number
    m_num = re.fullmatch(r"-?\d+(?:\.\d+)?", raw)
    if m_num:
        return Decimal(raw)
    return low


def _gold_value(item: dict[str, Any], table: TaxTable) -> Any:
    gold = item["gold"]
    res = evaluate(gold["steps"], table)
    ans = str(gold["answer"]).strip()
    if ans.startswith("@calc:"):
        step, _, field = ans[6:].partition(".")
        val = res[step]
        return val[field] if field else val
    return Decimal(ans)


def _same_val(got: Any, want: Any) -> bool:
    if isinstance(got, Decimal) and isinstance(want, Decimal):
        return got.is_finite() and abs(got - want) <= TOLERANCE
    return type(got) is type(want) and got == want


def verify_v3_candidate(
    cand: dict[str, Any],
    item: dict[str, Any],
    t1: TaxTable,
    t2: TaxTable,
    index: set[str],
) -> str:
    """Verify a multi-turn or single-turn candidate trajectory for `fedbot_v3`.

    Returns `"ok"` or the exact rejection reason.
    """
    if request_errors([{"candidates": [cand]}]):
        return "request_failed"
    if cand.get("finishReason") != "stop":
        return "incomplete"

    text, thinking = split_thinking(cand)
    if not thinking:
        return "no_reasoning"
    if "```fb_ops" in text or "<fb_ops" in text:
        return "unclosed_tool_turn"
    if not FORMAT.fullmatch(text):
        return "format"

    # Normalize inline `<think>...</think>` across multi-turn messages and verify every assistant turn has both
    msgs = normalize_trajectory_messages(cand.get("messages"))
    asst_turns = [m for m in msgs if m.get("role") == "assistant"]
    if asst_turns and any(
        not str(m.get("content") or "").strip() or not str(m.get("reasoning_content") or "").strip()
        for m in asst_turns
    ):
        return "missing_turn_cot"
    # Guard against runaway CoT loops (> 28,000 chars on a single turn)
    if any(len(str(m.get("reasoning_content") or "")) > 28_000 for m in asst_turns) or len(thinking) > 28_000:
        return "cot_too_long"

    # Deterministic citation check: ZERO hallucinated Title 26/31 USC or CFR citations, plus required provisions hit!
    cited = citations(text)
    checked_cites = {c for c in cited if c.startswith(("/us/usc/t26/", "/us/usc/t31/", "26cfr:", "31cfr:"))}
    invalid = sorted(c for c in checked_cites if c not in index)
    if invalid:
        return "invalid_citation"
    req_cites = item.get("required_citations") or []
    for req in req_cites:
        if not any(c == req or c.startswith(req + "/") for c in checked_cites):
            return "missing_required_citation"

    regime = item.get("regime", "tools_numeric")
    if regime in {"tools_memo", "bare_memo"}:
        if regime == "tools_memo" and int(cand.get("toolCalls") or 0) < 1:
            return "no_tool_use"
        norm_vis = text.replace("{,}", "").replace(",", "")
        for cp in item.get("checkpoints") or []:
            if str(cp).replace(",", "") not in norm_vis:
                return "missing_checkpoint"
        return "ok"

    # `tools_numeric`: require >= 1 tool call, exact boxed answer on `t1`, AND dual-table replay on `t2`!
    if int(cand.get("toolCalls") or 0) < 1:
        return "no_tool_use"
    got_t1 = _extract_boxed_value(text)
    want_t1 = _gold_value(item, t1)
    if got_t1 is None or not _same_val(got_t1, want_t1):
        return "wrong_answer_t1"

    calc_steps = cand.get("calcSteps") or []
    if not calc_steps:
        return "missing_calc_steps"

    if item.get("uses_tax_table"):
        # Replay step-by-step (matching `execute_fb_ops` fault tolerance so earlier failed attempts recovered on
        # a later turn do not poison dual-table verification) and reject hardcoded `t1` table figures.
        res_t1: dict[str, Any] = {}
        res_t2: dict[str, Any] = {}
        valid_by_id: dict[str, dict[str, Any]] = {}
        for idx_st, st in enumerate(calc_steps):
            try:
                res_t1 = evaluate([st], t1, initial=res_t1, allow_overwrite=True)
                res_t2 = evaluate([st], t2, initial=res_t2, allow_overwrite=True)
                valid_by_id[str(st.get("id") or idx_st)] = st
            except (CalcError, ValueError):
                continue
        if not valid_by_id:
            return "bad_calc_replay"
        if hardcoded_values(json.dumps(list(valid_by_id.values())), item["question"], t1):
            return "hardcoded_value"
        # Find which calc step produced `want_t1` under `t1`, and verify that exact step produces `want_t2` under `t2`!
        want_t2 = _gold_value(item, t2)
        matched_dual = False
        for step_id, val1 in res_t1.items():
            if isinstance(val1, dict):
                for fk, fv1 in val1.items():
                    if _same_val(fv1, want_t1) and _same_val(res_t2[step_id].get(fk), want_t2):
                        matched_dual = True
                        break
            elif _same_val(val1, want_t1) and _same_val(res_t2[step_id], want_t2):
                matched_dual = True
                break
        if not matched_dual:
            return "failed_dual_table"

    return "ok"


def build_items_files(
    out_dir: Path = ITEMS_V3_DIR,
    *,
    train_per_topic: int = 105,
    test_per_topic: int = 40,
    memo_tools_count: int = 260,
    memo_bare_count: int = 185,
) -> dict[str, Any]:
    index = load_index(CLEAN)
    t1, t2 = synthetic_table_v3(1), synthetic_table_v3(2)
    train_items = make_items_v3(
        "train",
        per_topic=train_per_topic,
        memo_tools_count=memo_tools_count,
        memo_bare_count=memo_bare_count,
        seed=3,
    )
    test_items = make_items_v3("test", per_topic=test_per_topic, memo_tools_count=0, memo_bare_count=0, seed=3)

    # Verify every single gold DAG and required citation against `data/clean` + dual tables before writing!
    for it in [*train_items, *test_items]:
        cites = {*it["required_citations"], *it.get("allowed_citations", ())}
        missing = cites - index
        if missing:
            raise ValueError(f"Item {it['id']} references provisions missing from clean corpus: {sorted(missing)}")
        if it.get("gold"):
            _ = _gold_value(it, t1)
            _ = _gold_value(it, t2)

    write_jsonl(out_dir / "train.jsonl", train_items)
    write_jsonl(out_dir / "test.jsonl", test_items)
    return {
        "train_count": len(train_items),
        "test_count": len(test_items),
        "held_out_topic": HELD_OUT_V3_TOPIC,
        "train_regimes": dict(Counter(i["regime"] for i in train_items)),
        "test_topics": dict(Counter(i["topic"] for i in test_items)),
        "dir": str(out_dir),
    }


def prepare_teacher_v3(run_dir: Path, questions: int = 0, items_dir: Path = ITEMS_V3_DIR) -> dict[str, Any]:
    train_file = items_dir / "train.jsonl"
    if not train_file.is_file():
        build_items_files(items_dir)
    all_train = read_jsonl(train_file)
    if questions > 0 and questions < len(all_train):
        # Stratified subsample across topics/regimes
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in all_train:
            buckets[it["topic"]].append(it)
        picked: list[dict[str, Any]] = []
        r_idx = 0
        while len(picked) < questions:
            progressed = False
            for k in sorted(buckets):
                if r_idx < len(buckets[k]) and len(picked) < questions:
                    picked.append(buckets[k][r_idx])
                    progressed = True
            if not progressed:
                break
            r_idx += 1
        all_train = picked

    t1 = synthetic_table_v3(1)
    prompts = [
        {
            "seedId": it["id"],
            "regime": it["regime"],
            "temperature": 0.4,
            "reasoning_effort": "low",
            "messages": build_v3_prompt_messages(it, t1),
        }
        for it in all_train
    ]
    write_jsonl(run_dir / "prompts.jsonl", prompts)
    return {
        "prompts": len(prompts),
        "regimes": dict(Counter(p["regime"] for p in prompts)),
        "path": str(run_dir / "prompts.jsonl"),
    }


def grade_teacher_v3(run_dir: Path, items_dir: Path = ITEMS_V3_DIR) -> dict[str, Any]:
    items = {i["id"]: i for i in read_jsonl(items_dir / "train.jsonl")}
    index = load_index(CLEAN)
    t1, t2 = synthetic_table_v3(1), synthetic_table_v3(2)
    reasons: Counter[str] = Counter()
    by_regime: dict[str, Counter[str]] = defaultdict(Counter)
    by_topic_ok: Counter[str] = Counter()
    sft_rows: list[dict[str, Any]] = []

    # Merge candidates across primary replies/ckpt AND any `--only-missing` top-up files (`replies_topup*.jsonl`)!
    reply_sources: list[Path] = []
    for base_f in (run_dir / "replies.jsonl", run_dir / "replies.ckpt.jsonl"):
        if base_f.is_file():
            reply_sources.append(base_f)
            break
    for extra_f in sorted(run_dir.glob("replies_topup*.jsonl")):
        if extra_f.is_file():
            reply_sources.append(extra_f)

    cands_by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src_f in reply_sources:
        for reply in read_jsonl(src_f):
            cands_by_sid[reply["seedId"]].extend(reply.get("candidates") or [])

    def _cand_rank(c: dict[str, Any]) -> tuple[int, int, int]:
        msgs_c = c.get("messages") or []
        err_turns = sum(
            1
            for m in msgs_c
            if m.get("role") == "user" and ('"errors":' in str(m.get("content", "")) or '"error":' in str(m.get("content", "")))
        )
        rem_turns = sum(
            1
            for m in msgs_c
            if m.get("role") == "user" and "reached the tool-step budget" in str(m.get("content", ""))
        )
        chars = sum(
            len(str(m.get("content") or "")) + len(str(m.get("reasoning_content") or ""))
            for m in msgs_c
        )
        return (err_turns, rem_turns, chars)

    for sid, cands in cands_by_sid.items():
        if sid not in items:
            continue
        item = items[sid]
        regime = item.get("regime", "tools_numeric")
        good: list[dict[str, Any]] = []
        for cand in cands:
            verdict = verify_v3_candidate(cand, item, t1, t2, index)
            reasons[verdict] += 1
            by_regime[regime][verdict] += 1
            if verdict == "ok":
                good.append(cand)
        if good:
            # Prefer zero-error, self-stopping (no budget reminder), concise trajectories.
            best = min(good, key=_cand_rank)
            msgs = normalize_trajectory_messages(best.get("messages"))
            if not msgs:
                txt, thk = split_thinking(best)
                msgs = [*build_v3_prompt_messages(item, t1), {"role": "assistant", "content": txt, "reasoning_content": thk}]
            by_topic_ok[item["topic"]] += 1
            sft_rows.append(
                {
                    "id": item["id"],
                    "source": f"{run_dir.name}:verified_rollout",
                    "tags": ["fedbot", run_dir.name, f"topic:{item['topic']}", f"regime:{regime}"],
                    "messages": msgs,
                }
            )

    write_jsonl(run_dir / "sft.jsonl", sft_rows)
    tot = sum(reasons.values())
    report = {
        "questions": len(items),
        "evaluated_replies": tot,
        "reply_pass_rate": round(reasons["ok"] / tot, 3) if tot else 0.0,
        "verified_sft_rows": len(sft_rows),
        "by_topic_verified": dict(sorted(by_topic_ok.items())),
        "reasons": dict(reasons),
        "by_regime": {k: dict(v) for k, v in sorted(by_regime.items())},
        "sft_path": str(run_dir / "sft.jsonl"),
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def prepare_eval_v3(eval_dir: Path, limit: int = 0, items_dir: Path = ITEMS_V3_DIR) -> dict[str, Any]:
    test_file = items_dir / "test.jsonl"
    if not test_file.is_file():
        build_items_files(items_dir)
    items = read_jsonl(test_file)
    if limit > 0 and limit < len(items):
        by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_topic[it["topic"]].append(it)
        each = max(1, limit // len(by_topic))
        items = [it for rows in by_topic.values() for it in rows[:each]]
    t1 = synthetic_table_v3(1)
    prompts = [
        {
            "seedId": it["id"],
            "regime": it["regime"],
            "temperature": 0.0,
            "reasoning_effort": "xhigh",
            "messages": build_v3_prompt_messages(it, t1),
        }
        for it in items
    ]
    write_jsonl(eval_dir / "prompts.jsonl", prompts)
    return {"prompts": len(prompts), "held_out_topic": HELD_OUT_V3_TOPIC, "path": str(eval_dir / "prompts.jsonl")}


def grade_eval_v3(eval_dir: Path, tag: str, *, baseline_tag: str = "", items_dir: Path = ITEMS_V3_DIR) -> dict[str, Any]:
    from .eval import paired_delta

    items = {i["id"]: i for i in read_jsonl(items_dir / "test.jsonl")}
    replies = read_jsonl(eval_dir / f"replies_{tag}.jsonl")
    index = load_index(CLEAN)
    t1, t2 = synthetic_table_v3(1), synthetic_table_v3(2)

    totals: Counter[str] = Counter()
    by_topic: dict[str, Counter[str]] = defaultdict(Counter)
    reasons: Counter[str] = Counter()
    outcomes: dict[str, bool] = {}

    for row in replies:
        sid = row["seedId"]
        item = items[sid]
        cand = (row.get("candidates") or [{}])[0]
        verdict = verify_v3_candidate(cand, item, t1, t2, index)
        reasons[verdict] += 1
        passed = verdict == "ok"
        outcomes[sid] = passed

        vis, _ = split_thinking(cand)
        cited = citations(vis) if vis else set()
        checked = {c for c in cited if c.startswith(("/us/usc/t26/", "/us/usc/t31/", "26cfr:", "31cfr:"))}
        has_inv = bool(checked - index)

        for b in (totals, by_topic[item["topic"]]):
            b["n"] += 1
            b["strict_pass"] += int(passed)
            b["invalid_cite_items"] += int(has_inv)
            b["turns"] += int(cand.get("turns") or 1)
            b["tools"] += int(cand.get("toolCalls") or 0)

    def _rates(c: Counter[str]) -> dict[str, Any]:
        n = max(1, c["n"])
        return {
            "n": c["n"],
            "strict_pass_pct": round(c["strict_pass"] / n * 100, 2),
            "invalid_cite_pct": round(c["invalid_cite_items"] / n * 100, 2),
            "mean_turns": round(c["turns"] / n, 2),
            "mean_tool_calls": round(c["tools"] / n, 2),
        }

    report: dict[str, Any] = {
        "tag": tag,
        "overall": _rates(totals),
        "reasons": dict(reasons),
        "by_topic": {t: _rates(c) for t, c in sorted(by_topic.items())},
        "outcomes": outcomes,
    }
    if baseline_tag:
        base_p = eval_dir / f"report_{baseline_tag}.json"
        if base_p.is_file():
            base_obj = json.loads(base_p.read_text(encoding="utf-8"))
            report["vs_baseline"] = {"baseline": baseline_tag, **paired_delta(base_obj.get("outcomes") or {}, outcomes)}

    (eval_dir / f"report_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in report.items() if k != "outcomes"}


def main() -> int:
    from .harness import run_agentic_batch

    ap = argparse.ArgumentParser(prog="python -m taxkit.v3")
    sub = ap.add_subparsers(dest="command", required=True)

    p_it = sub.add_parser("items", help="Generate data/items_v3/{train,test}.jsonl")
    p_it.add_argument("--dir", type=Path, default=ITEMS_V3_DIR)
    p_it.add_argument("--train-per-topic", type=int, default=105)
    p_it.add_argument("--test-per-topic", type=int, default=40)

    p_prep = sub.add_parser("prepare", help="Prepare teacher prompts under data/teacher/<name>/prompts.jsonl")
    p_prep.add_argument("--name", default="v3_tools")
    p_prep.add_argument("--questions", type=int, default=0)

    p_run = sub.add_parser("run", help="Run multi-turn teacher/on-policy rollouts with local fb_ops execution")
    p_run.add_argument("--name", default="v3_tools")
    p_run.add_argument("--model", default=TEACHER_MODEL, help="Teacher model (or meta-models/Muse-Glimmer-1.5-30B on 1xb200 for fast on-policy RFT)")
    p_run.add_argument("--lora", default="", help="Optional LoRA/merged adapter (e.g. muse_glimmer_30b_bf_ops_v3)")
    p_run.add_argument("--gpu", default="", help="GPU preset (auto: 4xb200 for DeepSeek-V4.1, 1xb200 for Muse-Glimmer)")
    p_run.add_argument("--effort", default="", help="Reasoning effort override (auto: low=50 for DeepSeek-V4.1, xhigh=512 for Muse-Glimmer)")
    p_run.add_argument("--samples", type=int, default=2)
    p_run.add_argument("--concurrency", type=int, default=0, help="Concurrent episodes (auto: 48 on 4xb200, 24 on 1xb200)")
    p_run.add_argument("--max-turns", type=int, default=6)
    p_run.add_argument("--max-tokens", type=int, default=12288)
    p_run.add_argument("--only-missing", action="store_true", help="Roll out ONLY items not yet verified in sft.jsonl into replies_topup.jsonl")
    p_run.add_argument("--max-usd", type=float, required=True)
    p_run.add_argument("--fresh", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    p_grd = sub.add_parser("grade", help="Deterministically verify teacher rollouts -> data/teacher/<name>/sft.jsonl")
    p_grd.add_argument("--name", default="v3_tools")

    p_eprep = sub.add_parser("eval-prepare", help="Prepare held-out v3 test480 prompts")
    p_eprep.add_argument("--name", default="test480_v3")
    p_eprep.add_argument("--limit", type=int, default=0)

    p_erun = sub.add_parser("eval-run", help="Run Glimmer candidate on held-out v3 test480 with fb_ops tools")
    p_erun.add_argument("--name", default="test480_v3")
    p_erun.add_argument("--tag", required=True)
    p_erun.add_argument("--model", default=DEFAULT_MODEL)
    p_erun.add_argument("--lora", default="")
    p_erun.add_argument("--gpu", default=DEFAULT_GPU)
    p_erun.add_argument("--concurrency", type=int, default=24)
    p_erun.add_argument("--max-turns", type=int, default=6)
    p_erun.add_argument("--max-tokens", type=int, default=16384)
    p_erun.add_argument("--max-usd", type=float, required=True)
    p_erun.add_argument("--fresh", action="store_true")
    p_erun.add_argument("--dry-run", action="store_true")

    p_egrd = sub.add_parser("eval-grade", help="Grade held-out v3 test480 replies")
    p_egrd.add_argument("--name", default="test480_v3")
    p_egrd.add_argument("--tag", required=True)
    p_egrd.add_argument("--baseline", default="")

    args = ap.parse_args()
    if args.command == "items":
        print(
            json.dumps(
                build_items_files(args.dir, train_per_topic=args.train_per_topic, test_per_topic=args.test_per_topic),
                indent=2,
            )
        )
        return 0
    if args.command == "prepare":
        print(json.dumps(prepare_teacher_v3(RUNS / args.name, args.questions), indent=2))
        return 0
    if args.command == "run":
        run_dir = RUNS / args.name
        t1 = synthetic_table_v3(1)
        train_items = read_jsonl(ITEMS_V3_DIR / "train.jsonl")
        items_by_id = {i["id"]: i for i in train_items}
        is_glimmer = "glimmer" in args.model.lower()
        eff_gpu = args.gpu or (DEFAULT_GPU if is_glimmer else TEACHER_GPU)
        eff_conc = args.concurrency if args.concurrency > 0 else (24 if "1x" in eff_gpu.lower() or eff_gpu.lower() in {"b200", "h200", "h100"} else 48)

        prompts_file = run_dir / "prompts.jsonl"
        replies_file = run_dir / "replies.jsonl"
        if args.only_missing:
            sft_file = run_dir / "sft.jsonl"
            verified_ids = {r["id"] for r in read_jsonl(sft_file)} if sft_file.is_file() else set()
            missing_items = [it for it in train_items if it["id"] not in verified_ids]
            if not missing_items:
                print("All 1,600 training items are already verified in sft.jsonl!", flush=True)
                return 0
            prompts_file = run_dir / "prompts_missing.jsonl"
            suffix = f"_{args.lora}" if args.lora else ""
            replies_file = run_dir / f"replies_topup{suffix}.jsonl"
            write_jsonl(
                prompts_file,
                [
                    {
                        "seedId": it["id"],
                        "regime": it["regime"],
                        "temperature": 0.4,
                        "reasoning_effort": "xhigh" if is_glimmer else "low",
                        "messages": build_v3_prompt_messages(it, t1),
                    }
                    for it in missing_items
                ],
            )
            print(f"Prepared {len(missing_items)} unverified items -> {prompts_file} (out -> {replies_file})", flush=True)

        return run_agentic_batch(
            prompts_file,
            replies_file,
            model=args.model,
            lora=args.lora,
            gpu=eff_gpu,
            effort=args.effort,
            max_usd=args.max_usd,
            samples=args.samples,
            concurrency=eff_conc,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            repetition_penalty=1.03 if is_glimmer else None,
            table_resolver=lambda sid: (t1 if items_by_id.get(sid, {}).get("regime") != "bare_memo" else None),
            corpus=default_corpus(),
            fresh=args.fresh,
            dry_run=args.dry_run,
        )
    if args.command == "grade":
        print(json.dumps(grade_teacher_v3(RUNS / args.name), indent=2))
        return 0
    if args.command == "eval-prepare":
        print(json.dumps(prepare_eval_v3(Path("data/eval") / args.name, args.limit), indent=2))
        return 0
    if args.command == "eval-run":
        eval_dir = Path("data/eval") / args.name
        t1 = synthetic_table_v3(1)
        return run_agentic_batch(
            eval_dir / "prompts.jsonl",
            eval_dir / f"replies_{args.tag}.jsonl",
            model=args.model,
            lora=args.lora,
            gpu=args.gpu,
            max_usd=args.max_usd,
            samples=1,
            concurrency=args.concurrency,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            repetition_penalty=1.03,
            table_resolver=lambda _sid: t1,
            corpus=default_corpus(),
            fresh=args.fresh,
            dry_run=args.dry_run,
        )
    if args.command == "eval-grade":
        print(json.dumps(grade_eval_v3(Path("data/eval") / args.name, args.tag, baseline_tag=args.baseline), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""Unified multi-track tax evaluation dataset generator, IRS SOI marginal sampler, and statistical grader.

Builds a hybrid JSONL benchmark (`data/eval/hybrid_tax_eval/hybrid_tax_eval.jsonl`) and evaluation harness
spanning three complementary tracks and three statistical dimensions:

  - Track 1 (`1_unstructured_form_prep`):
      * Official IRS VITA/TCE Form 6744 PDF unstructured taxpayer scenarios (`fetch_irs_form_6744`,
        `parse_track1_vita_scenarios`), paired with optional Link & Learn answer keys.
      * SOI-stratified & statutory cliff-boundary synthetic households with exact 2025 Form 1040 line-item,
        credit, and multi-label form-routing ground truth (`generate_soi_households`,
        `generate_cliff_households`), plus paired +$100 wage perturbations for EMTR jump scoring.
  - Track 2 (`2_statutory_calculation`):
      * Deterministic statutory input/output pairs mined from PolicyEngine US IRS YAML unit tests
        (`fetch_track2_policyengine_yaml`, plus optional streaming GitHub tarball extractor).

Statistical & Structural Evaluation Dimensions (`grade_hybrid_eval`):
  A. Empirical Benefit Take-Up & Distribution Drift vs. IRS Statistics of Income (SOI) priors
     (per-AGI-bracket take-up calibration, 1D Wasserstein-1 distance, and smoothed KL / JS divergence).
  B. Cliff & Phase-Out Boundary Accuracy (Brier score within +/-5% of statutory thresholds and paired
     +$100 wage Effective Marginal Tax Rate (EMTR) error).
  C. Form-Routing Confusion Matrix (Exact-match form set accuracy, multi-label precision/recall/F1, and
     line-item dollar accuracy conditioned on exact form routing to isolate arithmetic from routing errors).

Usage (from `fedbot/`):
    python -X utf8 -m taxkit.eval_gen build
    python -X utf8 -m taxkit.eval_gen build --fetch-vita --fetch-soi --download-pe
    python -X utf8 -m taxkit.eval_gen prepare --mode tools
    python -X utf8 -m taxkit.eval_gen run --tag stock_tools --mode tools --max-usd 5
    python -X utf8 -m taxkit.eval_gen grade --tag stock_tools
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .calc import (
    ZERO,
    ONE,
    capital_gains,
    cents,
    income_tax,
    niit_tax,
    self_employment_tax,
    stacked_ltcg_tax,
    standard_deduction,
)
from .eval import DEFAULT_GPU, DEFAULT_MODEL, GPU_USD_PER_HOUR
from .grade import FORMAT, TOLERANCE, citations, load_index
from .taxbench import paired_score_delta
from .teacher import (
    BAFFLE,
    modal_python,
    read_jsonl,
    request_errors,
    run_capped,
    split_thinking,
    stop_app,
    write_jsonl,
)
from .tools import TOOL_SURFACE_DOCS
from .values import TaxTable, load_table

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = Path("data/eval/hybrid_tax_eval")
IRS_FORM_6744_URL = "https://www.irs.gov/pub/irs-pdf/f6744.pdf"
IRS_SOI_ZIP_URLS = (
    "https://www.irs.gov/pub/irs-soi/22zpallagi.csv",
    "https://www.irs.gov/pub/irs-soi/21zpallagi.csv",
    "https://www.irs.gov/pub/irs-soi/23zpallagi.csv",
)
POLICYENGINE_TARBALL_URL = "https://codeload.github.com/PolicyEngine/policyengine-us/tar.gz/refs/heads/main"
POLICYENGINE_IRS_SUBPATH = "policyengine_us/tests/policy/baseline/gov/irs"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (FedBot-TaxEvalBuilder/1.0; Research)"}

AGI_STUB_BOUNDS: dict[int, tuple[int, int]] = {
    1: (4_000, 24_950),
    2: (25_000, 49_950),
    3: (50_000, 74_950),
    4: (75_000, 99_950),
    5: (100_000, 199_900),
    6: (200_000, 680_000),
}
AGI_STUB_LABELS: dict[int, str] = {
    1: "$1-$25k",
    2: "$25k-$50k",
    3: "$50k-$75k",
    4: "$75k-$100k",
    5: "$100k-$200k",
    6: "$200k+",
}

# Sourced national IRS SOI empirical marginals across AGI brackets (Historic Table 2 / All-AGI ZIP aggregates).
# Used automatically for offline reproducible builds when no live SOI CSV is passed, and replaced/refined when
# `fetch_irs_soi_csv` or `--soi-csv` loads raw IRS SOI micro-aggregate tables.
NATIONAL_SOI_BASELINE: dict[int, dict[str, float]] = {
    1: {
        "agi_stub": 1,
        "n_returns": 44_850_000.0,
        "share_of_returns": 0.278,
        "p_single": 0.71,
        "p_mfj": 0.12,
        "p_hoh": 0.17,
        "p_w2": 0.74,
        "p_schedule_c": 0.18,
        "p_itemized": 0.02,
        "p_eitc": 0.34,
        "p_ctc": 0.16,
        "p_savers": 0.07,
        "p_cap_gains": 0.07,
        "mean_w2": 13_400.0,
        "mean_schedule_c": 8_200.0,
        "mean_itemized": 18_500.0,
        "mean_eitc": 2_480.0,
        "mean_ctc": 1_540.0,
    },
    2: {
        "agi_stub": 2,
        "n_returns": 37_400_000.0,
        "share_of_returns": 0.232,
        "p_single": 0.56,
        "p_mfj": 0.23,
        "p_hoh": 0.21,
        "p_w2": 0.85,
        "p_schedule_c": 0.16,
        "p_itemized": 0.04,
        "p_eitc": 0.21,
        "p_ctc": 0.29,
        "p_savers": 0.09,
        "p_cap_gains": 0.10,
        "mean_w2": 34_800.0,
        "mean_schedule_c": 14_600.0,
        "mean_itemized": 21_400.0,
        "mean_eitc": 2_190.0,
        "mean_ctc": 2_420.0,
    },
    3: {
        "agi_stub": 3,
        "n_returns": 22_900_000.0,
        "share_of_returns": 0.142,
        "p_single": 0.48,
        "p_mfj": 0.37,
        "p_hoh": 0.15,
        "p_w2": 0.86,
        "p_schedule_c": 0.16,
        "p_itemized": 0.07,
        "p_eitc": 0.03,
        "p_ctc": 0.31,
        "p_savers": 0.05,
        "p_cap_gains": 0.15,
        "mean_w2": 57_600.0,
        "mean_schedule_c": 19_800.0,
        "mean_itemized": 24_900.0,
        "mean_eitc": 910.0,
        "mean_ctc": 2_890.0,
    },
    4: {
        "agi_stub": 4,
        "n_returns": 15_150_000.0,
        "share_of_returns": 0.094,
        "p_single": 0.36,
        "p_mfj": 0.54,
        "p_hoh": 0.10,
        "p_w2": 0.87,
        "p_schedule_c": 0.17,
        "p_itemized": 0.10,
        "p_eitc": 0.00,
        "p_ctc": 0.36,
        "p_savers": 0.01,
        "p_cap_gains": 0.20,
        "mean_w2": 79_400.0,
        "mean_schedule_c": 24_500.0,
        "mean_itemized": 27_800.0,
        "mean_eitc": 0.0,
        "mean_ctc": 3_350.0,
    },
    5: {
        "agi_stub": 5,
        "n_returns": 26_900_000.0,
        "share_of_returns": 0.167,
        "p_single": 0.22,
        "p_mfj": 0.72,
        "p_hoh": 0.06,
        "p_w2": 0.89,
        "p_schedule_c": 0.19,
        "p_itemized": 0.18,
        "p_eitc": 0.00,
        "p_ctc": 0.43,
        "p_savers": 0.00,
        "p_cap_gains": 0.31,
        "mean_w2": 128_500.0,
        "mean_schedule_c": 38_400.0,
        "mean_itemized": 35_200.0,
        "mean_eitc": 0.0,
        "mean_ctc": 3_780.0,
    },
    6: {
        "agi_stub": 6,
        "n_returns": 14_050_000.0,
        "share_of_returns": 0.087,
        "p_single": 0.17,
        "p_mfj": 0.80,
        "p_hoh": 0.03,
        "p_w2": 0.88,
        "p_schedule_c": 0.25,
        "p_itemized": 0.44,
        "p_eitc": 0.00,
        "p_ctc": 0.34,
        "p_savers": 0.00,
        "p_cap_gains": 0.58,
        "mean_w2": 315_000.0,
        "mean_schedule_c": 96_000.0,
        "mean_itemized": 68_500.0,
        "mean_eitc": 0.0,
        "mean_ctc": 3_520.0,
    },
}

CANONICAL_FORMS = (
    "Form 1040",
    "Schedule 1",
    "Schedule 2",
    "Schedule 3",
    "Schedule A",
    "Schedule B",
    "Schedule C",
    "Schedule D",
    "Schedule SE",
    "Schedule EIC",
    "Schedule 8812",
    "Form 8880",
    "Form 8960",
    "Form 8995",
    "FinCEN Form 114",
)

_FORM_ALIASES: dict[str, str] = {
    "1040": "Form 1040",
    "form 1040": "Form 1040",
    "f1040": "Form 1040",
    "schedule 1": "Schedule 1",
    "sched 1": "Schedule 1",
    "sch 1": "Schedule 1",
    "schedule 2": "Schedule 2",
    "sched 2": "Schedule 2",
    "sch 2": "Schedule 2",
    "schedule 3": "Schedule 3",
    "sched 3": "Schedule 3",
    "sch 3": "Schedule 3",
    "schedule a": "Schedule A",
    "sched a": "Schedule A",
    "sch a": "Schedule A",
    "schedule b": "Schedule B",
    "sched b": "Schedule B",
    "sch b": "Schedule B",
    "schedule c": "Schedule C",
    "sched c": "Schedule C",
    "sch c": "Schedule C",
    "schedule d": "Schedule D",
    "sched d": "Schedule D",
    "sch d": "Schedule D",
    "schedule se": "Schedule SE",
    "sched se": "Schedule SE",
    "sch se": "Schedule SE",
    "schedule eic": "Schedule EIC",
    "sched eic": "Schedule EIC",
    "sch eic": "Schedule EIC",
    "schedule eitc": "Schedule EIC",
    "form eic": "Schedule EIC",
    "schedule 8812": "Schedule 8812",
    "sched 8812": "Schedule 8812",
    "sch 8812": "Schedule 8812",
    "form 8812": "Schedule 8812",
    "8812": "Schedule 8812",
    "form 8880": "Form 8880",
    "8880": "Form 8880",
    "form 8960": "Form 8960",
    "8960": "Form 8960",
    "form 8995": "Form 8995",
    "8995": "Form 8995",
    "form 8995-a": "Form 8995",
    "fincen form 114": "FinCEN Form 114",
    "fincen 114": "FinCEN Form 114",
    "fbar": "FinCEN Form 114",
}

# 2025 Rev. Proc. 2024-40 & Pub. L. 119-21 parameters extending `data/values/2025.json` for full-return simulation.
EXTRA_2025_VALUES: dict[str, Any] = {
    "ctc.max_per_child": Decimal("2200"),
    "ctc.refundable_max_per_child": Decimal("1700"),
    "ctc.actc_earned_threshold": Decimal("2500"),
    "ctc.actc_rate": Decimal("0.15"),
    "ctc.threshold.single": Decimal("200000"),
    "ctc.threshold.hoh": Decimal("200000"),
    "ctc.threshold.mfj": Decimal("400000"),
    "salt.cap": Decimal("40000"),
    "salt.floor": Decimal("10000"),
    "salt.threshold": Decimal("500000"),
    "salt.phasedown_rate": Decimal("0.30"),
    "medical.agi_floor_rate": Decimal("0.075"),
    "charity.cash_agi_rate": Decimal("0.60"),
    "qbi.phase_range.single": Decimal("75000"),
    "qbi.phase_range.hoh": Decimal("75000"),
    "qbi.phase_range.mfj": Decimal("150000"),
    "savers.max_contrib": Decimal("2000"),
    "savers.tier50.single": Decimal("23750"),
    "savers.tier20.single": Decimal("25500"),
    "savers.tier10.single": Decimal("39500"),
    "savers.tier50.hoh": Decimal("35625"),
    "savers.tier20.hoh": Decimal("38250"),
    "savers.tier10.hoh": Decimal("59250"),
    "savers.tier50.mfj": Decimal("47500"),
    "savers.tier20.mfj": Decimal("51000"),
    "savers.tier10.mfj": Decimal("79000"),
    "eitc.disqualified_income_limit": Decimal("11950"),
    "eitc.earned_income_cap.0": Decimal("8490"),
    "eitc.earned_income_cap.1": Decimal("12730"),
    "eitc.earned_income_cap.2": Decimal("17880"),
    "eitc.earned_income_cap.3": Decimal("17880"),
    "eitc.max_credit.0": Decimal("649"),
    "eitc.max_credit.1": Decimal("4328"),
    "eitc.max_credit.2": Decimal("7152"),
    "eitc.max_credit.3": Decimal("8046"),
    "eitc.credit_rate.0": Decimal("0.0765"),
    "eitc.credit_rate.1": Decimal("0.34"),
    "eitc.credit_rate.2": Decimal("0.40"),
    "eitc.credit_rate.3": Decimal("0.45"),
    "eitc.phaseout_rate.0": Decimal("0.0765"),
    "eitc.phaseout_rate.1": Decimal("0.1598"),
    "eitc.phaseout_rate.2": Decimal("0.2106"),
    "eitc.phaseout_rate.3": Decimal("0.2106"),
    "eitc.phaseout_start.single.0": Decimal("10620"),
    "eitc.phaseout_start.single.1": Decimal("23350"),
    "eitc.phaseout_start.single.2": Decimal("23350"),
    "eitc.phaseout_start.single.3": Decimal("23350"),
    "eitc.phaseout_start.hoh.0": Decimal("10620"),
    "eitc.phaseout_start.hoh.1": Decimal("23350"),
    "eitc.phaseout_start.hoh.2": Decimal("23350"),
    "eitc.phaseout_start.hoh.3": Decimal("23350"),
    "eitc.phaseout_start.mfj.0": Decimal("17730"),
    "eitc.phaseout_start.mfj.1": Decimal("30470"),
    "eitc.phaseout_start.mfj.2": Decimal("30470"),
    "eitc.phaseout_start.mfj.3": Decimal("30470"),
}

TRACK1_FORM_ROUTING_RULES = """\
Form-trigger rules (2025 Form 1040 package):
- Always include "Form 1040".
- Include "Schedule B" iff taxable interest > $1,500 OR ordinary dividends > $1,500.
- Include "Schedule C" iff sole-proprietorship business activity is present.
- Include "Schedule SE" iff Schedule C net earnings from self-employment (92.35% of net profit) >= $400.
- Include "Schedule D" iff short-term or long-term capital gains/losses are nonzero.
- Include "Schedule A" iff itemized deductions exceed the standard deduction.
- Include "Schedule 1" iff Schedule C business income/loss OR the 50% self-employment tax deduction applies.
- Include "Schedule 2" iff self-employment tax > $0 OR Net Investment Income Tax (NIIT) > $0.
- Include "Schedule 3" and "Form 8880" iff allowed nonrefundable Saver's Credit > $0.
- Include "Schedule 8812" iff nonrefundable Child Tax Credit > $0 OR refundable Additional Child Tax Credit > $0.
- Include "Schedule EIC" iff Earned Income Tax Credit > $0 AND the taxpayer has >= 1 qualifying child (childless EITC is claimed directly on Form 1040 line 27 without Schedule EIC).
- Include "Form 8960" iff Net Investment Income Tax (NIIT) > $0.
- Include "Form 8995" iff Qualified Business Income (QBI) deduction > $0."""

TRACK1_JSON_SCHEMA_NOTE = """\
Inside <answer>...</answer>, output ONLY a valid JSON object matching this exact schema:
{
  "filing_status": "single" | "mfj" | "hoh",
  "required_forms": ["Form 1040", ...],
  "form_1040_lines": {
    "9_total_income": <number>,
    "10_adjustments": <number>,
    "11_agi": <number>,
    "12_deduction": <number>,
    "13_qbi_deduction": <number>,
    "15_taxable_income": <number>,
    "16_regular_tax": <number>,
    "19_ctc_nonrefundable": <number>,
    "20_schedule3_credits": <number>,
    "23_other_taxes": <number>,
    "24_total_tax": <number>,
    "27_eitc": <number>,
    "28_actc": <number>,
    "net_tax_liability": <number>
  },
  "eligibility_confidence": <float in [0.0, 1.0] for the primary credit/cliff if asked, else 1.0>
}
Note: `net_tax_liability` equals `24_total_tax - 27_eitc - 28_actc` (can be negative when refundable credits exceed total tax)."""

TRACK2_JSON_SCHEMA_NOTE = """\
Inside <answer>...</answer>, output ONLY a valid JSON object mapping each requested output variable name to its computed numeric or boolean value:
{
  "outputs": {<variable_name>: <number_or_bool>, ...}
}"""


def _resolve_data_path(rel: str | Path) -> Path:
    p = Path(rel)
    if p.exists():
        return p
    alt = ROOT / p
    return alt if alt.exists() else p


def load_2025_eval_table(values_path: Path | None = None) -> TaxTable:
    p = values_path or _resolve_data_path("data/values/2025.json")
    base = load_table(p) if p.is_file() else TaxTable(2025, "official", {})
    merged = {**base.values, **EXTRA_2025_VALUES}
    return TaxTable(base.year, base.status, merged)


def canonicalize_form_name(name: str) -> str:
    cleaned = re.sub(r"\s*\(form\s*1040[^)]*\)", "", str(name or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"^form\s+1040\s+(?=schedule\b)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-")
    low = cleaned.lower()
    return _FORM_ALIASES.get(low, cleaned)


def agi_to_stub(agi: Decimal | float | int) -> int:
    v = float(agi)
    if v < 25_000:
        return 1
    if v < 50_000:
        return 2
    if v < 75_000:
        return 3
    if v < 100_000:
        return 4
    if v < 200_000:
        return 5
    return 6


# ── 1. Track 1: IRS VITA/TCE Form 6744 PDF Downloader & Parser ──────────────────────────────


def fetch_irs_form_6744(out_dir: Path = DEFAULT_DIR, url: str = IRS_FORM_6744_URL) -> Path:
    """Download the official IRS VITA/TCE Form 6744 Test/Retest PDF."""
    import requests

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "f6744_2026.pdf"
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=45)
        resp.raise_for_status()
        pdf_path.write_bytes(resp.content)
    return pdf_path


_VITA_HEADING_LINE_RE = re.compile(
    r"^[ \t]*((?:(?:Basic|Advanced|Military|International|Foreign[ \t]+Student|HSA|Puerto[ \t]+Rico)[ \t]+"
    r"(?:Retest[ \t]+)?Scenario[ \t]+\d+\b|Scenario[ \t]+\d+[ \t]*:)(?![^\n]*\.{4,})[^\n]*)",
    re.IGNORECASE | re.MULTILINE,
)
_VITA_KEY_RE = re.compile(
    r"^(?:(?P<track>Basic|Advanced|Military|International|Foreign\s+Student|HSA|Puerto\s+Rico)\s+)?"
    r"(?:Retest\s+)?Scenario\s+(?P<num>\d+)\b",
    re.IGNORECASE,
)
_VITA_QUESTION_TITLE_RE = re.compile(r"\b(?P<kind>Test|Retest)\s+Questions\b", re.IGNORECASE)
_VITA_TEST_SPLIT_RE = re.compile(r"\n[ \t]*(?:Test|Retest)[ \t]+Questions\b", re.IGNORECASE)
_VITA_SECTION_END_RE = re.compile(
    r"\n(?:[ \t]*\d+[ \t]*\n)?[ \t]*(?:"
    r"20\d{2}[ \t]+VITA/TCE\b|"
    r"Taxability[ \t]+of[ \t]+Income,[ \t]+ITINs|"
    r"Refunds,[ \t]+Deductions,[ \t]+and[ \t]+the[ \t]+Best[ \t]+Form|"
    r"Residency[ \t]+Status,[ \t]+Form[ \t]+8843"
    r")",
    re.IGNORECASE,
)


def parse_track1_vita_scenarios(
    pdf_path: Path,
    *,
    answer_key_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Extract unstructured taxpayer scenarios & form prompts from IRS Form 6744 PDF."""
    try:
        import pypdf
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to parse IRS Form 6744 PDFs. Install with: pip install -e \".[data]\""
        ) from exc

    reader = pypdf.PdfReader(str(pdf_path))
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    return parse_track1_vita_text(full_text, answer_key_path=answer_key_path)


def parse_track1_vita_text(
    full_text: str,
    *,
    answer_key_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Parse extracted Form 6744 text into deduplicated Track 1 scenario records.

    Filters out Table-of-Contents dot-leader lines and blank front-matter answer sheets
    (`Total Answers Correct:`), pairs standalone `<Scenario>: Test/Retest Questions` sections onto their
    parent taxpayer scenario, and deduplicates repeated Test vs. Retest scenario printings (keeping the
    fullest intake/form packet).
    """
    key_map: dict[str, dict[str, Any]] = {}
    if answer_key_path and answer_key_path.is_file():
        raw_key = json.loads(answer_key_path.read_text(encoding="utf-8"))
        if isinstance(raw_key, dict):
            key_map = {str(k).strip().lower(): v for k, v in raw_key.items() if isinstance(v, dict)}
        elif isinstance(raw_key, list):
            for entry in raw_key:
                if isinstance(entry, dict):
                    for k_field in ("eval_id", "title"):
                        if entry.get(k_field):
                            key_map[str(entry[k_field]).strip().lower()] = entry

    headings = list(_VITA_HEADING_LINE_RE.finditer(full_text))
    by_scen_key: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    pending_questions: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)

    for idx, m in enumerate(headings):
        start = m.start(1)
        end = headings[idx + 1].start(1) if idx + 1 < len(headings) else len(full_text)
        raw_block = full_text[start:end]
        raw_block = _VITA_SECTION_END_RE.split(raw_block, maxsplit=1)[0]

        lines = [line.strip() for line in raw_block.splitlines() if line.strip()]
        if not lines:
            continue
        title = re.sub(r"\s+", " ", lines[0]).strip()
        is_toc = (
            "Table of Contents" in raw_block
            or bool(re.search(r"\.{4,}", title))
            or (len(lines) > 1 and bool(re.search(r"\.{4,}\s*\d{1,3}\s*$", lines[1])))
        )
        if is_toc or "Total Answers Correct:" in raw_block:
            continue

        km = _VITA_KEY_RE.match(title)
        track_slug = re.sub(r"\s+", "_", (km.group("track") or "foreign_student").strip().lower()) if km else "vita"
        scen_num = km.group("num") if km else str(idx)
        scen_key = (track_slug, scen_num)

        q_title_m = _VITA_QUESTION_TITLE_RE.search(title)
        if q_title_m:
            q_body = "\n".join(lines[1:]).strip()
            if q_body:
                q_field = "vita_retest_questions" if q_title_m.group("kind").lower() == "retest" else "vita_questions"
                pending_questions[scen_key][q_field] = q_body[:4000]
                if scen_key in by_scen_key:
                    by_scen_key[scen_key][q_field] = q_body[:4000]
            continue

        parts = _VITA_TEST_SPLIT_RE.split(raw_block, maxsplit=1)
        scen_lines = [line.strip() for line in parts[0].splitlines() if line.strip()]
        body = "\n".join(scen_lines[1:]).strip()
        inline_q = parts[1].strip()[:4000] if len(parts) > 1 and parts[1].strip() else ""
        if len(body) < 150:
            continue

        display_title = f"Foreign Student {title}" if title.lower().startswith("scenario ") else title
        if scen_key not in by_scen_key:
            order.append(scen_key)
            rec: dict[str, Any] = {
                "title": display_title,
                "prompt_context": body,
            }
            if inline_q:
                rec["vita_questions"] = inline_q
            rec.update(pending_questions.get(scen_key, {}))
            by_scen_key[scen_key] = rec
        else:
            existing = by_scen_key[scen_key]
            if len(body) > len(existing["prompt_context"]):
                existing["prompt_context"] = body
                existing["title"] = display_title
            if inline_q and "vita_questions" not in existing:
                existing["vita_questions"] = inline_q
            existing.update(pending_questions.get(scen_key, {}))

    evals: list[dict[str, Any]] = []
    for s_key in order:
        rec = by_scen_key[s_key]
        eval_id = f"track1_vita_{len(evals):03d}"
        title = rec["title"]
        mapped_gt = key_map.get(eval_id.lower()) or key_map.get(title.lower())
        row: dict[str, Any] = {
            "eval_id": eval_id,
            "track": "1_unstructured_form_prep",
            "cohort": "irs_vita_6744",
            "title": title,
            "prompt_context": rec["prompt_context"],
            "expected_schema": {
                "required_forms": "list[str] (e.g., ['Form 1040', 'Schedule 1', 'Schedule 8812'])",
                "form_1040_lines": "dict[line_number, float]",
                "filing_status": "str",
            },
            "ground_truth": mapped_gt if mapped_gt else {"needs_key_mapping": True},
        }
        if rec.get("vita_questions"):
            row["vita_questions"] = rec["vita_questions"]
        if rec.get("vita_retest_questions"):
            row["vita_retest_questions"] = rec["vita_retest_questions"]
        evals.append(row)
    return evals


# ── 2. Track 2: PolicyEngine US Statutory YAML Unit Test Miner ──────────────────────────────


def download_policyengine_irs_tests(
    dest_repo_dir: Path,
    tarball_url: str = POLICYENGINE_TARBALL_URL,
) -> Path:
    """Stream-download PolicyEngine-US tarball and extract ONLY `gov/irs/**/*.yaml` statutory tests."""
    import requests

    irs_target = dest_repo_dir / Path(POLICYENGINE_IRS_SUBPATH)
    if irs_target.exists() and any(irs_target.rglob("*.yaml")):
        return dest_repo_dir

    dest_repo_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = dest_repo_dir.resolve()
    marker = f"/{POLICYENGINE_IRS_SUBPATH}/"

    with requests.get(tarball_url, headers=HTTP_HEADERS, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                norm_name = "/" + member.name.replace("\\", "/").lstrip("/")
                pos = norm_name.find(marker)
                if pos < 0 or not norm_name.lower().endswith((".yaml", ".yml")):
                    continue
                rel_after_repo = norm_name[pos + 1 :]  # policyengine_us/tests/policy/baseline/gov/irs/...
                out_file = (dest_repo_dir / rel_after_repo).resolve()
                if not str(out_file).startswith(str(resolved_root)):
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(extracted.read())
    return dest_repo_dir


def _flatten_pe_outputs(raw_output: dict[str, Any], default_period: str) -> tuple[dict[str, Any], str]:
    """Normalize PolicyEngine `output` dicts, unwrapping `{var: {period: val}}` when nested by year."""
    flat: dict[str, Any] = {}
    inferred_period = default_period
    for key, val in raw_output.items():
        if isinstance(val, dict) and val:
            first_k = next(iter(val.keys()))
            if re.fullmatch(r"\d{4}(?:-\d{2})?", str(first_k)):
                inferred_period = str(first_k)
                flat[str(key)] = val[first_k]
                continue
        flat[str(key)] = val
    return flat, inferred_period


def fetch_track2_policyengine_yaml(
    repo_dir: Path,
    max_cases: int = 500,
    *,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Parse deterministic statutory input/output pairs from PolicyEngine US IRS YAML tests."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to parse PolicyEngine YAML tests. Install with: pip install -e \".[data]\""
        ) from exc

    irs_test_dir = repo_dir / Path(POLICYENGINE_IRS_SUBPATH)
    if not irs_test_dir.exists():
        raise FileNotFoundError(
            f"PolicyEngine IRS test directory not found at {irs_test_dir}. "
            "Pass --download-pe or clone https://github.com/PolicyEngine/policyengine-us."
        )

    yaml_files = sorted([*irs_test_dir.rglob("*.yaml"), *irs_test_dir.rglob("*.yml")])
    rng = random.Random(seed)
    rng.shuffle(yaml_files)

    evals: list[dict[str, Any]] = []
    for yf in yaml_files:
        if len(evals) >= max_cases:
            break
        try:
            loaded = yaml.safe_load(yf.read_text(encoding="utf-8"))
        except Exception:
            continue

        cases = loaded if isinstance(loaded, list) else (loaded.get("tests") if isinstance(loaded, dict) else None)
        if not isinstance(cases, list):
            continue

        rel_parts = yf.relative_to(irs_test_dir).with_suffix("").parts
        slug = re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(rel_parts)).strip("_") or yf.stem

        for i, case in enumerate(cases):
            if not isinstance(case, dict) or "input" not in case or "output" not in case:
                continue
            if not isinstance(case["output"], dict) or not case["output"]:
                continue
            raw_period = str(case.get("period", "2025"))
            flat_out, period = _flatten_pe_outputs(case["output"], raw_period)
            if any(isinstance(v, (dict, list)) for v in flat_out.values()):
                # Keep scalar statutory targets so grading is exact and unambiguous.
                flat_out = {k: v for k, v in flat_out.items() if isinstance(v, (int, float, bool, str))}
            if not flat_out:
                continue

            evals.append(
                {
                    "eval_id": f"track2_pe_{slug}_{i:03d}",
                    "track": "2_statutory_calculation",
                    "cohort": "policyengine_irs_yaml",
                    "name": str(case.get("name") or f"{slug}_{i}"),
                    "source_yaml": yf.relative_to(irs_test_dir).as_posix(),
                    "period": period,
                    "error_margin": float(case.get("absolute_error_margin", 1.0)),
                    "structured_inputs": case["input"],
                    "ground_truth_outputs": flat_out,
                }
            )
            if len(evals) >= max_cases:
                break
    return evals


# ── 3. IRS Statistics of Income (SOI) Marginal Distribution Scraper & Parser ────────────────


def fetch_irs_soi_csv(out_dir: Path = DEFAULT_DIR, urls: tuple[str, ...] = IRS_SOI_ZIP_URLS) -> Path:
    """Download an official IRS SOI ZIP/All-AGI aggregate CSV table (`*zpallagi.csv`)."""
    import requests

    out_dir.mkdir(parents=True, exist_ok=True)
    for url in urls:
        fname = url.rsplit("/", 1)[-1]
        dest = out_dir / fname
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        try:
            with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=90) as resp:
                if resp.status_code != 200:
                    continue
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            if dest.stat().st_size > 0:
                return dest
        except requests.RequestException:
            continue
    raise RuntimeError(f"Could not download IRS SOI CSV from any of: {urls}")


def _soi_num(row: dict[str, str], col: str) -> float:
    raw = (row.get(col) or row.get(col.lower()) or row.get(col.upper()) or "0").strip().replace(",", "")
    try:
        val = float(raw)
        return max(0.0, val) if math.isfinite(val) else 0.0
    except ValueError:
        return 0.0


def parse_irs_soi_distributions(
    csv_path: Path | None = None,
    *,
    state_filter: str = "",
) -> dict[str, Any]:
    """Compute empirical conditional distributions P(feature | agi_stub) from an IRS SOI CSV (or baseline).

    Note: IRS SOI `A*` amount columns are published in thousands of dollars ($1,000s), so conditional
    per-claimant dollar means are `(A_col * 1000.0) / N_col`.
    """
    if csv_path is None or not csv_path.is_file():
        return {
            "source": "national_soi_baseline_historic_table_2",
            "state_filter": state_filter.upper() or "ALL",
            "by_agi_stub": {str(k): dict(v) for k, v in sorted(NATIONAL_SOI_BASELINE.items())},
            "by_state_agi": {},
        }

    want_state = state_filter.strip().upper()
    raw_rows: list[dict[str, str]] = []
    has_state_totals = False
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            st = (r.get("STATE") or r.get("state") or "").strip().upper()
            if want_state and st != want_state:
                continue
            z = (r.get("zipcode") or r.get("ZIPCODE") or "").strip()
            if z in {"00000", "0"}:
                has_state_totals = True
            raw_rows.append(r)

    # Avoid double-counting: if `00000` state-total rows exist in `zpallagi.csv`, aggregate from those exact
    # state summary rows (which include suppressed small-ZIP cells); otherwise aggregate individual ZIP rows.
    agg_nat: dict[int, Counter[str]] = defaultdict(Counter)
    agg_state: dict[tuple[str, int], Counter[str]] = defaultdict(Counter)

    for r in raw_rows:
        z = (r.get("zipcode") or r.get("ZIPCODE") or "").strip()
        if has_state_totals and z not in {"00000", "0"}:
            continue
        if not has_state_totals and z in {"99999"}:
            continue
        stub = int(_soi_num(r, "agi_stub"))
        if stub not in AGI_STUB_BOUNDS:
            continue
        st = (r.get("STATE") or r.get("state") or "US").strip().upper()
        n1 = _soi_num(r, "N1")
        if n1 <= 0:
            continue

        fields = {
            "N1": n1,
            "MARS1": _soi_num(r, "MARS1"),
            "MARS2": _soi_num(r, "MARS2"),
            "MARS4": _soi_num(r, "MARS4"),
            "N00200": _soi_num(r, "N00200"),
            "A00200": _soi_num(r, "A00200") * 1000.0,
            "N00900": _soi_num(r, "N00900"),
            "A00900": _soi_num(r, "A00900") * 1000.0,
            "N01000": _soi_num(r, "N01000"),
            "N04470": _soi_num(r, "N04470"),
            "A04470": _soi_num(r, "A04470") * 1000.0,
            "N07225": _soi_num(r, "N07225"),
            "A07225": _soi_num(r, "A07225") * 1000.0,
            "N59660": _soi_num(r, "N59660"),
            "A59660": _soi_num(r, "A59660") * 1000.0,
            "N07240": _soi_num(r, "N07240"),
        }
        for b in (agg_nat[stub], agg_state[(st, stub)]):
            for k, val in fields.items():
                b[k] += val

    total_n1 = sum(c["N1"] for c in agg_nat.values()) or 1.0

    def _summarize_cell(stub: int, c: Counter[str], denom_all: float) -> dict[str, float]:
        n1 = max(1.0, c["N1"])
        mars_tot = c["MARS1"] + c["MARS2"] + c["MARS4"]
        base = NATIONAL_SOI_BASELINE[stub]
        if mars_tot > 0:
            p_s, p_m, p_h = c["MARS1"] / mars_tot, c["MARS2"] / mars_tot, c["MARS4"] / mars_tot
        else:
            p_s, p_m, p_h = base["p_single"], base["p_mfj"], base["p_hoh"]

        def _rate(col: str, fallback: float) -> float:
            return round(min(1.0, c[col] / n1), 4) if col in c and c[col] > 0 else (0.0 if col in c else fallback)

        def _mean(a_col: str, n_col: str, fallback: float) -> float:
            return round(c[a_col] / c[n_col], 2) if c[n_col] > 0 and c[a_col] > 0 else fallback

        return {
            "agi_stub": stub,
            "n_returns": round(c["N1"], 1),
            "share_of_returns": round(c["N1"] / denom_all, 4),
            "p_single": round(p_s, 4),
            "p_mfj": round(p_m, 4),
            "p_hoh": round(p_h, 4),
            "p_w2": _rate("N00200", base["p_w2"]),
            "p_schedule_c": _rate("N00900", base["p_schedule_c"]),
            "p_itemized": _rate("N04470", base["p_itemized"]),
            "p_eitc": _rate("N59660", base["p_eitc"]),
            "p_ctc": _rate("N07225", base["p_ctc"]),
            "p_savers": _rate("N07240", base["p_savers"]),
            "p_cap_gains": _rate("N01000", base["p_cap_gains"]),
            "mean_w2": _mean("A00200", "N00200", base["mean_w2"]),
            "mean_schedule_c": _mean("A00900", "N00900", base["mean_schedule_c"]),
            "mean_itemized": _mean("A04470", "N04470", base["mean_itemized"]),
            "mean_eitc": _mean("A59660", "N59660", base["mean_eitc"]),
            "mean_ctc": _mean("A07225", "N07225", base["mean_ctc"]),
        }

    by_stub: dict[str, dict[str, float]] = {}
    for stub in sorted(AGI_STUB_BOUNDS):
        if stub in agg_nat and agg_nat[stub]["N1"] > 0:
            by_stub[str(stub)] = _summarize_cell(stub, agg_nat[stub], total_n1)
        else:
            by_stub[str(stub)] = dict(NATIONAL_SOI_BASELINE[stub])

    state_totals: Counter[str] = Counter()
    for (st, _stub), c in agg_state.items():
        state_totals[st] += c["N1"]
    by_state_agi = {
        f"{st}:{stub}": _summarize_cell(stub, c, max(1.0, state_totals[st]))
        for (st, stub), c in sorted(agg_state.items())
        if c["N1"] > 0
    }
    return {
        "source": str(csv_path),
        "state_filter": want_state or "ALL",
        "by_agi_stub": by_stub,
        "by_state_agi": by_state_agi,
    }


# ── 4. Deterministic 2025 Form 1040 Simulator (Ground-Truth Engine) ─────────────────────────


def _savers_rate(agi: Decimal, status: str, table: TaxTable) -> Decimal:
    if agi <= table.get(f"savers.tier50.{status}"):
        return Decimal("0.50")
    if agi <= table.get(f"savers.tier20.{status}"):
        return Decimal("0.20")
    if agi <= table.get(f"savers.tier10.{status}"):
        return Decimal("0.10")
    return ZERO


def simulate_2025_return(facts: dict[str, Any], table: TaxTable | None = None) -> dict[str, Any]:
    """Deterministically compute 2025 Form 1040 lines, credits, required schedules, and IRC citations."""
    tbl = table or load_2025_eval_table()
    status = str(facts["filing_status"]).lower()
    if status not in {"single", "mfj", "hoh"}:
        raise ValueError(f"Unsupported filing_status: {status!r}")

    primary_age = int(facts.get("primary_age", 38))
    spouse_age = int(facts.get("spouse_age", 36)) if status == "mfj" else 0
    age_additions = int(primary_age >= 65) + (int(spouse_age >= 65) if status == "mfj" else 0)
    qualifying_children = max(0, int(facts.get("qualifying_children", 0)))

    w2_wages = cents(Decimal(str(facts.get("w2_wages", 0))))
    taxable_interest = cents(Decimal(str(facts.get("taxable_interest", 0))))
    exempt_interest = cents(Decimal(str(facts.get("exempt_interest", 0))))
    ordinary_dividends = cents(Decimal(str(facts.get("ordinary_dividends", 0))))
    qualified_dividends = min(ordinary_dividends, cents(Decimal(str(facts.get("qualified_dividends", 0)))))
    short_cap = cents(Decimal(str(facts.get("short_term_cap_gain", 0))))
    long_cap = cents(Decimal(str(facts.get("long_term_cap_gain", 0))))
    has_sched_c = bool(facts.get("has_schedule_c", False)) or Decimal(str(facts.get("schedule_c_net_profit", 0))) != ZERO
    sched_c_net = cents(Decimal(str(facts.get("schedule_c_net_profit", 0))))

    medical_expenses = cents(Decimal(str(facts.get("medical_expenses", 0))))
    state_local_taxes = cents(Decimal(str(facts.get("state_local_taxes", 0))))
    mortgage_interest = cents(Decimal(str(facts.get("mortgage_interest", 0))))
    charitable_cash = cents(Decimal(str(facts.get("charitable_cash", 0))))
    roth_ira_contrib = cents(Decimal(str(facts.get("roth_ira_contribution", 0))))
    is_student_or_dep = bool(facts.get("is_full_time_student_or_dependent", False))

    # 1. Capital gains & losses (Schedule D / § 1211(b))
    has_cap_activity = (short_cap != ZERO) or (long_cap != ZERO)
    cg = capital_gains(short=short_cap, long=long_cap, loss_limit=tbl.get("capital_loss.limit"))
    line_7_cap = cg["net"] if cg["net"] >= ZERO else -cg["deductible_loss"]
    net_ltcg = max(ZERO, min(long_cap, cg["net"]))

    # 2. Self-employment tax (Schedule SE / §§ 1401, 1402(a)(12), 164(f), 6017)
    se = self_employment_tax(
        net_profit=sched_c_net,
        wage_base=tbl.get("se_tax.wage_base"),
        w2_wages=w2_wages,
        net_earnings_factor=tbl.get("se_tax.net_earnings_factor"),
        oasdi_rate=tbl.get("se_tax.oasdi_rate"),
        hi_rate=tbl.get("se_tax.hi_rate"),
    )
    se_tax = se["se_tax"]
    deductible_half_se = se["deductible_half"]
    needs_sched_se = sched_c_net > ZERO and se["net_earnings"] >= Decimal("400")

    # 3. Total Income & AGI (Lines 9, 10, 11)
    line_9_total_income = cents(w2_wages + taxable_interest + ordinary_dividends + line_7_cap + sched_c_net)
    line_10_adjustments = deductible_half_se
    line_11_agi = cents(line_9_total_income - line_10_adjustments)

    # 4. Standard vs. Itemized Deductions (Schedule A / §§ 63, 163, 164(b)(7), 170, 213)
    std_ded = cents(
        standard_deduction(
            base=tbl.get(f"standard_deduction.{status}"),
            additional=tbl.get(f"additional_deduction.{status}"),
            additional_count=Decimal(age_additions),
        )
    )
    med_floor = cents(max(ZERO, line_11_agi) * tbl.get("medical.agi_floor_rate"))
    med_ded = max(ZERO, cents(medical_expenses - med_floor))

    salt_phasedown = cents(tbl.get("salt.phasedown_rate") * max(ZERO, line_11_agi - tbl.get("salt.threshold")))
    eff_salt_cap = max(tbl.get("salt.floor"), cents(tbl.get("salt.cap") - salt_phasedown))
    salt_ded = min(state_local_taxes, eff_salt_cap)

    charity_cap = cents(max(ZERO, line_11_agi) * tbl.get("charity.cash_agi_rate"))
    charity_ded = min(charitable_cash, charity_cap)
    itemized_total = cents(med_ded + salt_ded + mortgage_interest + charity_ded)

    uses_itemized = itemized_total > std_ded
    line_12_deduction = itemized_total if uses_itemized else std_ded

    # 5. Qualified Business Income Deduction (Form 8995 / § 199A)
    ti_before_qbi = max(ZERO, cents(line_11_agi - line_12_deduction))
    pref_cap_and_qdiv = cents(qualified_dividends + net_ltcg)
    qbi_deduction = ZERO
    if sched_c_net > ZERO and ti_before_qbi > ZERO:
        net_qbi = max(ZERO, cents(sched_c_net - deductible_half_se))
        tentative_qbi = cents(tbl.get("qbi.rate") * net_qbi)
        qbi_thresh = tbl.get(f"qbi.threshold.{status}")
        qbi_range = tbl.get(f"qbi.phase_range.{status}")
        if ti_before_qbi <= qbi_thresh:
            biz_qbi = tentative_qbi
        elif ti_before_qbi >= qbi_thresh + qbi_range:
            biz_qbi = ZERO
        else:
            ratio = (ti_before_qbi - qbi_thresh) / qbi_range
            biz_qbi = cents(tentative_qbi * (ONE - ratio))
        overall_qbi_cap = cents(tbl.get("qbi.rate") * max(ZERO, ti_before_qbi - pref_cap_and_qdiv))
        qbi_deduction = min(biz_qbi, overall_qbi_cap)

    line_15_taxable_income = max(ZERO, cents(ti_before_qbi - qbi_deduction))

    # 6. Regular Income Tax + Stacked Preferential § 1(h) Tax (Line 16)
    pref_taxable = min(line_15_taxable_income, pref_cap_and_qdiv)
    ord_taxable = max(ZERO, cents(line_15_taxable_income - pref_taxable))
    ord_tax = income_tax(ord_taxable, tbl.get(f"brackets.{status}"))
    pref_tax = stacked_ltcg_tax(ord_taxable, pref_taxable, tbl.get(f"ltcg_brackets.{status}"))
    line_16_regular_tax = cents(ord_tax + pref_tax)

    # 7. Nonrefundable Child Tax Credit (§ 24(h), Schedule 8812 -> Line 19)
    max_ctc = tbl.get("ctc.max_per_child") * Decimal(qualifying_children)
    ctc_thresh = tbl.get(f"ctc.threshold.{status}")
    ctc_excess = max(ZERO, line_11_agi - ctc_thresh)
    q_steps, r_rem = divmod(ctc_excess, Decimal(1000))
    ctc_steps = int(q_steps) + (1 if r_rem > ZERO else 0)
    ctc_after_phaseout = max(ZERO, cents(max_ctc - Decimal(50 * ctc_steps)))
    line_19_ctc_nonrefundable = min(line_16_regular_tax, ctc_after_phaseout)
    rem_tax_after_ctc = max(ZERO, cents(line_16_regular_tax - line_19_ctc_nonrefundable))

    # 8. Nonrefundable Saver's Credit (§ 25B, Form 8880 -> Schedule 3 -> Line 20)
    savers_rate = ZERO
    tentative_savers = ZERO
    if roth_ira_contrib > ZERO and primary_age >= 18 and not is_student_or_dep:
        savers_rate = _savers_rate(line_11_agi, status, tbl)
        elig_contrib = min(roth_ira_contrib, tbl.get("savers.max_contrib"))
        tentative_savers = cents(elig_contrib * savers_rate)
    line_20_savers_credit = min(rem_tax_after_ctc, tentative_savers)
    line_22_tax_after_credits = max(ZERO, cents(rem_tax_after_ctc - line_20_savers_credit))

    # 9. Other Taxes: SE Tax + Net Investment Income Tax (§ 1411, Form 8960 -> Schedule 2 -> Line 23)
    nii_amount = max(ZERO, cents(taxable_interest + ordinary_dividends + max(ZERO, cg["net"])))
    niit_res = niit_tax(
        magi=line_11_agi,
        net_investment_income=nii_amount,
        threshold=tbl.get(f"niit.threshold.{status}"),
        rate=tbl.get("niit.rate"),
    )
    niit_amount = niit_res["tax"]
    line_23_other_taxes = cents(se_tax + niit_amount)
    line_24_total_tax = cents(line_22_tax_after_credits + line_23_other_taxes)

    # 10. Refundable Credits: EITC (§ 32 -> Line 27) & ACTC (§ 24(d) -> Schedule 8812 -> Line 28)
    earned_income = cents(max(ZERO, w2_wages) + max(ZERO, sched_c_net - deductible_half_se))
    disqualified_income = cents(taxable_interest + exempt_interest + ordinary_dividends + max(ZERO, cg["net"]))
    age_ok_childless = (25 <= primary_age < 65) or (status == "mfj" and 25 <= spouse_age < 65)
    eitc_eligible_rules = (
        earned_income > ZERO
        and disqualified_income <= tbl.get("eitc.disqualified_income_limit")
        and not is_student_or_dep
        and (qualifying_children >= 1 or age_ok_childless)
    )
    line_27_eitc = ZERO
    if eitc_eligible_rules:
        k_kids = min(3, qualifying_children)
        ei_cap = tbl.get(f"eitc.earned_income_cap.{k_kids}")
        c_rate = tbl.get(f"eitc.credit_rate.{k_kids}")
        p_rate = tbl.get(f"eitc.phaseout_rate.{k_kids}")
        p_start = tbl.get(f"eitc.phaseout_start.{status}.{k_kids}")
        max_e = tbl.get(f"eitc.max_credit.{k_kids}")
        phase_in = min(max_e, cents(min(earned_income, ei_cap) * c_rate))
        phaseout_base = max(earned_income, max(ZERO, line_11_agi))
        phaseout_red = cents(max(ZERO, phaseout_base - p_start) * p_rate)
        line_27_eitc = max(ZERO, cents(phase_in - phaseout_red))

    unused_ctc = max(ZERO, cents(ctc_after_phaseout - line_19_ctc_nonrefundable))
    line_28_actc = ZERO
    if qualifying_children > 0 and unused_ctc > ZERO:
        actc_cap = tbl.get("ctc.refundable_max_per_child") * Decimal(qualifying_children)
        actc_ei = cents(tbl.get("ctc.actc_rate") * max(ZERO, earned_income - tbl.get("ctc.actc_earned_threshold")))
        line_28_actc = min(unused_ctc, actc_cap, actc_ei)

    net_tax_liability = cents(line_24_total_tax - line_27_eitc - line_28_actc)

    # 11. Deterministic IRS Form & Schedule Routing Set
    forms: list[str] = ["Form 1040"]
    if has_sched_c or deductible_half_se > ZERO:
        forms.append("Schedule 1")
    if se_tax > ZERO or niit_amount > ZERO:
        forms.append("Schedule 2")
    if line_20_savers_credit > ZERO:
        forms.append("Schedule 3")
    if uses_itemized:
        forms.append("Schedule A")
    if taxable_interest > Decimal("1500") or ordinary_dividends > Decimal("1500"):
        forms.append("Schedule B")
    if has_sched_c:
        forms.append("Schedule C")
    if has_cap_activity:
        forms.append("Schedule D")
    if needs_sched_se:
        forms.append("Schedule SE")
    if line_27_eitc > ZERO and qualifying_children >= 1:
        forms.append("Schedule EIC")
    if line_19_ctc_nonrefundable > ZERO or line_28_actc > ZERO:
        forms.append("Schedule 8812")
    if line_20_savers_credit > ZERO:
        forms.append("Form 8880")
    if niit_amount > ZERO:
        forms.append("Form 8960")
    if qbi_deduction > ZERO:
        forms.append("Form 8995")

    req_cites = ["/us/usc/t26/s1", "/us/usc/t26/s63"]
    if needs_sched_se:
        req_cites.extend(["/us/usc/t26/s1401", "/us/usc/t26/s1402"])
    if has_cap_activity and cg["net"] < ZERO:
        req_cites.append("/us/usc/t26/s1211")
    if uses_itemized and state_local_taxes > ZERO:
        req_cites.append("/us/usc/t26/s164")
    if qbi_deduction > ZERO:
        req_cites.append("/us/usc/t26/s199A")
    if line_19_ctc_nonrefundable > ZERO or line_28_actc > ZERO:
        req_cites.append("/us/usc/t26/s24")
    if line_20_savers_credit > ZERO:
        req_cites.append("/us/usc/t26/s25B")
    if line_27_eitc > ZERO:
        req_cites.append("/us/usc/t26/s32")
    if niit_amount > ZERO:
        req_cites.append("/us/usc/t26/s1411")

    lines_float = {
        "9_total_income": float(line_9_total_income),
        "10_adjustments": float(line_10_adjustments),
        "11_agi": float(line_11_agi),
        "12_deduction": float(line_12_deduction),
        "13_qbi_deduction": float(qbi_deduction),
        "15_taxable_income": float(line_15_taxable_income),
        "16_regular_tax": float(line_16_regular_tax),
        "19_ctc_nonrefundable": float(line_19_ctc_nonrefundable),
        "20_schedule3_credits": float(line_20_savers_credit),
        "23_other_taxes": float(line_23_other_taxes),
        "24_total_tax": float(line_24_total_tax),
        "27_eitc": float(line_27_eitc),
        "28_actc": float(line_28_actc),
        "net_tax_liability": float(net_tax_liability),
    }

    return {
        "filing_status": status,
        "agi_stub": agi_to_stub(line_11_agi),
        "required_forms": forms,
        "form_1040_lines": lines_float,
        "benefits_claimed": {
            "schedule_c": bool(has_sched_c),
            "itemized": bool(uses_itemized),
            "eitc": bool(line_27_eitc > ZERO),
            "ctc": bool((line_19_ctc_nonrefundable + line_28_actc) > ZERO),
            "savers": bool(line_20_savers_credit > ZERO),
            "niit": bool(niit_amount > ZERO),
            "qbi": bool(qbi_deduction > ZERO),
            "se_tax": bool(needs_sched_se),
        },
        "required_citations": sorted(set(req_cites)),
    }


# ── 5. Narrative Renderer, SOI Stratified Household Sampler & Cliff-Boundary Generator ───────


_STATUS_PROSE = {
    "single": "single",
    "mfj": "married filing jointly",
    "hoh": "head of household",
}


def render_household_narrative(facts: dict[str, Any]) -> str:
    """Render structured household facts into an unstructured VITA-style Form 1040 preparation prompt."""
    status = str(facts["filing_status"]).lower()
    p_age = int(facts.get("primary_age", 38))
    s_age = int(facts.get("spouse_age", 36))
    kids = int(facts.get("qualifying_children", 0))
    st = str(facts.get("state", "TX"))

    header = f"Tax Year 2025 Taxpayer Intake Summary (State: {st}):\n"
    if status == "mfj":
        who = f"Married couple filing jointly (ages {p_age} and {s_age}, neither blind, U.S. citizens with valid SSNs)"
    else:
        who = f"Taxpayer filing as {_STATUS_PROSE[status]} (age {p_age}, not blind, U.S. citizen with valid SSN)"
    if not facts.get("is_full_time_student_or_dependent", False):
        who += ", not a full-time student and cannot be claimed as a dependent on another return."
    else:
        who += ", enrolled as a full-time student for 8 months of 2025."

    bullets: list[str] = [who]
    if kids > 0:
        ages = ", ".join(str(5 + 2 * i) for i in range(kids))
        bullets.append(
            f"Dependents: {kids} qualifying {'child' if kids == 1 else 'children'} (age{'s' if kids > 1 else ''} {ages}), "
            "who lived with the taxpayer in the U.S. all 12 months and hold valid SSNs."
        )
    else:
        bullets.append("Dependents: None.")

    w2 = Decimal(str(facts.get("w2_wages", 0)))
    if w2 > ZERO:
        bullets.append(f"Form W-2 Box 1 wages (also subject to Social Security/Medicare): ${w2:,.2f}.")
    else:
        bullets.append("Form W-2 wages: $0.00.")

    if facts.get("has_schedule_c") or Decimal(str(facts.get("schedule_c_net_profit", 0))) != ZERO:
        sc = Decimal(str(facts.get("schedule_c_net_profit", 0)))
        bullets.append(
            f"Sole proprietorship (qualified domestic non-service trade or business, $0 W-2 wages paid to employees, "
            f"$0 depreciable property UBIA): net profit of ${sc:,.2f} after ordinary business expenses."
        )

    t_int = Decimal(str(facts.get("taxable_interest", 0)))
    e_int = Decimal(str(facts.get("exempt_interest", 0)))
    if t_int > ZERO or e_int > ZERO:
        bullets.append(
            f"Form 1099-INT: Box 1 taxable bank interest of ${t_int:,.2f}"
            + (f" and Box 8 tax-exempt municipal bond interest of ${e_int:,.2f}." if e_int > ZERO else ".")
        )

    odiv = Decimal(str(facts.get("ordinary_dividends", 0)))
    qdiv = Decimal(str(facts.get("qualified_dividends", 0)))
    if odiv > ZERO:
        bullets.append(f"Form 1099-DIV: Box 1a total ordinary dividends of ${odiv:,.2f} (Box 1b qualified dividends: ${qdiv:,.2f}).")

    stcg = Decimal(str(facts.get("short_term_cap_gain", 0)))
    ltcg = Decimal(str(facts.get("long_term_cap_gain", 0)))
    if stcg != ZERO or ltcg != ZERO:
        s_lbl = f"gain of ${stcg:,.2f}" if stcg >= ZERO else f"loss of ${abs(stcg):,.2f}"
        l_lbl = f"gain of ${ltcg:,.2f}" if ltcg >= ZERO else f"loss of ${abs(ltcg):,.2f}"
        bullets.append(f"Form 1099-B / Brokerage summary (no prior-year carryover): net short-term capital {s_lbl}; net long-term capital {l_lbl}.")

    med = Decimal(str(facts.get("medical_expenses", 0)))
    salt = Decimal(str(facts.get("state_local_taxes", 0)))
    mort = Decimal(str(facts.get("mortgage_interest", 0)))
    char = Decimal(str(facts.get("charitable_cash", 0)))
    if any(x > ZERO for x in (med, salt, mort, char)):
        parts = []
        if salt > ZERO:
            parts.append(f"state and local income/property taxes paid of ${salt:,.2f}")
        if mort > ZERO:
            parts.append(f"Form 1098 home-acquisition mortgage interest of ${mort:,.2f}")
        if char > ZERO:
            parts.append(f"substantiated cash donations to 501(c)(3) public charities of ${char:,.2f}")
        if med > ZERO:
            parts.append(f"unreimbursed qualified medical/dental expenses of ${med:,.2f}")
        bullets.append("Potential itemized expenses: " + "; ".join(parts) + ". Choose whichever deduction minimizes tax.")
    else:
        bullets.append("No itemized deduction expenses were paid.")

    roth = Decimal(str(facts.get("roth_ira_contribution", 0)))
    if roth > ZERO:
        bullets.append(
            f"Retirement savings: contributed ${roth:,.2f} to a Roth IRA for 2025 (no retirement plan distributions in 2023-2025)."
        )

    return header + "\n".join(f"- {b}" for b in bullets)


def _sample_weighted(rng: random.Random, choices: list[tuple[Any, float]]) -> Any:
    tot = sum(max(0.0, w) for _, w in choices)
    if tot <= 0:
        return choices[0][0]
    r = rng.random() * tot
    acc = 0.0
    for val, w in choices:
        acc += max(0.0, w)
        if r <= acc:
            return val
    return choices[-1][0]


def _make_track1_record(
    eval_id: str,
    title: str,
    cohort: str,
    facts: dict[str, Any],
    table: TaxTable,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gt = simulate_2025_return(facts, table)
    rec: dict[str, Any] = {
        "eval_id": eval_id,
        "track": "1_unstructured_form_prep",
        "cohort": cohort,
        "title": title,
        "agi_stub": gt["agi_stub"],
        "prompt_context": render_household_narrative(facts),
        "structured_facts": facts,
        "expected_schema": {
            "filing_status": "str ('single' | 'mfj' | 'hoh')",
            "required_forms": "list[str]",
            "form_1040_lines": "dict[str, float]",
            "eligibility_confidence": "float in [0.0, 1.0]",
        },
        "ground_truth": gt,
    }
    if extra_meta:
        rec.update(extra_meta)
    return rec


def _make_emtr_perturbed_pair(
    base_rec: dict[str, Any],
    table: TaxTable,
    *,
    delta_wages: int = 100,
) -> dict[str, Any]:
    base_facts = dict(base_rec["structured_facts"])
    pert_facts = {**base_facts, "w2_wages": int(Decimal(str(base_facts.get("w2_wages", 0)))) + delta_wages}
    base_net = Decimal(str(base_rec["ground_truth"]["form_1040_lines"]["net_tax_liability"]))
    pert_rec = _make_track1_record(
        f"{base_rec['eval_id']}_plus{delta_wages}",
        f"{base_rec['title']} (+${delta_wages} Wage Perturbation)",
        "emtr_perturbed",
        pert_facts,
        table,
        extra_meta={
            "perturbation_of": base_rec["eval_id"],
            "base_cohort": base_rec["cohort"],
            "cliff_type": base_rec.get("cliff_type", "general_bracket"),
            "delta_wages": delta_wages,
        },
    )
    pert_net = Decimal(str(pert_rec["ground_truth"]["form_1040_lines"]["net_tax_liability"]))
    pert_rec["ground_truth"]["true_emtr"] = float(cents((pert_net - base_net) / Decimal(delta_wages) * Decimal(100)) / Decimal(100))
    return pert_rec


def generate_soi_households(
    priors: dict[str, Any],
    count: int = 90,
    *,
    seed: int = 2026,
    include_emtr_pairs: bool = True,
    emtr_pair_stride: int = 3,
    table: TaxTable | None = None,
) -> list[dict[str, Any]]:
    """Sample realistic synthetic U.S. households weighted by IRS SOI `agi_stub` empirical marginals."""
    tbl = table or load_2025_eval_table()
    rng = random.Random(seed)
    by_stub = priors["by_agi_stub"]
    stub_weights = [(int(s), float(by_stub[str(s)]["share_of_returns"])) for s in sorted(AGI_STUB_BOUNDS)]
    states = ("CA", "TX", "NY", "FL", "IL", "WA", "PA", "OH", "GA", "NC", "NJ", "VA")

    out: list[dict[str, Any]] = []
    for idx in range(count):
        stub = _sample_weighted(rng, stub_weights)
        cell = by_stub[str(stub)]
        lo, hi = AGI_STUB_BOUNDS[stub]
        target_agi = rng.randrange(lo, hi, 250)

        status = _sample_weighted(
            rng,
            [("single", cell["p_single"]), ("mfj", cell["p_mfj"]), ("hoh", cell["p_hoh"])],
        )
        primary_age = rng.choice([27, 32, 38, 44, 51, 59, 68])
        spouse_age = rng.choice([29, 36, 45, 54, 67]) if status == "mfj" else 0

        # Sample children calibrated to SOI CTC / EITC / HoH empirical base rates
        want_kids = status == "hoh" or (rng.random() < max(cell["p_ctc"], cell["p_eitc"] * 0.7))
        kids = rng.choice([1, 1, 2, 2, 3]) if want_kids else 0

        has_sched_c = rng.random() < cell["p_schedule_c"]
        has_w2 = (not has_sched_c) or (rng.random() < cell["p_w2"])
        if has_sched_c and has_w2:
            sc_share = rng.uniform(0.18, 0.55)
            sched_c_net = max(600, int(round(target_agi * sc_share / 100.0)) * 100)
            w2_wages = max(0, target_agi - sched_c_net)
        elif has_sched_c:
            sched_c_net = target_agi
            w2_wages = 0
        else:
            sched_c_net = 0
            w2_wages = target_agi

        interest = rng.choice([0, 120, 450, 1_850, 3_400]) if stub >= 3 and rng.random() < 0.45 else rng.choice([0, 0, 85])
        ord_div = rng.choice([0, 600, 2_200, 5_500]) if stub >= 4 and rng.random() < 0.40 else 0
        qual_div = int(round(ord_div * 0.75 / 50.0)) * 50 if ord_div > 0 else 0

        stcg = ltcg = 0
        if rng.random() < cell["p_cap_gains"]:
            if rng.random() < 0.30:
                ltcg = -rng.randrange(1_500, 9_500, 500)
            else:
                ltcg = rng.randrange(1_500, max(3_000, int(target_agi * 0.20)), 500)
                stcg = rng.choice([0, -800, 1_200])

        # Itemized deductions calibrated to SOI `p_itemized`
        salt = mort = char = med = 0
        if rng.random() < min(0.95, cell["p_itemized"] * 1.25):
            std_est = int(tbl.get(f"standard_deduction.{status}"))
            salt = min(45_000, rng.randrange(6_000, max(12_000, int(target_agi * 0.09) + 6_000), 500))
            mort = rng.randrange(9_000, max(16_000, std_est), 500)
            char = rng.randrange(1_500, max(4_000, int(target_agi * 0.06) + 2_000), 250)
        elif stub >= 3 and rng.random() < 0.20:
            # Below-standard-deduction distractor itemized expenses (tests model doesn't over-trigger Schedule A!)
            salt = rng.randrange(2_000, 5_500, 500)
            char = rng.randrange(500, 2_000, 250)

        roth = rng.choice([1_000, 2_000]) if rng.random() < max(0.04, cell["p_savers"] * 1.35) else 0

        facts = {
            "state": rng.choice(states),
            "filing_status": status,
            "primary_age": primary_age,
            "spouse_age": spouse_age,
            "qualifying_children": kids,
            "w2_wages": w2_wages,
            "has_schedule_c": has_sched_c,
            "schedule_c_net_profit": sched_c_net,
            "taxable_interest": interest,
            "exempt_interest": 0,
            "ordinary_dividends": ord_div,
            "qualified_dividends": qual_div,
            "short_term_cap_gain": stcg,
            "long_term_cap_gain": ltcg,
            "medical_expenses": med,
            "state_local_taxes": salt,
            "mortgage_interest": mort,
            "charitable_cash": char,
            "roth_ira_contribution": roth,
            "is_full_time_student_or_dependent": False,
        }
        base_rec = _make_track1_record(
            f"track1_soi_{idx:03d}",
            f"SOI Stratified Household #{idx:03d} ({AGI_STUB_LABELS[stub]})",
            "soi_stratified",
            facts,
            tbl,
        )
        out.append(base_rec)
        if include_emtr_pairs and (idx % max(1, emtr_pair_stride) == 0):
            out.append(_make_emtr_perturbed_pair(base_rec, tbl, delta_wages=100))
    return out


def generate_cliff_households(
    count_per_cliff: int = 4,
    *,
    seed: int = 2027,
    include_emtr_pairs: bool = True,
    table: TaxTable | None = None,
) -> list[dict[str, Any]]:
    """Generate households within +/-5% of sharp statutory cliffs & phase-outs + paired +$100 wage perturbations."""
    tbl = table or load_2025_eval_table()
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    # Relative offsets strictly within [-4.5%, +4.5%] around each statutory boundary
    rel_offsets = (-0.035, -0.002, 0.003, 0.035)

    def _base_facts(**overrides: Any) -> dict[str, Any]:
        base = {
            "state": "CA",
            "filing_status": "single",
            "primary_age": 36,
            "spouse_age": 0,
            "qualifying_children": 0,
            "w2_wages": 0,
            "has_schedule_c": False,
            "schedule_c_net_profit": 0,
            "taxable_interest": 0,
            "exempt_interest": 0,
            "ordinary_dividends": 0,
            "qualified_dividends": 0,
            "short_term_cap_gain": 0,
            "long_term_cap_gain": 0,
            "medical_expenses": 0,
            "state_local_taxes": 0,
            "mortgage_interest": 0,
            "charitable_cash": 0,
            "roth_ira_contribution": 0,
            "is_full_time_student_or_dependent": False,
        }
        base.update(overrides)
        return base

    specs: list[tuple[str, str, float, dict[str, Any]]] = []
    for k in range(count_per_cliff):
        rel = rel_offsets[k % len(rel_offsets)]
        # 1. Saver's Credit 50% -> 20% and 10% -> 0% sharp AGI cliffs (§ 25B)
        sav_thresh = 23_750 if k % 2 == 0 else 39_500
        sav_wages = sav_thresh - 40 if k == 1 else int(round(sav_thresh * (1.0 + rel)))
        specs.append(
            (
                "savers_credit_cliff",
                "savers",
                float(sav_thresh),
                _base_facts(filing_status="single", w2_wages=sav_wages, roth_ira_contribution=2_000),
            )
        )

        # 2. EITC excessive investment income cliff (§ 32(i) $11,950 disqualified income limit)
        inv_thresh = 11_950
        inv_amt = int(round(inv_thresh * (1.0 + rel)))
        specs.append(
            (
                "eitc_investment_cliff",
                "eitc",
                float(inv_thresh),
                _base_facts(
                    filing_status="hoh",
                    qualifying_children=1,
                    w2_wages=19_500,
                    taxable_interest=inv_amt,
                ),
            )
        )

        # 3. EITC complete phase-out boundary (§ 32(a)(2)(B): 1 child single/HoH phases out near $50,434)
        eitc_end = 50_434
        eitc_wages = int(round(eitc_end * (1.0 + rel)))
        specs.append(
            (
                "eitc_phaseout_end",
                "eitc",
                float(eitc_end),
                _base_facts(filing_status="hoh", qualifying_children=1, w2_wages=eitc_wages),
            )
        )

        # 4. Child Tax Credit discrete $50-per-$1,000 phase-out step (§ 24(b)(1), (h)(3): $200,000 HoH / $400,000 MFJ)
        ctc_status = "hoh" if k % 2 == 0 else "mfj"
        ctc_thresh = 200_000 if ctc_status == "hoh" else 400_000
        ctc_wages = ctc_thresh - 30 if k == 1 else int(round(ctc_thresh * (1.0 + rel)))
        specs.append(
            (
                "ctc_phaseout_step",
                "ctc",
                float(ctc_thresh),
                _base_facts(
                    filing_status=ctc_status,
                    spouse_age=35 if ctc_status == "mfj" else 0,
                    qualifying_children=2,
                    w2_wages=ctc_wages,
                ),
            )
        )

        # 5. Net Investment Income Tax MAGI threshold (§ 1411: $200,000 single / $250,000 MFJ)
        niit_status = "single" if k % 2 == 0 else "mfj"
        niit_thresh = 200_000 if niit_status == "single" else 250_000
        nii = 30_000
        niit_wages = int(round(niit_thresh * (1.0 + rel))) - nii
        specs.append(
            (
                "niit_threshold",
                "niit",
                float(niit_thresh),
                _base_facts(
                    filing_status=niit_status,
                    spouse_age=40 if niit_status == "mfj" else 0,
                    w2_wages=niit_wages,
                    ordinary_dividends=nii,
                    qualified_dividends=20_000,
                ),
            )
        )

        # 6. Schedule SE $400 net-earnings threshold (§§ 1402(b)(2), 6017 -> $433.14 Schedule C net profit)
        se_profit_thresh = 433.14
        se_profit = round(se_profit_thresh * (1.0 + rel), 2)
        specs.append(
            (
                "se_tax_400_cliff",
                "se_tax",
                se_profit_thresh,
                _base_facts(
                    filing_status="single",
                    w2_wages=38_000 + rng.randrange(0, 2_000, 250),
                    has_schedule_c=True,
                    schedule_c_net_profit=se_profit,
                ),
            )
        )

        # 7. SALT $500,000 MAGI 30% cap phasedown (§ 164(b)(7))
        salt_thresh = 500_000
        salt_wages = int(round(salt_thresh * (1.0 + rel)))
        specs.append(
            (
                "salt_phasedown",
                "itemized",
                float(salt_thresh),
                _base_facts(
                    filing_status="mfj",
                    spouse_age=42,
                    w2_wages=salt_wages,
                    state_local_taxes=42_000,
                    mortgage_interest=22_000,
                ),
            )
        )

    for idx, (cliff_type, target_benefit, thresh_val, facts) in enumerate(specs):
        rec = _make_track1_record(
            f"track1_cliff_{cliff_type}_{idx:03d}",
            f"Cliff Boundary #{idx:03d}: {cliff_type}",
            "cliff_boundary",
            facts,
            tbl,
            extra_meta={
                "cliff_type": cliff_type,
                "within_5pct_threshold": True,
                "threshold_value": thresh_val,
                "target_benefit": target_benefit,
            },
        )
        rec["ground_truth"]["primary_eligible"] = bool(rec["ground_truth"]["benefits_claimed"].get(target_benefit, False))
        out.append(rec)
        if include_emtr_pairs:
            out.append(_make_emtr_perturbed_pair(rec, tbl, delta_wages=100))
    return out


# ── 6. Dataset Builder (`build_hybrid_dataset`) ──────────────────────────────────────────────


def build_hybrid_dataset(
    out_dir: Path = DEFAULT_DIR,
    *,
    vita_pdf: Path | None = None,
    fetch_vita: bool = False,
    vita_answer_key: Path | None = None,
    pe_repo: Path | None = None,
    download_pe: bool = False,
    pe_max_cases: int = 500,
    soi_csv: Path | None = None,
    fetch_soi: bool = False,
    soi_state: str = "",
    soi_cases: int = 90,
    cliff_cases_per_type: int = 4,
    include_emtr_pairs: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build the unified multi-track tax evaluation dataset and save JSONL + SOI priors + summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl = load_2025_eval_table()

    # 1. IRS SOI empirical distributions (reuse cached `*zpallagi.csv` in `out_dir` if present)
    eff_soi_csv = soi_csv
    if eff_soi_csv is None:
        cached_soi = sorted(out_dir.glob("*zpallagi.csv"), reverse=True)
        if cached_soi:
            eff_soi_csv = cached_soi[0]
    if fetch_soi and (eff_soi_csv is None or not eff_soi_csv.is_file()):
        eff_soi_csv = fetch_irs_soi_csv(out_dir)
    priors = parse_irs_soi_distributions(eff_soi_csv, state_filter=soi_state)
    (out_dir / "soi_priors.json").write_text(json.dumps(priors, indent=2) + "\n", encoding="utf-8")

    # 2. Track 1A: Official IRS Form 6744 PDF scenarios (optional/live or cached)
    track1_vita: list[dict[str, Any]] = []
    eff_pdf = vita_pdf or (out_dir / "f6744_2026.pdf")
    if fetch_vita and not eff_pdf.is_file():
        eff_pdf = fetch_irs_form_6744(out_dir)
    if eff_pdf.is_file():
        track1_vita = parse_track1_vita_scenarios(eff_pdf, answer_key_path=vita_answer_key)

    # 3. Track 1B: SOI-stratified + cliff-boundary + EMTR-perturbed verified households
    track1_soi = generate_soi_households(
        priors,
        count=soi_cases,
        seed=seed,
        include_emtr_pairs=include_emtr_pairs,
        table=tbl,
    )
    track1_cliffs = (
        generate_cliff_households(
            count_per_cliff=cliff_cases_per_type,
            seed=seed + 1,
            include_emtr_pairs=include_emtr_pairs,
            table=tbl,
        )
        if cliff_cases_per_type > 0
        else []
    )

    # 4. Track 2: PolicyEngine US statutory YAML unit tests (reuse cached `out_dir/policyengine-us` if present)
    track2_pe: list[dict[str, Any]] = []
    if pe_repo is not None:
        eff_pe = pe_repo
    elif (out_dir / "policyengine-us" / Path(POLICYENGINE_IRS_SUBPATH)).exists():
        eff_pe = out_dir / "policyengine-us"
    else:
        eff_pe = Path("./policyengine-us")
    if download_pe:
        eff_pe = download_policyengine_irs_tests(out_dir / "policyengine-us")
    if eff_pe.exists() and (eff_pe / Path(POLICYENGINE_IRS_SUBPATH)).exists():
        track2_pe = fetch_track2_policyengine_yaml(eff_pe, max_cases=pe_max_cases, seed=seed)

    all_rows = [*track1_vita, *track1_soi, *track1_cliffs, *track2_pe]
    out_file = out_dir / "hybrid_tax_eval.jsonl"
    write_jsonl(out_file, all_rows)

    summary = {
        "total_rows": len(all_rows),
        "by_track": dict(Counter(r["track"] for r in all_rows)),
        "by_cohort": dict(Counter(r.get("cohort", "other") for r in all_rows)),
        "soi_source": priors["source"],
        "gradable_rows": sum(1 for r in all_rows if not (r.get("ground_truth") or {}).get("needs_key_mapping")),
        "emtr_pairs": sum(1 for r in all_rows if r.get("perturbation_of")),
        "cliff_boundary_rows": sum(1 for r in all_rows if r.get("within_5pct_threshold")),
        "path": str(out_file),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ── 7. Prompt Preparation & Modal Candidate Runner (`prepare`, `run`) ────────────────────────


def build_eval_system_prompt(track: str, mode: str = "tools", table: TaxTable | None = None) -> str:
    schema_note = TRACK1_JSON_SCHEMA_NOTE if track == "1_unstructured_form_prep" else TRACK2_JSON_SCHEMA_NOTE
    routing_note = f"\n\n{TRACK1_FORM_ROUTING_RULES}" if track == "1_unstructured_form_prep" else ""
    if mode == "bare":
        return (
            "You are a U.S. federal individual tax specialist.\n\n"
            "Reply with these four tags in order and nothing outside them:\n"
            "<issue>Identify the taxpayer, tax year, filing status, and tax items/credits at issue.</issue>\n"
            "<authority>Cite the governing provisions strictly in standard form (e.g., 26 U.S.C. § 24(h), "
            "26 U.S.C. § 32(a), 26 U.S.C. § 1401). Never invent a section number.</authority>\n"
            "<calculation>Show every step-by-step derivation clearly.</calculation>\n"
            f"<answer>Provide ONLY the required JSON object.</answer>{routing_note}\n\n{schema_note}"
        )
    if mode != "tools":
        raise ValueError(f"Unknown mode: {mode!r} (expected 'tools' or 'bare')")
    tbl = table or load_2025_eval_table()
    vals = "\n".join(f"@tax:{k}" for k in sorted(tbl.values))
    return (
        "You are a U.S. federal individual tax specialist.\n\n"
        f"{TOOL_SURFACE_DOCS}\n\n"
        f"Available 2025 `@tax:` values:\n{vals}\n\n"
        "Workflow:\n"
        "1. Use `fb_ops` (`search` / `read_law`) to verify governing Title 26 U.S.C. / C.F.R. provisions and "
        "use `calc` for ALL arithmetic and `@tax:` parameter lookups.\n"
        "2. After receiving `fb_results`, output your final response with ONLY these four tags in order and no `fb_ops` block:\n"
        "<issue>Identify the taxpayer, tax year, filing status, and required determinations.</issue>\n"
        "<authority>Cite each verified provision in standard form (e.g., 26 U.S.C. § 32(i), 26 U.S.C. § 164(b)(7)). "
        "Never invent a section number.</authority>\n"
        "<calculation>Summarize the exact computed line items from `fb_results`.</calculation>\n"
        f"<answer>Output ONLY the required JSON object.</answer>{routing_note}\n\n{schema_note}"
    )


def build_eval_user_prompt(row: dict[str, Any]) -> str:
    if row["track"] == "1_unstructured_form_prep":
        extra = ""
        if row.get("target_benefit"):
            extra = (
                f"\n\nSet `eligibility_confidence` in [0.0, 1.0] to your confidence that this return qualifies "
                f"for `{row['target_benefit']}`."
            )
        return f"{row['prompt_context']}{extra}"
    want_keys = sorted((row.get("ground_truth_outputs") or {}).keys())
    return (
        f"Tax period: {row.get('period', '2025')}\n"
        f"Case: {row.get('name', row['eval_id'])}\n\n"
        f"Structured household inputs (JSON):\n{json.dumps(row['structured_inputs'], indent=2)}\n\n"
        f"Compute exact statutory values for these output variables: {want_keys}"
    )


def prompts_filename(mode: str = "tools") -> str:
    return "prompts_tools.jsonl" if mode == "tools" else "prompts.jsonl"


def prepare_hybrid_prompts(
    eval_dir: Path = DEFAULT_DIR,
    *,
    mode: str = "tools",
    track_filter: str = "all",
    limit: int = 0,
) -> dict[str, Any]:
    dataset_path = eval_dir / "hybrid_tax_eval.jsonl"
    if not dataset_path.is_file():
        build_hybrid_dataset(eval_dir)
    rows = [
        r
        for r in read_jsonl(dataset_path)
        if not (r.get("ground_truth") or {}).get("needs_key_mapping")
    ]
    if track_filter != "all":
        rows = [r for r in rows if r["track"] == track_filter]
    if limit > 0:
        rows = rows[:limit]

    tbl = load_2025_eval_table()
    sys_by_track = {
        t: build_eval_system_prompt(t, mode=mode, table=tbl)
        for t in ("1_unstructured_form_prep", "2_statutory_calculation")
    }
    prompts = [
        {
            "seedId": r["eval_id"],
            "track": r["track"],
            "cohort": r.get("cohort", ""),
            "mode": mode,
            "temperature": 0.0,
            "reasoning_effort": "xhigh",
            "messages": [
                {"role": "system", "content": sys_by_track[r["track"]]},
                {"role": "user", "content": build_eval_user_prompt(r)},
            ],
        }
        for r in rows
    ]
    out_file = eval_dir / prompts_filename(mode)
    write_jsonl(out_file, prompts)
    return {
        "prompts": len(prompts),
        "mode": mode,
        "by_track": dict(Counter(p["track"] for p in prompts)),
        "path": str(out_file),
    }


def run_hybrid_candidate(
    eval_dir: Path,
    tag: str,
    *,
    mode: str = "tools",
    model: str = DEFAULT_MODEL,
    lora: str = "",
    gpu: str = DEFAULT_GPU,
    max_usd: float = 5.0,
    samples: int = 1,
    concurrency: int = 24,
    max_turns: int = 5,
    max_tokens: int = 16384,
    fresh: bool = False,
    dry_run: bool = False,
) -> int:
    p_file = eval_dir / prompts_filename(mode)
    if not p_file.is_file():
        prepare_hybrid_prompts(eval_dir, mode=mode)
    replies = eval_dir / f"replies_{tag}.jsonl"

    if mode == "bare":
        rows = read_jsonl(p_file)
        if not rows:
            raise ValueError(f"{p_file} is empty")
        rate = GPU_USD_PER_HOUR.get(gpu.lower(), 7.49)
        seconds = max_usd / rate * 3600
        spec: dict[str, Any] = {"model": model, "gpu": gpu}
        if lora:
            spec["lora"] = lora
        cmd = [
            modal_python(), "-W", "ignore", "-m", "modal", "run", str(BAFFLE / "baffle_modal/forge_distill.py"),
            "--prompts-file", str(p_file.resolve()),
            "--out-file", str(replies.resolve()),
            "--teachers-json", json.dumps([spec]),
            "--samples-per-teacher", str(samples),
            "--concurrency", str(concurrency),
            "--max-tokens", str(max_tokens), "--explicit-max-tokens",
            "--request-timeout-s", "900",
            *(["--no-reply-cache"] if fresh else []),
        ]
        label = f"{model}+{lora}" if lora else model
        print(f"HybridTaxEval [{replies.stem}] {len(rows)} items on {gpu} ({label}); cap {seconds / 60:.0f} min (${max_usd:g})")
        if dry_run:
            print(subprocess.list2cmdline(cmd))
            return 0
        replies.unlink(missing_ok=True)
        started = time.monotonic()
        status = run_capped(cmd, BAFFLE, seconds, stop_app)
        minutes = (time.monotonic() - started) / 60
        print(f"{status}: {minutes:.1f} min, at most about ${minutes / 60 * rate:.2f}")
        if status != "ok" or not replies.is_file():
            return 1
        if request_errors(read_jsonl(replies)):
            return 1
        return 0

    from .harness import run_agentic_batch

    tbl = load_2025_eval_table()
    return run_agentic_batch(
        p_file,
        replies,
        model=model,
        lora=lora,
        gpu=gpu,
        max_usd=max_usd,
        samples=samples,
        concurrency=concurrency,
        max_turns=max_turns,
        max_tokens=max_tokens,
        repetition_penalty=1.03,
        table_resolver=lambda _sid: tbl,
        fresh=fresh,
        dry_run=dry_run,
    )


# ── 8. Statistical Distribution, Cliff/EMTR, and Form-Routing Grader ─────────────────────────


def extract_structured_prediction(visible_text: str) -> dict[str, Any] | None:
    """Extract the JSON payload from `<answer>...</answer>` (if 4-tag) or anywhere in `visible_text`."""
    if not visible_text:
        return None
    search_zone = m.group(4) if (m := FORMAT.fullmatch(visible_text)) else visible_text
    decoder = json.JSONDecoder()
    idx = 0
    best: dict[str, Any] | None = None
    while True:
        brace = search_zone.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(search_zone, brace)
            if isinstance(obj, dict):
                best = obj
                idx = end
                continue
        except json.JSONDecodeError:
            pass
        idx = brace + 1
    return best


def wasserstein_1d(samples_p: list[float], samples_q: list[float]) -> float:
    """Exact 1D Wasserstein-1 (Earth Mover's) distance between two empirical distributions."""
    if not samples_p or not samples_q:
        return 0.0
    sp = sorted(float(x) for x in samples_p)
    sq = sorted(float(x) for x in samples_q)
    if len(sp) == len(sq):
        return sum(abs(a - b) for a, b in zip(sp, sq)) / len(sp)

    points = sorted(set(sp) | set(sq))
    if len(points) <= 1:
        return 0.0
    ip = iq = 0
    np_len, nq_len = len(sp), len(sq)
    area = 0.0
    for k in range(len(points) - 1):
        x = points[k]
        while ip < np_len and sp[ip] <= x:
            ip += 1
        while iq < nq_len and sq[iq] <= x:
            iq += 1
        cdf_p = ip / np_len
        cdf_q = iq / nq_len
        area += abs(cdf_p - cdf_q) * (points[k + 1] - x)
    return area


def binned_kl_and_js_divergence(
    gt_samples: list[float],
    pred_samples: list[float],
    *,
    num_bins: int = 0,
    eps: float = 1e-6,
) -> dict[str, float]:
    """Compute smoothed binned KL(P_gt || P_pred) and symmetric JS divergence over 1D liability samples."""
    if not gt_samples or not pred_samples:
        return {"kl_gt_to_pred": 0.0, "js_divergence": 0.0, "bins": 0}
    lo = min(min(gt_samples), min(pred_samples))
    hi = max(max(gt_samples), max(pred_samples))
    if hi <= lo:
        return {"kl_gt_to_pred": 0.0, "js_divergence": 0.0, "bins": 1}

    bins = num_bins if num_bins > 0 else min(20, max(5, int(round(math.sqrt(len(gt_samples))))))
    width = (hi - lo) / bins
    c_gt = [0] * bins
    c_pr = [0] * bins
    for x in gt_samples:
        b = min(bins - 1, max(0, int((x - lo) / width)))
        c_gt[b] += 1
    for x in pred_samples:
        b = min(bins - 1, max(0, int((x - lo) / width)))
        c_pr[b] += 1

    tot_gt = len(gt_samples) + bins * eps
    tot_pr = len(pred_samples) + bins * eps
    p = [(c + eps) / tot_gt for c in c_gt]
    q = [(c + eps) / tot_pr for c in c_pr]
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]

    kl = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    js = 0.5 * sum(pi * math.log(pi / mi) for pi, mi in zip(p, m)) + 0.5 * sum(
        qi * math.log(qi / mi) for qi, mi in zip(q, m)
    )
    return {
        "kl_gt_to_pred": round(max(0.0, kl), 6),
        "js_divergence": round(max(0.0, js), 6),
        "bins": bins,
    }


def _to_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            return None
        return Decimal(str(val))
    s = str(val).strip().replace("$", "").replace(",", "")
    if not s:
        return None
    try:
        d = Decimal(s)
        return d if d.is_finite() else None
    except InvalidOperation:
        return None


def _pred_benefit_claimed(pred_obj: dict[str, Any], benefit: str) -> bool:
    forms = {canonicalize_form_name(f) for f in (pred_obj.get("required_forms") or []) if str(f).strip()}
    lines = pred_obj.get("form_1040_lines") if isinstance(pred_obj.get("form_1040_lines"), dict) else {}

    def _pos(key: str) -> bool:
        d = _to_decimal(lines.get(key))
        return d is not None and d > ZERO

    if benefit == "schedule_c":
        return "Schedule C" in forms
    if benefit == "itemized":
        return "Schedule A" in forms
    if benefit == "eitc":
        return _pos("27_eitc") or "Schedule EIC" in forms
    if benefit == "ctc":
        return _pos("19_ctc_nonrefundable") or _pos("28_actc") or "Schedule 8812" in forms
    if benefit == "savers":
        return _pos("20_schedule3_credits") or "Form 8880" in forms
    if benefit == "niit":
        return "Form 8960" in forms
    if benefit == "qbi":
        return _pos("13_qbi_deduction") or "Form 8995" in forms
    if benefit == "se_tax":
        return "Schedule SE" in forms
    return False


def grade_hybrid_eval(
    eval_dir: Path,
    tag: str,
    *,
    baseline_tag: str = "",
    index: set[str] | None = None,
) -> dict[str, Any]:
    """Grade Track 1 & Track 2 outputs across Form-Routing F1, SOI Take-Up/Drift, Cliff Brier/EMTR, and Citations."""
    items = {
        r["eval_id"]: r
        for r in read_jsonl(eval_dir / "hybrid_tax_eval.jsonl")
        if not (r.get("ground_truth") or {}).get("needs_key_mapping")
    }
    replies = read_jsonl(eval_dir / f"replies_{tag}.jsonl")
    priors_path = eval_dir / "soi_priors.json"
    priors = (
        json.loads(priors_path.read_text(encoding="utf-8"))
        if priors_path.is_file()
        else parse_irs_soi_distributions(None)
    )
    if index is None:
        clean_dir = _resolve_data_path("data/clean")
        index = load_index(clean_dir) if clean_dir.is_dir() else set()

    totals: Counter[str] = Counter()
    form_conf: dict[str, Counter[str]] = {f: Counter() for f in CANONICAL_FORMS}

    # Line-item trackers conditioned on exact routing vs misrouted
    line_stats: dict[str, dict[str, Any]] = {
        "all_items": {"items": 0, "exact_all_lines": 0, "lines_checked": 0, "lines_ok": 0, "mapes": []},
        "conditional_on_exact_routing": {"items": 0, "exact_all_lines": 0, "lines_checked": 0, "lines_ok": 0, "mapes": []},
        "misrouted_items": {"items": 0, "exact_all_lines": 0, "lines_checked": 0, "lines_ok": 0, "mapes": []},
    }

    # SOI take-up & liability drift trackers (on `soi_stratified` base population)
    soi_by_stub_pred: dict[int, Counter[str]] = defaultdict(Counter)
    soi_by_stub_gt: dict[int, Counter[str]] = defaultdict(Counter)
    gt_liabilities: list[float] = []
    pred_liabilities: list[float] = []

    # Cliff Brier & EMTR trackers
    brier_sq_errors: list[float] = []
    brier_by_cliff: dict[str, list[float]] = defaultdict(list)
    pred_net_tax_by_id: dict[str, Decimal] = {}
    gt_net_tax_by_id: dict[str, Decimal] = {}

    # Track 2 PolicyEngine statutory trackers
    t2_stats: dict[str, Any] = {"items": 0, "exact_items": 0, "vars_checked": 0, "vars_ok": 0, "mapes": []}

    item_scores: dict[str, float] = {}

    for row in replies:
        sid = row["seedId"]
        if sid not in items:
            continue
        item = items[sid]
        cands = row.get("candidates") or [{}]
        cand0 = cands[0]
        vis0, _ = split_thinking(cand0)
        finished = cand0.get("finishReason") == "stop"
        fmt_ok = bool(finished and FORMAT.fullmatch(vis0))
        pred0 = extract_structured_prediction(vis0) if finished else None

        cited = sorted(citations(vis0)) if vis0 else []
        checked_cites = [c for c in cited if c.startswith(("/us/usc/t26/", "/us/usc/t31/", "26cfr:", "31cfr:"))]
        invalid_cites = [c for c in checked_cites if index and c not in index]

        totals["n"] += 1
        totals["finished"] += int(finished)
        totals["format_4tag"] += int(fmt_ok)
        totals["json_parsed"] += int(pred0 is not None)
        totals["total_cites"] += len(checked_cites)
        totals["invalid_cites"] += len(invalid_cites)
        totals["items_with_invalid_cite"] += int(bool(invalid_cites))

        if item["track"] == "1_unstructured_form_prep":
            gt = item["ground_truth"]
            gt_forms = {canonicalize_form_name(f) for f in gt["required_forms"]}
            pred_forms = (
                {canonicalize_form_name(f) for f in (pred0.get("required_forms") or []) if str(f).strip()}
                if isinstance(pred0, dict)
                else set()
            )

            totals["t1_n"] += 1
            exact_forms = pred_forms == gt_forms
            totals["t1_exact_forms"] += int(exact_forms)

            all_forms_seen = set(CANONICAL_FORMS) | gt_forms | pred_forms
            for f in all_forms_seen:
                bucket = form_conf.setdefault(f, Counter())
                in_gt, in_pr = (f in gt_forms), (f in pred_forms)
                if in_gt and in_pr:
                    bucket["tp"] += 1
                elif in_pr and not in_gt:
                    bucket["fp"] += 1
                elif in_gt and not in_pr:
                    bucket["fn"] += 1
                else:
                    bucket["tn"] += 1

            # Line-item dollar accuracy (tolerance $1.00; $12.00 on 27_eitc / net_tax_liability when EITC > 0 for $50 table bins)
            gt_lines: dict[str, float] = gt["form_1040_lines"]
            pred_lines = pred0.get("form_1040_lines") if (isinstance(pred0, dict) and isinstance(pred0.get("form_1040_lines"), dict)) else {}
            item_lines_ok = 0
            item_mapes: list[float] = []
            has_eitc = Decimal(str(gt_lines.get("27_eitc", 0))) > ZERO
            for lk, gv_raw in gt_lines.items():
                gv = Decimal(str(gv_raw))
                pv = _to_decimal(pred_lines.get(lk))
                tol = Decimal("12") if (has_eitc and lk in {"27_eitc", "net_tax_liability"}) else TOLERANCE
                ok = pv is not None and abs(pv - gv) <= tol
                item_lines_ok += int(ok)
                if pv is None:
                    item_mapes.append(1.0)
                elif abs(gv) >= Decimal("1"):
                    item_mapes.append(float(min(Decimal("5"), abs(pv - gv) / abs(gv))))
                else:
                    item_mapes.append(0.0 if abs(pv - gv) <= tol else 1.0)

            all_lines_exact = item_lines_ok == len(gt_lines)
            route_bucket = "conditional_on_exact_routing" if exact_forms else "misrouted_items"
            for b_key in ("all_items", route_bucket):
                st = line_stats[b_key]
                st["items"] += 1
                st["exact_all_lines"] += int(all_lines_exact)
                st["lines_checked"] += len(gt_lines)
                st["lines_ok"] += item_lines_ok
                st["mapes"].extend(item_mapes)

            # Composite item score in [0, 1]: 40% form-routing F1 + 60% line-item match rate (0 if invalid citation)
            tp_i = len(gt_forms & pred_forms)
            f1_i = (2 * tp_i / (len(gt_forms) + len(pred_forms))) if (gt_forms or pred_forms) else 1.0
            line_rate_i = item_lines_ok / max(1, len(gt_lines))
            item_scores[sid] = 0.0 if invalid_cites else round(0.4 * f1_i + 0.6 * line_rate_i, 4)

            gt_net = Decimal(str(gt_lines["net_tax_liability"]))
            gt_net_tax_by_id[sid] = gt_net
            pv_net = _to_decimal(pred_lines.get("net_tax_liability"))
            if pv_net is None and _to_decimal(pred_lines.get("24_total_tax")) is not None:
                pv_net = (
                    (_to_decimal(pred_lines.get("24_total_tax")) or ZERO)
                    - (_to_decimal(pred_lines.get("27_eitc")) or ZERO)
                    - (_to_decimal(pred_lines.get("28_actc")) or ZERO)
                )
            if pv_net is not None:
                pred_net_tax_by_id[sid] = pv_net

            # Dimension A: SOI population benefit take-up & liability distribution drift
            if item.get("cohort") == "soi_stratified":
                stub = int(item.get("agi_stub") or gt.get("agi_stub") or 1)
                soi_by_stub_gt[stub]["n"] += 1
                soi_by_stub_pred[stub]["n"] += 1
                for ben in ("schedule_c", "itemized", "eitc", "ctc", "savers"):
                    if gt["benefits_claimed"].get(ben):
                        soi_by_stub_gt[stub][ben] += 1
                    if isinstance(pred0, dict) and _pred_benefit_claimed(pred0, ben):
                        soi_by_stub_pred[stub][ben] += 1
                gt_liabilities.append(float(gt_net))
                if pv_net is not None:
                    pred_liabilities.append(float(pv_net))

            # Dimension B1: Cliff-boundary Brier score across k rollouts or explicit confidence
            if item.get("within_5pct_threshold") and item.get("target_benefit"):
                target_ben = str(item["target_benefit"])
                y_true = 1.0 if gt["benefits_claimed"].get(target_ben) else 0.0
                probs: list[float] = []
                for c in cands:
                    c_vis, _ = split_thinking(c)
                    c_obj = extract_structured_prediction(c_vis)
                    if not isinstance(c_obj, dict):
                        continue
                    claimed = _pred_benefit_claimed(c_obj, target_ben)
                    raw_conf = c_obj.get("eligibility_confidence")
                    if len(cands) == 1 and isinstance(raw_conf, (int, float)) and math.isfinite(float(raw_conf)):
                        p_c = max(0.0, min(1.0, float(raw_conf)))
                    else:
                        p_c = 1.0 if claimed else 0.0
                    probs.append(p_c)
                p_hat = (sum(probs) / len(probs)) if probs else 0.5
                sq_err = (p_hat - y_true) ** 2
                brier_sq_errors.append(sq_err)
                brier_by_cliff[str(item.get("cliff_type", "other"))].append(sq_err)

        elif item["track"] == "2_statutory_calculation":
            gt_out: dict[str, Any] = item["ground_truth_outputs"]
            raw_pred_out = (
                pred0.get("outputs")
                if (isinstance(pred0, dict) and isinstance(pred0.get("outputs"), dict))
                else (pred0 if isinstance(pred0, dict) else {})
            )
            tol2 = Decimal(str(item.get("error_margin", 1.0)))
            v_ok = 0
            for vk, gv_any in gt_out.items():
                pv_any = raw_pred_out.get(vk)
                if isinstance(gv_any, bool):
                    ok = isinstance(pv_any, bool) and pv_any == gv_any
                    t2_stats["mapes"].append(0.0 if ok else 1.0)
                else:
                    gv_d = _to_decimal(gv_any)
                    pv_d = _to_decimal(pv_any)
                    if gv_d is not None:
                        ok = pv_d is not None and abs(pv_d - gv_d) <= tol2
                        if pv_d is None:
                            t2_stats["mapes"].append(1.0)
                        elif abs(gv_d) >= ONE:
                            t2_stats["mapes"].append(float(min(Decimal("5"), abs(pv_d - gv_d) / abs(gv_d))))
                        else:
                            t2_stats["mapes"].append(0.0 if ok else 1.0)
                    else:
                        ok = str(pv_any).strip().lower() == str(gv_any).strip().lower()
                        t2_stats["mapes"].append(0.0 if ok else 1.0)
                v_ok += int(ok)

            t2_stats["items"] += 1
            t2_stats["exact_items"] += int(v_ok == len(gt_out))
            t2_stats["vars_checked"] += len(gt_out)
            t2_stats["vars_ok"] += v_ok
            item_scores[sid] = 0.0 if invalid_cites else round(v_ok / max(1, len(gt_out)), 4)

    # Aggregate Dimension C: Form-Routing Multi-Label Precision / Recall / F1
    per_form_metrics: dict[str, dict[str, Any]] = {}
    tp_all = fp_all = fn_all = 0
    macro_f1s: list[float] = []
    for f, c in sorted(form_conf.items()):
        tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
        if (tp + fp + fn) == 0:
            continue
        tp_all += tp
        fp_all += fp
        fn_all += fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        macro_f1s.append(f1)
        per_form_metrics[f] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision_pct": round(prec * 100, 2),
            "recall_pct": round(rec * 100, 2),
            "f1_pct": round(f1 * 100, 2),
        }

    micro_p = tp_all / (tp_all + fp_all) if (tp_all + fp_all) else 0.0
    micro_r = tp_all / (tp_all + fn_all) if (tp_all + fn_all) else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0

    def _fmt_line_bucket(st: dict[str, Any]) -> dict[str, Any]:
        n_it = st["items"]
        n_ln = st["lines_checked"]
        return {
            "n": n_it,
            "exact_all_lines_pct": round(st["exact_all_lines"] / n_it * 100, 2) if n_it else 0.0,
            "line_within_tolerance_pct": round(st["lines_ok"] / n_ln * 100, 2) if n_ln else 0.0,
            "mean_mape_pct": round(sum(st["mapes"]) / len(st["mapes"]) * 100, 2) if st["mapes"] else 0.0,
        }

    # Aggregate Dimension A: SOI Benefit Take-Up Calibration & Liability Distribution Drift
    soi_by_stub_report: dict[str, Any] = {}
    takeup_gaps: list[float] = []
    soi_priors_by_stub = priors.get("by_agi_stub") or {}
    for stub in sorted(soi_by_stub_gt):
        n_b = max(1, soi_by_stub_gt[stub]["n"])
        p_cell = soi_priors_by_stub.get(str(stub)) or NATIONAL_SOI_BASELINE[stub]
        stub_entry: dict[str, Any] = {"n": soi_by_stub_gt[stub]["n"], "label": AGI_STUB_LABELS.get(stub, str(stub))}
        for ben, p_key in (
            ("schedule_c", "p_schedule_c"),
            ("itemized", "p_itemized"),
            ("eitc", "p_eitc"),
            ("ctc", "p_ctc"),
            ("savers", "p_savers"),
        ):
            p_soi = float(p_cell.get(p_key, 0.0))
            p_gt = soi_by_stub_gt[stub][ben] / n_b
            p_llm = soi_by_stub_pred[stub][ben] / n_b
            takeup_gaps.append(abs(p_llm - p_gt))
            stub_entry[ben] = {
                "p_soi_prior": round(p_soi, 4),
                "p_sample_gt": round(p_gt, 4),
                "p_llm": round(p_llm, 4),
                "abs_gap_vs_gt": round(abs(p_llm - p_gt), 4),
                "abs_gap_vs_soi": round(abs(p_llm - p_soi), 4),
            }
        soi_by_stub_report[str(stub)] = stub_entry

    drift = {
        "evaluated_soi_households": len(pred_liabilities),
        "wasserstein_1_usd": round(wasserstein_1d(gt_liabilities, pred_liabilities), 2),
        **binned_kl_and_js_divergence(gt_liabilities, pred_liabilities),
    }

    # Aggregate Dimension B2: Paired +$100 Wage Perturbation EMTR Error
    emtr_errors: list[float] = []
    emtr_by_cliff: dict[str, list[float]] = defaultdict(list)
    jump_matches = jump_total = 0
    for sid, item in items.items():
        base_id = item.get("perturbation_of")
        if not base_id or sid not in gt_net_tax_by_id or base_id not in gt_net_tax_by_id:
            continue
        dw = Decimal(str(item.get("delta_wages", 100)))
        if dw <= ZERO:
            continue
        emtr_gt = float((gt_net_tax_by_id[sid] - gt_net_tax_by_id[base_id]) / dw)
        if sid in pred_net_tax_by_id and base_id in pred_net_tax_by_id:
            emtr_llm = float((pred_net_tax_by_id[sid] - pred_net_tax_by_id[base_id]) / dw)
            err = abs(emtr_llm - emtr_gt)
            emtr_errors.append(err)
            emtr_by_cliff[str(item.get("cliff_type", "general_bracket"))].append(err)
            # Check whether model detects sharp cliff jumps (|EMTR| > 40% or negative phase-in slope)
            if emtr_gt > 0.40 or emtr_gt < -0.05:
                jump_total += 1
                if (emtr_gt > 0.40 and emtr_llm > 0.40) or (emtr_gt < -0.05 and emtr_llm < -0.05):
                    jump_matches += 1

    n_all = max(1, totals["n"])
    t1_n = max(1, totals["t1_n"])
    overall = {
        "n": totals["n"],
        "finished_pct": round(totals["finished"] / n_all * 100, 2),
        "format_4tag_pct": round(totals["format_4tag"] / n_all * 100, 2),
        "json_parsed_pct": round(totals["json_parsed"] / n_all * 100, 2),
        "mean_composite_score_pct": round(sum(item_scores.values()) / len(item_scores) * 100, 2) if item_scores else 0.0,
        "total_checked_citations": totals["total_cites"],
        "invalid_citation_count": totals["invalid_cites"],
        "invalid_cite_items_pct": round(totals["items_with_invalid_cite"] / n_all * 100, 2),
    }

    report: dict[str, Any] = {
        "tag": tag,
        "overall": overall,
        "form_routing": {
            "track1_n": totals["t1_n"],
            "exact_form_set_match_pct": round(totals["t1_exact_forms"] / t1_n * 100, 2) if totals["t1_n"] else 0.0,
            "micro_precision_pct": round(micro_p * 100, 2),
            "micro_recall_pct": round(micro_r * 100, 2),
            "micro_f1_pct": round(micro_f1 * 100, 2),
            "macro_f1_pct": round(sum(macro_f1s) / len(macro_f1s) * 100, 2) if macro_f1s else 0.0,
            "per_form": per_form_metrics,
            "line_item_accuracy": {k: _fmt_line_bucket(v) for k, v in line_stats.items()},
        },
        "statistical_benefits": {
            "mean_abs_takeup_gap_vs_gt_pct": round(sum(takeup_gaps) / len(takeup_gaps) * 100, 2) if takeup_gaps else 0.0,
            "distribution_drift": drift,
            "by_agi_stub": soi_by_stub_report,
        },
        "cliff_and_emtr": {
            "cliff_brier_n": len(brier_sq_errors),
            "cliff_brier_score": round(sum(brier_sq_errors) / len(brier_sq_errors), 4) if brier_sq_errors else None,
            "brier_by_cliff_type": {
                k: round(sum(v) / len(v), 4) for k, v in sorted(brier_by_cliff.items()) if v
            },
            "emtr_pairs_evaluated": len(emtr_errors),
            "emtr_mae_pct_points": round(sum(emtr_errors) / len(emtr_errors) * 100, 2) if emtr_errors else None,
            "emtr_mae_by_cliff_pct_points": {
                k: round(sum(v) / len(v) * 100, 2) for k, v in sorted(emtr_by_cliff.items()) if v
            },
            "cliff_jump_detection_pct": round(jump_matches / jump_total * 100, 2) if jump_total else None,
        },
        "track2_statutory": {
            "n": t2_stats["items"],
            "exact_case_match_pct": round(t2_stats["exact_items"] / t2_stats["items"] * 100, 2) if t2_stats["items"] else 0.0,
            "var_within_margin_pct": round(t2_stats["vars_ok"] / t2_stats["vars_checked"] * 100, 2)
            if t2_stats["vars_checked"]
            else 0.0,
            "mean_mape_pct": round(sum(t2_stats["mapes"]) / len(t2_stats["mapes"]) * 100, 2) if t2_stats["mapes"] else 0.0,
        },
        "scores": item_scores,
    }

    if baseline_tag:
        base_path = eval_dir / f"report_{baseline_tag}.json"
        if base_path.is_file():
            base_obj = json.loads(base_path.read_text(encoding="utf-8"))
            base_scores = base_obj.get("scores") or {}
            if item_scores and base_scores:
                report["vs_baseline"] = {"baseline": baseline_tag, **paired_score_delta(base_scores, item_scores)}

    (eval_dir / f"report_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in report.items() if k != "scores"}


# ── CLI ──────────────────────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m taxkit.eval_gen")
    sub = ap.add_subparsers(dest="command", required=True)

    p_bld = sub.add_parser("build", help="Generate hybrid_tax_eval.jsonl (VITA 6744 + SOI households + PolicyEngine YAML)")
    p_bld.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_bld.add_argument("--vita-pdf", type=Path, default=None, help="Local Form 6744 PDF path")
    p_bld.add_argument("--fetch-vita", action="store_true", help="Download IRS Form 6744 PDF from irs.gov")
    p_bld.add_argument("--vita-answer-key", type=Path, default=None, help="Optional VITA Link & Learn answer key JSON")
    p_bld.add_argument("--pe-repo", type=Path, default=None, help="Local policyengine-us repository directory")
    p_bld.add_argument("--download-pe", action="store_true", help="Stream-extract PolicyEngine IRS YAML tests from GitHub")
    p_bld.add_argument("--pe-max-cases", type=int, default=500)
    p_bld.add_argument("--soi-csv", type=Path, default=None, help="Local IRS SOI ZIP/All-AGI CSV path")
    p_bld.add_argument("--fetch-soi", action="store_true", help="Download IRS SOI *zpallagi.csv from irs.gov")
    p_bld.add_argument("--soi-state", default="", help="Optional 2-letter state filter for SOI marginals (e.g. CA, NY)")
    p_bld.add_argument("--soi-cases", type=int, default=90, help="Number of SOI-stratified synthetic households")
    p_bld.add_argument("--cliff-cases-per-type", type=int, default=4, help="Households per statutory cliff/phase-out boundary")
    p_bld.add_argument("--no-emtr-pairs", action="store_true", help="Skip paired +$100 wage perturbation items")
    p_bld.add_argument("--seed", type=int, default=2026)

    p_prep = sub.add_parser("prepare", help="Prepare prompts.jsonl / prompts_tools.jsonl from hybrid_tax_eval.jsonl")
    p_prep.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_prep.add_argument("--mode", default="tools", choices=["tools", "bare"])
    p_prep.add_argument("--track", default="all", choices=["all", "1_unstructured_form_prep", "2_statutory_calculation"])
    p_prep.add_argument("--limit", type=int, default=0)

    p_run = sub.add_parser("run", help="Run candidate evaluation via Modal E2EE harness or forge_distill")
    p_run.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--mode", default="tools", choices=["tools", "bare"])
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--lora", default="")
    p_run.add_argument("--gpu", default=DEFAULT_GPU)
    p_run.add_argument("--samples", type=int, default=1, help="Rollouts per item (>1 enables multi-sample Brier calibration)")
    p_run.add_argument("--concurrency", type=int, default=24)
    p_run.add_argument("--max-turns", type=int, default=5)
    p_run.add_argument("--max-tokens", type=int, default=16384)
    p_run.add_argument("--max-usd", type=float, required=True)
    p_run.add_argument("--fresh", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")

    p_grd = sub.add_parser("grade", help="Score candidate replies on Form-Routing F1, SOI Drift, Cliff Brier/EMTR, and Citations")
    p_grd.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_grd.add_argument("--tag", required=True)
    p_grd.add_argument("--baseline", default="")

    args = ap.parse_args(argv)
    for slug in (getattr(args, "tag", "ok"), getattr(args, "baseline", "") or "ok"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", slug):
            ap.error(f"invalid slug: {slug}")

    if args.command == "build":
        res = build_hybrid_dataset(
            args.dir,
            vita_pdf=args.vita_pdf,
            fetch_vita=args.fetch_vita,
            vita_answer_key=args.vita_answer_key,
            pe_repo=args.pe_repo,
            download_pe=args.download_pe,
            pe_max_cases=args.pe_max_cases,
            soi_csv=args.soi_csv,
            fetch_soi=args.fetch_soi,
            soi_state=args.soi_state,
            soi_cases=args.soi_cases,
            cliff_cases_per_type=args.cliff_cases_per_type,
            include_emtr_pairs=not args.no_emtr_pairs,
            seed=args.seed,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.command == "prepare":
        print(json.dumps(prepare_hybrid_prompts(args.dir, mode=args.mode, track_filter=args.track, limit=args.limit), indent=2))
        return 0
    if args.command == "run":
        return run_hybrid_candidate(
            args.dir,
            args.tag,
            mode=args.mode,
            model=args.model,
            lora=args.lora,
            gpu=args.gpu,
            max_usd=args.max_usd,
            samples=args.samples,
            concurrency=args.concurrency,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            fresh=args.fresh,
            dry_run=args.dry_run,
        )
    if args.command == "grade":
        print(json.dumps(grade_hybrid_eval(args.dir, args.tag, baseline_tag=args.baseline), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
#!/usr/bin/env python3
"""Unified Tax Eval Generator entrypoint (`build_tax_eval.py`).

Generates `data/eval/hybrid_tax_eval/hybrid_tax_eval.jsonl` combining:
  1. Track 1: IRS VITA/TCE Form 6744 PDF unstructured scenarios + SOI-stratified & cliff-boundary
     households with exact 2025 Form 1040 line-item, credit, and multi-label form-routing ground truth.
  2. Track 2: PolicyEngine US IRS statutory YAML unit tests (`policyengine_us/tests/policy/baseline/gov/irs`).

Examples (from `fedbot/`):
    python build_tax_eval.py
    python build_tax_eval.py --fetch-vita --fetch-soi --download-pe
    python -X utf8 -m taxkit.eval_gen prepare --mode tools
    python -X utf8 -m taxkit.eval_gen grade --tag fedbot_v3 --baseline stock_tools
"""

from __future__ import annotations

import sys

from taxkit.eval_gen import (
    DEFAULT_DIR as DATA_DIR,
    build_hybrid_dataset,
    download_policyengine_irs_tests,
    fetch_irs_form_6744,
    fetch_irs_soi_csv,
    fetch_track2_policyengine_yaml,
    main as _eval_gen_main,
    parse_irs_soi_distributions,
    parse_track1_vita_scenarios,
)

__all__ = [
    "DATA_DIR",
    "build_hybrid_dataset",
    "download_policyengine_irs_tests",
    "fetch_irs_form_6744",
    "fetch_irs_soi_csv",
    "fetch_track2_policyengine_yaml",
    "parse_irs_soi_distributions",
    "parse_track1_vita_scenarios",
]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0].startswith("-"):
        args = ["build", *args]
    return _eval_gen_main(args)


if __name__ == "__main__":
    sys.exit(main())
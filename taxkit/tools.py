"""Minimal 3-op `fb_ops` runtime (`search`, `read_law`, `calc`) shared across evals, teacher rollouts, and the private app.

Tool surface:
  - `{"op": "search", "query": "installment sale related party second disposition", "k": 5}`
  - `{"op": "read_law", "cite": "26 U.S.C. § 453(e)", "max_chars": 4500}`
  - `{"op": "calc", "id": "ratio", "expr": "cents(390000 / 420000)"}`
    or `{"op": "calc", "id": "tax", "fn": "income_tax", "args": {"taxable": "@calc:ti", "brackets": "@tax:brackets.single"}}`
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from .calc import FENCE, CalcError, evaluate, parse_all_ops
from .search import TaxCorpus, default_corpus
from .values import TaxTable, TaxValueError

ALLOWED_OPS = frozenset({"search", "read_law", "calc"})

TOOL_SURFACE_DOCS = f"""\
You have a deterministic `fb_ops` tool surface with 3 operations (`search`, `read_law`, `calc`).
To call tools, emit ONE fenced `{FENCE}fb_ops` JSON block and stop so the runtime returns `{FENCE}fb_results`:
{FENCE}fb_ops
{{"ops": [
  {{"op": "search", "query": "part gift part sale basis allocation", "k": 4}},
  {{"op": "read_law", "cite": "26 C.F.R. § 1.1015-4"}},
  {{"op": "calc", "id": "basis", "expr": "max(600000, 350000) + cents(95000 * (800000 / 1050000))"}}
]}}
{FENCE}

Operations:
1. `search` (`query`, `k`?=5): BM25 + section-number search over current Title 26 & Title 31 U.S.C. and C.F.R. (repealed sections already removed).
2. `read_law` (`cite`, `max_chars`?=4500): Read the exact statutory/regulatory text and verified sub-provisions for a citation (e.g., `"26 U.S.C. § 453(e)"`, `"26 C.F.R. § 15a.453-1"`, `"31 U.S.C. § 5314"`). Look up unfamiliar subsections instead of guessing section numbers!
3. `calc` (`id`, plus either `expr` or `fn`+`args`): Exact `Decimal` evaluator.
   - `expr` supports `+`, `-`, `*`, `/`, `//`, comparisons, `min(...)`, `max(...)`, `abs(...)`, `sum(...)`, `cents(x)`, `round(x, n)`, `@tax:<key>`, and `@calc:<id>` / `@calc:<id>.<field>`.
   - Built-in `fn` helpers:
     * `total(values)`
     * `subtract(a, b, floor_zero=false)`
     * `standard_deduction(base, additional=0, additional_count=0)`
     * `income_tax(taxable, brackets)` -> regular tax on ordinary taxable income using `@tax:brackets.<status>`
     * `stacked_ltcg_tax(ordinary_taxable, preferential_gain, ltcg_brackets)` -> preferential LTCG tax ONLY using `@tax:ltcg_brackets.<status>` (add `income_tax(ordinary_taxable, @tax:brackets.<status>)` for combined regular tax)
     * `self_employment_tax(net_profit, wage_base, w2_wages=0)` -> `{{net_earnings, se_tax, deductible_half}}`
     * `niit_tax(magi, net_investment_income, threshold)` -> `{{base, tax}}`
     * `capital_gains(short, long, loss_limit, carry_short=0, carry_long=0)` -> `{{net, deductible_loss, carry_short, carry_long, carry_total}}`
     * `home_sale(gain, months_owned, months_used, used_exclusion_recently, limit)` -> `{{excluded, taxable, check_partial_exclusion}}`
     * `wash_sale(loss, shares_sold, replacement_shares, days_between=null)` -> `{{disallowed, allowed, basis_increase}}`
     * `fbar(max_balances, threshold)` -> `{{aggregate, required}}`"""


def _serialize(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize(x) for x in obj]
    return obj


def execute_fb_ops(
    text: str,
    *,
    table: TaxTable | None = None,
    corpus: TaxCorpus | None = None,
    calc_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Parse and run any `fb_ops` block in `text`.

    Returns `(observation_payload_or_None, updated_calc_state)`.
    If `text` contains no `fb_ops` block, returns `(None, calc_state)`.
    """
    state = dict(calc_state or {})
    eff_table = table or TaxTable(2025, "official", {})
    try:
        ops = parse_all_ops(text)
    except (CalcError, ValueError) as e:
        return {"error": str(e)[:300]}, state
    if not ops:
        return None, state

    eff_corpus = corpus or default_corpus()
    search_out: list[dict[str, Any]] = []
    law_out: list[dict[str, Any]] = []
    calc_out: dict[str, Any] = {}
    errors: list[str] = []

    for op in ops:
        kind = op.get("op")
        if kind not in ALLOWED_OPS:
            errors.append(f"unknown op {kind!r}; valid ops are search, read_law, calc")
            continue
        if kind == "search":
            q = str(op.get("query") or "").strip()
            if not q:
                errors.append("search requires non-empty 'query'")
                continue
            hits = eff_corpus.search(q, k=int(op.get("k") or 5), scope=str(op.get("scope") or "all"))
            search_out.append({"query": q, "hits": hits})
        elif kind == "read_law":
            cite = str(op.get("cite") or op.get("id") or "").strip()
            if not cite:
                errors.append("read_law requires 'cite'")
                continue
            law_out.append(eff_corpus.get(cite, max_chars=int(op.get("max_chars") or 4500)))
        elif kind == "calc":
            try:
                step_id = str(op.get("id") or "")
                state = evaluate([op], eff_table, initial=state, allow_overwrite=True)
                calc_out[step_id] = state[step_id]
            except (CalcError, TaxValueError, ValueError) as e:
                errors.append(str(e)[:300])

    payload: dict[str, Any] = {}
    if search_out:
        payload["search"] = search_out
    if law_out:
        payload["law"] = law_out
    if calc_out:
        payload["results"] = _serialize(calc_out)
    if errors:
        payload["errors"] = errors
    return payload, state


def format_fb_results(payload: dict[str, Any]) -> str:
    return f"{FENCE}fb_results\n{json.dumps(payload, ensure_ascii=False, default=str)}\n{FENCE}"
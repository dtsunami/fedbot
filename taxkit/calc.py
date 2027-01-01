"""Deterministic calculators & safe Decimal expression evaluator the model calls instead of doing arithmetic.

A calculation is a list of steps, each `{"id", "fn", "args"}` (or `{"op": "calc", "id", "fn", "args"}`, or
an expression step `{"op": "calc", "id", "expr": "..."}`). Arguments and expressions may reference numbers,
`@tax:<key>` values, or `@calc:<id>` / `@calc:<id>.<field>` results of earlier steps.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
from decimal import ROUND_HALF_UP, Decimal, DecimalException
from typing import Any, Callable

from .values import REF, TaxTable, TaxValueError

ZERO = Decimal(0)
ONE = Decimal(1)
FENCE = "`" * 3
OPS_BLOCK = re.compile(
    rf"^{FENCE}fb_ops[ \t]*\n(.*?)\n{FENCE}(?=[ \t]*(?:</calculation>|\r?\n|$))",
    re.DOTALL | re.MULTILINE,
)
_EXPR_REF_RE = re.compile(r"@(?:tax|calc):[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")


class CalcError(ValueError):
    """A calculation is malformed or cannot be evaluated."""


def cents(v: Decimal) -> Decimal:
    return v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def round_dollars(v: Decimal) -> Decimal:
    return v.quantize(Decimal("1"), rounding=ROUND_HALF_UP)


def total(values: list[Decimal]) -> Decimal:
    return sum(values, ZERO)


def subtract(a: Decimal, b: Decimal, floor_zero: bool = False) -> Decimal:
    return max(ZERO, a - b) if floor_zero else a - b


def standard_deduction(base: Decimal, additional: Decimal = ZERO, additional_count: Decimal = ZERO) -> Decimal:
    """Base plus age/blindness amounts. Does not cover people claimed as dependents."""
    return base + additional * additional_count


def income_tax(taxable: Decimal, brackets: list) -> Decimal:
    """Progressive bracket tax. `brackets` is `[[upper_bound_or_null, rate], ...]` in ascending order."""
    tax, lower = ZERO, ZERO
    for upper, rate in brackets:
        top = taxable if upper is None else min(taxable, upper)
        if top > lower:
            tax += (top - lower) * rate
        if upper is None or taxable <= upper:
            return cents(tax)
        lower = upper
    raise CalcError("the last bracket must have no upper bound")


def stacked_ltcg_tax(ordinary_taxable: Decimal, preferential_gain: Decimal, brackets: list) -> Decimal:
    """26 U.S.C. § 1(h) stacked preferential LTCG / qualified-dividend tax (`0% / 15% / 20%`)."""
    if not isinstance(brackets, list) or not brackets or not isinstance(brackets[0], (list, tuple)) or len(brackets[0]) != 2:
        raise CalcError("stacked_ltcg_tax requires @tax:ltcg_brackets.<status>")
    first_rate = brackets[0][1] if isinstance(brackets[0][1], Decimal) else Decimal(str(brackets[0][1]))
    if first_rate != ZERO:
        raise CalcError(
            "stacked_ltcg_tax requires preferential @tax:ltcg_brackets.<status> (0%/15%/20%), not ordinary "
            "@tax:brackets.<status>; also compute ordinary tax with income_tax(ordinary_taxable, @tax:brackets.<status>) and add both"
        )
    ord_base = max(ZERO, ordinary_taxable)
    pref = max(ZERO, preferential_gain)
    if pref == ZERO:
        return cents(ZERO)
    return cents(income_tax(ord_base + pref, brackets) - income_tax(ord_base, brackets))


def self_employment_tax(
    net_profit: Decimal,
    wage_base: Decimal,
    w2_wages: Decimal = ZERO,
    net_earnings_factor: Decimal = Decimal("0.9235"),
    oasdi_rate: Decimal = Decimal("0.124"),
    hi_rate: Decimal = Decimal("0.029"),
) -> dict[str, Decimal]:
    """26 U.S.C. §§ 1401, 1402(a)(12), and 164(f) self-employment tax + 50% above-the-line deduction."""
    if net_profit <= ZERO:
        return {"net_earnings": ZERO, "se_tax": ZERO, "deductible_half": ZERO}
    net_earnings = cents(net_profit * net_earnings_factor)
    if net_earnings < Decimal("400"):
        return {"net_earnings": net_earnings, "se_tax": ZERO, "deductible_half": ZERO}
    rem_oasdi_cap = max(ZERO, wage_base - max(ZERO, w2_wages))
    oasdi_taxable = min(net_earnings, rem_oasdi_cap)
    se_tax = cents(oasdi_taxable * oasdi_rate + net_earnings * hi_rate)
    return {
        "net_earnings": net_earnings,
        "se_tax": se_tax,
        "deductible_half": cents(se_tax / Decimal(2)),
    }


def niit_tax(
    magi: Decimal,
    net_investment_income: Decimal,
    threshold: Decimal,
    rate: Decimal = Decimal("0.038"),
) -> dict[str, Decimal]:
    """26 U.S.C. § 1411 Net Investment Income Tax (`3.8%` on lesser of NII or MAGI excess over threshold)."""
    excess_magi = max(ZERO, magi - threshold)
    nii = max(ZERO, net_investment_income)
    base = min(nii, excess_magi)
    return {"base": base, "tax": cents(base * rate)}


def capital_gains(
    short: Decimal,
    long: Decimal,
    loss_limit: Decimal,
    carry_short: Decimal = ZERO,
    carry_long: Decimal = ZERO,
) -> dict[str, Decimal]:
    """Net gains and losses. Carryovers are positive loss amounts.

    Assumes taxable income is high enough to absorb the deductible loss.
    """
    ns, nl = short - carry_short, long - carry_long
    net = ns + nl
    short_loss = max(ZERO, -(ns + max(ZERO, nl)))
    long_loss = max(ZERO, -(nl + max(ZERO, ns)))
    deductible = min(loss_limit, max(ZERO, -net))
    from_short = min(deductible, short_loss)
    rem_short = short_loss - from_short
    rem_long = long_loss - (deductible - from_short)
    return {
        "net": net,
        "deductible_loss": deductible,
        "carry_short": rem_short,
        "carry_long": rem_long,
        "carry_total": rem_short + rem_long,
    }


def home_sale(
    gain: Decimal,
    months_owned: Decimal,
    months_used: Decimal,
    used_exclusion_recently: bool,
    limit: Decimal,
) -> dict[str, Any]:
    """Section 121 exclusion. Flags, but does not compute, a possible partial exclusion."""
    eligible = months_owned >= 24 and months_used >= 24 and not used_exclusion_recently
    excluded = min(max(ZERO, gain), limit) if eligible else ZERO
    return {
        "excluded": excluded,
        "taxable": max(ZERO, gain) - excluded,
        "check_partial_exclusion": not eligible and gain > 0,
    }


def wash_sale(
    loss: Decimal,
    shares_sold: Decimal,
    replacement_shares: Decimal,
    days_between: Decimal | None = None,
) -> dict[str, Decimal]:
    """`loss` is positive; if `days_between` is supplied and `abs(days_between) > 30`, no wash sale applies."""
    if loss < 0 or shares_sold <= 0 or replacement_shares < 0:
        raise CalcError("wash_sale needs a positive loss and share count")
    eff_rep = ZERO if (days_between is not None and abs(days_between) > Decimal(30)) else replacement_shares
    disallowed = cents(loss * min(eff_rep, shares_sold) / shares_sold)
    return {"disallowed": disallowed, "allowed": loss - disallowed, "basis_increase": disallowed}


def fbar(max_balances: list[Decimal] | Decimal, threshold: Decimal) -> dict[str, Any]:
    """`max_balances` holds each foreign account's highest balance in the year (or their pre-computed sum), in US dollars."""
    aggregate = max_balances if isinstance(max_balances, Decimal) else total(max_balances)
    return {"aggregate": aggregate, "required": aggregate > threshold}


def eval_decimal_expr(expr: str, results: dict[str, Any], table: TaxTable) -> Decimal | bool:
    """Safely evaluate an exact `Decimal` arithmetic / comparison expression over literals, `@tax:*`, and `@calc:*`."""
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 1000:
        raise CalcError("expr must be a non-empty string up to 1000 chars")

    env: dict[str, Any] = {}

    def _sub_ref(m: re.Match[str]) -> str:
        tok = m.group(0)
        var = f"__ref_{len(env)}"
        env[var] = lookup(tok, results, table)
        return var

    sanitized = _EXPR_REF_RE.sub(_sub_ref, expr.strip())
    try:
        tree = ast.parse(sanitized, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"invalid expr syntax {expr!r}: {e.msg}") from e

    def _num(v: Any) -> Decimal:
        if isinstance(v, bool) or not isinstance(v, Decimal):
            raise CalcError(f"expected Decimal number in expr, got {v!r}")
        return v

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return node.value
            if isinstance(node.value, (int, float)):
                return Decimal(str(node.value))
            raise CalcError(f"unsupported literal in expr: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in {"true", "True"}:
                return True
            if node.id in {"false", "False"}:
                return False
            raise CalcError(f"unknown identifier in expr: {node.id!r}")
        if isinstance(node, ast.UnaryOp):
            val = _eval(node.operand)
            if isinstance(node.op, ast.USub):
                return -_num(val)
            if isinstance(node.op, ast.UAdd):
                return +_num(val)
            if isinstance(node.op, ast.Not):
                return not bool(val)
            raise CalcError(f"unsupported unary op: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left, right = _num(_eval(node.left)), _num(_eval(node.right))
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == ZERO:
                    raise CalcError("division by zero")
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                if right == ZERO:
                    raise CalcError("division by zero")
                return left // right
            raise CalcError(f"unsupported binary op: {type(node.op).__name__}")
        if isinstance(node, ast.Compare):
            cur = _eval(node.left)
            for op_node, comp in zip(node.ops, node.comparators):
                nxt = _eval(comp)
                a, b = _num(cur), _num(nxt)
                ok = (
                    (a < b) if isinstance(op_node, ast.Lt)
                    else (a <= b) if isinstance(op_node, ast.LtE)
                    else (a > b) if isinstance(op_node, ast.Gt)
                    else (a >= b) if isinstance(op_node, ast.GtE)
                    else (a == b) if isinstance(op_node, ast.Eq)
                    else (a != b) if isinstance(op_node, ast.NotEq)
                    else None
                )
                if ok is None:
                    raise CalcError(f"unsupported comparison: {type(op_node).__name__}")
                if not ok:
                    return False
                cur = nxt
            return True
        if isinstance(node, ast.BoolOp):
            vals = [bool(_eval(v)) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.IfExp):
            return _eval(node.body) if bool(_eval(node.test)) else _eval(node.orelse)
        if isinstance(node, ast.List) or isinstance(node, ast.Tuple):
            return [_eval(elt) for elt in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            pargs = [_eval(a) for a in node.args]
            kwargs = {kw.arg: _eval(kw.value) for kw in node.keywords if kw.arg}
            if fname == "min":
                items = pargs[0] if (len(pargs) == 1 and isinstance(pargs[0], list)) else pargs
                return min(_num(x) for x in items)
            if fname == "max":
                items = pargs[0] if (len(pargs) == 1 and isinstance(pargs[0], list)) else pargs
                return max(_num(x) for x in items)
            if fname == "abs":
                return abs(_num(pargs[0]))
            if fname == "sum":
                items = pargs[0] if (len(pargs) == 1 and isinstance(pargs[0], list)) else pargs
                return sum((_num(x) for x in items), ZERO)
            if fname == "cents":
                return cents(_num(pargs[0]))
            if fname == "round":
                nd = int(_num(pargs[1])) if len(pargs) > 1 else 0
                q = Decimal(1) if nd <= 0 else Decimal(f"1e-{nd}")
                return _num(pargs[0]).quantize(q, rounding=ROUND_HALF_UP)
            if fname in FUNCTIONS:
                return FUNCTIONS[fname](*pargs, **kwargs)
            raise CalcError(f"unsupported function in expr: {fname!r}")
        raise CalcError(f"unsupported AST node in expr: {type(node).__name__}")

    return _eval(tree)


def expr_fn(formula: str, round_cents: bool = False, _results: dict[str, Any] | None = None, _table: TaxTable | None = None) -> Any:
    """Evaluate a Decimal formula string (`expr` calculator wrapper)."""
    if _table is None:
        raise CalcError("table required for expr")
    val = eval_decimal_expr(formula, _results or {}, _table)
    return cents(val) if (round_cents and isinstance(val, Decimal)) else val


FUNCTIONS: dict[str, Callable[..., Any]] = {
    f.__name__: f
    for f in (
        total,
        subtract,
        standard_deduction,
        income_tax,
        stacked_ltcg_tax,
        self_employment_tax,
        niit_tax,
        capital_gains,
        home_sale,
        wash_sale,
        fbar,
    )
}


def lookup(ref: Any, results: dict[str, Any], table: TaxTable) -> Any:
    if isinstance(ref, list):
        return [lookup(x, results, table) for x in ref]
    if ref is None or isinstance(ref, (bool, Decimal)):
        return ref
    if isinstance(ref, (int, float)):
        return Decimal(str(ref))
    if not isinstance(ref, str):
        raise CalcError(f"unsupported argument: {ref!r}")
    if m := REF.fullmatch(ref):
        return table.get(m.group(1))
    if ref.startswith("@calc:"):
        step, _, field = ref[6:].partition(".")
        value = results.get(step)
        if field:
            value = value.get(field) if isinstance(value, dict) else None
        if value is None:
            raise CalcError(f"unknown result: {ref}")
        return value
    raise CalcError(f"unsupported argument: {ref!r}")


def format_ops(steps: list[dict[str, Any]]) -> str:
    """Render ops as a single `fb_ops` fenced block (defaults `op` to `'calc'` when omitted)."""
    normalized = [{"op": s.get("op", "calc"), **{k: v for k, v in s.items() if k != "op"}} for s in steps]
    return f"{FENCE}fb_ops\n{json.dumps({'ops': normalized})}\n{FENCE}"


def parse_all_ops(text: str) -> list[dict[str, Any]]:
    """Parse all ops (`search`, `read_law`, `calc`) from the single `fb_ops` block in `text`, or `[]` if none."""
    blocks = OPS_BLOCK.findall(text)
    if len(blocks) > 1 or text.count(f"{FENCE}fb_ops") != len(blocks):
        raise CalcError("expected one closed fb_ops block")
    if not blocks:
        return []
    body = json.loads(blocks[0], parse_float=Decimal)
    ops = body.get("ops") if isinstance(body, dict) else None
    if not isinstance(ops, list) or any(not isinstance(o, dict) or not isinstance(o.get("op"), str) for o in ops):
        raise CalcError("fb_ops must hold a list of op objects")
    return ops


def parse_ops(text: str) -> list[dict[str, Any]]:
    """Return calculator steps from the single `fb_ops` block in `text`, rejecting unknown ops in calc-only mode."""
    ops = parse_all_ops(text)
    if any(o.get("op") != "calc" for o in ops):
        raise CalcError("fb_ops must hold a list of calc ops")
    return ops


def evaluate(
    steps: Any,
    table: TaxTable,
    initial: dict[str, Any] | None = None,
    *,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Run calculation steps in order and return results by step ID."""
    if not isinstance(steps, list):
        raise CalcError("steps must be a list")
    results: dict[str, Any] = dict(initial or {})
    for step in steps:
        try:
            step_id = step["id"]
            if not isinstance(step_id, str) or not step_id:
                raise CalcError(f"missing step id in {step!r}")
            if step_id in results and not allow_overwrite:
                raise CalcError(f"duplicate step: {step_id}")
            if "expr" in step and "fn" not in step:
                val = eval_decimal_expr(str(step["expr"]), results, table)
                if step.get("round_cents") and isinstance(val, Decimal):
                    val = cents(val)
                results[step_id] = val
                continue
            fn_name = step["fn"]
            raw_args = step.get("args")
            if fn_name == "expr":
                if isinstance(raw_args, list):
                    formula = str(raw_args[0])
                    rc = bool(raw_args[1]) if len(raw_args) > 1 else False
                else:
                    d_args = raw_args or {}
                    formula = str(d_args["formula"])
                    rc = bool(d_args.get("round_cents", False))
                val = expr_fn(formula, rc, _results=results, _table=table)
                results[step_id] = val
                continue
            fn = FUNCTIONS[fn_name]
            if isinstance(raw_args, list):
                pargs = [lookup(v, results, table) for v in raw_args]
                results[step_id] = fn(*pargs)
            else:
                kwargs = {k: lookup(v, results, table) for k, v in (raw_args or {}).items()}
                results[step_id] = fn(**kwargs)
        except (CalcError, TaxValueError):
            raise
        except (KeyError, TypeError, ValueError, AttributeError, DecimalException) as e:
            raise CalcError(f"bad step {step!r}: {e!r}") from e
    return results
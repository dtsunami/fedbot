"""Deterministic calculators the model calls instead of doing arithmetic.

A calculation is a list of steps, each `{"id", "fn", "args"}`. Arguments may be numbers, `@tax:` values, or
`@calc:ID` / `@calc:ID.field` results of earlier steps.
"""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal, DecimalException
from typing import Any, Callable

from .values import REF, TaxTable, TaxValueError

ZERO = Decimal(0)
FENCE = "`" * 3
OPS_BLOCK = re.compile(rf"^{FENCE}fb_ops[ \t]*\n(.*?)\n{FENCE}(?=[ \t]*(?:</calculation>|\r?\n|$))", re.DOTALL | re.MULTILINE)


class CalcError(ValueError):
    """A calculation is malformed or cannot be evaluated."""


def cents(v: Decimal) -> Decimal:
    return v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def total(values: list[Decimal]) -> Decimal:
    return sum(values, ZERO)


def subtract(a: Decimal, b: Decimal, floor_zero: bool = False) -> Decimal:
    return max(ZERO, a - b) if floor_zero else a - b


def standard_deduction(base: Decimal, additional: Decimal = ZERO, additional_count: Decimal = ZERO) -> Decimal:
    """Base plus age/blindness amounts. Does not cover people claimed as dependents."""
    return base + additional * additional_count


def income_tax(taxable: Decimal, brackets: list) -> Decimal:
    """Ordinary-rate tax. `brackets` is `[[upper_bound_or_null, rate], ...]` in ascending order."""
    tax, lower = ZERO, ZERO
    for upper, rate in brackets:
        top = taxable if upper is None else min(taxable, upper)
        if top > lower:
            tax += (top - lower) * rate
        if upper is None or taxable <= upper:
            return cents(tax)
        lower = upper
    raise CalcError("the last bracket must have no upper bound")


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
    return {
        "net": net,
        "deductible_loss": deductible,
        "carry_short": short_loss - from_short,
        "carry_long": long_loss - (deductible - from_short),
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


def wash_sale(loss: Decimal, shares_sold: Decimal, replacement_shares: Decimal) -> dict[str, Decimal]:
    """`loss` is positive; `replacement_shares` were bought within 30 days before or after the sale."""
    if loss < 0 or shares_sold <= 0 or replacement_shares < 0:
        raise CalcError("wash_sale needs a positive loss and share count")
    disallowed = cents(loss * min(replacement_shares, shares_sold) / shares_sold)
    return {"disallowed": disallowed, "allowed": loss - disallowed, "basis_increase": disallowed}


def fbar(max_balances: list[Decimal] | Decimal, threshold: Decimal) -> dict[str, Any]:
    """`max_balances` holds each foreign account's highest balance in the year (or their pre-computed sum), in US dollars."""
    aggregate = max_balances if isinstance(max_balances, Decimal) else total(max_balances)
    return {"aggregate": aggregate, "required": aggregate > threshold}


FUNCTIONS: dict[str, Callable[..., Any]] = {
    f.__name__: f
    for f in (total, subtract, standard_deduction, income_tax, capital_gains, home_sale, wash_sale, fbar)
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
    """Render calculator steps as an `fb_ops` block."""
    return f"{FENCE}fb_ops\n{json.dumps({'ops': [{'op': 'calc', **s} for s in steps]})}\n{FENCE}"


def parse_ops(text: str) -> list[dict[str, Any]]:
    """Return the calculator steps from the single `fb_ops` block in `text`, or [] if there is none."""
    blocks = OPS_BLOCK.findall(text)
    if len(blocks) > 1 or text.count(f"{FENCE}fb_ops") != len(blocks):
        raise CalcError("expected one closed fb_ops block")
    if not blocks:
        return []
    body = json.loads(blocks[0], parse_float=Decimal)
    ops = body.get("ops") if isinstance(body, dict) else None
    if not isinstance(ops, list) or any(not isinstance(o, dict) or o.get("op") != "calc" for o in ops):
        raise CalcError("fb_ops must hold a list of calc ops")
    return ops


def evaluate(steps: Any, table: TaxTable) -> dict[str, Any]:
    """Run steps in order and return results by step ID."""
    if not isinstance(steps, list):
        raise CalcError("steps must be a list")
    results: dict[str, Any] = {}
    for step in steps:
        try:
            step_id, fn = step["id"], FUNCTIONS[step["fn"]]
            args = {k: lookup(v, results, table) for k, v in step["args"].items()}
            if step_id in results:
                raise CalcError(f"duplicate step: {step_id}")
            results[step_id] = fn(**args)
        except (CalcError, TaxValueError):
            raise
        except (KeyError, TypeError, ValueError, AttributeError, DecimalException) as e:
            raise CalcError(f"bad step {step!r}: {e!r}") from e
    return results
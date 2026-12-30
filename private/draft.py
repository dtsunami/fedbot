"""Add up confirmed documents, and calculate tax only for cases the calculators fully cover."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

from taxkit.calc import income_tax, standard_deduction, subtract, total
from taxkit.values import TaxTable, TaxValueError, load_table

from .documents import FORMS, TAX_YEAR

STATUSES = {"single": "Single", "mfj": "Married filing jointly", "hoh": "Head of household"}
VALUES = Path(__file__).resolve().parents[1] / "data" / "values" / f"{TAX_YEAR}.json"

INCOME = [
    ("Wages", [("W-2", "wages")]),
    ("Taxable interest", [("1099-INT", "interest"), ("1099-INT", "treasury_interest")]),
    ("Ordinary dividends", [("1099-DIV", "ordinary_dividends")]),
    ("Capital gain distributions", [("1099-DIV", "capital_gain")]),
    ("Nonemployee compensation", [("1099-NEC", "compensation")]),
]


def load_official(path: Path = VALUES) -> TaxTable | None:
    if not path.is_file():
        return None
    table = load_table(path)
    if table.status != "official" or table.year != int(TAX_YEAR):
        raise TaxValueError(f"{path} is not an official {TAX_YEAR} table")
    return table


def empty_draft() -> dict[str, Any]:
    return {"status": "", "docs": []}


def add_up(draft: dict[str, Any], sources: list[tuple[str, str]]) -> Decimal:
    return total([Decimal(d["fields"][key] or 0) for d in draft["docs"] for form, key in sources if d["form"] == form])


def summarize(draft: dict[str, Any], table: TaxTable | None) -> dict[str, Any]:
    amounts = {label: add_up(draft, sources) for label, sources in INCOME}
    qualified = add_up(draft, [("1099-DIV", "qualified_dividends")])
    withheld = add_up(draft, [(form, "federal_withheld") for form in FORMS])
    lines = [(label, amount) for label, amount in amounts.items() if amount]
    if qualified:
        lines.append(("Qualified dividends (included above)", qualified))
    if exempt := add_up(draft, [("1099-INT", "exempt_interest")]):
        lines.append(("Tax-exempt interest", exempt))
    lines.append(("Federal tax withheld", withheld))

    blocked = []
    if not draft["docs"]:
        blocked.append("Add a document to begin.")
    if draft["status"] not in STATUSES:
        blocked.append("Choose a filing status.")
    if table is None:
        blocked.append(f"Official {TAX_YEAR} figures are not loaded, so tax is not calculated.")
    if amounts["Nonemployee compensation"]:
        blocked.append("Self-employment income needs Schedule C and self-employment tax, which are not supported yet.")
    if qualified or amounts["Capital gain distributions"]:
        blocked.append("Qualified dividends and capital gains use special rates, which are not supported yet.")
    if blocked:
        return {"lines": lines, "notes": blocked}

    status = draft["status"]
    deduction = standard_deduction(table.get(f"standard_deduction.{status}"))
    taxable = subtract(total(list(amounts.values())), deduction, True)
    tax = income_tax(taxable, table.get(f"brackets.{status}"))
    difference = withheld - tax
    lines += [
        ("Standard deduction", deduction),
        ("Taxable income", taxable),
        ("Income tax before credits", tax),
        ("Estimated refund before credits" if difference >= 0 else "Estimated amount owed before credits", abs(difference)),
    ]
    return {"lines": lines, "notes": [
        "Assumes the standard deduction, no other income or adjustments, no age or blindness amounts, and that no one can claim you as a dependent."
    ]}


def describe(draft: dict[str, Any], table: TaxTable | None) -> str:
    """Draft text for the model. Taxpayer IDs are left out entirely."""
    summary = summarize(draft, table)
    out = [f"Tax year {TAX_YEAR}. Filing status: {STATUSES.get(draft['status'], 'not chosen')}."]
    for doc in draft["docs"]:
        shown = [f"{label}: {doc['fields'][k]}" for k, label, kind in FORMS[doc["form"]] if kind in ("text", "money") and doc["fields"][k]]
        out.append(f"{doc['form']}: " + "; ".join(shown))
    out += [f"{label}: {amount}" for label, amount in summary["lines"]] + summary["notes"]
    return "\n".join(out)
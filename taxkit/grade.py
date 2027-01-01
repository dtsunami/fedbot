"""Grade an answer's format, result, citations, and use of `@tax:` references separately.

Expected results are computed from the item's gold steps with the supplied table, so the same item can be
graded under any tax year or made-up table.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from .calc import CalcError, evaluate, lookup, parse_ops
from .values import TaxTable, TaxValueError

FORMAT = re.compile(
    r"\s*<issue>(.+?)</issue>\s*<authority>(.+?)</authority>\s*"
    r"<calculation>(.*?)</calculation>\s*<answer>(.+?)</answer>\s*",
    re.DOTALL,
)
BOXED = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
USC = re.compile(r"(\d+)\s*U\.?\s?S\.?\s?C\.?\s*§*\s*(\d+[A-Z]*(?:-\d+[A-Z]?)?)((?:\([0-9A-Za-z]+\))*)")
CFR = re.compile(r"(\d+)\s*C\.?\s?F\.?\s?R\.?\s*§*\s*(\d+[A-Za-z]*\.\d+[A-Z]*(?:(?:\([0-9A-Za-z]+\))+(?=-\d))?(?:-\d+[A-Z]*)?)")
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
TOLERANCE = Decimal(1)


def citations(text: str) -> set[str]:
    found = set()
    for title, section, subs in USC.findall(text):
        found.add("/".join([f"/us/usc/t{title}/s{section}", *re.findall(r"\(([^)]+)\)", subs)]))
    found.update(f"{title}cfr:{section}" for title, section in CFR.findall(text))
    return found


def load_index(clean_dir: Path) -> set[str]:
    """Every citable provision in the clean corpus."""
    index: set[str] = set()
    for path in clean_dir.glob("*.jsonl"):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                index.update(row.get("provisions") or [row["id"]])
    return index


def _within(cited: str, target: str) -> bool:
    return cited == target or cited.startswith(target + "/")


def grade_citations(text: str, required: Iterable[str], allowed: Iterable[str], index: set[str]) -> dict[str, Any]:
    cited, required = citations(text), set(required)
    accepted = required | set(allowed)
    invalid = sorted(c for c in cited if c not in index)
    irrelevant = sorted(c for c in cited if c in index and not any(_within(c, a) for a in accepted))
    missing = sorted(r for r in required if not any(_within(c, r) for c in cited))
    return {"ok": not (invalid or irrelevant or missing), "invalid": invalid, "irrelevant": irrelevant, "missing": missing}


def _numbers(text: str) -> set[Decimal]:
    return {Decimal(n.replace(",", "")) for n in NUMBER.findall(text)}


def hardcoded_values(response: str, question: str, table: TaxTable) -> list[str]:
    """Table amounts the model typed out instead of referencing. Small numbers are too ambiguous to flag."""
    typed = _numbers(response) - _numbers(question)
    return sorted(k for k, v in table.values.items() if isinstance(v, Decimal) and v >= 1000 and v in typed)


def _final(answer: str, results: dict[str, Any], table: TaxTable) -> Any:
    answer = answer.strip()
    if answer.startswith(("@calc:", "@tax:")):
        return lookup(answer, results, table)
    try:
        return Decimal(answer.replace("$", "").replace(",", ""))
    except InvalidOperation:
        return {"yes": True, "no": False}.get(answer.lower(), answer.lower())


def _same(got: Any, want: Any) -> bool:
    if isinstance(got, Decimal) and isinstance(want, Decimal):
        return got.is_finite() and abs(got - want) <= TOLERANCE
    return type(got) is type(want) and got == want


def grade(response: str, item: dict[str, Any], table: TaxTable, index: set[str]) -> dict[str, Any]:
    gold = item["gold"]
    want = _final(gold["answer"], evaluate(gold["steps"], table), table)

    m = FORMAT.fullmatch(response)
    boxed = BOXED.findall(m.group(4)) if m else []
    format_ok = len(boxed) == 1
    answer_ok, error = False, ""
    if format_ok:
        try:
            steps = parse_ops(m.group(3))
            answer_ok = _same(_final(boxed[0], evaluate(steps, table), table), want)
        except (CalcError, TaxValueError, ValueError) as e:
            error = str(e)[:200]

    cites = grade_citations(response, item["required_citations"], item.get("allowed_citations", ()), index)
    hardcoded = hardcoded_values(response, item["question"], table)
    return {
        "format": format_ok,
        "answer": answer_ok,
        "citations": cites,
        "hardcoded": hardcoded,
        "error": error,
        "passed": format_ok and answer_ok and cites["ok"] and not hardcoded,
    }
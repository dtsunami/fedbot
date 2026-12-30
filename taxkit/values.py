"""Dated tax values behind `@tax:` references.

The model writes `@tax:standard_deduction.single`; the runtime supplies the figure for the return's tax
year. A missing key raises. It never falls back to another year.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

REF = re.compile(r"@tax:([a-z0-9_]+(?:\.[a-z0-9_]+)*)")


class TaxValueError(ValueError):
    """A tax value is missing, malformed, or unsourced."""


@dataclass(frozen=True)
class TaxTable:
    year: int
    status: str  # "official" or "synthetic"
    values: dict[str, Any]

    def get(self, key: str) -> Any:
        if key not in self.values:
            raise TaxValueError(f"no value for @tax:{key} in tax year {self.year}")
        return self.values[key]

    def fill(self, text: str) -> str:
        """Replace scalar `@tax:` references for display."""

        def show(m: re.Match[str]) -> str:
            v = self.get(m.group(1))
            if not isinstance(v, Decimal):
                raise TaxValueError(f"@tax:{m.group(1)} is a table, not a single value")
            return f"{v:,}"

        return REF.sub(show, text)


def _number(v: Any) -> Any:
    if isinstance(v, list):
        return [_number(x) for x in v]
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, str, Decimal)):
        raise TaxValueError(f"not a number: {v!r}")
    return Decimal(v)


def parse_table(obj: dict[str, Any]) -> TaxTable:
    status = obj.get("status")
    if status not in {"official", "synthetic"}:
        raise TaxValueError("status must be 'official' or 'synthetic'")
    values = {}
    for key, entry in obj["values"].items():
        if not REF.fullmatch(f"@tax:{key}"):
            raise TaxValueError(f"bad key: {key}")
        if status == "official" and not (entry.get("source") and entry.get("checked_on")):
            raise TaxValueError(f"{key}: official values need 'source' and 'checked_on'")
        values[key] = _number(entry["value"])
    return TaxTable(int(obj["year"]), status, values)


def load_table(path: Path) -> TaxTable:
    return parse_table(json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal))
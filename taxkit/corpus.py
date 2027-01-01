"""Build a clean corpus of current law from the raw USLM and eCFR XML.

Usage (from `fedbot/`): python -m taxkit.corpus

Drops editorial notes and repealed sections, keeps table rows, marks images, and tags each section
`core` (individual returns and FBAR) or `secondary`.
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

RAW = Path("data/raw")
OUT = Path("data/clean")

NOTE_TAGS = {"notes", "note", "sourceCredit", "toc"}
CONTAINERS = {"title", "subtitle", "chapter", "subchapter", "part", "subpart"}
LEVELS = {"subsection", "paragraph", "subparagraph", "clause", "subclause", "item", "subitem", "level"}
USC_BLOCKS = LEVELS | {"table", "p", "content", "chapeau", "continuation"}
CFR_SKIP = {"HEAD", "CITA", "SECAUTH", "EDNOTE", "SOURCE", "AUTH", "XREF", "APPRO"}
CFR_BLOCKS = {
    "P", "FP", "FP-1", "FP-2", "FP1-2", "FP-DASH", "P-2", "P-DASH", "PSPACE", "HED", "HD1", "HD2", "HD3",
    "EXAMPLE", "EXTRACT", "NOTE", "DIV", "TABLE", "img", "MATH", "LI",
}

# Chapter 1 subchapters that matter to individuals. The rest mostly cover entities.
CORE_SUBCHAPTERS = {"A", "B", "D", "E", "N", "O", "P"}
# Gift tax (Subtitle B, Chapter 12) and employee FICA / wage withholding (Subtitle C, Chapters 21 & 24).
SECONDARY_SUBTITLE_B_CHAPTERS = {"12"}
SECONDARY_SUBTITLE_C_CHAPTERS = {"21", "24"}
# Filing requirements, W-2/1099 receipts, joint returns, due dates, penalties, burden of proof, definitions/residency.
CORE_SUBTITLE_F = {
    "6012", "6013", "6015", "6017", "6041", "6051", "6072", "6081", "6151", "6651", "6654", "6662",
    "7491", "7701", "7703",
    "6038", "6038D", "6039F", "6046", "6046A", "6048", "6677",
}
CORE_USC31 = {"5314", "5321", "5322"}
CORE_CFR31 = {"1010.100", "1010.306", "1010.350", "1010.420", "1010.820", "1010.821"}
MUST_HAVE = {f"/us/usc/t26/s{n}" for n in ("1", "61", "63", "121", "1091", "1211", "1401", "1411", "6012", "7703")}


def local(e: ET.Element) -> str:
    return e.tag.rsplit("}", 1)[-1] if isinstance(e.tag, str) else ""


def squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _skipped(e: ET.Element) -> bool:
    return (
        local(e) in NOTE_TAGS
        or local(e) in CFR_SKIP
        or "footnoteRef" in e.get("class", "")
        or e.get("status") in {"repealed", "omitted", "reserved"}
    )


def _raw_inline(e: ET.Element) -> str:
    parts = [e.text or ""]
    for c in e:
        if not _skipped(c):
            parts.append(_raw_inline(c))
        parts.append(c.tail or "")
    return "".join(parts)


def inline(e: ET.Element | None) -> str:
    return "" if e is None else squash(_raw_inline(e))


def child(e: ET.Element, name: str) -> ET.Element | None:
    return next((c for c in e if local(c) == name), None)


def table_lines(table: ET.Element) -> list[str]:
    rows = []
    for tr in table.iter():
        if local(tr).lower() == "tr":
            cells = [inline(c) for c in tr if local(c).lower() in {"td", "th"}]
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
    return rows


def blocks(e: ET.Element, names: set[str], omit: frozenset[str] = frozenset()) -> list[str]:
    """Render an element as lines, one per block, keeping provision numbers and table rows."""
    lines: list[str] = []
    buf = [e.text or ""]

    def flush() -> None:
        text = squash("".join(buf))
        if text:
            lines.append(text)
        buf.clear()

    for c in e:
        name = local(c)
        if name not in omit and not _skipped(c):
            if name in names:
                flush()
                lines.extend(_block(c, names))
            else:
                buf.append(_raw_inline(c))
        buf.append(c.tail or "")
    flush()
    return lines


def _block(e: ET.Element, names: set[str]) -> list[str]:
    name = local(e)
    if name.lower() == "table":
        return table_lines(e)
    if name == "img":
        return [f"[IMAGE {e.get('src', '').rsplit('/', 1)[-1]}]"]
    if name in LEVELS:
        heading = inline(child(e, "heading"))
        head = squash(f"{inline(child(e, 'num'))} {heading}")
        body = blocks(e, names, frozenset({"num", "heading"}))
        if not head:
            return body
        return [head, *body] if heading or not body else [f"{head} {body[0]}", *body[1:]]
    return blocks(e, names)


def operative(e: ET.Element) -> Iterator[ET.Element]:
    """Yield descendants that are current law, not notes or repealed text."""
    for c in e:
        if not _skipped(c):
            yield c
            yield from operative(c)


def usc_sections(e: ET.Element, path: tuple = ()) -> Iterator[tuple[ET.Element, tuple]]:
    for c in e:
        name = local(c)
        if name in NOTE_TAGS or name == "quotedContent":
            continue
        if name == "section":
            yield c, path
        elif name in CONTAINERS:
            num = child(c, "num")
            value = (num.get("value") or inline(num)) if num is not None else ""
            yield from usc_sections(c, (*path, (name, value, inline(child(c, "heading")))))
        else:
            yield from usc_sections(c, path)


def usc26_scope(num: str, path: tuple) -> str | None:
    at = {name: value for name, value, _ in path}
    subtitle, chapter = at.get("subtitle"), at.get("chapter")
    if subtitle == "F":
        return "core" if num in CORE_SUBTITLE_F else None
    if subtitle == "B":
        return "secondary" if chapter in SECONDARY_SUBTITLE_B_CHAPTERS else None
    if subtitle == "C":
        return "secondary" if chapter in SECONDARY_SUBTITLE_C_CHAPTERS else None
    if subtitle != "A":
        return None
    if chapter in {"2", "2A"}:
        return "core"
    if chapter != "1":
        return None
    return "core" if at.get("subchapter") in CORE_SUBCHAPTERS else "secondary"


def usc31_scope(num: str, _path: tuple) -> str | None:
    if not re.fullmatch(r"53(1[1-9]|2\d|3[0-6])", num):
        return None
    return "core" if num in CORE_USC31 else "secondary"


def parse_usc(xml: Path, title: int, scope_of, stats: Counter) -> list[dict]:
    root = ET.parse(xml).getroot()
    version = next((inline(e) for e in root.iter() if local(e) == "docPublicationName"), "")
    out = []
    for sec, path in usc_sections(root):
        num_el = child(sec, "num")
        num = (num_el.get("value") or "") if num_el is not None else ""
        scope = scope_of(num, path)
        if scope is None:
            continue
        if sec.get("status"):
            stats[f"skipped_{sec.get('status')}"] += 1
            continue
        text = "\n".join(blocks(sec, USC_BLOCKS, frozenset({"num", "heading"})))
        if not text:
            stats["skipped_empty"] += 1
            continue
        parts = list(operative(sec))
        ident = sec.get("identifier", "")
        out.append(
            {
                "id": ident,
                "source": f"{title}_USC",
                "section": num,
                "heading": inline(child(sec, "heading")),
                "scope": scope,
                "path": [squash(f"{name} {value} {heading}") for name, value, heading in path],
                "provisions": [ident, *(p.get("identifier") for p in parts if p.get("identifier"))],
                "refs": sorted({p.get("href") for p in parts if p.get("href", "").startswith("/us/usc/")}),
                "pending_amendment": any(
                    local(n) == "note" and n.get("topic") == "prospectiveAmendment" for n in sec.iter()
                ),
                "version": version,
                "text": text,
            }
        )
    return out


def parse_cfr(xml: Path, title: int, scope_of, stats: Counter) -> list[dict]:
    root = ET.parse(xml).getroot()
    version = next((inline(e) for e in root.iter() if local(e) == "AMDDATE"), "")
    out = []
    for sec in root.iter("DIV8"):
        num = re.sub(r"^§+\s*", "", sec.get("N", "").strip()).rstrip(".")
        scope, statute = scope_of(num)
        if sec.get("TYPE") != "SECTION" or scope is None:
            continue
        # HEAD is skipped inside bodies, so read it directly.
        head = child(sec, "HEAD")
        heading = squash("".join(head.itertext())) if head is not None else ""
        if re.search(r"\[reserved\]|xxx$", heading, re.IGNORECASE):
            stats["skipped_reserved"] += 1
            continue
        text = "\n".join(blocks(sec, CFR_BLOCKS))
        if not text:
            stats["skipped_empty"] += 1
            continue
        out.append(
            {
                "id": f"{title}cfr:{num}",
                "source": f"{title}_CFR",
                "section": num,
                "heading": heading,
                "scope": scope,
                "statute": statute,
                "has_image": "[IMAGE " in text,
                "has_math": any(local(e) == "MATH" for e in sec.iter()),
                "version": version,
                "text": text,
            }
        )
    return out


def cfr26_scope(statutes: dict[str, str]):
    def scope_of(num: str) -> tuple[str | None, str | None]:
        m = re.match(r"(?:1|15a|301)\.(\d+[A-Z]*)", num)
        if not m:
            return None, None
        sec = m.group(1)
        for cand in (sec, sec.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")):
            ident = f"/us/usc/t26/s{cand}"
            if ident in statutes:
                return statutes[ident], ident
        return None, None

    return scope_of


def cfr31_scope(num: str) -> tuple[str | None, str | None]:
    if not num.startswith("1010."):
        return None, None
    return ("core" if num in CORE_CFR31 else "secondary"), None


def build(raw: Path = RAW, out: Path = OUT) -> dict:
    stats = {k: Counter() for k in ("usc26", "ecfr26", "usc31", "ecfr31")}
    data = {"usc26": parse_usc(raw / "usc26.xml", 26, usc26_scope, stats["usc26"])}
    statutes = {r["id"]: r["scope"] for r in data["usc26"]}
    data["ecfr26"] = parse_cfr(raw / "ECFR-title26.xml", 26, cfr26_scope(statutes), stats["ecfr26"])
    data["usc31"] = parse_usc(raw / "usc31.xml", 31, usc31_scope, stats["usc31"])
    data["ecfr31"] = parse_cfr(raw / "ECFR-title31.xml", 31, cfr31_scope, stats["ecfr31"])

    problems = [f"missing {i}" for i in sorted(MUST_HAVE - statutes.keys())]
    report: dict = {}
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        ids = Counter(r["id"] for r in rows)
        problems += [f"duplicate {i}" for i, n in ids.items() if n > 1]
        problems += [
            f"notes leaked into {r['id']}"
            for r in rows
            if re.search(r"^(Editorial Notes|Statutory Notes|Amendments)\b", r["text"], re.MULTILINE)
        ]
        with open(out / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        report[name] = {
            "rows": len(rows),
            "core": sum(r["scope"] == "core" for r in rows),
            "chars": sum(len(r["text"]) for r in rows),
            "core_chars": sum(len(r["text"]) for r in rows if r["scope"] == "core"),
            "with_tables": sum("\n| " in "\n" + r["text"] for r in rows),
            "with_images": sum(bool(r.get("has_image")) for r in rows),
            "pending_amendment": sum(bool(r.get("pending_amendment")) for r in rows),
            "version": rows[0]["version"] if rows else "",
            **stats[name],
        }
    report["problems"] = problems
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    result = build()
    print(json.dumps(result, indent=2)[:6000])
    sys.exit(1 if result["problems"] else 0)
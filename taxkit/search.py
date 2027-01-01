"""Fast in-memory BM25 + exact-citation statutory & regulatory search over `data/clean/*.jsonl`."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .grade import CFR, USC

CLEAN_DEFAULT = Path(__file__).resolve().parents[1] / "data" / "clean"
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SEC_HINT_RE = re.compile(r"(?:§|section|irc|reg\.?)\s*(\d+[A-Za-z]*(?:[.-]\d+[A-Za-z]*)?)", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "under", "from", "this", "such", "any", "shall",
        "are", "was", "were", "has", "have", "had", "not", "but", "into", "which", "their",
        "other", "than", "may", "section", "paragraph", "subparagraph", "subsection", "tax",
        "taxable", "year", "taxpayer", "income",
    }
)


def format_citation(ident: str) -> str:
    if m := re.fullmatch(r"/us/usc/t(\d+)/s([^/]+)(?:/(.+))?", ident):
        subs = "".join(f"({p})" for p in m.group(3).split("/")) if m.group(3) else ""
        return f"{m.group(1)} U.S.C. § {m.group(2)}{subs}"
    if "cfr:" in ident:
        title, sec = ident.split("cfr:", 1)
        return f"{title} C.F.R. § {sec}"
    return ident


def normalize_cite_ref(ref: str) -> tuple[str, list[str]]:
    """Normalize any canonical ID (`/us/usc/t26/s453/e`, `26cfr:1.1015-4`) or prose citation
    (`26 U.S.C. § 453(e)(1)`, `IRC § 121(d)(6)`, `Reg. § 1.183-2`, `31 CFR 1010.350`)
    into `(base_section_id, sub_parts)`.
    """
    s = str(ref or "").strip()
    if not s:
        return "", []
    if s.startswith("/us/usc/"):
        parts = s.split("/")
        # ['', 'us', 'usc', 't26', 's453', 'e', '1']
        if len(parts) >= 5:
            base = "/".join(parts[:5])
            return base, parts[5:]
        return s, []
    if re.match(r"^\d+cfr:", s, re.IGNORECASE):
        title, sec = s.split(":", 1)
        # Strip trailing subsection like `1.1015-4(a)` if present while preserving `1.1(h)-1` / `1.401(a)(4)-1`
        m_cfr = re.match(r"^(\d+[A-Za-z]*\.\d+[A-Z]*(?:(?:\([0-9A-Za-z]+\))+(?=-\d))?(?:-\d+[A-Z]*)?)(?:\((.+)\))?$", sec.strip())
        if m_cfr:
            subs = re.findall(r"\(([^)]+)\)", sec[len(m_cfr.group(1)) :])
            return f"{title.lower()}:{m_cfr.group(1)}", subs
        return s.lower(), []
    if m := CFR.search(s):
        base = f"{m.group(1)}cfr:{m.group(2)}"
        tail = s[m.end() :]
        subs = re.findall(r"\(([^)]+)\)", tail) if tail.startswith("(") else []
        return base, subs
    if m_reg := re.match(
        r"^(?:treas\.?\s*)?reg\.?\s*§*\s*(\d+[A-Za-z]*\.\d+[A-Z]*(?:(?:\([0-9A-Za-z]+\))+(?=-\d))?(?:-\d+[A-Z]*)?)((?:\([^)]+\))*)$",
        s,
        re.IGNORECASE,
    ):
        sec_num = m_reg.group(1)
        title = "31" if sec_num.startswith("1010.") else "26"
        subs = re.findall(r"\(([^)]+)\)", m_reg.group(2) or "")
        return f"{title}cfr:{sec_num}", subs
    if m := USC.search(s):
        subs = re.findall(r"\(([^)]+)\)", m.group(3) or "")
        return f"/us/usc/t{m.group(1)}/s{m.group(2)}", subs
    if m_irc := re.match(r"^(?:irc|section|§)+\s*(\d+[A-Z]*(?:-\d+[A-Z]?)?)((?:\([^)]+\))*)$", s, re.IGNORECASE):
        sec_num = m_irc.group(1)
        title = "31" if re.fullmatch(r"53(1[1-9]|2\d|3[0-6])", sec_num) else "26"
        subs = re.findall(r"\(([^)]+)\)", m_irc.group(2) or "")
        return f"/us/usc/t{title}/s{sec_num}", subs
    if re.fullmatch(r"\d+[A-Z]*", s):
        title = "31" if re.fullmatch(r"53(1[1-9]|2\d|3[0-6])", s) else "26"
        return f"/us/usc/t{title}/s{s}", []
    return s, []


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


class TaxCorpus:
    """Deterministic BM25 + exact-provision statutory corpus loaded from `data/clean/*.jsonl`."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.by_id: dict[str, dict[str, Any]] = {}
        self.by_section_num: dict[str, list[str]] = {}
        self.related_refs: dict[str, list[str]] = {}
        self.provisions: set[str] = set()
        self._doc_tf: list[Counter[str]] = []
        self._heading_tf: list[Counter[str]] = []
        self._doc_len: list[int] = []
        df: Counter[str] = Counter()

        for row in rows:
            rid = row["id"]
            self.by_id[rid] = row
            sec = str(row.get("section") or "")
            if sec:
                self.by_section_num.setdefault(sec.lower(), []).append(rid)
            for p in row.get("provisions") or [rid]:
                self.provisions.add(p)
            stat = row.get("statute")
            if isinstance(stat, str) and stat:
                self.related_refs.setdefault(rid, []).append(stat)
                self.related_refs.setdefault(stat, []).append(rid)

            h_toks = _tokenize(f"{sec} {row.get('heading', '')}")
            # Cap indexed body prefix to first 24k chars so huge omnibus sections don't dominate memory
            b_toks = _tokenize(str(row.get("text") or "")[:24000])
            tf = Counter(b_toks)
            htf = Counter(h_toks)
            for term, cnt in htf.items():
                tf[term] += cnt * 4
            self._doc_tf.append(tf)
            self._heading_tf.append(htf)
            self._doc_len.append(sum(tf.values()) or 1)
            for term in tf:
                df[term] += 1

        # Link Title 31 FBAR statute <-> Part 1010 FBAR regulations when both are loaded in corpus
        if "/us/usc/t31/s5314" in self.by_id:
            for fbar_cfr in ("31cfr:1010.350", "31cfr:1010.306"):
                if fbar_cfr in self.by_id:
                    self.related_refs.setdefault("/us/usc/t31/s5314", []).append(fbar_cfr)
                    self.related_refs.setdefault(fbar_cfr, []).append("/us/usc/t31/s5314")

        n_docs = max(1, len(rows))
        self._avgdl = (sum(self._doc_len) / n_docs) if self._doc_len else 1.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def load(cls, clean_dir: Path = CLEAN_DEFAULT) -> "TaxCorpus":
        rows: list[dict[str, Any]] = []
        for name in ("usc26.jsonl", "ecfr26.jsonl", "usc31.jsonl", "ecfr31.jsonl"):
            p = clean_dir / name
            if p.is_file():
                with open(p, encoding="utf-8") as f:
                    rows.extend(json.loads(line) for line in f if line.strip())
        return cls(rows)

    @staticmethod
    def _is_roman_clause_line(lines: list[str], idx: int, ch: str, cur_code: int) -> bool:
        """Distinguish Roman-numeral clauses `(i)`, `(v)`, `(x)` inside paragraphs from top-level subsections."""
        if ch not in {"i", "v", "x"}:
            return False
        code = ord(ch)
        if cur_code >= ord("a") and (code - cur_code > 4):
            return True
        if idx > 0 and lines[idx - 1].rstrip().endswith(("—", ":", "-")):
            return True
        sibling = {"i": "(ii)", "v": "(vi)", "x": "(xi)"}[ch]
        next_sub = chr(code + 1)
        for k in range(idx + 1, min(len(lines), idx + 25)):
            s = lines[k].lstrip()
            if s.startswith(sibling) and (len(s) == len(sibling) or s[len(sibling)].isspace()):
                return True
            if s.startswith("(1)") or (next_sub <= "z" and re.match(rf"^\[?\({next_sub}\)(?:\s|$)", s)):
                break
        return False

    @classmethod
    def _map_top_subsections(cls, lines: list[str]) -> list[tuple[str, int]]:
        """Return ordered `(letter, line_idx)` pairs for genuine top-level `(a)`..`(z)` subsections."""
        found: list[tuple[str, int]] = []
        cur_code = ord("a") - 1
        for idx, raw_ln in enumerate(lines):
            m = re.match(r"^\[?\(([a-z])\)(?:\s|$)", raw_ln)
            if not m:
                continue
            ch = m.group(1)
            code = ord(ch)
            if code <= cur_code:
                continue
            if cur_code >= ord("a") and (code - cur_code > 5):
                continue
            if cls._is_roman_clause_line(lines, idx, ch, cur_code):
                continue
            found.append((ch, idx))
            cur_code = code
        return found

    def _slice_subsection(self, text: str, subs: list[str], max_chars: int) -> str:
        if not subs:
            return self._clip(text, max_chars)
        lines = text.split("\n")
        target = subs[0]
        top_is_single_lower = len(target) == 1 and target.islower() and target.isalpha()
        start_idx = -1
        end_idx = len(lines)

        if top_is_single_lower:
            top_map = self._map_top_subsections(lines)
            for pos, (ch, ln_idx) in enumerate(top_map):
                if ch == target:
                    start_idx = ln_idx
                    if pos + 1 < len(top_map):
                        end_idx = top_map[pos + 1][1]
                    break

        if start_idx < 0:
            top = f"({target})"
            start_idx = next((i for i, ln in enumerate(lines) if ln.lstrip().startswith(top)), -1)
            if start_idx < 0:
                return self._clip(text, max_chars)

        sub_text = "\n".join(lines[start_idx:end_idx])
        if len(subs) >= 2:
            sub2 = f"({subs[1]})"
            pos2 = sub_text.find(f"\n{sub2}")
            if pos2 > 0 and len(sub_text) > max_chars:
                sub_text = sub_text[max(0, pos2 - 240) :]
        return self._clip(sub_text, max_chars)

    @staticmethod
    def _clip(text: str, max_chars: int) -> str:
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        cut = text.rfind("\n", 0, max_chars)
        return text[: cut if cut > max_chars // 2 else max_chars] + "\n[...truncated; request specific subsection if needed]"

    def get(self, ref: str, *, max_chars: int = 4500) -> dict[str, Any]:
        """Fetch an exact USC or CFR section (or subsection like `26 U.S.C. § 453(e)`) from the clean corpus."""
        base_id, subs = normalize_cite_ref(ref)
        row = self.by_id.get(base_id)
        if row is None and base_id:
            # Try stripping trailing uppercase letters on CFR -> USC guess or section number lookup
            sec_candidates = self.by_section_num.get(ref.strip().lower(), [])
            if sec_candidates:
                row = self.by_id[sec_candidates[0]]
                base_id = row["id"]
        if row is None:
            return {"found": False, "query": ref, "normalized": base_id, "error": f"Provision not found in corpus: {ref}"}

        exact_prov = "/".join([base_id, *subs]) if (subs and base_id.startswith("/us/usc/")) else base_id
        prov_exists = exact_prov in self.provisions
        child_provs = sorted(
            p for p in (row.get("provisions") or [])
            if p != base_id and p.count("/") <= 6
        )[:24]
        linked = list(dict.fromkeys([*self.related_refs.get(base_id, ()), *(row.get("refs") or ())]))[:14]
        return {
            "found": True,
            "id": base_id,
            "citation": format_citation(exact_prov if prov_exists else base_id),
            "exact_provision_verified": prov_exists,
            "heading": row.get("heading", ""),
            "scope": row.get("scope", ""),
            "sub_provisions": [format_citation(p) for p in child_provs],
            "cross_refs": [format_citation(r) for r in linked],
            "text": self._slice_subsection(row.get("text", ""), subs, max_chars=max(400, min(16000, int(max_chars)))),
        }

    def search(self, query: str, *, k: int = 5, scope: str = "all") -> list[dict[str, Any]]:
        """BM25 + exact-citation-boosted search across Title 26/31 USC & CFR."""
        q_str = str(query or "").strip()
        if not q_str:
            return []
        k = max(1, min(12, int(k or 5)))

        pinned_ids: list[str] = []
        base_id, _ = normalize_cite_ref(q_str)
        if base_id in self.by_id:
            pinned_ids.append(base_id)
        for m_sec in _SEC_HINT_RE.finditer(q_str):
            tok_sec = m_sec.group(1).lower()
            for rid in self.by_section_num.get(tok_sec, []):
                if rid not in pinned_ids:
                    pinned_ids.append(rid)

        q_terms = _tokenize(q_str)
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for idx, row in enumerate(self.rows):
            if scope == "core" and row.get("scope") != "core":
                continue
            rid = row["id"]
            score = 50.0 if rid in pinned_ids else 0.0
            tf = self._doc_tf[idx]
            dl = self._doc_len[idx]
            for term in q_terms:
                f = tf.get(term, 0)
                if not f:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avgdl))
            if score > 0:
                if row.get("source") in ("26_USC", "31_USC"):
                    score *= 1.08
                if row.get("scope") == "core":
                    score *= 1.05
                scored.append((score, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[dict[str, Any]] = []
        for score, idx in scored[:k]:
            row = self.rows[idx]
            snippet = self._best_snippet(row.get("text", ""), q_terms, max_chars=520)
            hits.append(
                {
                    "id": row["id"],
                    "citation": format_citation(row["id"]),
                    "heading": row.get("heading", ""),
                    "scope": row.get("scope", ""),
                    "score": round(score, 2),
                    "snippet": snippet,
                }
            )
        return hits

    @staticmethod
    def _best_snippet(text: str, q_terms: list[str], max_chars: int = 520) -> str:
        if len(text) <= max_chars or not q_terms:
            return text[:max_chars]
        lines = [ln for ln in text.split("\n") if ln.strip()]
        best_i, best_hits = 0, -1
        q_set = set(q_terms)
        for i, ln in enumerate(lines[:120]):
            low = ln.lower()
            h = sum(1 for t in q_set if t in low)
            if h > best_hits:
                best_hits, best_i = h, i
        chunk = "\n".join(lines[best_i : best_i + 6])
        return chunk[:max_chars] + ("..." if len(chunk) > max_chars else "")


_DEFAULT_CORPUS: TaxCorpus | None = None


def default_corpus(clean_dir: Path = CLEAN_DEFAULT) -> TaxCorpus:
    global _DEFAULT_CORPUS
    if _DEFAULT_CORPUS is None or clean_dir != CLEAN_DEFAULT:
        loaded = TaxCorpus.load(clean_dir)
        if clean_dir == CLEAN_DEFAULT:
            _DEFAULT_CORPUS = loaded
        return loaded
    return _DEFAULT_CORPUS
"""External out-of-distribution evaluation on `accordance-ai/TaxBench` via Hugging Face `datasets`.

Supports two candidate evaluation tracks:
  - `--mode tools` (default): Candidate uses the clean 3-op `fb_ops` surface (`search`, `read_law`, `calc`)
    against `data/clean/*.jsonl` (official Title 26 & 31 USC/CFR current law) + `data/values/2025.json`
    before writing its 4-tag `<issue>/<authority>/<calculation>/<answer>` determination.
  - `--mode bare`: Single-turn bare-weights ablation with no corpus search or calculator.

Usage (from `fedbot/`):
    python -X utf8 -m taxkit.taxbench pull
    python -X utf8 -m taxkit.taxbench prepare --scope individual --mode tools
    python -X utf8 -m taxkit.taxbench run --tag stock_tools --mode tools --max-usd 4
    python -X utf8 -m taxkit.taxbench run --tag fedbot_v3 --mode tools --lora muse_glimmer_30b_fedbot_v3 --max-usd 4
    python -X utf8 -m taxkit.taxbench judge-run --tag stock_tools,fedbot_v3 --max-usd 4 --fresh
    python -X utf8 -m taxkit.taxbench grade --tag stock_tools
    python -X utf8 -m taxkit.taxbench grade --tag fedbot_v3 --baseline stock_tools
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .eval import DEFAULT_GPU, DEFAULT_MODEL, GPU_USD_PER_HOUR
from .grade import FORMAT, citations, load_index
from .items import CLEAN
from .teacher import (
    BAFFLE,
    GPU as JUDGE_GPU,
    MODEL as JUDGE_MODEL,
    USD_PER_HOUR as JUDGE_USD_PER_HOUR,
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

DATASET_REPO = "accordance-ai/TaxBench"
DEFAULT_DIR = Path("data/eval/taxbench")
FALLBACK_RAW = Path("data/external/taxbench/raw_114.jsonl")
VALUES_2025 = Path("data/values/2025.json")
JUDGE_MAX_TOKENS = 16384
POINT_MARKER = re.compile(r"\[\s*\+\s*(?:\d+(?:\.\d+)?|\.\d+)\s*\]")
JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

# Scope patterns calibrated across all 114 rows of `accordance-ai/TaxBench`.
_FOREIGN_RE = re.compile(
    r"\b(?:VAT|value[- ]added tax|EU jurisdictions?|deemed domicile|scission principle|UK will|HMRC|"
    r"Canadian-controlled|Safeguards Agreement|Section 201 petition|ITC determination|OECD|Pillar Two|GloBE)\b|€\s*\d",
    re.IGNORECASE,
)
_STATE_LOCAL_RE = re.compile(
    r"\b(?:NMSA|gross receipts tax|GRT\b|apportionment factor|sales and use tax|sales tax scenarios|"
    r"sales tax calculation|economic nexus|physical(?: presence)? nexus|Wayfair|franchise tax|"
    r"New Mexico municipalities|state corporate income tax|combined reporting|Joyce|Finnigan|UDITPA|PL 86-272)\b",
    re.IGNORECASE,
)
_CORP_REORG_RE = re.compile(
    r"\b(?:Type [A-G] reorganization|368\(a\)|Section 351|IRC §\s*351|§\s*351|earnings and profits|E&P\b|"
    r"accumulated E&P|current E&P|controlled foreign corporation|CFC\b|Form 5471|GILTI\b|Subpart F|"
    r"consolidated return|dividends[- ]received deduction|Delaware (?:C-)?corporation|"
    r"plan to organize [A-Z][A-Za-z]+ Corporation)\b",
)
_PASSTHROUGH_RE = re.compile(
    r"\b(?:S[- ][Cc]orporation|\w+\s+Partnership\b|Partners LP\b|TechReal Partners|Apex Partners|"
    r"family limited partnership|partnership for tax purposes|partnership with|domestic partnership|"
    r"owned equally by|equal partners|equal shareholders|real estate investment company|"
    r"(?:IRC|Section|§)\s*(?:704|707|721|731|732|743|751|752|754|1366|1367|1368|1374|1377)\b|"
    r"outside basis|inside basis)\b",
)

CANDIDATE_BARE_SYSTEM = """\
You are a U.S. federal tax specialist answering an open-ended tax scenario.

Reply with these four tags in order and nothing outside them:
<issue>Identify the taxpayer, tax year, filing status, and each tax issue presented.</issue>
<authority>Cite the governing provisions strictly in standard form (e.g., 26 U.S.C. § 121(a), 26 C.F.R. § 1.183-2, 31 U.S.C. § 5314) and state the legal rule for each issue. Never invent a section number; if unsure of a sub-clause letter, cite the parent section rather than guessing.</authority>
<calculation>Show every step-by-step dollar, basis, percentage, or day-count derivation clearly, including alternative treatments when relevant.</calculation>
<answer>Provide a clear, complete determination addressing every part of the question.</answer>"""

CANDIDATE_TOOLS_TEMPLATE = """\
You are a U.S. federal tax specialist answering an open-ended tax scenario.

{tools}

Available 2025 `@tax:` values (use only when the scenario is for tax year 2025; for earlier tax years such as 2023 or 2024, verify statutory thresholds via `read_law` or the scenario facts):
{values}

Workflow:
1. First use `fb_ops` (`search` and `read_law`) to verify the governing U.S.C. and C.F.R. provisions and exact subsection numbers, and use `calc` to compute every intermediate and final dollar, basis, ratio, or day-count figure accurately.
2. After receiving `fb_results`, reply with your complete final analysis in these four tags in order and nothing outside them (no `fb_ops` block in the final reply):
<issue>Identify the taxpayer, tax year, filing status, and each tax issue presented.</issue>
<authority>Cite the verified governing provisions strictly in standard form (e.g., 26 U.S.C. § 121(d)(6), 26 C.F.R. § 1.1015-4, 26 C.F.R. § 15a.453-1, 31 U.S.C. § 5314) and state the legal rule for each issue. Never invent a section number.</authority>
<calculation>Show every step-by-step dollar, basis, percentage, and day-count derivation clearly using the exact computed numbers from `fb_results`, addressing alternative treatments when applicable.</calculation>
<answer>Provide a clear, complete determination addressing every part and sub-question.</answer>"""

JUDGE_SYSTEM = """\
You are a strict, impartial tax-exam rubric grader.
Score the candidate's response strictly against the provided `answer_rubric` for the `question`.

Grading rules:
- Award points ONLY for criteria the candidate explicitly and accurately satisfies (including required numbers, percentages, or legal conclusions).
- Respect the rubric's structure: if a rubric section has sub-bullets summing to the parent header's weight, or mutually exclusive partial-credit tiers (e.g., full credit vs. partial credit vs. 0), do NOT double-count them.
- Keep each entry in `missed` concise (under 25 words) and output ONLY a single JSON object with this exact schema:
{"score": <float between 0.0 and 1.0>, "earned_points": <float>, "max_points": <float>, "missed": ["<short note on any missed criterion>"]}"""


def _load_2025_table() -> TaxTable:
    return load_table(VALUES_2025) if VALUES_2025.is_file() else TaxTable(2025, "official", {})


def build_candidate_system(mode: str = "bare", table: TaxTable | None = None) -> str:
    if mode == "bare":
        return CANDIDATE_BARE_SYSTEM
    if mode != "tools":
        raise ValueError(f"unknown mode: {mode!r} (expected 'tools' or 'bare')")
    tbl = table or _load_2025_table()
    vals = "\n".join(f"@tax:{k}" for k in sorted(tbl.values)) or "none loaded"
    return CANDIDATE_TOOLS_TEMPLATE.format(tools=TOOL_SURFACE_DOCS, values=vals)


# Backwards-compatible alias
CANDIDATE_SYSTEM = CANDIDATE_BARE_SYSTEM


def classify_scope(question: str, rubric: str = "") -> str:
    """Classify a TaxBench row as `individual` or a specific out-of-scope tax regime."""
    blob = f"{question}\n{rubric}"
    if _FOREIGN_RE.search(blob):
        return "foreign_vat_crossborder"
    if _STATE_LOCAL_RE.search(blob):
        return "state_local"
    if _CORP_REORG_RE.search(blob):
        return "entity_corp_reorg"
    if _PASSTHROUGH_RE.search(question):
        return "passthrough_entity"
    return "individual"


def normalize_rows(raw_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Normalize raw `accordance-ai/TaxBench` rows and tag scope + rubric marker counts."""
    all_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for idx, r in enumerate(raw_rows):
        rid = str(r.get("id") or f"taxbench-{idx:04d}").strip()
        question = str(r.get("question") or "").strip()
        rubric = str(r.get("answer_rubric") or "").strip()
        if not question or not rubric:
            continue
        scope = classify_scope(question, rubric)
        markers = len(POINT_MARKER.findall(rubric))
        counts[scope] += 1
        all_rows.append(
            {
                "id": rid,
                "scope": scope,
                "rubric_markers": markers,
                "question": question,
                "answer_rubric": rubric,
            }
        )
    summary = {
        "dataset": DATASET_REPO,
        "total_rows": len(all_rows),
        "individual_rows": counts["individual"],
        "by_scope": dict(sorted(counts.items())),
    }
    return all_rows, summary


def pull_taxbench(
    out_dir: Path = DEFAULT_DIR,
    repo: str = DATASET_REPO,
    split: str = "train",
    raw_fallback: Path = FALLBACK_RAW,
) -> dict[str, Any]:
    """Load `accordance-ai/TaxBench` via Hugging Face `datasets` (or local fallback) and save splits."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        if not raw_fallback.is_file():
            raise SystemExit(
                "Hugging Face `datasets` is not installed in this environment.\n"
                "Install it with: .\\.venv\\Scripts\\python.exe -m pip install -e \".[data]\""
            ) from exc
        raw_iter = read_jsonl(raw_fallback)
    else:
        ds = load_dataset(repo, split=split)
        raw_iter = [dict(row) for row in ds]

    all_rows, summary = normalize_rows(raw_iter)
    indiv_rows = [r for r in all_rows if r["scope"] == "individual"]

    write_jsonl(out_dir / "all.jsonl", all_rows)
    write_jsonl(out_dir / "individual.jsonl", indiv_rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def prompts_filename(mode: str = "bare") -> str:
    return "prompts_tools.jsonl" if mode == "tools" else "prompts.jsonl"


def prepare_prompts(
    eval_dir: Path = DEFAULT_DIR,
    scope: str = "individual",
    limit: int = 0,
    *,
    mode: str = "bare",
) -> dict[str, Any]:
    src_file = eval_dir / ("individual.jsonl" if scope == "individual" else "all.jsonl")
    if not src_file.is_file():
        raise ValueError(f"{src_file} not found — run `python -m taxkit.taxbench pull` first")
    rows = read_jsonl(src_file)
    if scope not in {"individual", "all"}:
        rows = [r for r in rows if r.get("scope") == scope]
    if limit > 0:
        rows = rows[:limit]
    sys_msg = build_candidate_system(mode=mode)
    prompts = [
        {
            "seedId": r["id"],
            "mode": mode,
            "temperature": 0.0,
            "reasoning_effort": "xhigh",
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": r["question"]},
            ],
        }
        for r in rows
    ]
    out_file = eval_dir / prompts_filename(mode)
    write_jsonl(out_file, prompts)
    return {"prompts": len(prompts), "scope": scope, "mode": mode, "path": str(out_file)}


def _run_modal_batch(
    prompts: Path,
    replies: Path,
    *,
    model: str,
    gpu: str,
    rate: float,
    max_usd: float,
    lora: str = "",
    concurrency: int = 64,
    max_tokens: int = 32768,
    fresh: bool = False,
    dry_run: bool = False,
) -> int:
    rows = read_jsonl(prompts)
    if not rows:
        raise ValueError(f"{prompts} is empty")
    seconds = max_usd / rate * 3600
    spec: dict[str, Any] = {"model": model, "gpu": gpu}
    if lora:
        spec["lora"] = lora
    cmd = [
        modal_python(), "-W", "ignore", "-m", "modal", "run", str(BAFFLE / "baffle_modal/forge_distill.py"),
        "--prompts-file", str(prompts.resolve()),
        "--out-file", str(replies.resolve()),
        "--teachers-json", json.dumps([spec]),
        "--samples-per-teacher", "1",
        "--concurrency", str(concurrency),
        "--max-tokens", str(max_tokens), "--explicit-max-tokens",
        "--request-timeout-s", "900",
        *(["--no-reply-cache"] if fresh else []),
    ]
    label = f"{model}+{lora}" if lora else model
    print(f"TaxBench [{replies.stem}] {len(rows)} items on {gpu} ({label}); cap {seconds / 60:.0f} min (${max_usd:g})")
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
    if errors := request_errors(read_jsonl(replies)):
        print(f"FAILED REQUESTS: {errors.total()} of {len(rows)}")
        for msg, n in errors.most_common(3):
            print(f"  {n} x {msg}")
        return 1
    return 0


def run_candidate(
    eval_dir: Path,
    tag: str,
    *,
    mode: str = "tools",
    model: str = DEFAULT_MODEL,
    lora: str = "",
    gpu: str = DEFAULT_GPU,
    max_usd: float = 4.0,
    concurrency: int = 24,
    max_turns: int = 5,
    max_tokens: int = 16384,
    fresh: bool = False,
    dry_run: bool = False,
) -> int:
    p_file = eval_dir / prompts_filename(mode)
    if not p_file.is_file():
        prepare_prompts(eval_dir, scope="individual", mode=mode)
    replies = eval_dir / f"replies_{tag}.jsonl"
    if mode == "bare":
        rate = GPU_USD_PER_HOUR.get(gpu.lower(), 7.49)
        return _run_modal_batch(
            p_file,
            replies,
            model=model,
            lora=lora,
            gpu=gpu,
            rate=rate,
            max_usd=max_usd,
            concurrency=concurrency,
            max_tokens=max_tokens,
            fresh=fresh,
            dry_run=dry_run,
        )
    from .harness import run_agentic_batch

    tbl = _load_2025_table()
    return run_agentic_batch(
        p_file,
        replies,
        model=model,
        lora=lora,
        gpu=gpu,
        max_usd=max_usd,
        samples=1,
        concurrency=concurrency,
        max_turns=max_turns,
        max_tokens=max_tokens,
        repetition_penalty=1.03,
        table_resolver=lambda _sid: tbl,
        fresh=fresh,
        dry_run=dry_run,
    )


def run_judge_multi(
    eval_dir: Path,
    tags: list[str],
    *,
    model: str = JUDGE_MODEL,
    gpu: str = JUDGE_GPU,
    max_usd: float = 5.0,
    max_tokens: int = JUDGE_MAX_TOKENS,
    fresh: bool = False,
    dry_run: bool = False,
) -> int:
    """Judge one or more tags in a SINGLE `4xb200` DeepSeek-V4.1-Flash-1214 spin-up (`max_tokens=16384`)."""
    combined: list[dict[str, Any]] = []
    for tag in tags:
        p_file = eval_dir / f"judge_prompts_{tag}.jsonl"
        if fresh or not p_file.is_file():
            prepare_judge(eval_dir, tag)
        for row in read_jsonl(p_file):
            combined.append({**row, "seedId": f"{tag}::{row['seedId']}"})
    combo_prompts = eval_dir / f"judge_prompts_combo_{'_'.join(tags)}.jsonl"
    combo_replies = eval_dir / f"judge_replies_combo_{'_'.join(tags)}.jsonl"
    write_jsonl(combo_prompts, combined)
    rate = GPU_USD_PER_HOUR.get(gpu.lower(), JUDGE_USD_PER_HOUR)
    rc = _run_modal_batch(
        combo_prompts,
        combo_replies,
        model=model,
        gpu=gpu,
        rate=rate,
        max_usd=max_usd,
        concurrency=64,
        max_tokens=max_tokens,
        fresh=fresh,
        dry_run=dry_run,
    )
    if rc != 0 or dry_run:
        return rc
    by_tag: dict[str, list[dict[str, Any]]] = {t: [] for t in tags}
    for row in read_jsonl(combo_replies):
        tag, _, orig_id = str(row["seedId"]).partition("::")
        if tag in by_tag and orig_id:
            by_tag[tag].append({**row, "seedId": orig_id})
    for tag, rows in by_tag.items():
        write_jsonl(eval_dir / f"judge_replies_{tag}.jsonl", rows)
    return 0


def prepare_judge(eval_dir: Path, tag: str) -> dict[str, Any]:
    items = {r["id"]: r for r in read_jsonl(eval_dir / "all.jsonl")}
    replies = read_jsonl(eval_dir / f"replies_{tag}.jsonl")
    judge_prompts = []
    for row in replies:
        item = items[row["seedId"]]
        cand = (row.get("candidates") or [{}])[0]
        visible, _ = split_thinking(cand)
        user_msg = (
            f"Question:\n{item['question']}\n\n"
            f"Answer Rubric:\n{item['answer_rubric']}\n\n"
            f"Candidate Response:\n{visible or '[EMPTY RESPONSE]'}"
        )
        judge_prompts.append(
            {
                "seedId": item["id"],
                "temperature": 0.0,
                "reasoning_effort": "low",
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
            }
        )
    out = eval_dir / f"judge_prompts_{tag}.jsonl"
    write_jsonl(out, judge_prompts)
    return {"judge_prompts": len(judge_prompts), "tag": tag, "path": str(out)}


def parse_judge_score(text: str) -> dict[str, Any]:
    """Extract clamped `[0.0, 1.0]` rubric score from a judge reply."""
    m = JSON_BLOCK.search(text)
    if not m:
        return {"ok": False, "score": 0.0, "missed": ["unparseable_judge_json"]}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"ok": False, "score": 0.0, "missed": ["invalid_judge_json"]}
    raw_score = obj.get("score")
    if raw_score is None and obj.get("max_points"):
        raw_score = float(obj.get("earned_points", 0.0)) / float(obj["max_points"])
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return {"ok": False, "score": 0.0, "missed": ["missing_judge_score"]}
    if not math.isfinite(score):
        return {"ok": False, "score": 0.0, "missed": ["non_finite_score"]}
    missed = obj.get("missed") if isinstance(obj.get("missed"), list) else []
    return {"ok": True, "score": max(0.0, min(1.0, score)), "missed": [str(x)[:200] for x in missed[:10]]}


def paired_score_delta(scores_a: dict[str, float], scores_b: dict[str, float]) -> dict[str, Any]:
    common = sorted(set(scores_a) & set(scores_b))
    n = len(common)
    if n == 0:
        return {"paired_n": 0}
    diffs = [scores_b[k] - scores_a[k] for k in common]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var_d / n)
    return {
        "paired_n": n,
        "delta_pct": round(mean_d * 100, 2),
        "ci95_pct": [round((mean_d - 1.96 * se) * 100, 2), round((mean_d + 1.96 * se) * 100, 2)],
        "improved": sum(d > 1e-6 for d in diffs),
        "regressed": sum(d < -1e-6 for d in diffs),
    }


def grade_taxbench(
    eval_dir: Path,
    tag: str,
    *,
    baseline_tag: str = "",
    index: set[str] | None = None,
) -> dict[str, Any]:
    """Grade deterministic citation/format gates and (if present) rubric judge scores.

    Judge truncation/parse failures (`parsed['ok'] == False`) are recorded in `judge_error_count` and
    excluded from `scores` instead of silently injecting false `0.0` candidate scores.
    """
    items = {r["id"]: r for r in read_jsonl(eval_dir / "all.jsonl")}
    replies = read_jsonl(eval_dir / f"replies_{tag}.jsonl")
    if index is None:
        index = load_index(CLEAN)

    judge_file = eval_dir / f"judge_replies_{tag}.jsonl"
    judge_by_id = {r["seedId"]: r for r in read_jsonl(judge_file)} if judge_file.is_file() else {}

    totals: Counter[str] = Counter()
    scores: dict[str, float] = {}
    judge_error_ids: list[str] = []
    details: dict[str, dict[str, Any]] = {}

    for row in replies:
        sid = row["seedId"]
        item = items[sid]
        cand = (row.get("candidates") or [{}])[0]
        visible, _ = split_thinking(cand)
        finished = cand.get("finishReason") == "stop"
        fmt_ok = bool(finished and FORMAT.fullmatch(visible))
        turns = int(cand.get("turns") or 1)
        tool_calls = int(cand.get("toolCalls") or 0)

        cited = sorted(citations(visible)) if visible else []
        checked_cites = [c for c in cited if c.startswith(("/us/usc/t26/", "/us/usc/t31/", "26cfr:", "31cfr:"))]
        invalid_cites = [c for c in checked_cites if c not in index]

        totals["n"] += 1
        totals["finished"] += int(finished)
        totals["format_ok"] += int(fmt_ok)
        totals["total_cites"] += len(checked_cites)
        totals["invalid_cites"] += len(invalid_cites)
        totals["items_with_invalid_cite"] += int(bool(invalid_cites))
        totals["total_turns"] += turns
        totals["total_tool_calls"] += tool_calls

        item_detail: dict[str, Any] = {
            "scope": item["scope"],
            "finished": finished,
            "format": fmt_ok,
            "turns": turns,
            "tool_calls": tool_calls,
            "cited": checked_cites,
            "invalid_citations": invalid_cites,
        }
        if sid in judge_by_id:
            jcand = (judge_by_id[sid].get("candidates") or [{}])[0]
            jtext, _ = split_thinking(jcand)
            parsed = parse_judge_score(jtext)
            item_detail["judge_ok"] = parsed["ok"]
            item_detail["missed"] = parsed["missed"]
            if parsed["ok"]:
                scores[sid] = parsed["score"]
                totals["judged_n"] += 1
                item_detail["rubric_score"] = round(parsed["score"], 4)
            else:
                totals["judge_errors"] += 1
                judge_error_ids.append(sid)
                item_detail["rubric_score"] = None
        details[sid] = item_detail

    n = max(1, totals["n"])
    overall: dict[str, Any] = {
        "n": totals["n"],
        "finished_pct": round(totals["finished"] / n * 100, 2),
        "format_pct": round(totals["format_ok"] / n * 100, 2),
        "mean_turns": round(totals["total_turns"] / n, 2),
        "mean_tool_calls": round(totals["total_tool_calls"] / n, 2),
        "total_checked_citations": totals["total_cites"],
        "invalid_citation_count": totals["invalid_cites"],
        "invalid_cite_items_pct": round(totals["items_with_invalid_cite"] / n * 100, 2),
    }
    if judge_by_id:
        overall["judged_n"] = len(scores)
        overall["judge_error_count"] = totals["judge_errors"]
        if judge_error_ids:
            overall["judge_error_ids"] = judge_error_ids
    if scores:
        overall["mean_rubric_pct"] = round(sum(scores.values()) / len(scores) * 100, 2)

    report: dict[str, Any] = {
        "tag": tag,
        "dataset": DATASET_REPO,
        "overall": overall,
        "scores": scores,
        "items": details,
    }

    if baseline_tag:
        base_path = eval_dir / f"report_{baseline_tag}.json"
        if base_path.is_file():
            base_obj = json.loads(base_path.read_text(encoding="utf-8"))
            base_ov = base_obj.get("overall") or {}
            # Filter out legacy `unparseable_judge_json` 0.0 entries if baseline wasn't re-graded yet
            base_items = base_obj.get("items") or {}
            clean_base_scores = {
                k: v
                for k, v in (base_obj.get("scores") or {}).items()
                if not (
                    isinstance(base_items.get(k), dict)
                    and (base_items[k].get("judge_ok") is False or "unparseable_judge_json" in (base_items[k].get("missed") or []))
                )
            }
            vs: dict[str, Any] = {
                "baseline": baseline_tag,
                "finished_delta_pct": round(overall["finished_pct"] - float(base_ov.get("finished_pct", 0.0)), 2),
                "invalid_cite_items_delta_pct": round(
                    overall["invalid_cite_items_pct"] - float(base_ov.get("invalid_cite_items_pct", 0.0)), 2
                ),
            }
            if scores and clean_base_scores:
                vs.update(paired_score_delta(clean_base_scores, scores))
            report["vs_baseline"] = vs

    (eval_dir / f"report_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {k: v for k, v in report.items() if k not in {"scores", "items"}}


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m taxkit.taxbench")
    sub = ap.add_subparsers(dest="command", required=True)

    p_pull = sub.add_parser("pull")
    p_pull.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_pull.add_argument("--repo", default=DATASET_REPO)
    p_pull.add_argument("--split", default="train")

    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_prep.add_argument("--scope", default="individual", choices=["individual", "all"])
    p_prep.add_argument("--mode", default="tools", choices=["tools", "bare"])
    p_prep.add_argument("--limit", type=int, default=0)

    p_run = sub.add_parser("run")
    p_run.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--mode", default="tools", choices=["tools", "bare"])
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--lora", default="")
    p_run.add_argument("--gpu", default=DEFAULT_GPU)
    p_run.add_argument("--concurrency", type=int, default=24)
    p_run.add_argument("--max-turns", type=int, default=5)
    p_run.add_argument("--max-tokens", type=int, default=16384)
    p_run.add_argument("--max-usd", type=float, required=True)
    p_run.add_argument("--fresh", action="store_true", help="bypass reply checkpoint cache")
    p_run.add_argument("--dry-run", action="store_true")

    p_jprep = sub.add_parser("judge-prepare")
    p_jprep.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_jprep.add_argument("--tag", required=True)

    p_jrun = sub.add_parser("judge-run")
    p_jrun.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_jrun.add_argument("--tag", required=True, help="single tag or comma-separated tags (e.g. stock_tools,fedbot_v3)")
    p_jrun.add_argument("--model", default=JUDGE_MODEL, help="judge model (DeepSeek-V4.1-Flash-1214 default)")
    p_jrun.add_argument("--gpu", default=JUDGE_GPU, help="GPU preset (4xb200 default; native Blackwell MXFP4/MXFP8)")
    p_jrun.add_argument("--max-tokens", type=int, default=JUDGE_MAX_TOKENS)
    p_jrun.add_argument("--max-usd", type=float, default=5.0)
    p_jrun.add_argument("--fresh", action="store_true", help="bypass Modal volume reply cache")
    p_jrun.add_argument("--dry-run", action="store_true")

    p_grd = sub.add_parser("grade")
    p_grd.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_grd.add_argument("--tag", required=True)
    p_grd.add_argument("--baseline", default="")

    args = ap.parse_args()
    raw_tags = [t.strip() for t in str(getattr(args, "tag", "ok")).split(",") if t.strip()]
    for slug in (*raw_tags, getattr(args, "baseline", "") or "ok"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", slug):
            ap.error(f"invalid slug: {slug}")

    if args.command == "pull":
        print(json.dumps(pull_taxbench(args.dir, args.repo, args.split), indent=2))
    elif args.command == "prepare":
        print(json.dumps(prepare_prompts(args.dir, args.scope, args.limit, mode=args.mode), indent=2))
    elif args.command == "run":
        return run_candidate(
            args.dir,
            args.tag,
            mode=args.mode,
            model=args.model,
            lora=args.lora,
            gpu=args.gpu,
            max_usd=args.max_usd,
            concurrency=args.concurrency,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            fresh=args.fresh,
            dry_run=args.dry_run,
        )
    elif args.command == "judge-prepare":
        for t in raw_tags:
            print(json.dumps(prepare_judge(args.dir, t), indent=2))
    elif args.command == "judge-run":
        return run_judge_multi(
            args.dir,
            raw_tags,
            model=args.model,
            gpu=args.gpu,
            max_usd=args.max_usd,
            max_tokens=args.max_tokens,
            fresh=args.fresh,
            dry_run=args.dry_run,
        )
    else:
        print(json.dumps(grade_taxbench(args.dir, args.tag, baseline_tag=args.baseline), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
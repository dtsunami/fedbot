"""Held-out evaluation of stock Glimmer 1.5 vs. post-trained adapters on `data/items/test.jsonl`.

Usage (from `fedbot/`):
    python -X utf8 -m taxkit.eval prepare --name test500
    python -X utf8 -m taxkit.eval run --name test500 --tag stock --max-usd 6
    python -X utf8 -m taxkit.eval run --name test500 --tag fedbot_v1 --lora muse_glimmer_30b_fedbot_v1 --max-usd 6
    python -X utf8 -m taxkit.eval grade --name test500 --tag stock
    python -X utf8 -m taxkit.eval grade --name test500 --tag fedbot_v1 --baseline stock
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .grade import grade, load_index
from .items import CLEAN, HELD_OUT_TOPIC, OUT as ITEMS, synthetic_table
from .teacher import (
    BAFFLE,
    build_messages,
    modal_python,
    read_jsonl,
    request_errors,
    run_capped,
    split_thinking,
    stop_app,
    stray_dollars,
    write_jsonl,
)

EVALS = Path("data/eval")
DEFAULT_MODEL = "meta-models/Muse-Glimmer-1.5-30B"
DEFAULT_GPU = "1xb200"
GPU_USD_PER_HOUR = {
    "1xh100": 3.95,
    "h100": 3.95,
    "2xh100": 7.90,
    "4xh100": 15.80,
    "1xh200": 4.99,
    "4xh200": 19.96,
    "1xb200": 7.49,
    "b200": 7.49,
    "2xb200": 14.98,
    "4xb200": 29.96,
    "1xb300": 8.99,
    "4xb300": 35.96,
}


def prepare_eval(eval_dir: Path, limit: int = 0) -> dict[str, Any]:
    items = read_jsonl(ITEMS / "test.jsonl")
    if not items:
        raise ValueError("data/items/test.jsonl is empty — run `python -m taxkit.items` first")
    if any(i.get("split") != "test" for i in items):
        raise ValueError("non-test item found in test.jsonl")
    if limit > 0:
        by_topic: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_topic[it["topic"]].append(it)
        each = max(1, limit // len(by_topic))
        items = [it for rows in by_topic.values() for it in rows[:each]]

    sources = {r["id"]: r for p in CLEAN.glob("*.jsonl") for r in read_jsonl(p)}
    prompts = [
        {
            "seedId": i["id"],
            "temperature": 0.0,
            "reasoning_effort": "xhigh",
            "messages": build_messages(i, sources),
        }
        for i in items
    ]
    write_jsonl(eval_dir / "prompts.jsonl", prompts)
    summary = {
        "prompts": len(prompts),
        "topics": dict(Counter(i["topic"] for i in items)),
        "held_out_topic": HELD_OUT_TOPIC,
        "path": str(eval_dir / "prompts.jsonl"),
    }
    return summary


def run_eval(
    eval_dir: Path,
    tag: str,
    *,
    model: str = DEFAULT_MODEL,
    lora: str = "",
    gpu: str = DEFAULT_GPU,
    max_usd: float = 6.0,
    concurrency: int = 64,
    max_tokens: int = 32768,
    fresh: bool = False,
    dry_run: bool = False,
) -> int:
    prompts = (eval_dir / "prompts.jsonl").resolve()
    replies = (eval_dir / f"replies_{tag}.jsonl").resolve()
    rows = read_jsonl(prompts)
    rate = GPU_USD_PER_HOUR.get(gpu.lower(), 7.49)
    seconds = max_usd / rate * 3600
    teacher_spec: dict[str, Any] = {"model": model, "gpu": gpu}
    if lora:
        teacher_spec["lora"] = lora
    cmd = [
        modal_python(), "-W", "ignore", "-m", "modal", "run", str(BAFFLE / "baffle_modal/forge_distill.py"),
        "--prompts-file", str(prompts),
        "--out-file", str(replies),
        "--teachers-json", json.dumps([teacher_spec]),
        "--samples-per-teacher", "1",
        "--concurrency", str(concurrency),
        "--max-tokens", str(max_tokens), "--explicit-max-tokens",
        "--request-timeout-s", "900",
        *(["--no-reply-cache"] if fresh else []),
    ]
    label = f"{model}+{lora}" if lora else model
    print(f"Eval [{tag}] {len(rows)} test items on {gpu} ({label}); cap {seconds / 60:.0f} min (${max_usd:g})")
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


def paired_delta(outcomes_a: dict[str, bool], outcomes_b: dict[str, bool]) -> dict[str, Any]:
    """Paired accuracy delta (`b - a`) with normal-approx 95% CI on paired differences `d_i in {-1, 0, +1}`."""
    common = sorted(set(outcomes_a) & set(outcomes_b))
    n = len(common)
    if n == 0:
        return {"paired_n": 0}
    diffs = [int(outcomes_b[k]) - int(outcomes_a[k]) for k in common]
    wins = sum(d == 1 for d in diffs)
    losses = sum(d == -1 for d in diffs)
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var_d / n)
    return {
        "paired_n": n,
        "delta_pct": round(mean_d * 100, 2),
        "ci95_pct": [round((mean_d - 1.96 * se) * 100, 2), round((mean_d + 1.96 * se) * 100, 2)],
        "gained": wins,
        "lost": losses,
    }


def grade_eval(
    eval_dir: Path,
    tag: str,
    *,
    baseline_tag: str = "",
    items_path: Path = ITEMS / "test.jsonl",
    index: set[str] | None = None,
) -> dict[str, Any]:
    items = {i["id"]: i for i in read_jsonl(items_path)}
    replies = read_jsonl(eval_dir / f"replies_{tag}.jsonl")
    if index is None:
        index = load_index(CLEAN)
    tables = [synthetic_table(1), synthetic_table(2)]

    totals = Counter()
    by_topic: dict[str, Counter[str]] = defaultdict(Counter)
    outcomes: dict[str, bool] = {}

    for row in replies:
        item = items[row["seedId"]]
        cand = (row.get("candidates") or [{}])[0]
        text, _ = split_thinking(cand)
        finished = cand.get("finishReason") == "stop"
        g1 = grade(text, item, tables[0], index) if finished else None
        g2 = grade(text, item, tables[1], index) if finished else None

        fmt_ok = bool(g1 and g1["format"])
        math_t1 = bool(g1 and g1["answer"])
        math_both = bool(g1 and g2 and g1["answer"] and g2["answer"])
        cite_ok = bool(g1 and g1["citations"]["ok"])
        no_hard = bool(g1 and g2 and not g1["hardcoded"] and not g2["hardcoded"])
        no_stray = finished and not stray_dollars(text, item["question"])
        strict_pass = fmt_ok and math_both and cite_ok and no_hard and no_stray

        outcomes[item["id"]] = strict_pass
        for bucket in (totals, by_topic[item["topic"]]):
            bucket["n"] += 1
            bucket["format_ok"] += int(fmt_ok)
            bucket["math_t1_ok"] += int(math_t1)
            bucket["math_dual_table_ok"] += int(math_both)
            bucket["citations_ok"] += int(cite_ok)
            bucket["strict_pass"] += int(strict_pass)
            bucket["invalid_cite_items"] += int(bool(g1 and g1["citations"]["invalid"]))
            bucket["hardcoded_items"] += int(not no_hard) if finished else 0

    def _rates(c: Counter[str]) -> dict[str, Any]:
        n = max(1, c["n"])
        return {
            "n": c["n"],
            "strict_pass_pct": round(c["strict_pass"] / n * 100, 2),
            "math_dual_table_pct": round(c["math_dual_table_ok"] / n * 100, 2),
            "format_pct": round(c["format_ok"] / n * 100, 2),
            "citations_pct": round(c["citations_ok"] / n * 100, 2),
            "invalid_cite_pct": round(c["invalid_cite_items"] / n * 100, 2),
            "hardcoded_pct": round(c["hardcoded_items"] / n * 100, 2),
        }

    report: dict[str, Any] = {
        "tag": tag,
        "overall": _rates(totals),
        "by_topic": {t: _rates(c) for t, c in sorted(by_topic.items())},
        "outcomes": outcomes,
    }

    if baseline_tag:
        base_file = eval_dir / f"report_{baseline_tag}.json"
        if base_file.is_file():
            base_obj = json.loads(base_file.read_text(encoding="utf-8"))
            report["vs_baseline"] = {
                "baseline": baseline_tag,
                **paired_delta(base_obj.get("outcomes") or {}, outcomes),
            }

    (eval_dir / f"report_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shown = {k: v for k, v in report.items() if k != "outcomes"}
    return shown


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--name", required=True)
    p_prep.add_argument("--limit", type=int, default=0)

    p_run = sub.add_parser("run")
    p_run.add_argument("--name", required=True)
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--model", default=DEFAULT_MODEL)
    p_run.add_argument("--lora", default="")
    p_run.add_argument("--gpu", default=DEFAULT_GPU)
    p_run.add_argument("--concurrency", type=int, default=64)
    p_run.add_argument("--max-tokens", type=int, default=32768)
    p_run.add_argument("--max-usd", type=float, required=True)
    p_run.add_argument("--fresh", action="store_true", help="bypass Modal volume reply cache")
    p_run.add_argument("--dry-run", action="store_true")

    p_grd = sub.add_parser("grade")
    p_grd.add_argument("--name", required=True)
    p_grd.add_argument("--tag", required=True)
    p_grd.add_argument("--baseline", default="")

    args = ap.parse_args()
    for val in (args.name, getattr(args, "tag", "ok"), getattr(args, "baseline", "") or "ok"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", val):
            ap.error(f"invalid slug: {val}")
    eval_dir = EVALS / args.name

    if args.command == "prepare":
        print(json.dumps(prepare_eval(eval_dir, args.limit), indent=2))
    elif args.command == "run":
        return run_eval(
            eval_dir, args.tag, model=args.model, lora=args.lora, gpu=args.gpu,
            max_usd=args.max_usd, concurrency=args.concurrency, max_tokens=args.max_tokens,
            fresh=args.fresh, dry_run=args.dry_run,
        )
    else:
        print(json.dumps(grade_eval(eval_dir, args.tag, baseline_tag=args.baseline), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
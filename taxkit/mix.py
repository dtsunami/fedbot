"""Build the Glimmer 1.5 SFT training mix (`data/sft_glimmer_fedbot_v1.jsonl`).

Interleaves verified Fedbot teacher trajectories with general `bf_ops`/`tx` replay from
`~/.baffle/forge_data/sft_glimmer_v5_branch.jsonl` and fails closed on any overlap with held-out
`data/items/test.jsonl` or Baffle's `ut_det_75.jsonl`.

Note: keeping `sft_glimmer` in the output filename ensures `forge_trainer.py` treats it as a curated
Glimmer corpus and never applies host-side smoke stride-truncation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .items import OUT as ITEMS
from .teacher import BAFFLE, read_jsonl, write_jsonl

DEFAULT_OUT = Path("data/sft_glimmer_fedbot_v1.jsonl")
DEFAULT_REPLAY = Path.home() / ".baffle" / "forge_data" / "sft_glimmer_v5_branch.jsonl"
DET75 = BAFFLE / "eval_sweep" / "ultraterminal" / "ut_det_75.jsonl"


def _interleave(primary: list[dict[str, Any]], replay: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not replay:
        return list(primary)
    if not primary:
        return list(replay)
    out: list[dict[str, Any]] = []
    r_idx = 0
    stride = len(primary) / len(replay)
    for i, row in enumerate(primary):
        out.append(row)
        while r_idx < len(replay) and (i + 1) >= int((r_idx + 1) * stride):
            out.append(replay[r_idx])
            r_idx += 1
    out.extend(replay[r_idx:])
    return out


def _stratify_topics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin across `topic:*` tags so every gradient-accumulation step sees all tax topics."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        topic = next((t for t in (r.get("tags") or []) if str(t).startswith("topic:")), "topic:other")
        buckets[topic].append(r)
    keys = sorted(buckets)
    out: list[dict[str, Any]] = []
    round_i = 0
    while True:
        progressed = False
        for k in keys:
            if round_i < len(buckets[k]):
                out.append(buckets[k][round_i])
                progressed = True
        if not progressed:
            break
        round_i += 1
    return out


def build_mix(
    teacher_sft: Path,
    out_path: Path = DEFAULT_OUT,
    *,
    replay_path: Path | None = DEFAULT_REPLAY,
    max_replay_ratio: float = 0.15,
    test_items_path: Path = ITEMS / "test.jsonl",
    det75_path: Path = DET75,
) -> dict[str, Any]:
    fed_rows = read_jsonl(teacher_sft)
    if not fed_rows:
        raise ValueError(f"No rows in {teacher_sft}")

    test_items = read_jsonl(test_items_path) if test_items_path.is_file() else []
    held_out_ids = {str(i["id"]) for i in test_items if i.get("id")}
    held_out_qs = {str(i["question"]).strip() for i in test_items if i.get("question")}
    det75_ids = (
        {str(i["task_id"]) for i in read_jsonl(det75_path) if i.get("task_id")}
        if det75_path.is_file()
        else set()
    )

    clean_fed: list[dict[str, Any]] = []
    topics = Counter()
    for r in fed_rows:
        rid = str(r.get("id") or "")
        if rid in held_out_ids:
            raise ValueError(f"Held-out test ID leaked into teacher SFT: {rid}")
        user_txt = "\n".join(str(m.get("content") or "") for m in (r.get("messages") or []) if m.get("role") == "user")
        for q in held_out_qs:
            if q and q in user_txt:
                raise ValueError(f"Held-out test question leaked into teacher SFT ({rid})")
        asst = next((m for m in (r.get("messages") or []) if m.get("role") == "assistant"), None)
        if not asst or not str(asst.get("content") or "").strip() or not str(asst.get("reasoning_content") or "").strip():
            raise ValueError(f"Row {rid} is missing assistant content or reasoning_content")
        topic = next((t for t in (r.get("tags") or []) if str(t).startswith("topic:")), "topic:other")
        topics[topic] += 1
        clean_fed.append({**r, "sft_weight": float(r.get("sft_weight") or 1.0)})

    stratified_fed = _stratify_topics(clean_fed)

    replay_rows: list[dict[str, Any]] = []
    if replay_path and replay_path.is_file() and max_replay_ratio > 0:
        raw_replay = read_jsonl(replay_path)
        cap = max(1, round(len(stratified_fed) * max_replay_ratio / max(0.05, 1.0 - max_replay_ratio)))
        if len(raw_replay) > cap:
            step = len(raw_replay) / cap
            raw_replay = [raw_replay[int(i * step)] for i in range(cap)]
        for r in raw_replay:
            tid = str(r.get("task_id") or str(r.get("source") or "").removeprefix("ultraterminal:"))
            if tid and tid in det75_ids:
                raise ValueError(f"Held-out det75 task leaked into replay: {tid}")
            tags = list(dict.fromkeys([*(r.get("tags") or []), "replay:baffle"]))
            replay_rows.append({**r, "tags": tags, "sft_weight": float(r.get("sft_weight") or 0.75)})

    mixed = _interleave(stratified_fed, replay_rows)
    if "sft_glimmer" not in out_path.name:
        raise ValueError(f"Output filename '{out_path.name}' must contain 'sft_glimmer' to prevent host stride-slicing")
    write_jsonl(out_path, mixed)

    report = {
        "out": str(out_path),
        "total_rows": len(mixed),
        "fedbot_rows": len(stratified_fed),
        "replay_rows": len(replay_rows),
        "replay_share": round(len(replay_rows) / len(mixed), 3) if mixed else 0.0,
        "topics": dict(topics),
        "held_out_test_checked": len(held_out_ids),
        "held_out_det75_checked": len(det75_ids),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-sft", type=Path, default=Path("data/teacher/v1_1500/sft.jsonl"))
    ap.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--max-replay-ratio", type=float, default=0.15)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    rep = build_mix(
        args.teacher_sft,
        args.out,
        replay_path=None if args.no_replay else args.replay,
        max_replay_ratio=args.max_replay_ratio,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
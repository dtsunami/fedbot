"""Build the Glimmer 1.5 SFT training mix (`data/sft_glimmer_fedbot_v3.jsonl`).

Interleaves verified Fedbot single-turn and multi-turn (`search`, `read_law`, `calc`) trajectories
with general `bf_ops`/`tx` replay from Baffle Forge, and fails closed on any overlap with held-out
`data/items/test.jsonl`, `data/items_v3/test.jsonl`, `accordance-ai/TaxBench` (`data/eval/taxbench/all.jsonl`),
or Baffle's `ut_det_75.jsonl`.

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

DEFAULT_OUT = Path("data/sft_glimmer_fedbot_v3.jsonl")
REPLAY_CANDIDATES = [
    Path.home() / ".baffle" / "forge_data" / "sft_glimmer_v5_branch.jsonl",
    Path.home() / ".baffle" / "forge_data" / "sft_glimmer_v2_mix.jsonl",
    Path.home() / ".baffle" / "forge_data" / "sft_onpolicy_rft.jsonl",
    BAFFLE / "eval_sweep" / "ultraterminal" / "ut_sft_trajectories.jsonl",
]
DEFAULT_REPLAY = next((p for p in REPLAY_CANDIDATES if p.is_file()), REPLAY_CANDIDATES[0])
V3_TEST_ITEMS = Path("data/items_v3/test.jsonl")
TAXBENCH_ALL = Path("data/eval/taxbench/all.jsonl")
HYBRID_TAX_EVAL = Path("data/eval/hybrid_tax_eval/hybrid_tax_eval.jsonl")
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
    """Round-robin across `topic:*` tags so every gradient-accumulation step sees all tax topics & regimes."""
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
    teacher_sft: Path | list[Path],
    out_path: Path = DEFAULT_OUT,
    *,
    replay_path: Path | None = DEFAULT_REPLAY,
    max_replay_ratio: float = 0.15,
    max_asst_turns: int = 0,
    drop_budget_exhausted: bool = False,
    strip_budget_reminder: bool = True,
    test_items_path: Path = ITEMS / "test.jsonl",
    extra_test_paths: tuple[Path, ...] = (V3_TEST_ITEMS, TAXBENCH_ALL, HYBRID_TAX_EVAL),
    det75_path: Path = DET75,
) -> dict[str, Any]:
    sft_paths = [teacher_sft] if isinstance(teacher_sft, Path) else list(teacher_sft)
    fed_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for sp_idx, sp in enumerate(sft_paths):
        for row in read_jsonl(sp):
            rid = str(row.get("id") or "")
            if rid and rid in seen_ids:
                continue
            msgs = row.get("messages") or []
            if max_asst_turns > 0:
                n_asst = sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant")
                if n_asst > max_asst_turns:
                    continue
            if drop_budget_exhausted and any(
                isinstance(m, dict) and m.get("role") == "user" and "reached the tool-step budget" in str(m.get("content") or "")
                for m in msgs
            ):
                continue
            # When backfilling missing items from secondary SFT files (`sp_idx > 0`), skip legacy numeric system prompts
            if sp_idx > 0 and msgs and isinstance(msgs[0], dict):
                sys0 = str(msgs[0].get("content") or "")
                if "No statutes are pre-loaded. Use `fb_ops`" in sys0:
                    continue
            if strip_budget_reminder:
                from .harness import FINAL_TURN_REMINDER

                cot_mentions_budget = any(
                    isinstance(m, dict)
                    and m.get("role") == "assistant"
                    and "tool-step budget" in str(m.get("reasoning_content") or "").lower()
                    for m in msgs
                )
                if not cot_mentions_budget:
                    cleaned_msgs = []
                    for m in msgs:
                        if isinstance(m, dict) and m.get("role") == "user" and FINAL_TURN_REMINDER.strip() in str(m.get("content") or ""):
                            cleaned_msgs.append(
                                {**m, "content": str(m["content"]).replace(FINAL_TURN_REMINDER, "").replace(FINAL_TURN_REMINDER.strip(), "").rstrip()}
                            )
                        else:
                            cleaned_msgs.append(m)
                    row = {**row, "messages": cleaned_msgs}
            if rid:
                seen_ids.add(rid)
            fed_rows.append(row)
    if not fed_rows:
        raise ValueError(f"No rows in {sft_paths}")

    held_out_ids: set[str] = set()
    held_out_qs: set[str] = set()
    for t_path in (test_items_path, *extra_test_paths):
        if t_path and t_path.is_file():
            for i in read_jsonl(t_path):
                rec_id = i.get("id") or i.get("eval_id")
                if rec_id:
                    held_out_ids.add(str(rec_id))
                q_str = str(i.get("question") or i.get("prompt_context") or "").strip()
                if len(q_str) >= 24:
                    held_out_qs.add(q_str)

    det75_ids = (
        {str(i["task_id"]) for i in read_jsonl(det75_path) if i.get("task_id")}
        if det75_path.is_file()
        else set()
    )

    clean_fed: list[dict[str, Any]] = []
    topics: Counter[str] = Counter()
    regimes: Counter[str] = Counter()
    multi_turn_count = 0

    for r in fed_rows:
        rid = str(r.get("id") or "")
        if rid in held_out_ids:
            raise ValueError(f"Held-out test ID leaked into teacher SFT: {rid}")
        msgs = r.get("messages") or []
        user_txt = "\n".join(str(m.get("content") or "") for m in msgs if m.get("role") == "user")
        for q in held_out_qs:
            if q and q in user_txt:
                raise ValueError(f"Held-out test question leaked into teacher SFT ({rid})")

        asst_turns = [m for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
        if not asst_turns:
            raise ValueError(f"Row {rid} has no assistant turns")
        for t_i, asst in enumerate(asst_turns):
            if not str(asst.get("content") or "").strip() or not str(asst.get("reasoning_content") or "").strip():
                raise ValueError(f"Row {rid} assistant turn {t_i} is missing content or reasoning_content")

        if len(asst_turns) > 1:
            multi_turn_count += 1
        topic = next((t for t in (r.get("tags") or []) if str(t).startswith("topic:")), "topic:other")
        regime = next((t for t in (r.get("tags") or []) if str(t).startswith("regime:")), "regime:single")
        topics[topic] += 1
        regimes[regime] += 1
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

    return {
        "out": str(out_path),
        "total_rows": len(mixed),
        "fedbot_rows": len(stratified_fed),
        "multi_turn_fedbot_rows": multi_turn_count,
        "replay_rows": len(replay_rows),
        "replay_share": round(len(replay_rows) / len(mixed), 3) if mixed else 0.0,
        "topics": dict(topics),
        "regimes": dict(regimes),
        "held_out_test_checked": len(held_out_ids),
        "held_out_det75_checked": len(det75_ids),
    }


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m taxkit.mix")
    ap.add_argument(
        "--teacher-sft",
        type=Path,
        nargs="+",
        default=[Path("data/teacher/v4_deepseek/sft.jsonl")],
        help="One or more verified SFT JSONL files (primary first, optional backfill second)",
    )
    ap.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--max-replay-ratio", type=float, default=0.15)
    ap.add_argument("--max-asst-turns", type=int, default=0)
    ap.add_argument("--drop-budget-exhausted", action="store_true")
    ap.add_argument("--keep-budget-reminder", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    rep = build_mix(
        args.teacher_sft,
        args.out,
        replay_path=None if args.no_replay else args.replay,
        max_replay_ratio=args.max_replay_ratio,
        max_asst_turns=args.max_asst_turns,
        drop_budget_exhausted=args.drop_budget_exhausted,
        strip_budget_reminder=not args.keep_budget_reminder,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
"""Generate teacher answers with Forge's batch worker, then keep only verified ones.

Usage (from `fedbot/`):
    python -m taxkit.teacher prepare --name pilot --questions 100
    python -m taxkit.teacher run --name pilot --max-usd 12     # uses GPUs
    python -m taxkit.teacher grade --name pilot
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from decimal import Decimal
from itertools import combinations
from pathlib import Path
from typing import Any

from .calc import format_ops
from .grade import FORMAT, grade, load_index
from .items import CLEAN, OUT as ITEMS, cite_text, synthetic_table

RUNS = Path("data/teacher")
BAFFLE = Path(__file__).resolve().parents[2] / "baffle"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
GPU, USD_PER_HOUR = "4xb200", 29.96
EFFORT = "low"
EFFORTS = {"low", "high", "xhigh", "max", *range(1, 101)}  # From the server's own error message; not "medium".
TAX_YEAR = 2025
MAX_SOURCE_CHARS = 8_000
DOLLARS = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")

FUNCTION_DOCS = """\
total(values) -> number
subtract(a, b, floor_zero=false) -> number
standard_deduction(base, additional=0, additional_count=0) -> number
income_tax(taxable, brackets) -> number
stacked_ltcg_tax(ordinary_taxable, preferential_gain, brackets) -> number
self_employment_tax(net_profit, wage_base, w2_wages=0, net_earnings_factor=0.9235, oasdi_rate=0.124, hi_rate=0.029) -> {net_earnings, se_tax, deductible_half}
niit_tax(magi, net_investment_income, threshold, rate=0.038) -> {base, tax}
capital_gains(short, long, loss_limit, carry_short=0, carry_long=0) -> {net, deductible_loss, carry_short, carry_long}; losses are negative, carryovers positive
home_sale(gain, months_owned, months_used, used_exclusion_recently, limit) -> {excluded, taxable, check_partial_exclusion}
wash_sale(loss, shares_sold, replacement_shares, days_between=null) -> {disallowed, allowed, basis_increase}; loss is positive, and replacement_shares counts shares bought (zeroed automatically if abs(days_between) > 30)
fbar(max_balances, threshold) -> {aggregate, required}"""

SYSTEM = """\
You answer U.S. individual tax questions using the supplied sources and calculators.

Reply with exactly these four tags in order and nothing outside them:
<issue>The tax question, in a sentence or two.</issue>
<authority>Each source you relied on, cited like 26 U.S.C. § 61 or 26 C.F.R. § 1.61-1, and what it says.</authority>
<calculation>A short explanation, then one fb_ops block.</calculation>
<answer>\\boxed{{...}}</answer>

Rules:
- Write the fb_ops block like this example, with one op per calculator call and every argument passed by name:
{example}
- Arguments are numbers from the question, @tax: values, or earlier results: @calc:id, or @calc:id.field when a function returns fields.
- Never write a dollar limit, threshold, deduction, or bracket amount yourself, even if you remember it or see it in a source. Amounts change every year. Use the matching @tax: value.
- Do not do the arithmetic. The calculators run your ops.
- The box holds one @calc: reference to the final result, including for yes-or-no questions.
- Cite only the sources below, and only those you relied on.

Calculators:
{functions}

Available values:
{values}

Sources:
{sources}"""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def excerpt(text: str) -> str:
    if len(text) <= MAX_SOURCE_CHARS:
        return text
    cut = text.rfind("\n", 0, MAX_SOURCE_CHARS)
    return text[: cut if cut > 0 else MAX_SOURCE_CHARS] + "\n[excerpt ends here]"


def build_messages(item: dict[str, Any], sources: dict[str, dict[str, Any]]) -> list[dict[str, str]]:
    # Sorted, so the order does not reveal which sources the grader requires.
    refs = sorted({*item["required_citations"], *item["allowed_citations"]})
    system = SYSTEM.format(
        example=format_ops([{"id": "sum", "fn": "total", "args": {"values": [100, 250]}}]),
        functions=FUNCTION_DOCS,
        values="\n".join(f"@tax:{k}" for k in sorted(synthetic_table(1).values)),
        sources="\n\n".join(f"[{cite_text(r)}] {sources[r]['heading']}\n{excerpt(sources[r]['text'])}" for r in refs),
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Tax year: {TAX_YEAR}\n\n{item['question']}"},
    ]


def select(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Take an equal number of training items from each topic."""
    by_topic = defaultdict(list)
    for item in items:
        if item["split"] != "train":
            raise ValueError(f"{item['id']} is not a training item")
        by_topic[item["topic"]].append(item)
    each = count // len(by_topic)
    if each < 1 or any(len(rows) < each for rows in by_topic.values()):
        raise ValueError(f"cannot take {count} questions from {len(by_topic)} topics")
    return [item for rows in by_topic.values() for item in rows[:each]]


def prepare(run: Path, count: int) -> None:
    items = select(read_jsonl(ITEMS / "train.jsonl"), count)
    sources = {r["id"]: r for p in CLEAN.glob("*.jsonl") for r in read_jsonl(p)}
    prompts = [
        {"seedId": i["id"], "temperature": 0.6, "reasoning_effort": EFFORT, "messages": build_messages(i, sources)}
        for i in items
    ]
    write_jsonl(run / "prompts.jsonl", prompts)
    sizes = [sum(len(m["content"]) for m in p["messages"]) for p in prompts]
    print(f"{len(prompts)} prompts, {min(sizes):,}-{max(sizes):,} characters -> {run / 'prompts.jsonl'}")
    print(prompts[-1]["messages"][0]["content"][:3200])
    print("...\n" + prompts[-1]["messages"][1]["content"])


def stray_dollars(text: str, question: str) -> list[str]:
    """Dollar amounts of $1,000 or more in `<calculation>`/`<answer>` not derived from `question`.

    Statutory summaries in `<authority>` (e.g. quoting 26 U.S.C. § 121(b)(1)) are excluded when 4-tag
    format matches so verbatim statutory quotes do not false-fail dual-table `@tax:` answers.
    """

    def amounts(s: str) -> set[Decimal]:
        return {Decimal(a.replace(",", "")) for a in DOLLARS.findall(s)}

    checked = f"{m.group(3)}\n{m.group(4)}" if (m := FORMAT.fullmatch(text)) else text
    given = amounts(question)
    known = given | {sum(given, Decimal(0))}
    for a, b in combinations(given, 2):
        known |= {a + b, abs(a - b)}
    return sorted(str(a) for a in amounts(checked) - known if a >= 1000)


def check_prompts(prompts: list[dict[str, Any]]) -> None:
    """Refuse settings the server is known to reject, before paying for a GPU."""
    bad = {p.get("reasoning_effort") for p in prompts} - EFFORTS
    if bad or not prompts:
        raise SystemExit(f"Unsupported reasoning_effort {bad or 'in an empty prompt file'}. Run `prepare` again.")


def request_errors(replies: list[dict[str, Any]]) -> Counter[str]:
    """Count replies that failed as requests, by message. These say nothing about the model's answers."""
    reasons = (str(c.get("finishReason") or "") for r in replies for c in r["candidates"])
    return Counter(r[:300] for r in reasons if r.startswith(("http_", "err:")))


_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def split_inline_text_thinking(raw_text: str, raw_thinking: str = "") -> tuple[str, str]:
    """Split inline `<think>...</think>` (including prefilled `<think>` without opening tag) into `(visible, thinking)`."""
    text = str(raw_text or "")
    thinking = str(raw_thinking or "").strip()
    if "</think>" in text:
        raw_think, post = text.rsplit("</think>", 1)
        inline_think = _THINK_TAG_RE.sub("", raw_think).strip()
        text = post
        if not thinking:
            thinking = inline_think
        elif inline_think and inline_think not in thinking:
            thinking = f"{thinking}\n{inline_think}".strip()
    thinking = _THINK_TAG_RE.sub("", thinking).strip()
    return text.strip(), thinking


def split_thinking(cand: dict[str, Any]) -> tuple[str, str]:
    """Return `(visible_text, reasoning_text)`, splitting inline `<think>...</think>` when needed."""
    return split_inline_text_thinking(str(cand.get("text") or ""), str(cand.get("thinking") or ""))


def review(cand: dict[str, Any], item: dict[str, Any], tables: list, index: set[str]) -> str:
    """Return "ok" or the first reason to reject a teacher reply."""
    if request_errors([{"candidates": [cand]}]):
        return "request_failed"
    if cand.get("finishReason") != "stop":
        return "incomplete"
    text, thinking = split_thinking(cand)
    if not thinking:
        return "no_reasoning"
    for table in tables:
        g = grade(text, item, table, index)
        if not g["format"]:
            return "format"
        if not g["answer"]:
            return "bad_steps" if g["error"] else "wrong_answer"
        if not g["citations"]["ok"]:
            return "citations"
        if g["hardcoded"]:
            return "hardcoded_value"
    if stray_dollars(text, item["question"]):
        return "stray_dollars"
    return "ok"


def grade_run(run: Path) -> dict[str, Any]:
    items = {i["id"]: i for i in read_jsonl(ITEMS / "train.jsonl")}
    prompts = {p["seedId"]: p["messages"] for p in read_jsonl(run / "prompts.jsonl")}
    index, tables = load_index(CLEAN), [synthetic_table(1), synthetic_table(2)]
    reasons, topics, rows = Counter(), defaultdict(Counter), []
    for reply in read_jsonl(run / "replies.jsonl"):
        item = items[reply["seedId"]]
        good = []
        for cand in reply["candidates"]:
            verdict = review(cand, item, tables, index)
            reasons[verdict] += 1
            topics[item["topic"]][verdict] += 1
            if verdict == "ok":
                good.append(cand)
        if good:
            best_txt, best_thk = min((split_thinking(c) for c in good), key=lambda pair: len(pair[0]) + len(pair[1]))
            answer = {"role": "assistant", "content": best_txt, "reasoning_content": best_thk}
            rows.append(
                {
                    "id": item["id"],
                    "source": "fedbot:deepseek-v4.1-flash-1214",
                    "tags": ["fedbot", f"topic:{item['topic']}"],
                    "messages": [*prompts[item["id"]], answer],
                }
            )
    write_jsonl(run / "sft.jsonl", rows)
    total = sum(reasons.values())
    report = {
        "questions": len(prompts),
        "replies": total,
        "reply_pass_rate": round(reasons["ok"] / total, 3) if total else 0,
        "questions_with_verified_answer": len(rows),
        "reasons": dict(reasons),
        "by_topic": {t: dict(c) for t, c in topics.items()},
    }
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_capped(cmd: list[str], cwd: Path, seconds: float, stop: Callable[[str], None], grace: float = 20) -> str:
    """Run `cmd`, calling `stop(app_id)` if it outlives `seconds`, fails, or is interrupted."""
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    seen: dict[str, Any] = {"app": "", "written": None}

    def follow() -> None:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if not seen["app"] and (m := re.search(r"\bap-[A-Za-z0-9]{12,}\b", line)):
                seen["app"] = m.group()
            if line.startswith("BAFFLE_DISTILL_OUTPUT_WRITTEN"):
                seen["written"] = time.monotonic()

    reader = threading.Thread(target=follow, daemon=True)
    reader.start()
    deadline = time.monotonic() + seconds
    try:
        while proc.poll() is None:
            now = time.monotonic()
            # Modal's client can hang on Windows after the output is already saved.
            if seen["written"] is not None and now - seen["written"] > grace:
                return "ok"
            if now >= deadline:
                return "cost cap reached"
            time.sleep(0.2)
        reader.join(5)
        return "ok" if proc.returncode == 0 else f"exit code {proc.returncode}"
    finally:
        if proc.poll() != 0:
            try:
                stop(seen["app"])
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                reader.join(5)
        proc.stdout.close()


def modal_python() -> str:
    for p in (BAFFLE / ".venv/Scripts/python.exe", BAFFLE / ".venv/bin/python"):
        if p.is_file():
            return str(p)
    return sys.executable


def stop_app(app_id: str) -> None:
    if not app_id:
        print("WARNING: no Modal app ID seen. Check `modal app list` for a running app.", flush=True)
        return
    # Isolate cleanup child in its own Windows process group so a second Ctrl+C does not abort cloud teardown.
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    stopped = False
    for _ in range(2):
        try:
            res = subprocess.run(
                [modal_python(), "-W", "ignore", "-m", "modal", "app", "stop", "-y", app_id],
                capture_output=True,
                text=True,
                timeout=45,
                creationflags=flags,
            )
            stopped = res.returncode == 0
            break
        except KeyboardInterrupt:
            continue
        except (OSError, subprocess.TimeoutExpired):
            stopped = False
            break
    print(f"Stopped {app_id}" if stopped else f"WARNING: could not stop {app_id}. Run: modal app stop -y {app_id}", flush=True)


def launch(run: Path, samples: int, max_usd: float, dry_run: bool, gpu: str = GPU) -> int:
    rate = {"4xh100": 15.80, "4xh200": 19.96, "4xb200": 29.96}.get(gpu.lower(), USD_PER_HOUR)
    prompts, replies = (run / "prompts.jsonl").resolve(), (run / "replies.jsonl").resolve()
    rows = read_jsonl(prompts)
    check_prompts(rows)
    count = len(rows)
    seconds = max_usd / rate * 3600
    cmd = [
        modal_python(), "-W", "ignore", "-m", "modal", "run", str(BAFFLE / "baffle_modal/forge_distill.py"),
        "--prompts-file", str(prompts),
        "--out-file", str(replies),
        "--teachers-json", json.dumps([{"model": MODEL, "gpu": gpu}]),
        "--samples-per-teacher", str(samples),
        "--concurrency", "128",
        "--max-tokens", "8192", "--explicit-max-tokens",
        "--request-timeout-s", "900",
    ]
    print(f"{count} questions x {samples} replies on {gpu}; stops after {seconds / 60:.0f} min (${max_usd:g})")
    if dry_run:
        print(subprocess.list2cmdline(cmd))
        return 0
    replies.unlink(missing_ok=True)
    started = time.monotonic()
    status = run_capped(cmd, BAFFLE, seconds, stop_app)
    minutes = (time.monotonic() - started) / 60
    print(f"{status}: {minutes:.1f} min, at most about ${minutes / 60 * rate:.2f}")
    if status != "ok" or not replies.is_file():
        print("No reply file. Finished replies are cached on the Modal volume, so rerunning resumes.")
        return 1
    if errors := request_errors(read_jsonl(replies)):
        print(f"FAILED REQUESTS: {errors.total()} of {count * samples}")
        for message, n in errors.most_common(3):
            print(f"  {n} x {message}")
        return 1
    return 0

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    parsers = {name: sub.add_parser(name) for name in ("prepare", "run", "grade")}
    for p in parsers.values():
        p.add_argument("--name", required=True)
    parsers["prepare"].add_argument("--questions", type=int, default=100)
    parsers["run"].add_argument("--samples", type=int, default=4)
    parsers["run"].add_argument("--gpu", default=GPU, help="GPU preset (4xh100 default @ $15.80/hr)")
    parsers["run"].add_argument("--max-usd", type=float, required=True)
    parsers["run"].add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9_-]+", args.name):
        ap.error("--name may use only a-z, 0-9, _ and -")
    run = RUNS / args.name
    if args.command == "prepare":
        prepare(run, args.questions)
    elif args.command == "run":
        if args.max_usd <= 0 or args.samples < 1:
            ap.error("--max-usd and --samples must be positive")
        return launch(run, args.samples, args.max_usd, args.dry_run, gpu=args.gpu)
    else:
        print(json.dumps(grade_run(run), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
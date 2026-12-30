"""Generate calculation questions with computed answers.

Usage (from `fedbot/`, after `python -m taxkit.corpus`): python -m taxkit.items

The test split holds out the last phrasing of every topic and all of `HELD_OUT_TOPIC`. Items never contain
table amounts, so they can be graded under any tax year.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .calc import format_ops
from .grade import grade, load_index
from .values import TaxTable, parse_table

CLEAN = Path("data/clean")
OUT = Path("data/items")
HELD_OUT_TOPIC = "wash_sale"
STATUSES = {"single": "single", "mfj": "married filing jointly", "hoh": "head of household"}


def usd(n: int) -> str:
    return f"${n:,}"


def ordinary_tax(rng: random.Random) -> dict[str, Any]:
    status = rng.choice(list(STATUSES))
    wages, interest = rng.randrange(18_000, 400_000, 50), rng.randrange(0, 6_000, 10)
    return {
        "facts": {"status": STATUSES[status], "wages": usd(wages), "interest": usd(interest)},
        "steps": [
            {"id": "income", "fn": "total", "args": {"values": [wages, interest]}},
            {
                "id": "taxable",
                "fn": "subtract",
                "args": {"a": "@calc:income", "b": f"@tax:standard_deduction.{status}", "floor_zero": True},
            },
            {"id": "tax", "fn": "income_tax", "args": {"taxable": "@calc:taxable", "brackets": f"@tax:brackets.{status}"}},
        ],
        "answer": "@calc:tax",
        "required": ["/us/usc/t26/s1", "/us/usc/t26/s63"],
        "allowed": ["/us/usc/t26/s61", "/us/usc/t26/s62"],
    }


def capital_loss(rng: random.Random) -> dict[str, Any]:
    short, long = rng.randrange(-20_000, 12_000, 50), rng.randrange(-20_000, 12_000, 50)

    def words(n: int) -> str:
        return f"{'gain' if n >= 0 else 'loss'} of {usd(abs(n))}"

    return {
        "facts": {"short": words(short), "long": words(long), "wages": usd(rng.randrange(90_000, 200_000, 500))},
        "steps": [
            {"id": "net", "fn": "capital_gains", "args": {"short": short, "long": long, "loss_limit": "@tax:capital_loss.limit"}}
        ],
        "answer": "@calc:net.deductible_loss",
        "required": ["/us/usc/t26/s1211"],
        "allowed": ["/us/usc/t26/s1212", "/us/usc/t26/s1222", "/us/usc/t26/s165"],
    }


def home_sale(rng: random.Random) -> dict[str, Any]:
    owned = rng.randrange(26, 61)
    used = rng.randrange(8, 24) if rng.random() < 0.35 else rng.randrange(24, owned + 1)
    gain = rng.randrange(40_000, 600_000, 500)
    return {
        "facts": {"owned": owned, "used": used, "gain": usd(gain)},
        "steps": [
            {
                "id": "sale",
                "fn": "home_sale",
                "args": {
                    "gain": gain,
                    "months_owned": owned,
                    "months_used": used,
                    "used_exclusion_recently": False,
                    "limit": "@tax:home_sale.limit.single",
                },
            }
        ],
        "answer": "@calc:sale.taxable",
        "required": ["/us/usc/t26/s121"],
        "allowed": ["26cfr:1.121-1", "26cfr:1.121-2", "26cfr:1.121-3"],
    }


def wash_sale(rng: random.Random) -> dict[str, Any]:
    sold, bought = rng.randrange(20, 500, 10), rng.randrange(10, 600, 10)
    loss, days = rng.randrange(300, 20_000, 25), rng.choice([*range(1, 31), *range(31, 46)])
    return {
        "facts": {"sold": sold, "bought": bought, "loss": usd(loss), "days": days},
        "steps": [
            {
                "id": "ws",
                "fn": "wash_sale",
                "args": {"loss": loss, "shares_sold": sold, "replacement_shares": bought if days <= 30 else 0},
            }
        ],
        "answer": "@calc:ws.disallowed",
        "required": ["/us/usc/t26/s1091"],
        "allowed": ["26cfr:1.1091-1", "26cfr:1.1091-2"],
    }


def fbar(rng: random.Random) -> dict[str, Any]:
    balances = [rng.randrange(400, 7_000, 25) for _ in range(rng.randrange(2, 5))]
    return {
        "facts": {"balances": ", ".join(usd(b) for b in balances), "count": len(balances)},
        "steps": [{"id": "f", "fn": "fbar", "args": {"max_balances": balances, "threshold": "@tax:fbar.threshold"}}],
        "answer": "@calc:f.required",
        "required": ["/us/usc/t31/s5314", "31cfr:1010.350"],
        "allowed": ["31cfr:1010.306", "31cfr:1010.100"],
    }


# The last phrasing in each list is held out for testing.
TOPICS: dict[str, tuple[Any, list[str]]] = {
    "ordinary_tax": (
        ordinary_tax,
        [
            "I'm filing as {status}. I had {wages} in wages and {interest} in taxable interest, and I take the standard deduction. What is my federal income tax before credits?",
            "Filing status: {status}. Wages: {wages}. Taxable interest: {interest}. Standard deduction, no other income or adjustments. Compute regular income tax before credits.",
            "How much regular federal income tax, before credits, is due on {wages} of wages plus {interest} of taxable interest for someone filing as {status} with the standard deduction?",
            "My W-2 shows {wages} and my 1099-INT shows {interest}. Nothing else to report, no itemizing, filing {status}. What's the tax before any credits?",
        ],
    ),
    "capital_loss": (
        capital_loss,
        [
            "I'm single with {wages} in wages. This year I had a net short-term {short} and a net long-term {long}. How much capital loss can I deduct against my wages this year?",
            "Single filer, wages {wages}. Net short-term {short}; net long-term {long}; no carryovers. What capital loss is deductible against ordinary income this year?",
            "A single taxpayer earning {wages} has a net short-term {short} and a net long-term {long}, with no prior carryovers. Find the capital loss deduction against other income.",
            "My broker's summary says short-term: {short}, long-term: {long}. I'm single, made {wages} at work, and have nothing carried over. How much of any loss offsets my salary this year?",
        ],
    ),
    "home_sale": (
        home_sale,
        [
            "I'm single. I bought a house, lived in it as my main home for the first {used} months, and sold it {owned} months after buying it for a gain of {gain}. I moved by choice, never rented it or claimed depreciation, and haven't used the home-sale exclusion before. How much of the gain is taxable?",
            "Single seller; gain {gain}; sold {owned} months after purchase; main home for the first {used} months, then vacant. Voluntary move, no depreciation, no earlier exclusion. Compute the taxable gain.",
            "A single taxpayer sells a former main home at a gain of {gain}. They owned it for {owned} months and lived there for the first {used}. The move was voluntary, there was no depreciation, and no exclusion was used before. What gain is taxed?",
            "We're talking about one owner, unmarried. House bought {owned} months before the sale, lived in for only the first {used} of those months, then left empty after a move I simply wanted to make. Profit was {gain}. No depreciation, first time using any exclusion. What do I pay tax on?",
        ],
    ),
    "wash_sale": (
        wash_sale,
        [
            "I sold {sold} shares at a total loss of {loss}, then bought {bought} shares of the same stock {days} days later in the same taxable account. How much of the loss is disallowed?",
            "Sale: {sold} shares, loss {loss}. Repurchase: {bought} identical shares, {days} days later, taxable account. Compute the disallowed loss.",
            "A taxpayer sells {sold} shares for a {loss} loss and buys {bought} identical shares {days} days afterward. What loss is disallowed this year?",
            "Took a {loss} hit selling {sold} shares and changed my mind: {days} days later I bought {bought} back. How much of that loss can't I claim now?",
        ],
    ),
    "fbar": (
        fbar,
        [
            "I'm a U.S. citizen with {count} foreign bank accounts. Their highest balances this year, in U.S. dollars, were {balances}. Do I have to file an FBAR? Answer yes or no.",
            "U.S. resident, {count} foreign financial accounts, maximum values during the year: {balances} (USD). Is an FBAR required? Answer yes or no.",
            "A U.S. person owns {count} foreign accounts that peaked at {balances} in U.S. dollars. Must they report them on an FBAR? Answer yes or no.",
            "None of my {count} overseas accounts is big. At their highest they held {balances}, converted to dollars. I'm a U.S. citizen. Is an FBAR needed? Answer yes or no.",
        ],
    ),
}


def make_items(split: str, per_topic: int, seed: int) -> list[dict[str, Any]]:
    if split not in {"train", "test"}:
        raise ValueError(f"unknown split: {split}")
    rng = random.Random(f"{split}:{seed}")
    items = []
    for topic, (make, phrasings) in TOPICS.items():
        held_out = topic == HELD_OUT_TOPIC
        if split == "train" and held_out:
            continue
        choices = range(len(phrasings))
        if not held_out:
            choices = choices[-1:] if split == "test" else choices[:-1]
        seen: set[str] = set()
        while len(seen) < per_topic:
            template, case = rng.choice(choices), make(rng)
            question = phrasings[template].format(**case["facts"])
            if question in seen:
                continue
            seen.add(question)
            items.append(
                {
                    "id": f"{split}-{topic}-{len(seen):04d}",
                    "split": split,
                    "topic": topic,
                    "template": f"{topic}:{template}",
                    "question": question,
                    "gold": {"steps": case["steps"], "answer": case["answer"]},
                    "required_citations": case["required"],
                    "allowed_citations": case["allowed"],
                }
            )
    return items


def synthetic_table(seed: int) -> TaxTable:
    """A made-up tax year, for checking that answers follow the supplied values."""
    rng = random.Random(f"table:{seed}")
    values: dict[str, Any] = {
        "home_sale.limit.single": rng.randrange(100_000, 400_000, 1_000),
        "capital_loss.limit": rng.randrange(1_500, 6_000, 100),
        "fbar.threshold": rng.randrange(8_000, 15_000, 100),
    }
    for status in STATUSES:
        low = rng.randrange(8_000, 20_000, 100)
        mid = low + rng.randrange(20_000, 60_000, 100)
        values[f"standard_deduction.{status}"] = rng.randrange(6_000, 30_000, 100)
        values[f"brackets.{status}"] = [[low, "0.08"], [mid, "0.17"], [mid * 3, "0.26"], [None, "0.33"]]
    return parse_table({"year": 2090 + seed, "status": "synthetic", "values": {k: {"value": v} for k, v in values.items()}})


def cite_text(ref: str) -> str:
    if m := re.fullmatch(r"/us/usc/t(\d+)/s(.+)", ref):
        return f"{m.group(1)} U.S.C. § {m.group(2)}"
    title, section = ref.split("cfr:")
    return f"{title} C.F.R. § {section}"


def reference_response(item: dict[str, Any]) -> str:
    return (
        f"<issue>{item['topic'].replace('_', ' ')}</issue>"
        f"<authority>{'; '.join(cite_text(c) for c in item['required_citations'])}</authority>"
        f"<calculation>\n{format_ops(item['gold']['steps'])}\n</calculation>"
        f"<answer>\\boxed{{{item['gold']['answer']}}}</answer>"
    )


def check(items: list[dict[str, Any]], tables: list[TaxTable], index: set[str]) -> list[str]:
    """Return items with unknown citations or a reference answer that fails the grader."""
    bad = []
    for item in items:
        cites = {*item["required_citations"], *item["allowed_citations"]}
        if cites - index or not all(grade(reference_response(item), item, t, index)["passed"] for t in tables):
            bad.append(f"{item['id']} unknown_citations={sorted(cites - index)}")
    return bad


def main() -> None:
    index = load_index(CLEAN)
    tables = [synthetic_table(1), synthetic_table(2)]
    OUT.mkdir(parents=True, exist_ok=True)
    for split, per_topic in (("test", 100), ("train", 375)):
        items = make_items(split, per_topic, seed=1)
        if bad := check(items, tables, index):
            raise SystemExit(f"{len(bad)} bad {split} items, e.g. {bad[:3]}")
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
        print(split, len(items), dict(Counter(i["topic"] for i in items)))


if __name__ == "__main__":
    main()
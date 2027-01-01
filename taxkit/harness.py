"""Multi-turn E2EE Modal rollout & evaluation harness for `fb_ops` (`search`, `read_law`, `calc`).

Spawns a single ephemeral E2EE vLLM worker (`baffle/baffle_modal/ephemeral_vllm.py`), keeps KV prefix
cache hot across multi-turn tool observations, executes `fb_ops` locally against `data/clean/*.jsonl`
and `TaxTable`, checkpoints completed items, and enforces a strict `--max-usd` teardown deadline.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import secrets
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from private.transport import TransportError, check_worker_url, open_event, seal_request

from .calc import FENCE
from .eval import GPU_USD_PER_HOUR
from .search import TaxCorpus, default_corpus
from .teacher import BAFFLE, modal_python, read_jsonl, stop_app, write_jsonl
from .tools import execute_fb_ops, format_fb_results
from .values import TaxTable

FINAL_TURN_REMINDER = (
    "\n\nYou have reached the tool-step budget. Now write your complete final response using the four tags "
    "<issue>...</issue><authority>...</authority><calculation>...</calculation><answer>...</answer> "
    "with NO further fb_ops blocks."
)

MAX_TURN_COT_CHARS = 12_000
TRIMMED_PREFILL_COT_CHARS = 2_800
PREEMPT_COT_NUDGE = (
    "Enough deliberation — trust the active @tax:* and fb_results figures directly and emit the required output now."
)
_LATEX_BOX_WRAP_RE = re.compile(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}")
_COUNTING_DEGEN_RE = re.compile(r"\$0\.\s*-\d+")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return str(obj)


def has_final_four_tags(text: str) -> bool:
    return all(tag in text for tag in ("<issue>", "</issue>", "<authority>", "</authority>", "<calculation>", "</calculation>", "<answer>", "</answer>"))


def detect_cot_loop(thinking: str, *, max_chars: int = MAX_TURN_COT_CHARS) -> bool:
    """Detect runaway CoT length, exact n-gram loops, or semantic oscillation inside `to=self` reasoning."""
    n = len(thinking)
    if n >= max_chars:
        return True
    if n < 1600:
        return False
    window = thinking[-2400:]
    for span in (120, 72, 36):
        if len(window) >= span * 3:
            needle = window[-span:]
            if window.count(needle) >= 3:
                return True
    tail800 = window[-800:]
    if len(_COUNTING_DEGEN_RE.findall(tail800)) >= 6:
        return True
    words = tail800.split()
    if len(words) >= 90 and (len(set(words)) / len(words)) < 0.16:
        return True
    # Near-verbatim semantic oscillation (e.g. circling the same 8-word doubt clause >= 6 times)
    if n >= 3600 and len(window) >= 1800:
        w_osc = window[-1800:].lower().split()
        if len(w_osc) >= 180:
            shingles: dict[tuple[str, ...], int] = {}
            for i in range(len(w_osc) - 7):
                sh = tuple(w_osc[i : i + 8])
                cnt = shingles.get(sh, 0) + 1
                if cnt >= 6:
                    return True
                shingles[sh] = cnt
    return False


def trim_looping_cot(thinking: str, *, max_chars: int = TRIMMED_PREFILL_COT_CHARS, nudge: bool = True) -> str:
    """Keep the clean pre-loop reasoning prefix and append a decisive closing nudge before `<|eom|>`."""
    s = str(thinking or "").strip()
    if not s:
        return PREEMPT_COT_NUDGE
    for probe_span in (96, 48):
        if len(s) >= probe_span * 3:
            probe = s[-probe_span * 2 : -probe_span]
            first = s.find(probe)
            if 0 <= first < len(s) - probe_span * 2 - 20:
                s = s[: first + len(probe)].strip()
                break
    if len(s) > max_chars:
        cut = s.rfind("\n", 0, max_chars)
        if cut < max_chars // 2:
            cut = s.rfind(". ", 0, max_chars)
        s = s[: cut + 1 if cut > max_chars // 2 else max_chars].strip()
    if not s:
        return PREEMPT_COT_NUDGE
    return f"{s}\n\n{PREEMPT_COT_NUDGE}" if nudge else s


def _parse_first_boxed(answer_body: str) -> Any:
    from decimal import Decimal
    from .grade import BOXED

    boxes = BOXED.findall(answer_body)
    if not boxes:
        return None
    raw = _LATEX_BOX_WRAP_RE.sub(r"\1", boxes[0].strip())
    raw = raw.replace("{,}", ",").replace("\\$", "").replace("$", "").replace(",", "").strip()
    low = raw.lower().rstrip(".!")
    if low in {"yes", "true", "required"}:
        return True
    if low in {"no", "false", "not required"}:
        return False
    if re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
        return Decimal(raw)
    return low


def _value_in_calc_state(val: Any, calc_state: dict[str, Any]) -> bool:
    from decimal import Decimal
    from .grade import TOLERANCE

    for entry in calc_state.values():
        candidates = entry.values() if isinstance(entry, dict) else (entry,)
        for cv in candidates:
            if isinstance(val, Decimal) and isinstance(cv, Decimal):
                if val.is_finite() and abs(val - cv) <= TOLERANCE:
                    return True
            elif type(val) is type(cv) and val == cv:
                return True
    return False


def check_final_reply_bounce(
    text: str,
    *,
    system_prompt: str,
    user_question: str,
    table: TaxTable | None,
    corpus: TaxCorpus,
    calc_steps: list[dict[str, Any]],
    calc_state: dict[str, Any],
    turns_remaining: int,
) -> str | None:
    """Validate generic runtime invariants on a candidate final reply before ending the episode.

    Uses ONLY the live response, system contract, clean corpus index, and executed `calc` state
    (zero access to benchmark gold answers or required-citation lists).
    Returns a corrective observation prompt if an invariant failed, or `None` when clean.
    """
    if turns_remaining <= 0 or not system_prompt or "<issue>" not in system_prompt:
        return None

    from .grade import BOXED, FORMAT, citations, hardcoded_values
    from .search import format_citation

    expect_tools = "fb_ops" in system_prompt
    expect_boxed = "\\boxed" in system_prompt

    m = FORMAT.fullmatch(text.strip())
    if not m:
        return (
            "Your response did not match the required 4-tag format. Output ONLY "
            "<issue>...</issue><authority>...</authority><calculation>...</calculation><answer>...</answer> "
            "in order with no text outside those four tags and no unclosed fb_ops block."
        )

    boxes = BOXED.findall(m.group(4))
    if expect_boxed and not boxes:
        return "Your <answer> tag is missing \\boxed{...}. Output your complete 4-tag response with the final answer wrapped in a single \\boxed{...}."

    cited = citations(text)
    checked = {c for c in cited if c.startswith(("/us/usc/t26/", "/us/usc/t31/", "26cfr:", "31cfr:"))}
    invalid = sorted(c for c in checked if c not in corpus.provisions)
    if invalid:
        bad_str = ", ".join(format_citation(c) for c in invalid[:4])
        if expect_tools and turns_remaining >= 2:
            return (
                f"Citation verification failed: {bad_str} does not exist in current Title 26/31 U.S.C. or C.F.R. "
                "Emit an fb_ops read_law or search block to verify the exact section/subsection before writing your final 4-tag response."
            )
        return (
            f"Citation verification failed: {bad_str} does not exist in current Title 26/31 U.S.C. or C.F.R. "
            "Rewrite your complete 4-tag response now citing only verified provisions (or the parent section) with NO fb_ops block."
        )

    # Corpus-linked companion check (e.g., citing a 26 C.F.R. section without its authorizing 26 U.S.C. statute,
    # or citing 31 U.S.C. § 5314 FBAR delegation without 31 C.F.R. § 1010.350)
    missing_companions: list[str] = []
    for c in sorted(checked):
        if c.startswith("26cfr:"):
            stat = (corpus.by_id.get(c) or {}).get("statute")
            if isinstance(stat, str) and stat in corpus.provisions:
                if not any(x == stat or x.startswith(stat + "/") for x in checked):
                    missing_companions.append(stat)
        elif (c == "/us/usc/t31/s5314" or c.startswith("/us/usc/t31/s5314/")) and "31cfr:1010.350" in corpus.provisions:
            if "31cfr:1010.350" not in checked:
                missing_companions.append("31cfr:1010.350")
    if missing_companions:
        comp_str = ", ".join(format_citation(x) for x in dict.fromkeys(missing_companions))
        if expect_tools and turns_remaining >= 2:
            return (
                f"Your <authority> cited a provision without its companion governing authority ({comp_str}). "
                f"Verify {comp_str} with fb_ops read_law if applicable, then output your complete 4-tag response."
            )
        return (
            f"Include the companion governing authority ({comp_str}) alongside your cited provisions in <authority>, "
            "and output your complete 4-tag response now with NO fb_ops block."
        )

    if expect_tools and expect_boxed and turns_remaining >= 2:
        if not calc_steps:
            return (
                "You answered without running any fb_ops calc steps. Emit an fb_ops block with calc to compute the exact "
                "final figure (passing @tax:* references directly where applicable) before writing your final 4-tag response."
            )
        if table is not None:
            active_by_id = {str(st.get("id") or i): st for i, st in enumerate(calc_steps)}
            steps_json = json.dumps(list(active_by_id.values()))
            leaked = hardcoded_values(steps_json, user_question, table)
            if leaked:
                keys = ", ".join(f"@tax:{k}" for k in leaked[:4])
                return (
                    f"Your calc step hardcoded literal tax-table amount(s) instead of referencing {keys}. "
                    f"Emit an fb_ops calc block overwriting those step IDs using {keys} directly."
                )
            boxed_val = _parse_first_boxed(m.group(4))
            if "@tax:" in steps_json and boxed_val is not None and not _value_in_calc_state(boxed_val, calc_state):
                return (
                    "Your \\boxed{...} value does not match any computed result in fb_results. "
                    "Do NOT override @tax:* with memorized thresholds or mental math — emit an fb_ops calc step that "
                    "computes the exact final figure from @tax:* / @calc:*, then report that exact figure."
                )

    return None


def _extract_system_and_question(messages: list[dict[str, Any]]) -> tuple[str, str]:
    sys_txt = str(messages[0].get("content") or "") if messages and messages[0].get("role") == "system" else ""
    q_txt = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    return sys_txt, q_txt


def _record_succeeded_calc_steps(text: str, succeeded_ids: set[str], calc_steps: list[dict[str, Any]]) -> None:
    from .calc import CalcError, parse_all_ops

    try:
        for op in parse_all_ops(text):
            if op.get("op") == "calc" and op.get("id") in succeeded_ids:
                op_id = op.get("id")
                replaced = False
                for idx, prev in enumerate(calc_steps):
                    if prev.get("id") == op_id:
                        calc_steps[idx] = op
                        replaced = True
                        break
                if not replaced:
                    calc_steps.append(op)
    except (CalcError, ValueError):
        pass


def run_episode_sync(
    initial_messages: list[dict[str, Any]],
    generate_fn: Callable[[list[dict[str, Any]], int], dict[str, Any]],
    *,
    table: TaxTable | None = None,
    corpus: TaxCorpus | None = None,
    max_turns: int = 6,
) -> dict[str, Any]:
    """Drive a single multi-turn `fb_ops` conversation using a synchronous `generate_fn(messages, turn_idx)`.

    Used directly by unit tests (`$0` GPU) and wrapped by async Modal rollouts.
    `generate_fn` returns `{"text": str, "thinking": str, "finishReason": str}`.
    """
    eff_corpus = corpus or default_corpus()
    messages = [dict(m) for m in initial_messages]
    sys_prompt, user_question = _extract_system_and_question(messages)
    calc_state: dict[str, Any] = {}
    calc_steps: list[dict[str, Any]] = []
    tool_calls = 0
    bounced_final = False
    last_cand: dict[str, Any] = {"text": "", "thinking": "", "finishReason": "err:empty"}

    from .teacher import split_inline_text_thinking

    for turn_idx in range(max(1, max_turns)):
        cand = generate_fn(messages, turn_idx)
        text, thinking = split_inline_text_thinking(
            str(cand.get("text") or ""),
            str(cand.get("thinking") or ""),
        )
        finish = str(cand.get("finishReason") or "stop")
        last_cand = {"text": text, "thinking": thinking, "finishReason": finish}

        asst_msg: dict[str, Any] = {"role": "assistant", "content": text}
        if thinking:
            asst_msg["reasoning_content"] = thinking
        messages.append(asst_msg)

        if finish != "stop" or turn_idx >= max_turns - 1:
            break

        outcome, next_state = execute_fb_ops(text, table=table, corpus=eff_corpus, calc_state=calc_state)
        if outcome is None:
            if not bounced_final:
                bounce_msg = check_final_reply_bounce(
                    text,
                    system_prompt=sys_prompt,
                    user_question=user_question,
                    table=table,
                    corpus=eff_corpus,
                    calc_steps=calc_steps,
                    calc_state=calc_state,
                    turns_remaining=(max_turns - 1) - turn_idx,
                )
                if bounce_msg:
                    bounced_final = True
                    messages.append({"role": "user", "content": bounce_msg})
                    continue
            break

        _record_succeeded_calc_steps(text, set(outcome.get("results") or {}), calc_steps)
        calc_state = next_state
        tool_calls += 1

        # If the model emitted BOTH all 4 tags AND an fb_ops block inside `<calculation>` (v1 single-turn style)
        # without requesting search/read_law, stop if there were no errors or law lookups.
        if has_final_four_tags(text) and "search" not in outcome and "law" not in outcome and "errors" not in outcome and "error" not in outcome:
            break

        obs = format_fb_results(outcome)
        if turn_idx == max_turns - 2:
            obs += FINAL_TURN_REMINDER
        messages.append({"role": "user", "content": obs})

    return {
        "text": last_cand["text"],
        "thinking": last_cand["thinking"],
        "finishReason": last_cand["finishReason"],
        "turns": sum(1 for m in messages if m.get("role") == "assistant"),
        "toolCalls": tool_calls,
        "calcSteps": calc_steps,
        "messages": messages,
    }


async def _stream_e2ee_once(
    client: httpx.AsyncClient,
    url: str,
    pubkey: bytes,
    auth: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    repetition_penalty: float | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    abort_on_cot_loop: bool = True,
) -> dict[str, Any]:
    stream_id = f"fb-{secrets.token_hex(8)}"
    opts: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": reasoning_effort,
        "cancelPrior": False,
        "streamId": stream_id,
    }
    if repetition_penalty is not None and repetition_penalty > 1.0:
        opts["repetition_penalty"] = repetition_penalty
    if chat_template_kwargs:
        opts["chat_template_kwargs"] = chat_template_kwargs

    envelope, reply_key = seal_request(messages, pubkey, auth, **opts)
    text_parts: list[str] = []
    think_parts: list[str] = []
    think_chars = 0
    next_loop_check = 1600
    aborted_cot_loop = False
    finish_reason = "stop"
    saw_stop = False

    try:
        async with client.stream("POST", f"{url}/e2ee/chat/stream", json=envelope) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:240]
                return {"text": "", "thinking": "", "finishReason": f"http_{resp.status_code}:{body}", "cotLoop": False}
            seq = 0
            async for line in resp.aiter_lines():
                if not line:
                    continue
                ev = open_event(line, reply_key, seq)
                seq += 1
                kind = ev.get("t")
                if kind == "text":
                    text_parts.append(str(ev.get("delta") or ""))
                elif kind == "thinking":
                    delta_t = str(ev.get("delta") or "")
                    think_parts.append(delta_t)
                    think_chars += len(delta_t)
                    if abort_on_cot_loop and not text_parts and think_chars >= next_loop_check:
                        next_loop_check = think_chars + 400
                        if detect_cot_loop("".join(think_parts)):
                            aborted_cot_loop = True
                            break
                elif kind == "error":
                    msg = str(ev.get("message") or "worker_error")[:240]
                    return {"text": "", "thinking": "", "finishReason": f"err:{msg}", "cotLoop": False}
                elif kind == "stop":
                    saw_stop = True
                    finish_reason = "length" if ev.get("reason") == "max_tokens" else "stop"
    except (httpx.HTTPError, TransportError) as exc:
        return {"text": "", "thinking": "", "finishReason": f"err:{type(exc).__name__}:{str(exc)[:200]}", "cotLoop": False}

    if aborted_cot_loop:
        finish_reason = "length"
        try:
            abort_env, _ = seal_request([], pubkey, auth, streamId=stream_id)
            await client.post(f"{url}/e2ee/abort", json=abort_env, timeout=3.0)
        except Exception:
            pass
    elif not saw_stop:
        finish_reason = "err:stream_eof"
    return {
        "text": "".join(text_parts).strip(),
        "thinking": "".join(think_parts).strip(),
        "finishReason": finish_reason,
        "cotLoop": aborted_cot_loop,
    }


async def _stream_e2ee_turn(
    client: httpx.AsyncClient,
    url: str,
    pubkey: bytes,
    auth: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float,
    reasoning_effort: str,
    repetition_penalty: float | None = None,
) -> dict[str, Any]:
    """Stream one turn, automatically rescuing runaway `to=self` CoT loops via `prefill_thinking` continuation."""
    first = await _stream_e2ee_once(
        client,
        url,
        pubkey,
        auth,
        messages,
        max_tokens=max_tokens,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        repetition_penalty=repetition_penalty,
        abort_on_cot_loop=True,
    )
    if (first.get("cotLoop") or first["finishReason"] == "length") and not first["text"]:
        trimmed_cot = trim_looping_cot(first["thinking"])
        rescue = await _stream_e2ee_once(
            client,
            url,
            pubkey,
            auth,
            messages,
            max_tokens=min(max_tokens, 4096),
            temperature=max(temperature, 0.2),
            reasoning_effort=reasoning_effort,
            repetition_penalty=max(repetition_penalty or 1.0, 1.10),
            chat_template_kwargs={"prefill_thinking": trimmed_cot},
            abort_on_cot_loop=False,
        )
        if rescue["text"]:
            return {
                "text": rescue["text"],
                "thinking": trimmed_cot,
                "finishReason": rescue["finishReason"],
            }
    return {
        "text": first["text"],
        "thinking": first["thinking"],
        "finishReason": first["finishReason"],
    }


def resolve_rollout_effort(model: str, row_effort: str | None, override_effort: str = "") -> str:
    """Keep Muse-Glimmer rollouts aligned to `xhigh` (`Reasoning strength: 512.`) when prompts default to teacher `low`."""
    if override_effort:
        return override_effort
    low_m = model.lower()
    if ("muse-glimmer" in low_m or "glimmer-1.5" in low_m) and (not row_effort or row_effort == "low"):
        return "xhigh"
    return str(row_effort or "xhigh")


async def _run_episode_async(
    client: httpx.AsyncClient,
    url: str,
    pubkey: bytes,
    auth: str,
    prompt_row: dict[str, Any],
    *,
    model: str,
    effort_override: str = "",
    samples: int,
    table: TaxTable | None,
    corpus: TaxCorpus,
    max_turns: int,
    max_tokens: int,
    repetition_penalty: float | None,
) -> dict[str, Any]:
    base_temp = float(prompt_row.get("temperature", 0.0))
    effort = resolve_rollout_effort(model, prompt_row.get("reasoning_effort"), effort_override)
    init_msgs = prompt_row["messages"]
    sys_prompt, user_question = _extract_system_and_question(init_msgs)
    candidates: list[dict[str, Any]] = []

    for s_idx in range(max(1, samples)):
        temp = base_temp if (s_idx == 0 or samples == 1) else min(0.95, max(0.5, base_temp) + 0.12 * s_idx)
        messages = [dict(m) for m in init_msgs]
        calc_state: dict[str, Any] = {}
        calc_steps: list[dict[str, Any]] = []
        tool_calls = 0
        bounced_final = False
        last_cand = {"text": "", "thinking": "", "finishReason": "err:empty"}

        from .teacher import split_inline_text_thinking

        for turn_idx in range(max(1, max_turns)):
            cand = await _stream_e2ee_turn(
                client,
                url,
                pubkey,
                auth,
                messages,
                max_tokens=max_tokens,
                temperature=temp,
                reasoning_effort=effort,
                repetition_penalty=repetition_penalty,
            )
            clean_txt, clean_thk = split_inline_text_thinking(cand["text"], cand["thinking"])
            cand = {"text": clean_txt, "thinking": clean_thk, "finishReason": cand["finishReason"]}
            last_cand = cand
            asst_msg: dict[str, Any] = {"role": "assistant", "content": cand["text"]}
            if cand["thinking"]:
                asst_msg["reasoning_content"] = cand["thinking"]
            messages.append(asst_msg)

            if cand["finishReason"] != "stop" or turn_idx >= max_turns - 1:
                break

            outcome, next_state = execute_fb_ops(cand["text"], table=table, corpus=corpus, calc_state=calc_state)
            if outcome is None:
                if not bounced_final:
                    bounce_msg = check_final_reply_bounce(
                        cand["text"],
                        system_prompt=sys_prompt,
                        user_question=user_question,
                        table=table,
                        corpus=corpus,
                        calc_steps=calc_steps,
                        calc_state=calc_state,
                        turns_remaining=(max_turns - 1) - turn_idx,
                    )
                    if bounce_msg:
                        bounced_final = True
                        messages.append({"role": "user", "content": bounce_msg})
                        continue
                break

            _record_succeeded_calc_steps(cand["text"], set(outcome.get("results") or {}), calc_steps)
            calc_state = next_state
            tool_calls += 1
            if (
                has_final_four_tags(cand["text"])
                and "search" not in outcome
                and "law" not in outcome
                and "errors" not in outcome
                and "error" not in outcome
            ):
                break

            obs = format_fb_results(outcome)
            if turn_idx == max_turns - 2:
                obs += FINAL_TURN_REMINDER
            messages.append({"role": "user", "content": obs})

        candidates.append(
            {
                "text": last_cand["text"],
                "thinking": last_cand["thinking"],
                "finishReason": last_cand["finishReason"],
                "turns": sum(1 for m in messages if m.get("role") == "assistant"),
                "toolCalls": tool_calls,
                "calcSteps": [_json_safe(st) for st in calc_steps],
                "messages": messages,
            }
        )

    return {"seedId": prompt_row["seedId"], "candidates": candidates}


_STARTUP_LOG_PREFIXES = (
    "BAFFLE_MODAL_APP_ID",
    "BAFFLE_MODAL_GPU_SPINUP_START",
    "[baffle-modal]",
    "BAFFLE_VLLM_FATAL",
    "(EngineCore",
    "(APIServer",
    "(Worker_TP",
    "Loading safetensors",
    "Capturing CUDA graphs",
)


def run_agentic_batch(
    prompts_path: Path,
    replies_path: Path,
    *,
    model: str,
    gpu: str,
    max_usd: float,
    lora: str = "",
    effort: str = "",
    samples: int = 1,
    concurrency: int = 24,
    max_turns: int = 5,
    max_tokens: int = 16384,
    max_model_len: int = 65536,
    repetition_penalty: float | None = None,
    table_resolver: Callable[[str], TaxTable | None] | None = None,
    corpus: TaxCorpus | None = None,
    fresh: bool = False,
    dry_run: bool = False,
) -> int:
    """Boot one ephemeral E2EE Modal worker and drive multi-turn `fb_ops` episodes concurrently."""
    rows = read_jsonl(prompts_path)
    if not rows:
        raise ValueError(f"{prompts_path} is empty")

    rate = GPU_USD_PER_HOUR.get(gpu.lower(), 7.49)
    seconds = max_usd / rate * 3600
    worker_script = BAFFLE / "baffle_modal" / "ephemeral_vllm.py"
    cmd = [
        modal_python(), "-W", "ignore", "-m", "modal", "run", str(worker_script),
        "--model", model,
        "--gpu", gpu,
        "--max-model-len", str(max_model_len),
        "--idle-kill-sec", "600",
        "--max-num-seqs", str(max(16, min(128, concurrency + 8))),
        *(["--lora", lora] if lora else []),
    ]
    label = f"{model}+{lora}" if lora else model
    print(
        f"Agentic fb_ops [{replies_path.stem}] {len(rows)} items x {samples} (max_turns={max_turns}, c={concurrency}) "
        f"on {gpu} ({label}); cap {seconds / 60:.0f} min (${max_usd:g})",
        flush=True,
    )
    if dry_run:
        print(subprocess.list2cmdline(cmd))
        return 0

    eff_corpus = corpus or default_corpus()
    ckpt_path = replies_path.with_suffix(".ckpt.jsonl")
    if fresh:
        ckpt_path.unlink(missing_ok=True)
        replies_path.unlink(missing_ok=True)

    completed: dict[str, dict[str, Any]] = {}
    if ckpt_path.is_file():
        for rec in read_jsonl(ckpt_path):
            sid = str(rec.get("seedId") or "")
            cands = rec.get("candidates") or []
            if sid and len(cands) >= samples and all(not str(c.get("finishReason", "")).startswith(("err:", "http_")) for c in cands):
                completed[sid] = rec
        if completed:
            print(f"Resumed {len(completed)}/{len(rows)} completed items from {ckpt_path}", flush=True)

    pending = [r for r in rows if r["seedId"] not in completed]
    if not pending:
        ordered = [completed[r["seedId"]] for r in rows]
        write_jsonl(replies_path, ordered)
        return 0

    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(BAFFLE)}
    proc = subprocess.Popen(
        cmd,
        cwd=BAFFLE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    ready_ev = threading.Event()
    worker_info: dict[str, Any] = {"app": "", "url": "", "pubkey": b"", "last": "", "last_log_t": time.monotonic()}

    def _follow() -> None:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line or "DeprecationWarning" in line or "WindowsSelectorEventLoopPolicy" in line:
                continue
            worker_info["last"] = line
            if not worker_info["app"] and (m := re.search(r"\bap-[A-Za-z0-9]{12,}\b", line)):
                worker_info["app"] = m.group(0)
                print(f"[modal] app={worker_info['app']} booting {gpu} container...", flush=True)
                worker_info["last_log_t"] = time.monotonic()
            if line.startswith("BAFFLE_MODAL_READY "):
                try:
                    info = json.loads(line.split(" ", 1)[1])
                    worker_info["url"] = check_worker_url(info["url"])
                    worker_info["pubkey"] = base64.b64decode(info["pubkey"])
                    ready_ev.set()
                except Exception as exc:
                    worker_info["last"] = f"bad handshake: {exc}"
                    ready_ev.set()
            elif not ready_ev.is_set() and (
                line.startswith(_STARTUP_LOG_PREFIXES)
                or any(k in line for k in ("Staging", "Resolved", "Application startup", "Uvicorn", "ERROR", "FATAL"))
            ):
                print(f"  {line[:180]}", flush=True)
                worker_info["last_log_t"] = time.monotonic()

    reader = threading.Thread(target=_follow, daemon=True)
    reader.start()
    started = time.monotonic()
    last_beat = started
    deadline = started + seconds
    auth = secrets.token_urlsafe(32)

    try:
        while not ready_ev.wait(timeout=1.0):
            if proc.poll() is not None:
                print(f"Worker exited during startup: {worker_info['last']}", flush=True)
                return 1
            now = time.monotonic()
            if now >= deadline:
                print("Cost cap reached before worker became ready.", flush=True)
                return 1
            if now - max(last_beat, worker_info["last_log_t"]) >= 15.0:
                last_beat = now
                el_s = int(now - started)
                app_lbl = worker_info["app"] or "allocating"
                tail = worker_info["last"][:110]
                print(f"  [boot {el_s}s · {app_lbl}] {tail}", flush=True)
        if not worker_info["url"] or not worker_info["pubkey"]:
            print(f"Worker failed handshake: {worker_info['last']}", flush=True)
            return 1

        boot_min = (time.monotonic() - started) / 60
        print(f"Worker ready in {boot_min:.1f} min — running {len(pending)} multi-turn episodes...", flush=True)

        async def _drive() -> bool:
            sem = asyncio.Semaphore(max(1, concurrency))
            ckpt_lock = asyncio.Lock()
            done_count = 0
            limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency)
            timeout = httpx.Timeout(600.0, connect=30.0)

            async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:

                async def _worker_task(item_row: dict[str, Any]) -> None:
                    nonlocal done_count
                    async with sem:
                        if time.monotonic() >= deadline:
                            return
                        tbl = table_resolver(item_row["seedId"]) if table_resolver else None
                        rec = await _run_episode_async(
                            client,
                            worker_info["url"],
                            worker_info["pubkey"],
                            auth,
                            item_row,
                            model=model,
                            effort_override=effort,
                            samples=samples,
                            table=tbl,
                            corpus=eff_corpus,
                            max_turns=max_turns,
                            max_tokens=max_tokens,
                            repetition_penalty=repetition_penalty,
                        )
                        async with ckpt_lock:
                            completed[item_row["seedId"]] = rec
                            with open(ckpt_path, "a", encoding="utf-8", newline="\n") as cf:
                                cf.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                            done_count += 1
                            if done_count == 1 or done_count % max(1, min(10, len(pending) // 10 or 1)) == 0 or done_count == len(pending):
                                elapsed_m = (time.monotonic() - started) / 60
                                print(
                                    f"  [{done_count}/{len(pending)}] seed={item_row['seedId']} "
                                    f"turns={rec['candidates'][0]['turns']} tools={rec['candidates'][0]['toolCalls']} "
                                    f"fin={rec['candidates'][0]['finishReason']} ({elapsed_m:.1f}m, ~${elapsed_m / 60 * rate:.2f})",
                                    flush=True,
                                )

                tasks = [asyncio.create_task(_worker_task(r)) for r in pending]
                while any(not t.done() for t in tasks):
                    if time.monotonic() >= deadline:
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        return False
                    await asyncio.sleep(0.5)
                await asyncio.gather(*tasks)
                return True

        finished_all = asyncio.run(_drive())
        minutes = (time.monotonic() - started) / 60
        print(f"{'ok' if finished_all else 'cost_cap'}: {minutes:.1f} min (~${minutes / 60 * rate:.2f})", flush=True)
        if not finished_all or len(completed) < len(rows):
            return 1

        ordered = [completed[r["seedId"]] for r in rows]
        write_jsonl(replies_path, ordered)
        return 0
    except KeyboardInterrupt:
        print(f"\nInterrupted — saved {len(completed)}/{len(rows)} items in {ckpt_path}; tearing down Modal worker...", flush=True)
        return 130
    finally:
        if worker_info["url"] and worker_info["pubkey"]:
            try:
                envelope, _ = seal_request([], worker_info["pubkey"], auth)
                httpx.post(f"{worker_info['url']}/e2ee/shutdown", json=envelope, timeout=5.0)
            except Exception:
                pass
        if proc.poll() is None:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if worker_info["app"]:
            stop_app(worker_info["app"])
        if proc.stdout is not None:
            proc.stdout.close()
# Fedbot v5 Handoff — Post-Mortem, Hardened `v5h` Baselines & Fresh-From-Base Teacher Distillation Plan

## 1. Current State & Hardened `test480_v3` Baselines (`69 / 69` Unit Tests Passing)

In this session we root-caused the `fedbot_v4` regression (`58.96%` vs `74.38%`), hardened the shared `taxkit` runtime (`calc.py`, `tools.py`, `search.py`, `grade.py`, `v3.py`, `harness.py`), added live `to=self` CoT loop pre-emption (`/e2ee/abort` + `prefill_thinking` nudge) and 1-turn pre-final verification bounces, and re-evaluated **Base `Muse-Glimmer-1.5-30B`**, **`muse_glimmer_30b_bf_ops_v3`**, and **`muse_glimmer_30b_fedbot_v4`** on `test480_v3`:

| Model (`1xB200`, `n = 480` across 12 topics, `niit` 100% OOD) | Prior (`v4p`) | Hardened (`v5h`) | Invalid Cites | `incomplete` (`length`) | Mean Turns / Tools | Mean `to=self` CoT | UltraTerminal `det75` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Base `Muse-Glimmer-1.5-30B`** (`stock_v5h`) | `74.38%` (`357`) | **`94.17%`** (`452`) | **`0.0%`** (`0`) | **`0`** (`4` nudges) | `3.45` / `2.37` | `2,683` chars | `70.7%` (`17.3%` `tx`) |
| **`muse_glimmer_30b_bf_ops_v3`** (`bf_ops_v3_v5h`) | — | **`95.00%`** (`456`) | **`0.0%`** (`0`) | **`0`** (`1` nudge) | `3.43` / `2.36` | `2,613` chars | **`73.3%`** (`24.0%` `tx`) |
| **`muse_glimmer_30b_fedbot_v4`** (`fedbot_v4_v5h`) | `58.96%` (`283`) | **`93.33%`** (`448`) | **`0.0%`** (`0`) | **`1`** *(down from `125`)* | **`2.34` / `1.24`** | **`1,121` chars** | *(untested)* |

### Per-Topic Hardened Breakdown (`Strict Pass@1 %`)

| Topic (`n = 40` each) | `stock_tools_v4p` *(old)* | `fedbot_v4` *(old)* | **`stock_v5h` *(Base)*** | **`bf_ops_v3_v5h`** | **`fedbot_v4_v5h`** | Remaining Gap Notes |
|---|---:|---:|---:|---:|---:|---|
| `capital_loss` | `97.5` | `65.0` | `97.5` | `97.5` | **`100.0`** | Fixed by `carry_total` in `capital_gains` |
| `charitable_agi` | `75.0` | `85.0` | **`100.0`** | **`100.0`** | `97.5` | Pre-final citation gate eliminated stock's `25%` invalid cites |
| `fbar` | `70.0` | `75.0` | **`100.0`** | `97.5` | **`100.0`** | Fixed by `5314 <-> 1010.350` companion link + CFR range regex |
| `home_sale` | `65.0` | `40.0` | **`95.0`** | **`95.0`** | `87.5` | Fixed by `Tax year: 2091` alignment (`0` `$250k` overrides) |
| `installment_recapture` | `15.0` | `60.0` | `62.5` | `70.0` | **`72.5`** | `§ 453(i)` slice fixed (`+47.5%`); residual basis-addition formula errors |
| `like_kind_boot` | `100.0` | `85.0` | **`97.5`** | **`97.5`** | `85.0` | `v4` DeepSeek SFT slightly degraded mortgage-boot netting |
| `ltcg_stack` | `55.0` | `5.0` | `95.0` | `92.5` | **`100.0`** | Fixed by `stacked_ltcg_tax` `ltcg_brackets` guard + loop nudge |
| `niit` *(100% OOD)* | `62.5` | `55.0` | `90.0` | **`97.5`** | **`97.5`** | `39 / 40` zero-shot on held-out topic |
| `ordinary_tax` | `90.0` | `25.0` | `95.0` | `95.0` | **`97.5`** | `27` Turn-2 CoT loops eliminated |
| `part_gift_sale` | `95.0` | `77.5` | **`100.0`** | **`100.0`** | `82.5` | `v4` DeepSeek `effort=low` leaked `§ 1011(b)` proration onto family gifts |
| `se_tax` | `67.5` | `37.5` | `97.5` | `97.5` | **`100.0`** | `§ 164(f)` citation discipline + `0` loops |
| `wash_sale` | `100.0` | `97.5` | **`100.0`** | **`100.0`** | **`100.0`** | Fixed by `boxes[0]` extraction |

*(Union oracle across the 3 runs solves **`479 / 480` = `99.79%`**; `stock_v5h ∪ bf_ops_v3_v5h` alone solves **`473 / 480` = `98.54%`**.)*

---

## 2. Why Post-Training Subtly Degrades Models (and How `fedbot_v5` Avoids It)

Your observation—that SFT runs often quietly degrade capabilities outside the target eval—matches four concrete mechanisms visible in `fedbot_v4` and `glimmer.md`:

1. **Off-Policy Cross-Family CoT Supervision (`to=self` Distribution Shift):**
   - In `sft_glimmer_fedbot_v4.jsonl`, ~85% of supervised tokens were raw `DeepSeek-V4.1-Flash-1214` (`reasoning_effort="low"`) `<think>` scratchpads (`mean = 3,903` chars) forced into Glimmer's `to=self<|message|>...<|eom|>` channel at `Reasoning strength: 512.`.
   - That shifted Glimmer's `<|eom|>` end-of-thought probability mass, causing `125 / 480` greedy limit-cycle loops before our runtime pre-emptor caught them, and quietly overrode base Glimmer's `100%` `part_gift_sale` accuracy down to `82.5%`.
2. **Adapter Chaining (`base -> adapter_A -> adapter_B`) vs. Fresh-From-Base:**
   - Stacking multiple SFT bursts accumulates weight drift in `q/k/v/o/gate/up/down_proj`, dulls tail-knowledge calibration, and invalidates the paired `DFlash-2 (k=15)` speculative drafter (`accept_len` drops and TTFT/spinup rises).
   - **Rule for `fedbot_v5`:** Always train **fresh from `meta-models/Muse-Glimmer-1.5-30B`**, mixing general agentic replay (`bf_ops` + `tx`) directly into the single SFT dataset rather than chaining LoRAs.
3. **Over-Training Easy In-Distribution Templates:**
   - Spending 1,300 gradient updates on 11 template topics where base Glimmer already scores `95–100%` pulls weights toward narrow prompt phrasings without adding new statutory knowledge.
4. **Unmeasured Regression Axes:**
   - Grading only `test480_v3` hides regressions on open-ended multi-issue reasoning (`TaxBench`), messy taxpayer intake (`hybrid_tax_eval` Track 1 VITA/SOI), broad IRC breadth (`PolicyEngine` Track 2), and general coding/tool use (`ut_det_75` + `A1 mega`).

### Mandatory Anti-Degradation Guardrails for `fedbot_v5`

- **Train fresh from base `meta-models/Muse-Glimmer-1.5-30B`** (`--bf16`, `lora_rank=32`, `alpha/r=1.0`, `--no-dpo`).
- **100% Glimmer-native `to=self` tokens:** Never supervise raw foreign-model (`DeepSeek` / `Ergo`) `<think>` text with `--cot keep`. Every row trained with `--cot keep` must have a **Glimmer-generated `to=self` trace** (`<= 4,500` chars, `0` loop nudges, `0` error turns).
- **Low-touch surgical LR & step budget:** `--lr 6e-6` to `8e-6` (Baffle's calibrated `muse_glimmer` default in `src/forge/client.js:417`), `1` epoch (`~150–180` steps at `grad_accum=8`, or step-capped `--steps 60` for micro-RFT), plus **`20%` general Baffle `bf_ops`/`tx` replay** (`--max-replay-ratio 0.20`).
- **4-Suite Promotion Gate:** Promote `fedbot_v5` over `stock_v5h` / `bf_ops_v3` **only** if it:
  1. Beats `95.0%` on `test480_v3` *while* cutting mean tool calls from `2.37` $\rightarrow$ `~1.2–1.4` (`2×` faster inference),
  2. Improves or holds `TaxBench` (`22` U.S. individual + citation hallucination check `== 0%`),
  3. Improves `hybrid_tax_eval` (`676` VITA + SOI + PolicyEngine items), **and**
  4. Holds `ut_det_75` within $\ge 71\%$ (no general coding/tool regression vs base `70.7%`).

---

## 3. What Was Hardened on Disk in This Session

All patches are live in `G:\dfstar\fedbot` and covered by `tests/test_taxkit.py` + `tests/test_v3_pipeline.py` (`69 / 69` passing):

- `taxkit/calc.py` — `capital_gains` returns `carry_total`; `stacked_ltcg_tax` rejects non-zero-floor ordinary `@tax:brackets.*` with a self-correcting `CalcError`.
- `taxkit/tools.py` — `TOOL_SURFACE_DOCS` clarifies `stacked_ltcg_tax(..., ltcg_brackets)` + `income_tax(...)` combination and `carry_total`.
- `taxkit/search.py` — Monotonic top-level subsection mapper (`_map_top_subsections` + `_is_roman_clause_line`) so Roman clauses like `§ 453(e)(2)(B)(i)` never shadow top-level `§ 453(i)`; bidirectional `statute <-> 26 C.F.R.` and `31 U.S.C. § 5314 <-> 31 C.F.R. § 1010.350` `cross_refs`.
- `taxkit/grade.py` — `CFR` regex handles hyphenated subsection ranges (`31 C.F.R. § 1010.350(a)-(b)`) and multi-paren IDs (`26 C.F.R. § 1.401(a)(4)-1`).
- `taxkit/v3.py` — `build_v3_prompt_messages` stamps `Tax year: {table.year}` (`2091` on synthetic tables); `_extract_boxed_value` reads `boxes[0]`; `verify_v3_candidate` deduplicates overwritten `calc` step IDs; default `--max-turns 6`.
- `taxkit/harness.py` — Live `detect_cot_loop` (`36/72/120`-char cycles, `$0. -N` collapse, `<16%` lexical diversity, 8-word shingle semantic oscillation, `12k` cap) + sealed `/e2ee/abort` + `trim_looping_cot` `prefill_thinking` nudge + 1-turn `check_final_reply_bounce` (format, `\boxed{}`, zero invalid USC/CFR cites, corpus-linked companion cites, `calc` provenance).

---

## 4. Three Strategic Options for `fedbot_v5` (Next Session)

### Option A — Frontier Teacher Hindsight Re-Synthesis + Fresh-From-Base SFT *(Recommended)*

**Core idea:** Use `DeepSeek-V4.1-Flash-1214` (`763B` MoE, high parametric legal breadth) **where it actually has an edge over a 30B model**—solving Glimmer's `0/K` failures, 1-turn `fb_ops` section targeting, and open-ended multi-issue memos—**without ever training Glimmer on DeepSeek's raw `<think>` tokens**.

1. **Benchmark Base Glimmer on `hybrid_tax_eval` (`676` items) & `TaxBench` (`22` individual) first** (`~$4` on `1xB200`) to find real parametric blind spots alongside `installment_recapture`.
2. **Pass 1 — On-Policy Student Rollout (`1xB200`):** Run Base `Muse-Glimmer-1.5-30B` (`--samples 2`, `temp=0.4`) on the 1,600 `v3` training items (plus any non-held-out curriculum items). Keep Glimmer's cleanest 1–2 turn verified rollouts directly (~95%+ of items).
3. **Pass 2 — Frontier Teacher Rescue + Hindsight CoT Re-Synthesis (`4xB200` $\rightarrow$ `1xB200`):**
   - Run `DeepSeek-V4.1-Flash-1214` at **`--effort medium` (or `high`, NOT `low`)** *only* on the `~80–150` hard-tail items where Glimmer failed `0/2` (and on complex multi-issue memo seeds).
   - Strip DeepSeek's `<think>`, extract its **verified `fb_ops` plan + cited provisions + final answer** as a temporary system-level hindsight hint, and run **Base Glimmer (`1xB200`)** to generate a verified trajectory **in Glimmer's own native `to=self` distribution** (then strip the hint before saving to `sft.jsonl`).
   - *(Optional Phase-2 polish:* Run `baffle forge train --opd-only --opd-steps 40` Hindsight Self-OPD on `1xB200` so per-token Top-64 Reverse KL only updates tokens where unhinted Glimmer diverges from hinted Glimmer—zero full-sequence SFT drift!)*
4. **Train `muse_glimmer_30b_fedbot_v5` Fresh From Base:** `--lr 8e-6`, `--epochs 1`, `--grad-accum 8`, `--max-replay-ratio 0.20`, `--cot keep`, `--effort xhigh`, `--no-dpo`, `--merge` + align `DFlash-2`.

- **Pros:** Transfers DeepSeek's frontier IRC/CFR recall and `1.2`-tool-call efficiency while preserving `100%` native Glimmer `to=self` calibration (`0` CoT loops, `0` off-policy degradation).
- **Est. GPU Cost:** `~$18–24` total across rollouts, SFT, DFlash alignment, and 4-suite eval.

---

### Option B — Pure On-Policy RFT Fresh From Base *(Simplest / Lowest Risk of Drift)*

**Core idea:** Base Glimmer + `v5h` already hits `94.17%` (`bf_ops_v3` hits `95.0%`), and `base ∪ bf_ops_v3` solves `473 / 480` (`98.54%`). Harvest `K=3` on-policy rollouts from Base `Muse-Glimmer-1.5-30B` on `data/items_v3/train.jsonl`, filter strictly to **concise (`<= 2` tool calls, `0` bounces, `0` loop nudges)** trajectories, interleave `20%` Baffle replay, and run a surgical 1-epoch (`lr=6e-6`) fresh-from-base RFT + merge.

- **Pros:** Zero cross-model mismatch, fastest pipeline (`1xB200` only), compresses base Glimmer's `3.45` turns down toward `~2.1` turns and fixes `installment_recapture` via rejection sampling (`70%` pass@1 $\rightarrow$ `97%` pass@3).
- **Cons:** Cannot teach Glimmer statutory rules that Base Glimmer assigns `0%` probability to on true OOD IRC subchapters.
- **Est. GPU Cost:** `~$12–15`.

---

### Option C — DeepSeek as Curriculum & Verifier Architect (Expand Beyond 12 Topics)

**Core idea:** On the existing 12 topics, `v5h` is already at `95%`—the real ceiling is **breadth across Title 26** (evaluated by `hybrid_tax_eval` Track 1 VITA/SOI + Track 2 PolicyEngine and `TaxBench`). Use `DeepSeek-V4.1-Flash-1214` offline as a **synthetic task + deterministic `calc`-DAG author** over clean `usc26.jsonl` / `ecfr26.jsonl` clusters not yet in `TOPICS_V3`:
- `§ 199A` QBI deduction + SSTB / wage-basis phase-in,
- `§ 469(i)` `$25,000` active-participation rental loss allowance & `$100k–$150k` MAGI phase-out,
- `§ 280A(c)(5)` / `(g)` mixed-use vacation home allocation (`14`-day rule + Bolton/IRS ordering),
- `§ 21` Child & Dependent Care Credit / `§ 24` CTC & ACTC earned-income phase-in / `§ 32` EITC cliffs,
- `§ 422` / `§ 56(b)(3)` ISO bargain-element AMT adjustment,
- `§ 1033` involuntary conversion partial-reinvestment boot & basis.

Every generated seed includes an executable `calc` DAG verified against dual synthetic `@tax:*` tables before entering `items_v5`, and student trajectories are still harvested in Glimmer's native `to=self` voice (Option A/B).

---

## 5. Ready-to-Run Commands for Next Session

### Step 1: Establish Unbiased Baselines on `TaxBench` & `hybrid_tax_eval` (Before Training `v5`)

```powershell
cd G:\dfstar\fedbot

# 1A. TaxBench (22 U.S. individual open-ended memos, tools mode) — Base Glimmer vs bf_ops_v3
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench prepare --scope individual --mode tools
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench run --tag stock_v5h --mode tools --max-turns 6 --max-usd 3 --fresh
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench judge-prepare --tag stock_v5h
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench judge-run --tag stock_v5h --max-usd 3 --fresh
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench grade --tag stock_v5h

# 1B. hybrid_tax_eval (676 VITA + SOI + PolicyEngine items, tools mode) — Base Glimmer baseline
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen prepare --mode tools
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen run --tag stock_v5h --mode tools --max-turns 6 --max-usd 6 --fresh
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen grade --tag stock_v5h
```

### Step 2: Harvest On-Policy Glimmer Trajectories + Optional DeepSeek `0/K` Tail Rescue

```powershell
cd G:\dfstar\fedbot

# 2A. Prepare v5 prompts (Tax year: 2091 + hardened tool docs) & roll out Base Glimmer on-policy (1xB200)
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 prepare --name v5_base_onpolicy
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 run `
  --name v5_base_onpolicy `
  --model meta-models/Muse-Glimmer-1.5-30B `
  --gpu 1xb200 `
  --samples 2 `
  --max-turns 6 `
  --max-usd 10 `
  --fresh
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 grade --name v5_base_onpolicy

# (Option A only: for any items still missing from sft.jsonl, run DeepSeek-V4.1 at `--effort medium --only-missing`,
#  then re-synthesize native Glimmer `to=self` CoTs over the verified solutions before mixing!)

# 2B. Build clean SFT mix with 20% general Baffle bf_ops/tx replay & zero budget-exhausted trajectories
.\.venv\Scripts\python.exe -X utf8 -m taxkit.mix `
  --teacher-sft data/teacher/v5_base_onpolicy/sft.jsonl `
  --max-replay-ratio 0.20 `
  --max-asst-turns 3 `
  --drop-budget-exhausted `
  --out data/sft_glimmer_fedbot_v5.jsonl
```

### Step 3: Train `muse_glimmer_30b_fedbot_v5` Fresh From Base + Align `DFlash-2` + 4-Suite Gate

```powershell
cd G:\dfstar\baffle

# 3A. Preflight mask & template check ($0 CPU/fast check), then surgical 1-epoch BF16 LoRA FROM BASE
node .\bin\baffle.js forge train `
  -m muse-glimmer-1.5-30b `
  --gpu 1xb200 `
  --sft-file G:\dfstar\fedbot\data\sft_glimmer_fedbot_v5.jsonl `
  --adapter muse_glimmer_30b_fedbot_v5 `
  --inspect-only

node .\bin\baffle.js forge train `
  -m muse-glimmer-1.5-30b `
  --gpu 1xb200 `
  --sft-file G:\dfstar\fedbot\data\sft_glimmer_fedbot_v5.jsonl `
  --adapter muse_glimmer_30b_fedbot_v5 `
  --cot keep `
  --effort xhigh `
  --epochs 1 `
  --grad-accum 8 `
  --lr 6e-6 `
  --no-dpo `
  --merge

# 3B. Align DFlash2 (k=15) drafter to the fresh merged checkpoint
node .\bin\baffle.js forge dflash train -m muse-glimmer-1.5-30b --gpu 1xb200 --lora muse_glimmer_30b_fedbot_v5 --steps 120

# 3C. General-capability non-degradation gate (`ut_det_75` >= 71%)
node .\bin\baffle.js forge ut-bench -m muse-glimmer-1.5-30b@1xb200 --lora muse_glimmer_30b_fedbot_v5 --suite det75 --temp 0.3 --concurrency 24 --tag fedbot-v5-det75

# 3D. Tax promotion gates (`test480_v3`, `TaxBench`, `hybrid_tax_eval`)
cd G:\dfstar\fedbot
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 eval-run --name test480_v3 --tag fedbot_v5 --lora muse_glimmer_30b_fedbot_v5 --max-usd 5 --fresh
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 eval-grade --name test480_v3 --tag fedbot_v5 --baseline stock_v5h
```
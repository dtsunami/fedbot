# Fedbot Evaluation Plan, Live Dataset Status & Next Steps (`eval.md`)

## 1. Current Snapshot

- **Active Model Training (In Progress):** **`muse_glimmer_30b_fedbot_v3`** (`Muse-Glimmer-1.5-30B` SFT on `data/sft_glimmer_fedbot_v3.jsonl`, `1,200` stratified multi-turn `fb_ops` + bare-memo + Baffle replay trajectories across 11 tax topics, holding out `niit` 100%).
- **Live External Data Fetch:** **Complete.** All three live data sources for `hybrid_tax_eval` have been fetched and parsed locally under `data/eval/hybrid_tax_eval/`:
  - Official IRS VITA/TCE Form 6744 PDF (`f6744_2026.pdf` -> `30` deduplicated certification scenarios across Basic, Advanced, Military, International, and Foreign Student tracks).
  - Official IRS Statistics of Income (SOI) All-AGI ZIP table (`22zpallagi.csv` -> `156.16M` individual returns aggregated across `agi_stub` 1–6 and all 50 states + DC in `soi_priors.json`).
  - PolicyEngine US statutory unit tests (`policyengine-us/.../gov/irs/**/*.yaml` -> `378` YAML files cached on disk, `500` scalar statutory test cases sampled into Track 2).
- **Contamination Lock (`taxkit/mix.py`):** `data/items/test.jsonl`, `data/items_v3/test.jsonl`, `data/eval/taxbench/all.jsonl`, and `data/eval/hybrid_tax_eval/hybrid_tax_eval.jsonl` are all registered as held-out evaluation sets (checked by both record ID and prompt text).
- **Local Verification Suite:** `67 / 67` unit & integration tests passing (`tests/test_eval_gen.py`, `tests/test_v3_pipeline.py`, `tests/test_taxbench.py`, `tests/test_eval_and_mix.py`, `tests/test_items.py`, `tests/test_teacher.py`, `tests/test_taxkit.py`, `tests/test_private.py`).

---

## 2. Four-Suite Evaluation Architecture

To evaluate `muse_glimmer_30b_fedbot_v3` rigorously once training completes—without blind spots between tool use, statutory grounding, form preparation, and population-level calibration—Fedbot evaluates across four complementary suites:

| Suite | Module | Rows Ready | Tool Regime | Primary Signal | Current Status |
|---|---|---:|---|---|---|
| **1. `hybrid_tax_eval`** | `taxkit.eval_gen` / `build_tax_eval.py` | **`676` gradable** *(+`30` VITA unmapped)* | `tools` & `bare` | Form-routing Multi-Label F1, SOI take-up & Wasserstein/KL drift, $\pm 5\%$ cliff Brier & $+\$100$ EMTR error, PolicyEngine statutory math | **Fetched & prompts built** (`prompts_tools.jsonl`, `prompts.jsonl`); awaiting `fedbot_v3` checkpoint |
| **2. `test480_v3`** | `taxkit.v3` | **`480`** (`40` $\times$ `12` topics) | `tools` (`search`, `read_law`, `calc`) | Multi-turn `fb_ops` execution, dual synthetic tables (`2091` & `2092`), 0% invalid citations, 100% held-out OOD topic (`niit`) | **Prompts built** (`data/eval/test480_v3/prompts.jsonl`); awaiting `stock` vs `fedbot_v3` run |
| **3. `TaxBench`** | `taxkit.taxbench` | **`22` individual** (`114` total) | `tools` & `bare` | Open-ended multi-issue tax memo quality (`DeepSeek-V4.1-Flash-1214` rubric judge) + deterministic Title 26/31 USC & CFR citation hallucination rate | `bare` baselines recorded for `stock` & `fedbot_v1`; `prompts_tools.jsonl` ready for `stock_tools` vs `fedbot_v3` |
| **4. `test500` (v1 regression)** | `taxkit.eval` | **`500`** (`100` $\times$ `5` topics) | Single-turn `calc` | Backward-compatibility & regression check against `fedbot_v1` (`98.6%` dual-table math, `0.0%` invalid citations) | Completed for `stock` (`80.0%`) & `fedbot_v1` (`96.4%` / `98.6%` updated `stray_dollars`) |

*(Plus Baffle's `ut_det_75` general coding/tool benchmark in `../baffle` to verify the 15% replay slice prevented catastrophic forgetting on `bf_ops` / `tx`.)*

---

## 3. Deep Dive: `hybrid_tax_eval` Materialized Dataset (`706` Total / `676` Auto-Gradable)

Generated via `build_tax_eval.py` into `data/eval/hybrid_tax_eval/`:

### Track 1: Unstructured Taxpayer Form Preparation (`206` rows; `176` auto-gradable today)

1. **`soi_stratified` (`90` base households) + `30` paired `+$100` wage perturbations:**
   - Sampled directly from live IRS SOI `22zpallagi.csv` empirical marginals (`156,164,250` U.S. returns across `agi_stub` 1–6; `00000` state-total rows deduplicated against individual ZIP rows, and `$1,000`s `A*` amount columns scaled to exact dollars):
     - **Stub 1 (`$1–$25k`, `27.5%` of returns):** `p_eitc = 35.0%`, `p_schedule_c = 23.9%`, `p_itemized = 1.4%`
     - **Stub 2 (`$25k–$50k`, `23.3%` of returns):** `p_ctc = 27.4%`, `p_eitc = 22.3%`, `p_savers = 16.2%`
     - **Stub 3 (`$50k–$75k`, `15.1%` of returns):** `p_ctc = 28.6%`, `p_cap_gains = 15.0%`, `p_itemized = 7.8%`
     - **Stub 4 (`$75k–$100k`, `9.7%` of returns):** `p_mfj = 49.6%`, `p_ctc = 31.4%`, `p_itemized = 12.4%`
     - **Stub 5 (`$100k–$200k`, `16.6%` of returns):** `p_mfj = 71.8%`, `p_ctc = 38.7%`, `p_cap_gains = 32.5%`
     - **Stub 6 (`$200k+`, `7.9%` of returns):** `p_mfj = 84.4%`, `p_cap_gains = 62.5%`, `p_itemized = 38.4%`
   - Includes sub-standard-deduction itemized distractors on 20% of middle/upper-bracket non-itemizers to test that the model does **not** falsely trigger `Schedule A`.
   - Ground truth computed via `simulate_2025_return` (`Decimal` engine aligned with `data/values/2025.json`, Rev. Proc. 2024-40, and Pub. L. 119-21 statutory text in `data/clean/usc26.jsonl`).

2. **`cliff_boundary` (`28` base households within $\pm 5\%$ of statutory discontinuities) + `28` paired `+$100` wage perturbations:**
   - `savers_credit_cliff` (`26 U.S.C. § 25B` — `50% -> 20%` at `$23,750` Single and `10% -> 0%` at `$39,500` Single, where $+\$100$ wages causes a $>400\%$ effective marginal tax spike).
   - `eitc_investment_cliff` (`26 U.S.C. § 32(i)` — `$11,950` disqualified investment income cliff zeroing out a `$4,328` credit).
   - `eitc_phaseout_end` (`26 U.S.C. § 32(a)(2)(B)` — 1-child HoH complete phase-out boundary near `$50,434`).
   - `ctc_phaseout_step` (`26 U.S.C. § 24(b)(1), (h)(3)` — discrete `$50`-per-`$1,000`-or-fraction step above `$200,000` HoH / `$400,000` MFJ).
   - `niit_threshold` (`26 U.S.C. § 1411` — `3.8%` NIIT onset at `$200,000` Single / `$250,000` MFJ MAGI).
   - `se_tax_400_cliff` (`26 U.S.C. §§ 1402(b)(2), 6017` — `$400` net SE earnings / `$433.14` Schedule C profit trigger for `Schedule SE` & `Schedule 2`).
   - `salt_phasedown` (`26 U.S.C. § 164(b)(7)` — `30%` SALT cap phasedown above `$500,000` MAGI).

3. **`irs_vita_6744` (`30` official IRS Form 6744 scenarios extracted from `f6744_2026.pdf`):**
   - Covers `Basic Scenarios 1–9`, `Advanced Scenarios 1–9`, `Military Scenarios 1–5`, `International Scenarios 1–3`, and `Foreign Student Scenarios 1–4`, with both `vita_questions` and `vita_retest_questions` separated from `prompt_context`.
   - Tagged `ground_truth: {"needs_key_mapping": true}` until paired with a VITA Link & Learn JSON answer key (`--vita-answer-key`), so `prepare` holds them out of automated numeric runs rather than scoring against dummy values.

### Track 2: PolicyEngine US Statutory Calculations (`500` rows, all auto-gradable)

- Sampled with fixed seed (`2026`) across `378` official IRS statutory YAML test files (`credits/earned_income`, `income/taxable_income`, `deductions/itemized`, `tax/federal_income`, `salt_refund_integration`, `credits/cdcc`, `credits/ctc`, `income/strike_benefits`, `credits/claim_of_right`, `credits/retirement_saving`, `credits/energy_efficient_home_improvement`, `credits/clean_vehicle`, `credits/federal_scholarship`, `credits/education`).
- Spans tax periods `2015–2030` (concentrated in `2024` [`94`] and `2025` [`183`]), testing whether the model respects explicit `period` law via `read_law` rather than assuming a single tax year.

---

## 4. Statistical & Structural Metrics (`taxkit.eval_gen grade`)

`grade_hybrid_eval` produces `data/eval/hybrid_tax_eval/report_<tag>.json` with four orthogonal scorecards plus paired 95% CIs (`vs_baseline`):

1. **Form-Routing Confusion Matrix (`form_routing`):**
   - `exact_form_set_match_pct`: Exact set equality across all 14 Form 1040 schedules/forms (`Form 1040`, `Schedules 1/2/3/A/B/C/D/SE/EIC/8812`, `Forms 8880/8960/8995`). Note subtle statutory routing traps: childless EITC goes on Form 1040 line 27 *without* `Schedule EIC`, and Schedule C profit $< \$433.14$ triggers `Schedule C` + `Schedule 1` *without* `Schedule SE` or `Schedule 2`.
   - `micro_f1_pct`, `macro_f1_pct`, and `per_form` TP/FP/FN/TN precision/recall/F1.
   - **Conditioned Line-Item Accuracy (`line_item_accuracy`):** Reports exact-all-lines %, per-line tolerance match %, and MAPE separately for `conditional_on_exact_routing` vs. `misrouted_items` so arithmetic bugs and form-selection bugs are cleanly isolated.
2. **Empirical Benefit Take-Up & Population Drift (`statistical_benefits`):**
   - Per-`agi_stub` take-up calibration (`p_soi_prior`, `p_sample_gt`, `p_llm`, `abs_gap_vs_gt`, `abs_gap_vs_soi`) across `schedule_c`, `itemized`, `eitc`, `ctc`, and `savers`.
   - `wasserstein_1_usd` (exact 1D Earth Mover's Distance in dollars) and smoothed `kl_gt_to_pred` / `js_divergence` between the LLM's predicted `net_tax_liability` distribution and ground truth.
3. **Cliff & Phase-Out Boundary Calibration (`cliff_and_emtr`):**
   - `cliff_brier_score` ($\frac{1}{N}\sum (\hat{p}_i - y_i)^2$, overall and per `cliff_type`) on households within $\pm 5\%$ of statutory thresholds, using either single-turn `eligibility_confidence` or empirical rollout frequency when `--samples k` ($k \ge 4$) is used.
   - `emtr_mae_pct_points` and `cliff_jump_detection_pct` across all `58` paired $+\$100$ wage perturbations ($\frac{\Delta \text{Tax}_{\text{LLM}}}{100}$ vs. $\frac{\Delta \text{Tax}_{\text{GT}}}{100}$).
4. **Statutory Grounding & Track 2 Precision (`overall`, `track2_statutory`):**
   - Zero-tolerance `invalid_citation_count` / `invalid_cite_items_pct` verified against `data/clean/*.jsonl` (`3,984` active Title 26 & 31 USC/CFR sections).
   - `exact_case_match_pct`, `var_within_margin_pct`, and `mean_mape_pct` across the 500 PolicyEngine statutory test cases.

---

## 5. Historical Baselines (Reference Before `fedbot_v3`)

| Benchmark | Metric | Stock `Muse-Glimmer-1.5-30B` | `muse_glimmer_30b_fedbot_v1` | Target for `muse_glimmer_30b_fedbot_v3` |
|---|---|---:|---:|---:|
| **`test500`** (`single-turn calc`) | Strict Pass@1 / Dual-Table Math | `80.0%` / `99.8%` | `96.4%` (`98.6%` w/ fixed `stray_dollars`) | **`>= 98.5%`** |
| **`test500`** | Invalid USC/CFR Citations | `1.8%` (`9.0%` FBAR) | **`0.0%`** (`0 / 500`) | **`0.0%`** |
| **`TaxBench`** (`n=22` indiv, `bare` mode) | Items w/ Hallucinated Citation | `63.64%` (`28` bad cites) | `27.27%` (`11` bad cites) | **`< 5.0%`** in `tools` mode (`read_law` verified) |
| **`TaxBench`** (`n=22` indiv, `bare` mode) | DeepSeek-V4.1 Mean Rubric Score | `35.07%` | `28.29%` *(v1 over-specialized to single-number `\boxed{}`)* | **`>= 50.0%`** (`tools_memo` + `bare_memo` SFT + `fb_ops`) |
| **`test480_v3`** (`12` topics, `niit` OOD) | Strict Dual-Table + Tool Pass@1 | *Pending baseline run* | *N/A (no `search`/`read_law`)* | **`>= 90.0%`** (`>= 80%` on held-out `niit`) |
| **`hybrid_tax_eval`** (`n=676`, `tools`) | Form-Routing Micro-F1 / EMTR / Drift | *Pending baseline run* | *N/A* | **`>= 92%` Form F1**, significant Wasserstein & EMTR drop vs. stock |

*(Note why `fedbot_v1` dipped on `TaxBench` open-ended memos: `v1` was trained 100% on single-turn pre-stuffed-source numeric `\boxed{@calc:...}` replies. `fedbot_v3` specifically fixes this by training across three regimes—`tools_numeric`, `tools_memo`, and `bare_memo`—over the live 3-op `search` / `read_law` / `calc` surface.)*

---

## 6. Execution Runbook (Once `muse_glimmer_30b_fedbot_v3` Training Finishes)

Run all commands from `G:\dfstar\fedbot` using `.\.venv\Scripts\python.exe` (Modal jobs auto-delegate to `..\baffle\.venv` and enforce hard `--max-usd` teardown deadlines).

### Step 1 — Held-Out 12-Topic Dual-Table & OOD `niit` Gate (`test480_v3`, ~$3–$4 total on `1xB200`)

```powershell
cd G:\dfstar\fedbot

# Prompts are already prepared at data/eval/test480_v3/prompts.jsonl (480 items)
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 eval-run --name test480_v3 --tag stock_tools --max-usd 5
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 eval-run --name test480_v3 --tag fedbot_v3 --lora muse_glimmer_30b_fedbot_v3 --max-usd 5

.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 eval-grade --name test480_v3 --tag stock_tools
.\.venv\Scripts\python.exe -X utf8 -m taxkit.v3 eval-grade --name test480_v3 --tag fedbot_v3 --baseline stock_tools
```

### Step 2 — External `accordance-ai/TaxBench` (`n = 22` Individual, `--mode tools`, ~$3–$5 total)

```powershell
# Run both stock and fedbot_v3 with the 3-op fb_ops surface against data/clean/*.jsonl + 2025.json
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench prepare --scope individual --mode tools
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench run --tag stock_tools --mode tools --max-usd 4
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench run --tag fedbot_v3_tools --mode tools --lora muse_glimmer_30b_fedbot_v3 --max-usd 4

# Judge both tags together in ONE DeepSeek-V4.1-Flash-1214 (4xB200) spin-up, then grade paired CIs + citations
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench judge-run --tag stock_tools,fedbot_v3_tools --max-usd 4 --fresh
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench grade --tag stock_tools
.\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench grade --tag fedbot_v3_tools --baseline stock_tools
```

### Step 3 — Unified Statistical & Multi-Track Eval (`hybrid_tax_eval`, `n = 676`, ~$6–$8 total)

*(Tip: Run Track 1 first with `--track 1_unstructured_form_prep` [`176` items, ~$2] if you want a fast read on Form-Routing F1, SOI Wasserstein drift, and Cliff EMTR before running all `500` Track 2 PolicyEngine statutory cases.)*

```powershell
# Optional fast Track 1 slice (176 items: 90 SOI + 28 cliff + 58 +$100 EMTR pairs):
# .\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen prepare --mode tools --track 1_unstructured_form_prep

# Full 676-item Track 1 + Track 2 prompts (already materialized in data/eval/hybrid_tax_eval/prompts_tools.jsonl):
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen run --tag stock_tools --mode tools --max-usd 8
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen run --tag fedbot_v3_tools --mode tools --lora muse_glimmer_30b_fedbot_v3 --max-usd 8

.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen grade --tag stock_tools
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen grade --tag fedbot_v3_tools --baseline stock_tools
```

### Step 4 — Optional Multi-Rollout Cliff Brier Calibration & General-Coding Regression

```powershell
# A. Sample k=4 stochastic rollouts on Track 1 to measure empirical rollout Brier calibration on +/-5% cliffs
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen prepare --mode tools --track 1_unstructured_form_prep
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen run --tag fedbot_v3_k4 --mode tools --lora muse_glimmer_30b_fedbot_v3 --samples 4 --max-usd 6
.\.venv\Scripts\python.exe -X utf8 -m taxkit.eval_gen grade --tag fedbot_v3_k4

# B. Verify 0 orphaned Modal containers after evaluation
cd G:\dfstar\baffle
node .\bin\baffle.js model teardown --dry-run
```

---

## 7. Follow-On Roadmap After `fedbot_v3` Readout

1. **VITA Form 6744 Answer-Key Mapping (`30` extracted scenarios):**
   - Author `data/eval/hybrid_tax_eval/vita_6744_key.json` mapping the 26 domestic/military/international Form 1040 scenarios (and 4 `1040-NR`/`8843` Foreign Student scenarios) to their official Link & Learn solutions, then re-run `python build_tax_eval.py --vita-answer-key data/eval/hybrid_tax_eval/vita_6744_key.json` to promote all `30` VITA items into `gradable_rows` (`706 / 706`).
2. **Track 2 PolicyEngine Period Filtering & On-Policy RFT / GRPO (`fedbot_v4`):**
   - Inspect `report_fedbot_v3_tools.json` by failure mode:
     - If Track 2 errors cluster on pre-TCJA (`2015–2017`) or sunset (`2026–2030`) PolicyEngine cases, split Track 2 reporting into `current_law_2024_2025` (`277` cases) vs. `historical_and_future_law` (`223` cases).
     - Use the verifiable composite reward from `taxkit.v3` and `taxkit.eval_gen` (form-routing F1 + dual-table/line-item exactness + hard `-0.5` invalid-citation penalty) for on-policy RFT or GRPO on failure clusters (e.g., `se_tax`, `ltcg_stack`, `installment_recapture`, and sharp Saver's/EITC cliffs).
3. **Multimodal Form-Photo Benchmark (`Phase 5`):**
   - Pair synthetic `W-2`, `1099-INT`, `1099-DIV`, and `1099-NEC` rendered images (`private/sample_w2.py` extensions) with Track 1 `soi_stratified` households to benchmark end-to-end camera extraction $\rightarrow$ local `@id:*` vaulting $\rightarrow$ `Form 1040` draft accuracy.
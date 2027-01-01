# Fedbot × Baffle Forge — Glimmer 1.5 Post-Training & Sovereign E2EE App Handoff

## 1. Executive Summary

We end-to-end hardened Baffle's Modal SFT trainer, built the clean U.S. tax/FBAR statutory pipeline + `fb_ops` deterministic calculator & dual-table verifier, harvested `1,459` verified teacher trajectories from `DeepSeek-V4.1-Flash-1214`, post-trained & merged **`muse_glimmer_30b_fedbot_v1`** (`Muse-Glimmer-1.5-30B` + aligned `DFlash-2` `k=15`), and built the local-first encrypted **Fedbot** web application (`FastAPI` + `Argon2id`/`XChaCha20-Poly1305` vault + `X25519` sealed Modal worker).

On the **500-item held-out benchmark (`test500`)** — using unseen phrasings across all topics, dual synthetic tax-year tables (`2091` & `2092`) to defeat memorized thresholds, and an entire held-out topic (`wash_sale`, `0` training examples):

| Metric (`n = 500` held-out) | Stock `Muse-Glimmer-1.5-30B` | **`muse_glimmer_30b_fedbot_v1`** | Change |
|---|---:|---:|---:|
| **Strict Pass@1 (all gates)** | `80.0%` | **`96.4%`** | **`+16.4%`** *(95% CI `[+12.47%, +20.33%]`, `+98` / `-16`)* |
| **Citations Exact & Grounded** | `80.2%` | **`99.6%`** | **`+19.4%`** |
| **Hallucinated / Invalid Citations** | `1.8%` (`9.0%` on FBAR) | **`0.0%`** | **`-1.8%` (`0 / 500`)** |
| **Dual-Table Math Pass@1** | `99.8%` | **`98.6%`** | `-1.2%` |
| **4-Tag + `fb_ops` Format** | `100.0%` | **`99.6%`** | `-0.4%` |
| **Hardcoded Threshold Leaks** | `0.0%` | **`0.0%`** | `0.0%` |
| **Mean `to=self` CoT Length** | `9,387` chars | **`2,379` chars** | **`3.95×` more concise** (`7.3 min` / `$0.92` for 500 items on `1xB200`) |

### Per-Topic Breakdown (`Strict Pass@1`)

| Topic | Split Regime | Stock | `fedbot_v1` | Notes |
|---|---|---:|---:|---|
| `ordinary_tax` | Held-out phrasing | `100.0%` | **`100.0%`** | Brackets + standard deduction across Single / MFJ / HoH |
| `capital_loss` | Held-out phrasing | `100.0%` | **`99.0%`** | `100%` dual-table math; 1 item quoted `$3,000` in `<authority>` prose |
| `fbar` | Held-out phrasing | `1.0%` | **`99.0%`** | Stock missed `31 U.S.C. § 5314` (`99%`) & hallucinated CFR cites (`9%`); `fedbot_v1` hit `100%` math + `100%` citations (`0%` invalid) |
| `home_sale` | Held-out phrasing | `99.0%` | **`88.0%`** | `97%` dual-table math; 9 items quoted `$250,000` in `<authority>` prose, 2 hit `max_tokens` |
| `wash_sale` | **100% held-out topic (`0` train rows)** | `100.0%` | **`96.0%`** | `100%` format & citations (`0%` invalid); 4 items with `>30`-day repurchase passed replacement shares into `wash_sale` |

---

## 2. Failure-Mode Post-Mortem of the 16 Lost Items (Clear Targets for `v2`)

Inspecting all 16 items where stock passed and `fedbot_v1` failed (`data/eval/test500/replies_fedbot_v1.jsonl`):
1. **10 / 16 (`9` `home_sale`, `1` `capital_loss`) — Statutory prose dollar mentions (`stray_dollars`), NOT wrong math:**
   - The `fb_ops` calculation used `@tax:home_sale.limit.single` / `@tax:capital_loss.limit` and **passed dual-table math**, but `<authority>` summarized `26 U.S.C. § 121(b)(1)` as *"limits the exclusion to $250,000"* (copied from the statute excerpt in context).
   - *Cure for `v2`:* Either replace statutory dollar literals in `Sources:` excerpts / prompt rules with *"refer to statutory dollar caps qualitatively in `<authority>` without quoting historical dollar figures"*, or restrict `stray_dollars` to `<calculation>` + `<answer>`.
2. **4 / 16 (`wash_sale` out-of-distribution topic) — 30-day window boundary (`35–40` days):**
   - `wash_sale` had zero training examples; on 4 items where repurchase was `35–40` days later (`> 30` days), the model passed `replacement_shares=bought` instead of `0`. Adding `days_between` directly to the `wash_sale(...)` calculator signature (or including wash-sale / multi-topic rules in `v2` train while holding out a new topic like `self_employment` / `niit`) eliminates this cleanly.
3. **2 / 16 (`home_sale-0059`, `home_sale-0090`) — Empty visible text (`max_tokens=12288` exhausted in `to=self`):**
   - Raising eval `max_tokens` to `16384` (or `32768`, Glimmer's native default) prevents truncation on long deliberative traces.

---

## 3. What Changed Across `baffle/` and `fedbot/`

### A. Baffle Forge Trainer Refactor & Fail-Closed Hardening (`baffle/baffle_modal/`)
- Split `forge_trainer.py` (`6,090` → `3,989` lines) into 5 CPU-testable modules:
  - `forge_sft_data.py` — tag filters, CoT projection, `fb_results` / `bf_results` / `da_results` observation detection, compaction, turn-mass weights.
  - `forge_sft_prep.py` — chat rendering, `ROW_INDEX_COLUMN`-pinned response-label masking (immune to Unsloth row drops), fail-closed `SftMaskError`, and real-row `--inspect-only` preflight.
  - `forge_dpo_data.py` — DPO CoT projection & two-level stratified pair weighting.
  - `forge_losses.py` — `MutableMapping`-safe (`BatchEncoding`!) weighted marginal SFT & DPO loss wrappers (fixes silent weight drop under `DataCollatorForSeq2Seq`).
  - `forge_model_patches.py` — activation checkpointing & Ricursive `65B` kernel patches.
- Registered ```` ```fb_ops ```` and ```` ```fb_results ```` in `baffle_muse_glimmer.jinja` and `baffle_templates.py` so Glimmer preserves `to=self` CoT across multi-turn calculator steps.
- Added `session_auth` constant-time HMAC check in `ephemeral_vllm.py` (`create_e2ee_fastapi_app`) and moved `activity[0]` idle-timer updates *after* payload unsealing + auth verification.
- Registered `fedbot-private` / `modal_worker.py` in `src/baffle/modal_reaper.js` and `baffle_modal/cli.py` (`baffle model teardown`).
- Added `test/forge-trainer-masking.test.js` (**438 / 438** Vitest tests passing).

### B. Fedbot Tax Corpus, `fb_ops` Calculators, Teacher & Eval Pipeline (`fedbot/taxkit/`)
- `taxkit/corpus.py` — parses raw `usc26.xml`, `ECFR-title26.xml`, `usc31.xml`, `ECFR-title31.xml` into `data/clean/*.jsonl` (`3,835` current-law sections, `2,528` core individual/FBAR, `0` leaked editorial/amendment notes, `126` repealed sections dropped, Markdown tables preserved).
- `taxkit/values.py` — `@tax:*` dated parameter tables (`official` tables require `source` + `checked_on`; missing keys fail closed).
- `taxkit/calc.py` — deterministic `Decimal` calculators (`total`, `subtract`, `standard_deduction`, `income_tax`, `capital_gains`, `home_sale`, `wash_sale`, `fbar`) + ```` ```fb_ops ```` parser/formatter.
- `taxkit/grade.py` — grades 4-tag structure, `fb_ops` execution against arbitrary `TaxTable`s (`±$1`), provision-level USC/CFR citations (`invalid` vs `irrelevant` vs `missing`), and hardcoded threshold leaks.
- `taxkit/items.py` — deterministic `1,500` train + `500` test generator holding out the final phrasing of every topic and 100% of `wash_sale`.
- `taxkit/teacher.py` — cost-capped `DeepSeek-V4.1-Flash-1214` (`4xB200`) batch rollout runner + inline `<think>` splitter + dual-table verifier (`1,459 / 1,500` verified in `17.9 min`, `~$8.96`).
- `taxkit/mix.py` — builds `data/sft_glimmer_fedbot_v1.jsonl` (`1,459` stratified Fedbot rows + `174` Baffle `bf_ops`/`tx` replay rows = `1,633` rows) with zero-leakage assertions against `test.jsonl` and `ut_det_75.jsonl`.
- `taxkit/eval.py` — paired `1xB200` evaluation runner & McNemar/normal-CI grader (`data/eval/test500/report_*.json`).
- `taxkit/v3.py`, `taxkit/tools.py`, `taxkit/search.py`, `taxkit/harness.py` — 12-topic multi-turn 3-op `fb_ops` (`search`, `read_law`, `calc`) pipeline holding out `niit` (`test480_v3`), E2EE Modal rollout harness, and `data/sft_glimmer_fedbot_v3.jsonl` (`1,200` rows).
- `taxkit/taxbench.py` — external OOD evaluation harness for `accordance-ai/TaxBench` (`22` U.S. individual + `92` entity/state/international rows) in `--mode tools` and `--mode bare` with paired DeepSeek-V4.1 rubric judging + deterministic citation verification.
- `taxkit/eval_gen.py` & `build_tax_eval.py` — unified multi-track tax benchmark (`data/eval/hybrid_tax_eval/hybrid_tax_eval.jsonl`: IRS VITA Form 6744 scenarios, IRS SOI `22zpallagi.csv` empirically weighted households, $\pm 5\%$ statutory cliff-boundary & $+\$100$ wage EMTR perturbation pairs, and `500` PolicyEngine US IRS statutory YAML cases) + statistical grader (`eval.md`).

### C. Fedbot Private Local Web App & E2EE Modal Worker (`fedbot/private/`, `fedbot/modal_worker.py`)
- `private/vault.py` — `Argon2id` + `XChaCha20-Poly1305` local vault (`~/.fedbot/vault.enc`), `RLock`-synchronized, scrubbing SSNs/EINs/TINs/account numbers into typed `@id:*` placeholders.
- `private/transport.py` — `X25519` `SealedBox` outbound requests + `XChaCha20-Poly1305` monotonic-sequence inbound stream verification; enforces `.modal.host` HTTPS tunnels and embedded `data:image/...;base64` only (zero external URL fetches, zero third-party LLM providers).
- `private/documents.py` — EXIF/GPS stripping + orientation normalization (`Pillow`), Glimmer multimodal JSON extraction (`W-2`, `1099-INT`, `1099-DIV`, `1099-NEC`), confidence flagging (`Check this one`), and user-confirmed ID vaulting.
- `private/server.py` & `private/web/*` — loopback-only `FastAPI` + zero-dependency vanilla JS/CSS UI (`Content-Security-Policy: default-src 'none'`, one-time launch code → `HttpOnly; SameSite=Strict` cookie, `Origin`/`Host` guard, 15-min idle auto-lock, RAM-only photo buffer wiped on confirm/lock).
- `modal_worker.py` & `private/worker.py` — defaults to `muse_glimmer_30b_fedbot_v1` (auto-attaching merged weights + aligned `DFlash-2` `k=15` drafter on `1xB200`), pre-caches weights on `$0` CPU first, enforces per-session 256-bit `session_auth`, 10-min idle self-destruct, and 2-hour Modal hard ceiling.

---

## 4. Cloud & Local Artifacts

- **Modal Volume (`baffle-hf-cache`):**
  - LoRA adapter: `/cache/loras/muse_glimmer_30b_fedbot_v1` (with `sft_final_backup`)
  - Merged 16-bit model: `/cache/merged/muse_glimmer_30b_fedbot_v1`
  - Aligned DFlash-2 (`k=15`) drafter: `/cache/dflash/muse_glimmer_30b_fedbot_v1`
- **Local Datasets (`G:\dfstar\fedbot\data\`, gitignored):**
  - Clean statutes & regs: `data/clean/{usc26,ecfr26,usc31,ecfr31}.jsonl` + `report.json`
  - Benchmark splits: `data/items/{train,test}.jsonl`
  - Verified DeepSeek V4.1 rollouts: `data/teacher/v1_1500/sft.jsonl` (`1,459` rows)
  - Glimmer SFT mix: `data/sft_glimmer_fedbot_v1.jsonl` (`1,633` rows)
  - Eval reports: `data/eval/test500/report_stock.json` & `data/eval/test500/report_fedbot_v1.json`

---

## 5. Next Phase Roadmap

1. **Official 2025 IRS / FinCEN Parameter Table (`fedbot/data/values/2025.json`):**
   - Populate sourced `status: "official"` figures (Rev. Proc. 2024-40 standard deductions, brackets, capital-loss limit, § 121 limits, 31 C.F.R. § 1010.306(c) FBAR threshold) with `source` citation + `checked_on` date so `private/draft.py` unlocks live 2025 refund/amount-owed estimates.
2. **General-Capability Regression Check (`det75`):**
   - Run `baffle forge ut-bench` on `muse_glimmer_30b_fedbot_v1` (`1xB200`) to confirm the `10.7%` Baffle replay slice preserved general `bf_ops` + `tx` coding performance (`~72–75%` band).
3. **Multimodal Form-Extraction SFT & Eval (`Phase 5`):**
   - Extend `private/sample_w2.py` into a synthetic renderer for `W-2`, `1099-INT`, `1099-DIV`, `1099-NEC`, and `1098` with camera/scan augmentations (skew, blur, phone lighting — zero real PII).
   - Benchmark `muse_glimmer_30b_fedbot_v1`'s zero-shot vision extraction accuracy on 200 synthetic form photos first; only unfreeze/LoRA multimodal text-side layers in `forge_sft_prep.py` if vision extraction errors appear.
4. **Expanded Tax Coverage (`fedbot_v2`):**
   - Add Schedule C / self-employment tax (`§ 1401`), qualified-dividend / LTCG preferential brackets (`§ 1(h)`), child/dependent credits, and trap/ineligibility items, plus a fillable PDF 1040 draft exporter (`pypdf`) that hydrates `@id:*` strictly on local disk.

---

## 6. Operator Quick-Start Commands

```powershell
# A. Run local unit & integration suites ($0 GPU)
cd G:\dfstar\fedbot
.\.venv\Scripts\python.exe -W ignore::DeprecationWarning -m unittest discover -s tests

cd G:\dfstar\baffle
npx vitest run

# B. Launch the private Fedbot web app (now defaults to muse_glimmer_30b_fedbot_v1 on 1xB200 when "Start worker" is clicked)
cd G:\dfstar\fedbot
.\.venv\Scripts\python.exe -m private.sample_w2 sample_w2.png
.\.venv\Scripts\fedbot.exe --demo          # $0 local UI dry-run
.\.venv\Scripts\fedbot.exe                 # Live E2EE Modal worker (muse_glimmer_30b_fedbot_v1 + DFlash2 k=15)

# C. Check or tear down any active Modal containers
cd G:\dfstar\baffle
node .\bin\baffle.js model teardown --dry-run
```
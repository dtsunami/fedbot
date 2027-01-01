# FedBot: U.S. Individual Federal Tax Post-Training Plan (`fedbot.md`)

## 1. Objective & Scope
Build **FedBot**, a specialized reasoning LLM post-trained on U.S. individual federal income tax law using Supervised Fine-Tuning (SFT) followed by Group Relative Policy Optimization (GRPO).
* **Statutory Scope:** Title 26 U.S.C. (Internal Revenue Code), Subtitle A, Chapter 1 (Normal Taxes and Surtaxes, §§ 1–1400Z-2), prioritizing Subchapter A (Tax Liability, Rates, Credits, AMT) and Subchapter B (Computation of Taxable Income, Deductions, Exclusions).
* **Regulatory Scope:** Title 26 CFR (Treasury Regulations), Chapter I, Subchapter A, Part 1 (Income Taxes).
* **Guidance Scope:** IRS Publication 17 (*Your Federal Income Tax for Individuals*) and current-year IRS Revenue Procedures for inflation-adjusted tax brackets, standard deductions, and phase-outs.
* **Target Outcome:** Zero hallucinated statutory citations, deterministic arithmetic execution, and structured multi-hop reasoning across cross-referenced IRC/CFR sections.

---

## 2. Architecture & Inference Separation
To prevent model weights from becoming stale when Congress or the IRS updates annual dollar thresholds:
1. **Parametric Knowledge (Weights):** Teaches statutory logic, legal definitions, eligibility tests, phase-out formulas, and cross-reference resolution.
2. **Dynamic Context / Tool Injection (Runtime):** Passes tax-year-specific dollar amounts (e.g., 2026 standard deduction, marginal rate tables, capital gain brackets, SALT/AMT thresholds) in the system prompt or via a lightweight lookup/Python calculator tool.
3. **Structured Output Protocol:** Every response follows a strict 4-stage reasoning template:
   * `<issue>`: Identification of taxable events, filing status, and relevant tax year.
   * `<authority>`: Exact citations (`26 U.S.C. § ...`, `26 C.F.R. § ...`) with governing rules.
   * `<calculation>`: Step-by-step algebraic derivation with explicit intermediate values.
   * `<answer>`: Final dollar figure or legal determination wrapped in `\boxed{...}`.

---

## 3. Data Pipeline Architecture

### Stage 3.1: Baseline Raw Data Pull (`pull_tax_data.py`)
* **Title 26 USLM XML:** Scrapes the latest `xml_usc26@*.zip` release from the Office of the Law Revision Counsel (`uscode.house.gov/download.html`), extracts `usc26.xml`, and parses the USLM tree.
* **26 CFR XML:** Downloads `ECFR-title26.xml` from the GovInfo Bulk Data Repository (`govinfo.gov/bulkdata/ECFR/title-26/ECFR-title26.xml`).
* **Filtering & Normalization:**
  * Filters Title 26 to `Subtitle A > Chapter 1` (individual income tax core).
  * Extracts full hierarchical breadcrumbs (`Title > Subtitle > Chapter > Subchapter > Part > Section > Subsection`).
  * Extracts inline `<ref href="...">` cross-references to build a directed statutory dependency graph.
  * Outputs normalized `data/processed/usc26_individual.jsonl` and `data/processed/ecfr26_part1.jsonl`.

### Stage 3.2: Cross-Reference Clustering & Synthetic SFT Generation
* **Cluster Sampling:** Sample 1 anchor section (e.g., `§ 1091` Wash Sales or `§ 121` Exclusion of Gain from Sale of Principal Residence) plus 1–3 directly linked sections via `<ref>` edges and matching `26 C.F.R. § 1.<section>-*` regulations.
* **Teacher Distillation:** Prompt a strong reasoning model (e.g., DeepSeek-R1 / V3) with the exact XML-derived statutory text + current-year tax tables to generate:
  1. Realistic, multi-variable taxpayer fact patterns (including edge cases, exceptions, and phase-outs).
  2. Verified step-by-step reasoning traces adhering to the `<issue> / <authority> / <calculation> / <answer>` schema.
  3. Executable Python verification scripts that independently compute the ground-truth numerical answer.
* **SFT Dataset Mix (~25k–50k examples):**
  * **55%** Multi-hop individual tax calculation & scenario problems.
  * **20%** Statutory lookup, exception analysis, and filing-status edge cases (non-numeric).
  * **10%** Adversarial/trap prompts (e.g., repealed provisions, ineligible deductions, wash-sale traps).
  * **15%** General reasoning, math, and tool-calling replay data to prevent catastrophic forgetting.

---

## 4. Training Stages

### Stage 4.1: Supervised Fine-Tuning (SFT)
* **Objective:** Align base/instruct weights to the structured tax reasoning format, statutory terminology, and citation syntax.
* **Hyperparameters (Starting Baseline for 30B–65B Dense/MoE):**
  * Sequence Length: `8,192` – `16,384` tokens (accommodates injected tax tables + multi-hop statutory traces).
  * Optimizer: AdamW ($eta_1=0.9, eta_2=0.95$, weight decay `0.01`).
  * Learning Rate: `1e-5` (full fine-tune) or `1e-4` (LoRA rank 64, alpha 128) with cosine decay and 5% warmup.
  * Epochs: `2` epochs (monitor validation loss closely to avoid memorizing specific numbers).
  * Loss Masking: Compute cross-entropy loss strictly on assistant tokens (`<issue>` through `</answer>`).

### Stage 4.2: Reinforcement Learning via GRPO
Use Group Relative Policy Optimization (GRPO) on 5k–10k held-out programmatic tax problems where ground-truth answers and required IRC citations are deterministically known.

* **Group Size ($G$):** `8` to `16` rollouts per prompt.
* **KL Penalty ($eta$):** `0.01` – `0.02` against the SFT reference checkpoint.
* **Composite Verifiable Reward Function ($R_{	ext{total}}$):**
  $$R_{	ext{total}} = 0.50 \, R_{	ext{math}} + 0.30 \, R_{	ext{cite}} + 0.20 \, R_{	ext{format}}$$
  1. **$R_{	ext{math}} \in \{0.0, 1.0\}$:** Extracts `\boxed{...}` from `<answer>`, normalizes currency/percentages, and checks equality against the Python ground-truth script within a `±$1.00` rounding tolerance (or exact match for integer/boolean outputs).
  2. **$R_{	ext{cite}} \in [0.0, 1.0]$:** Regex-extracts all cited IRC/CFR sections (`§ X`, `26 U.S.C. X`, `26 C.F.R. 1.X`) from `<authority>` and `<calculation>`:
     * Checks every cited section against the local `usc26_individual.jsonl` / `ecfr26_part1.jsonl` symbol table.
     * Applies a **hard penalty (`-0.5` per invalid section)** if any cited section does not exist in Title 26 / 26 CFR.
     * Rewards recall of the ground-truth anchor and cross-referenced sections ($F_1$ overlap with expected section set).
  3. **$R_{	ext{format}} \in \{0.0, 1.0\}$:** Verifies presence and valid ordering of `<issue>`, `<authority>`, `<calculation>`, and `<answer>` tags with a single parseable `\boxed{...}` output.

---

## 5. Evaluation Suite (`data/eval/` — see [`eval.md`](eval.md) for full plan, live status & runbooks)
1. **Held-Out Dual-Table & OOD Topic Benchmarks (`test500` & `test480_v3` — `taxkit.eval`, `taxkit.v3`):** Unseen phrasings across all topics, dual synthetic tax-year tables (`2091` & `2092`) to defeat memorized thresholds, and 100% held-out OOD topics (`wash_sale` in `v1`, `niit` in `v3`).
2. **External Open-Ended Rubric Benchmark (`accordance-ai/TaxBench` — `taxkit.taxbench`):** `22` U.S. individual (`114` total) multi-issue tax memos evaluated in `--mode tools` (`search`, `read_law`, `calc` + `data/values/2025.json`) and `--mode bare`, graded with paired `DeepSeek-V4.1-Flash-1214` rubric judging + zero-tolerance USC/CFR citation verification.
3. **Unified Multi-Track & Statistical Benchmark (`hybrid_tax_eval` — `taxkit.eval_gen` / `build_tax_eval.py`):**
   * **Track 1 (`1_unstructured_form_prep`):** Official IRS VITA/TCE Form 6744 scenarios (`f6744_2026.pdf`), IRS Statistics of Income (`22zpallagi.csv`) empirically stratified 2025 households, $\pm 5\%$ statutory cliff-boundary households, and paired $+\$100$ wage perturbations.
   * **Track 2 (`2_statutory_calculation`):** `500` deterministic statutory input/output cases mined from `PolicyEngine/policyengine-us` (`gov/irs/**/*.yaml`).
   * **Three Statistical Grading Dimensions:** (A) Empirical benefit take-up calibration vs. IRS SOI priors + 1D Wasserstein-1 & KL/JS liability drift; (B) Cliff-boundary Brier score & Effective Marginal Tax Rate (EMTR) jump accuracy; (C) Multi-label form-routing confusion matrix (Exact-Match & Micro/Macro F1) isolating routing errors from Form 1040 line-item arithmetic.

---

## 6. Execution Checklist
- [ ] Run `pull_tax_data.py` to download and parse Title 26 USLM XML + eCFR Title 26 XML.
- [ ] Verify JSONL counts (~1,500+ active sections in Subtitle A, Chapter 1) and `<ref>` cross-reference graph integrity.
- [ ] Generate 30k synthetic SFT traces with Python-verified ground-truth scripts.
- [ ] Run SFT stage and evaluate Pass@1 + Citation Hallucination Rate on EA Part 1 validation set.
- [ ] Run GRPO stage with `R_math + R_cite + R_format` verifiable rewards.
- [ ] Export quantized/merged checkpoint for local or cloud deployment.


   cd G:\dfstar\fedbot

   # Uses GPUs: stops after 24 minutes ($12)
   python -X utf8 -m taxkit.teacher run --name pilot --max-usd 12

   # Free: grade replies and write data\teacher\pilot\sft.jsonl
   python -X utf8 -m taxkit.teacher grade --name pilot

   # Confirm nothing is still running
   ..\baffle\.venv\Scripts\python.exe -m modal app list

  
   cd G:\dfstar\fedbot
   .\.venv\Scripts\python.exe -c "from private.draft import load_official, summarize; t = load_official(); print('Loaded:', t.year, t.status, len(t.values), 'keys'); print(summarize({'status': 'single', 'docs': [{'id': 'w2', 'form': 'W-2', 'fields': {'wages': '52000.00', 'federal_withheld': '5100.00'}}]}, t))"


 Wired accordance-ai/TaxBench into fedbot (taxkit/taxbench.py + tests/test_taxbench.py + pyproject.toml), audited all 114 rows you pulled into
 data/external/taxbench/raw_114.jsonl, and materialized the ready-to-run evaluation files under fedbot/data/eval/taxbench/.

 What Was Added & Audited

 1. fedbot/taxkit/taxbench.py (load_dataset("accordance-ai/TaxBench") + Local Fallback):
    - pull: Calls Hugging Face datasets.load_dataset("accordance-ai/TaxBench", split="train") (and falls back seamlessly to data/external/taxbench/raw_114.jsonl if
  datasets isn't installed yet in .venv), writing all.jsonl, individual.jsonl, and summary.json.
    - prepare: Builds data/eval/taxbench/prompts.jsonl (--scope individual default, or --scope all for all 114 rows).
    - run: Runs candidate inference via baffle_modal/forge_distill.py on 1xB200 (max_tokens=16384, cost-capped via --max-usd).
    - judge-prepare / judge-run: Scores open-ended [+0.10] answer_rubric checklists with DeepSeek-V4.1-Flash-1214 on Modal (temperature=0.0).
    - grade: Deterministically verifies 4-tag format + every cited Title 26 / Title 31 USC & CFR provision against data/clean/*.jsonl (flagging any hallucinated
 section numbers), aggregates rubric scores, and computes paired 95% CIs against --baseline stock.
 2. Exact Breakdown of the 114 TaxBench Rows (data/eval/taxbench/summary.json):
    - individual: 22 rows (prompts.jsonl already generated) — U.S. federal individual cases: L-1A substantial presence test, gold-coin collectibles (§ 408(m)(3))
 vs. § 1091 wash sale, MFJ multi-source AGI + qualified dividends + muni bonds + inherited IRA, § 183 hobby losses, § 170 cash/inventory/capital-gain donations,
 crypto/DeFi hard forks & staking, § 102(c) employee gifts, Schedule C + § 199A QBI + § 1411 NIIT + § 63(f) age/blindness + SALT cap, part-gift/part-sale (§ 1015),
  and mixed-use § 121 / § 1031 / § 280A home-office & § 1250 recapture.
    - foreign_vat_crossborder: 31 rows — EU 19% VAT, UK wills/deemed domicile, Canadian CCPCs, WTO/Section 201 tariffs, German/Irish hybrid entities.
    - state_local: 22 rows — Multi-state *Wayfair* sales-tax nexus, New Mexico GRT, NY/CA/TX/HI/WY state tax codes.
    - passthrough_entity: 20 rows — Multi-partner partnership / S-Corp allocations (§ 704, § 1377).
    - entity_corp_reorg: 19 rows — C-Corp E&P, § 351 / § 368 reorganizations, § 482 transfer pricing, Form 5471 / Subpart F.
 3. fedbot/pyproject.toml & fedbot/tests/test_taxbench.py:
    - Added "datasets>=3.0" to [project.optional-dependencies] data and unit tests covering load_dataset pulling, scope classification, deterministic citation
 hallucination checks, and paired rubric grading.

 Next Steps

 ── powershell 
   cd G:\dfstar\fedbot

   # 1. Run local unit test suite (including new test_taxbench.py) at $0 GPU
   .\.venv\Scripts\python.exe -W ignore::DeprecationWarning -m unittest discover -s tests

   # (Optional) Install HF `datasets` into fedbot/.venv so `taxkit.taxbench pull` uses `load_dataset` directly
   .\.venv\Scripts\python.exe -m pip install -e ".[data]"
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench pull
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench prepare --scope individual

   # 2. Run stock Glimmer 1.5 vs. muse_glimmer_30b_fedbot_v1 on the 22 U.S. individual TaxBench items (1xB200)
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench run --tag stock --max-usd 3
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench run --tag fedbot_v1 --lora muse_glimmer_30b_fedbot_v1 --max-usd 3

   # 3. Grade deterministic citation hallucinations immediately ($0 GPU), or run DeepSeek-V4.1 rubric judge
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench grade --tag stock
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench grade --tag fedbot_v1 --baseline stock

   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench judge-prepare --tag stock
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench judge-run --tag stock --max-usd 3
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench judge-prepare --tag fedbot_v1
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench judge-run --tag fedbot_v1 --max-usd 3
   .\.venv\Scripts\python.exe -X utf8 -m taxkit.taxbench grade --tag fedbot_v1 --baseline stock
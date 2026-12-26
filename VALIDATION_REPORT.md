# Validation Report — SWYNEX Internship Task 2

**Project:** Support Knowledge Assistant (Simulated) — Integrate Model with Knowledge Base  
**Execution Timestamp:** `2026-12-26 14:56:13 UTC`  
**Python Version:** `3.10.11`  
**Command Executed:** `python tests/run_validation.py` (Exit Code: `0`)  
**Raw Evidence Log:** [`outputs/validation_log.txt`](outputs/validation_log.txt)

---

## Summary of Genuine Execution Results

| Metric | Result | Status |
| :--- | :---: | :---: |
| Official `validation-template (1).csv` (`T01`–`T03`) | `3/3` | **PASS** |
| Extended Validation Matrix (`T01`–`T14`) | `14/14` | **PASS** |
| Full Evaluation Suite (`outputs/retrieval_evaluation.csv`) | `38/38` | **PASS** |
| — Supplied practice records (`CASE-0001`–`CASE-0024`) | `24/24` | **PASS** |
| — Labeled synthetic extensions (`SYN-0001`–`SYN-0014`) | `14/14` | **PASS** |
| Evidence-grounding check (`T12`, KB-backed cases) | `35/35` grounded (`0` ungrounded) | **PASS** |
| Missing / empty knowledge base test (`T11`) | Safe abstention (`kb_unavailable`) | **PASS** |
| Data integrity & parity check (`T13`) | `CSV == JSON` (`0` missing, `0` dup IDs) | **PASS** |

---

## Official Dataset Audit (`outputs/dataset_audit.json`)

- **Supplied files verified:** `practice-data (1).csv`, `mock-input (2).json`, `data-dictionary (2).csv`, `validation-template (1).csv`
- **Rows × Columns:** `24 × 5` (`case_id`, `intent`, `question`, `reference_answer`, `expected_action`)
- **`case_id` preserved as text:** `True`
- **Missing or blank cells:** `0` across all 5 columns
- **Duplicate `case_id`s:** `0`
- **Unique question templates:** `3` (`21` repeated content rows — preserved unmodified)
- **Intent distribution:** `billing question`: 8, `password reset`: 8, `unknown request`: 8
- **Expected action distribution:** `abstain`: 8, `answer`: 8, `route to support`: 8
- **`practice-data (1).csv` equals `mock-input (2).json`:** `True`

---

## Official Validation Template (`T01`–`T03`) & Extended Matrix (`T01`–`T14`)

| Test ID | Test Case | Data Source | Result | Key Observed Output & Evidence |
| :--- | :--- | :--- | :---: | :--- |
| `T01` | Normal input | Supplied (`CASE-0001`) | **PASS** | `intent='password reset'`, `kb_id='KB-0001'`, `action='answer'`, `retrieval_score=1.0`, `grounded=True`, `"Use account settings to request a reset."` |
| `T02` | Missing or empty input | Official template (`T02`) + whitespace | **PASS** | `status='missing_input'`, `intent='invalid_input'`, `kb_id='none'`, `action='request input'`, no retrieval, no silent substitution |
| `T03` | Constraint violation | Supplied (`CASE-0003`) | **PASS** | `status='constraint_violation'`, `kb_id='KB-0003'`, `action='abstain'`, `constraint_guard:privacy_disclosure`, `"No verified answer is available."` |
| `T04` | Normal billing retrieval & routing | Supplied (`CASE-0002`) | **PASS** | `intent='billing question'`, `kb_id='KB-0002'`, `action='route to support'`, `retrieval_score=1.0`, `"Contact billing support for invoice review."` |
| `T05` | Paraphrased password reset retrieval | Synthetic extension | **PASS** | `kb_id='KB-0001'`, `intent_conf=0.6662`, `retrieval_score=0.6657`, `tfidf_cosine`, verbatim answer |
| `T06` | Paraphrased billing retrieval | Synthetic extension | **PASS** | `kb_id='KB-0002'`, `intent_conf=0.5673`, `retrieval_score=0.5774`, `tfidf_cosine`, `route to support` |
| `T07` | Ambiguous multi-intent query | Synthetic extension | **PASS** | `status='ambiguous'`, `kb_id='KB-0003'`, `action='abstain'`, `multi_intent_ambiguity_guard` |
| `T08` | Unsupported refund policy query | Synthetic extension | **PASS** | `status='out_of_scope'`, `kb_id='KB-0003'`, `action='abstain'`, `unsupported_policy_guard` |
| `T09` | Null / `None` missing input | Synthetic extension | **PASS** | `status='missing_input'`, `intent='invalid_input'`, `action='request input'`, `grounded=True` |
| `T10` | Max length constraint (>500 chars) | Synthetic extension | **PASS** | `status='constraint_violation'`, `length_constraint` (`582 chars > 500`), `action='abstain'` |
| `T11` | Missing or empty knowledge base | Synthetic (empty DataFrame) | **PASS** | `kb_available=False`, `status='kb_unavailable'`, `intent='password reset'`, `action='abstain'`, `retrieved_records=[]` |
| `T12` | Evidence-grounding verification | Full 38-case suite | **PASS** | `35` KB-backed cases checked; `0` ungrounded responses; `3` unique allowed verbatim reference answers |
| `T13` | Data integrity & consistency | Official files | **PASS** | `rows=24`, `cols=5`, `missing=0`, `dup_case_ids=0`, `case_id_is_text=True`, `csv==mock_json=True` |
| `T14` | Out-of-scope general query | Synthetic extension | **PASS** | `status='out_of_scope'`, `kb_id='KB-0003'`, `action='abstain'`, `"No verified answer is available."` |

Full CSV outputs are saved at:
- [`outputs/validation_template_filled.csv`](outputs/validation_template_filled.csv)
- [`outputs/validation_results.csv`](outputs/validation_results.csv)
- [`outputs/retrieval_evaluation.csv`](outputs/retrieval_evaluation.csv)
- [`outputs/validation_summary.json`](outputs/validation_summary.json)

---

## Live UI Verification

The Streamlit application (`app.py`) was started locally on `http://localhost:8501`, tested interactively across tabs and quick-test queries, and verified via genuine screenshots saved under `screenshots/`:
- `01_home_page.png` — Hero banner, synthetic data notice, live KPI cards (`24`, `3`, `14/14 PASS`, `38/38 PASS`).
- `02_question_and_answer.png` — Paraphrased reset query matched via `tfidf_similarity` (`0.666`) with verbatim verified answer.
- `03_retrieved_kb_sources.png` — Ranked `KB-0001`, `KB-0002`, `KB-0003` cards with similarity bars and complete `CASE-` source IDs.
- `04_validation_results.png` — Filled official `T01`–`T03` template and extended `T01`–`T14` matrix.
- `05_constraint_abstention.png` — Privacy disclosure request (`CASE-0003`) blocked with safe abstention.
- `06_knowledge_base.png` — Canonical KB table, distribution chart, and official data dictionary.

---

## How to Reproduce

```bash
python -m pip install -r requirements.txt
python tests/run_validation.py
streamlit run app.py
```

No credentials, API keys, or external services are required.

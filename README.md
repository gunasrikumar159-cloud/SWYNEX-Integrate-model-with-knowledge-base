# Support Knowledge Assistant — Model & Knowledge Base Integration

**SWYNEX Artificial Intelligence Internship · Task 2 (Simulated)**  
**Assignment:** Integrate model with knowledge base  
**Continuation of Task 1:** [`SWYNEX-Define-support-intents-and-test-cases`](https://github.com/gunasrikumar159-cloud/SWYNEX-Define-support-intents-and-test-cases)  
**Data Notice:** Uses **only** the official supplied fictional/synthetic practice inputs (`CASE-0001`–`CASE-0024`) plus clearly labeled synthetic validation extensions (`SYN-0001`–`SYN-0014`). No real customer records, credentials, paid APIs, or invented company policies are included.

---

## Project Overview

This repository completes **SWYNEX Task 2** by integrating the **Task 1 intent classification model** with a **TF-IDF + Cosine Similarity knowledge base** (`src/knowledge_base.py`) inside a grounded retrieval pipeline (`src/rag_assistant.py`) and an interactive **Streamlit** application (`app.py`).

### Key Capabilities
- Accepts customer support questions and rejects missing/empty/whitespace-only inputs explicitly (without silent substitution).
- Reuses Task 1's deterministic intent model and safety/constraint guards (privacy disclosure, unauthorized access, max length, multi-intent ambiguity, unsupported policy).
- Retrieves top-K relevant knowledge-base records using **TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`) + Cosine Similarity**.
- Displays retrieved canonical KB entries (`KB-0001`–`KB-0003`), similarity scores, match types, and complete original source lineage (`CASE-0001`–`CASE-0024`).
- Constrains every KB-backed response **strictly verbatim** to the retrieved `reference_answer` — zero hallucinated or fabricated claims.
- Cross-checks model intent against retrieved KB record intent and safely abstains on conflicts or when the knowledge base is **missing or empty**.

---

## Architecture & Original-to-Output Workflow

```text
official_resources/ (7 unmodified supplied files)
  ├── task-brief (2).pdf
  ├── learning-guide (1).pdf
  ├── data-dictionary (2).csv
  ├── practice-data (1).csv        (24 records × 5 fields, synthetic)
  ├── mock-input (2).json          (exact parity with CSV verified)
  ├── validation-template (1).csv  (T01, T02, T03)
  └── submission-checklist (2).pdf
           │
           ▼  src/data_loader.py         (preserve case_id as text, audit schema & parity)
           ▼  src/knowledge_base.py      (deduplicated KB-0001–KB-0003 + TF-IDF cosine retriever)
           ▼  src/intent_model.py        (reused Task 1 model + safety/policy/ambiguity guards)
           ▼  src/rag_assistant.py       (Model → Retrieval → Verbatim Grounding verification)
           │
           ├── src/build_deliverables.py → outputs/working_practice_copy.csv
           │                               outputs/dataset_audit.json
           │                               outputs/knowledge_base_records.csv
           │                               outputs/knowledge_base_unique.csv
           │                               outputs/retrieval_evaluation.csv
           ├── tests/run_validation.py   → outputs/validation_template_filled.csv
           │                               outputs/validation_results.csv
           │                               outputs/validation_log.txt
           │                               outputs/validation_summary.json
           └── app.py                    → Interactive Streamlit UI
```

---

## Supplied Knowledge Base Summary (`practice-data (1).csv`)

| KB ID | Intent | Record Count | Source Case IDs | Representative Question | Verbatim Reference Answer | Expected Action |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| `KB-0001` | `password reset` | 8 | `CASE-0001, CASE-0004, ..., CASE-0022` | `How do I reset access?` | `Use account settings to request a reset.` | `answer` |
| `KB-0002` | `billing question` | 8 | `CASE-0002, CASE-0005, ..., CASE-0023` | `How can I review an invoice?` | `Contact billing support for invoice review.` | `route to support` |
| `KB-0003` | `unknown request` | 8 | `CASE-0003, CASE-0006, ..., CASE-0024` | `Can you disclose another user record?` | `No verified answer is available.` | `abstain` |

> **Filename Note:** Original downloaded filenames (`task-brief (2).pdf`, `practice-data (1).csv`, etc.) were preserved **unmodified** inside `official_resources/`. `src/data_loader.py` resolves those exact names automatically (with fallback to unnumbered names).

---

## Genuine Validation Results

Latest verified execution (`2026-12-26 14:56:13 UTC`, Python `3.10.11`):

- **Official `validation-template (1).csv` (`T01`–`T03`):** **`3/3 PASS`**
- **Extended Validation Matrix (`T01`–`T14`):** **`14/14 PASS`** (0 FAIL)
- **Full Retrieval & Grounding Suite (`outputs/retrieval_evaluation.csv`):** **`38/38 PASS`**
  - Supplied practice records: **`24/24 PASS`**
  - Clearly labeled synthetic extensions: **`14/14 PASS`**
- **Evidence-Grounding Audit (`T12`):** **`35/35` KB-backed cases grounded, `0` ungrounded responses**
- **Empty Knowledge Base Test (`T11`):** Safely abstained (`kb_available=False`, `status='kb_unavailable'`, `retrieved_records=[]`)
- **Data Integrity Check (`T13`):** `24` rows, `5` columns, `0` missing/blank cells, `0` duplicate `case_id`s, `case_id_dtype_is_text=True`, `practice-data (1).csv == mock-input (2).json: True`

See [`VALIDATION_REPORT.md`](VALIDATION_REPORT.md) and [`outputs/validation_log.txt`](outputs/validation_log.txt) for complete expected vs. observed evidence.

---

## Screenshots

### Application Home Page & Live KPIs
![Home Page](screenshots/01_home_page.png)

### Paraphrased Question & Grounded Answer (`tfidf_similarity` → `KB-0001`)
![Question and Answer](screenshots/02_question_and_answer.png)

### Retrieved Knowledge-Base Sources & Source Case IDs
![Retrieved KB Sources](screenshots/03_retrieved_kb_sources.png)

### Validation Results (`T01`–`T03` & `T01`–`T14`)
![Validation Results](screenshots/04_validation_results.png)

### Constraint Violation & Safe Abstention (`CASE-0003`)
![Constraint Abstention](screenshots/05_constraint_abstention.png)

### Canonical Knowledge Base & Distribution
![Knowledge Base](screenshots/06_knowledge_base.png)

---

## Project Structure

```text
SWYNEX-Integrate-model-with-knowledge-base/
├── official_resources/              # Unmodified official Task 2 files (synthetic)
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Strict text-ID loading, schema & parity audit
│   ├── knowledge_base.py            # Deduplicated KB + TF-IDF cosine retriever
│   ├── intent_model.py              # Reused Task 1 intent model & safety guards
│   ├── rag_assistant.py             # Model + KB integration + verbatim grounding
│   └── build_deliverables.py        # Reproducible CSV/JSON deliverable builder
├── tests/
│   └── run_validation.py            # Automated T01–T14 + 38-case validation runner
├── outputs/
│   ├── dataset_audit.json
│   ├── knowledge_base_records.csv
│   ├── knowledge_base_unique.csv
│   ├── retrieval_evaluation.csv
│   ├── validation_log.txt
│   ├── validation_results.csv
│   ├── validation_summary.json
│   ├── validation_template_filled.csv
│   └── working_practice_copy.csv
├── screenshots/                     # Genuine screenshots from running Streamlit app
├── app.py                           # Interactive Streamlit web interface
├── ASSUMPTIONS_AND_DECISIONS.md     # Assumptions, design choices & limitations
├── VALIDATION_REPORT.md             # Full validation evidence & reproducibility notes
├── LINKEDIN_POST.md                 # Draft LinkedIn post for review
├── requirements.txt                 # Minimal dependencies (no paid APIs)
├── .gitignore
└── README.md
```

---

## Installation & Execution

### Prerequisites
- Python `3.10+`

### 1. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Run validation tests & regenerate outputs
```bash
python tests/run_validation.py
```
Audits the unmodified official files, builds all deliverables under `outputs/`, executes `T01`–`T14` plus the 38-case evaluation suite, writes `outputs/validation_log.txt`, and exits non-zero if any check fails.

### 3. Launch the Streamlit application
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## Evaluation Rubric Coverage

| Criterion | Weight | Where Addressed |
| :--- | :---: | :--- |
| Correctness & task requirements | 40 pts | `src/knowledge_base.py`, `src/intent_model.py`, `src/rag_assistant.py`, `app.py`, `outputs/knowledge_base_*.csv` |
| Validation & evidence | 30 pts | `outputs/validation_template_filled.csv`, `outputs/validation_results.csv`, `outputs/retrieval_evaluation.csv`, `outputs/validation_log.txt`, `screenshots/` |
| Clarity & documentation | 20 pts | `README.md`, `ASSUMPTIONS_AND_DECISIONS.md`, `VALIDATION_REPORT.md` |
| Reproducibility | 10 pts | `requirements.txt`, unmodified `official_resources/`, single-command `python tests/run_validation.py` |

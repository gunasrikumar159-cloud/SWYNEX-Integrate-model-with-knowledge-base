# Assumptions, Technical Decisions & Limitations

**Project:** Support Knowledge Assistant (Simulated) — SWYNEX Internship Task 2  
**Assignment:** Integrate model with knowledge base

---

## 1. Inputs & Data Provenance

- **Official supplied files (`official_resources/`, unmodified):**
  - `task-brief (2).pdf`
  - `learning-guide (1).pdf`
  - `data-dictionary (2).csv`
  - `practice-data (1).csv` (24 records × 5 fields: `case_id`, `intent`, `question`, `reference_answer`, `expected_action`)
  - `mock-input (2).json` (24 JSON objects; verified identical to `practice-data (1).csv`)
  - `validation-template (1).csv` (`T01`, `T02`, `T03`)
  - `submission-checklist (2).pdf`
- **Synthetic Data Notice:** All 24 supplied records (`CASE-0001`–`CASE-0024`) are **fictional practice records**. SHA-256 comparison confirmed `practice-data (1).csv` is byte-for-byte identical to Task 1's `practice-data.csv` (`94E79E8E4BC9DFE9D30D26B996BAC825167DD7D5C54CF1DA4B7D9A31EB61E78A`).
- **Synthetic Extension Tests:** Queries `SYN-0001`–`SYN-0014` in `outputs/retrieval_evaluation.csv` and extra validation rows (`T05`–`T11`, `T14`) are **explicitly labeled** `synthetic_extension (clearly labeled)` and used solely to test paraphrased retrieval, constraints, empty inputs, empty knowledge base handling, and out-of-scope abstention.

---

## 2. Key Technical Decisions

### Reuse of Task 1 Without Modifying Task 1
- Task 1 (`SWYNEX-Define-support-intents-and-test-cases`) was inspected read-only and never altered.
- Task 2 reuses Task 1's proven patterns: strict `case_id` text loading (`dtype=str`, `keep_default_na=False`), dataset audit (`CSV == JSON`), deterministic safety/privacy guards, multi-intent ambiguity guard, unsupported-policy guard, and TF-IDF cosine intent classifier (`src/intent_model.py`).

### Preserving Exact Original Filenames
- The 7 files copied from Chrome's Downloads folder kept their exact original filenames (`task-brief (2).pdf`, `practice-data (1).csv`, etc.) so originals remain untouched and verifiable. `src/data_loader.py` resolves those exact names with fallback to unnumbered names.

### Deduplicated Canonical Knowledge Base with Full Source Lineage
- `practice-data (1).csv` repeats 3 unique templates 8 times each (`24` records, `21` repeated content rows).
- Indexing duplicate copies naively would return three identical copies of `CASE-0001` as the top-3 retrieval results.
- Therefore `src/knowledge_base.py` builds 3 canonical KB entries (`KB-0001`, `KB-0002`, `KB-0003`) while **preserving every original `case_id`** in `source_case_ids` and also exporting the full 24-row mapping (`outputs/knowledge_base_records.csv`).

### Retrieval Method: TF-IDF + Cosine Similarity (No Paid APIs)
- Uses `scikit-learn`'s `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` + `cosine_similarity` — fully local, deterministic, zero API keys, zero external cost.
- Scoped non-factual phrasing cues (`SYNTHETIC_RETRIEVAL_CUES`) improve paraphrase recall (e.g., matching `"I forgot my password and need to recover access."` → `KB-0001` at cosine similarity `0.6657`) without introducing any new policy claims or changing stored `reference_answer` values.

### Strict Evidence-Grounding & Conservative Abstention
- Every KB-backed response is constrained **verbatim** to `top_record.reference_answer` and checked programmatically against `knowledge_base.all_reference_answers` plus non-empty `source_case_ids`.
- If the intent model and top retrieved KB record disagree, if retrieval score < `0.28`, if a constraint/policy guard triggers, or if the knowledge base is **missing/empty**, the assistant **safely abstains** with `"No verified answer is available."`.
- Missing, null, empty, or whitespace-only inputs are **rejected explicitly** (`status='missing_input'`, `expected_action='request input'`) and never silently replaced.

### Handling Missing or Empty Knowledge Base
- `KnowledgeBase` catches load/schema errors cleanly without crashing and exposes `is_available`.
- `SupportRAGAssistant` checks `knowledge_base.is_available` before retrieval; verified genuinely by test `T11` (empty DataFrame KB) and exposed via the **"Simulate empty KB"** toggle in `app.py`.

---

## 3. Assumptions

1. **Synthetic scope only:** Because the supplied practice dataset only covers `password reset`, `billing question`, and `unknown request`, no additional intents or company-specific policies (refund windows, SLAs, pricing tiers, etc.) are assumed or fabricated.
2. **Exact verbatim answers:** In this regulated/simulated support setting, returning the exact supplied `reference_answer` is strictly safer than paraphrasing it with a generative model that might introduce unverified claims.
3. **Single-intent queries:** Mixed multi-intent queries (`SYN-0008`, `T07`) intentionally abstain until clarified.
4. **Input length bound:** A documented constraint of `MAX_INPUT_LENGTH = 500` characters protects against oversized/malformed inputs (`T10`).

---

## 4. Limitations

- **Small, repetitive dataset:** Only **3 unique question templates** appear across the 24 supplied records. High test pass rates validate **pipeline correctness, retrieval lineage, constraint enforcement, and evidence grounding**, not broad real-world NLU accuracy.
- **Lexical retrieval:** TF-IDF + cosine similarity relies on shared vocabulary/n-grams and small scoped cue lists. Novel phrasing with zero lexical overlap may score below `0.28` and safely abstain (favoring precision and safety over recall).
- **No neural reranker or LLM synthesis:** Multi-document synthesis or conversational follow-ups are out of scope for this deterministic Task 2 prototype.
- **No persistent database:** The knowledge base is indexed in memory at startup from `official_resources/practice-data (1).csv`. For large production KBs, a persistent vector/search index would be used instead.

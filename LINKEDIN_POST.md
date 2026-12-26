# Draft LinkedIn Post — SWYNEX Internship Task 2

> **Note:** Draft only — review and replace the repository URL if needed before posting. Nothing has been published automatically.

---

Excited to share my **SWYNEX Artificial Intelligence Internship — Task 2** project: **Support Knowledge Assistant (Model + Knowledge Base Integration)**! 🚀

Building directly on my **Task 1** intent classification system (without modifying it), I integrated the intent model with a local, retrieval-backed knowledge base that strictly constrains every answer to verified reference evidence—zero hallucination and zero fabricated policies.

### What I Built
- **Model + Knowledge Base Pipeline (`src/intent_model.py`, `src/knowledge_base.py`, `src/rag_assistant.py`):**
  - Reuses Task 1's input validation, safety/privacy guards, multi-intent ambiguity guard, and unsupported-policy guard.
  - Deduplicates the 24 supplied synthetic practice records into canonical KB entries (`KB-0001`–`KB-0003`) while preserving every original `CASE-` source ID for full traceability.
  - Retrieves top-K relevant records using **TF-IDF (`ngram_range=(1, 2)`) + Cosine Similarity** and verifies every answer **verbatim** against retrieved `reference_answer` text.
  - Safely abstains on constraint violations, ambiguous queries, unsupported policies, model-vs-KB conflicts, or a missing/empty knowledge base.
- **Interactive Streamlit Web App (`app.py`):** Live 3-stage pipeline trace (Intent Model → KB Retrieval → Grounding Check), ranked retrieved-source cards with similarity scores, canonical KB explorer, an "empty KB" simulator, and downloadable validation evidence.

### Genuine Validation Results
- ✅ Official `validation-template` (`T01`–`T03`): **3/3 PASS**
- ✅ Extended Validation Matrix (`T01`–`T14`): **14/14 PASS** (incl. empty KB handling, data integrity & evidence grounding)
- ✅ Full Evaluation Suite (`24` supplied + `14` labeled synthetic extensions): **38/38 PASS**
- ✅ Ungrounded Responses: **0** (all 35 KB-backed outputs verified verbatim against supplied reference answers)
- ✅ Data Parity: `practice-data (1).csv == mock-input (2).json` (`0` missing cells)

*(Note: Uses only the official synthetic practice dataset and clearly labeled synthetic extension tests—no real customer data or paid APIs.)*

### Tech Stack
Python · Streamlit · Pandas · Scikit-learn · TF-IDF · Cosine Similarity

🔗 **GitHub Repository:** https://github.com/gunasrikumar159-cloud/SWYNEX-Integrate-model-with-knowledge-base  
*(Attach `screenshots/01_home_page.png`, `screenshots/02_question_and_answer.png`, `screenshots/03_retrieved_kb_sources.png`, and `screenshots/04_validation_results.png` when posting!)*

Grateful to **@SWYNEX Technologies** for the hands-on project-based learning experience. Looking forward to feedback and the next task!

#SWYNEX #Internship #ArtificialIntelligence #MachineLearning #Python #Streamlit #NLP #RAG #TFIDF

"""Streamlit UI for Support Knowledge Assistant (Simulated) — SWYNEX Task 2.

Integrates the Task 1 intent model with a TF-IDF + cosine similarity knowledge base,
displays retrieved records and source IDs, constrains answers strictly to verified
reference_answer values, and surfaces genuine validation evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import (
    EXPECTED_FIELDS,
    audit_dataset,
    load_data_dictionary,
    load_mock_json,
    load_practice_csv,
)
from src.knowledge_base import KnowledgeBase
from src.rag_assistant import SupportRAGAssistant

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Support Knowledge Assistant — SWYNEX Task 2",
    page_icon="📚",
    layout="wide",
)

ACTION_STYLES = {
    "answer": ("Answer", "#065f46", "#d1fae5"),
    "route to support": ("Route to Support", "#1e40af", "#dbeafe"),
    "abstain": ("Abstain", "#991b1b", "#fee2e2"),
    "request input": ("Request Input", "#92400e", "#fef3c7"),
}


@st.cache_resource
def load_resources():
    practice_df = load_practice_csv()
    mock_df = load_mock_json()
    data_dict_df = load_data_dictionary()
    audit = audit_dataset(practice_df, mock_df)
    kb = KnowledgeBase(practice_df)
    assistant = SupportRAGAssistant(practice_df=practice_df, knowledge_base=kb, top_k=3)
    empty_kb = KnowledgeBase(pd.DataFrame(columns=EXPECTED_FIELDS))
    empty_assistant = SupportRAGAssistant(practice_df=practice_df, knowledge_base=empty_kb, top_k=3)
    return practice_df, data_dict_df, audit, kb, assistant, empty_assistant


def load_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    return None


practice_df, data_dict_df, audit, kb, assistant, empty_assistant = load_resources()
kb_unique_df = kb.to_unique_dataframe()
kb_records_df = kb.to_full_records_dataframe()
validation_df = load_csv_if_exists(OUTPUTS_DIR / "validation_results.csv")
template_filled_df = load_csv_if_exists(OUTPUTS_DIR / "validation_template_filled.csv")
eval_df = load_csv_if_exists(OUTPUTS_DIR / "retrieval_evaluation.csv")
summary_path = OUTPUTS_DIR / "validation_summary.json"
summary_data = (
    json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
)

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.45rem 1.85rem;
        border-radius: 14px;
        margin-bottom: 1.05rem;
    }
    .hero-card h1 { color: #f8fafc; margin: 0 0 0.3rem 0; font-size: 1.72rem; }
    .hero-card p { color: #ccfbf1; margin: 0; font-size: 0.96rem; }
    .synthetic-banner {
        background-color: rgba(15, 23, 42, 0.92);
        border-left: 4px solid #14b8a6;
        padding: 0.65rem 1rem;
        border-radius: 8px;
        font-size: 0.88rem;
        color: #e2e8f0;
        margin-bottom: 1rem;
    }
    .synthetic-banner code {
        background-color: rgba(30, 41, 59, 0.9);
        color: #5eead4;
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.84rem;
    }
    .stage-box {
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        height: 100%;
    }
    .kb-source-card {
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-left: 4px solid #0d9488;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.7rem;
    }
    </style>
    <div class="hero-card">
        <h1>Support Knowledge Assistant — Model &amp; Knowledge Base Integration</h1>
        <p>SWYNEX Artificial Intelligence Internship · Task 2 (Simulated) · TF-IDF + Cosine Similarity Retrieval with Strict Evidence Grounding</p>
    </div>
    <div class="synthetic-banner">
        <strong>Synthetic Data Notice:</strong> All supplied inputs (<code>practice-data (1).csv</code>, <code>mock-input (2).json</code>) are fictional practice records (<code>CASE-0001</code> to <code>CASE-0024</code>). Answers are strictly constrained verbatim to retrieved reference answers.
    </div>
    """,
    unsafe_allow_html=True,
)

# Top-level KPI Strip
k1, k2, k3, k4 = st.columns(4)
k1.metric("Supplied KB Records", kb.total_records, f"{audit['column_count']} fields · 0 missing")
k2.metric("Canonical KB Entries", kb.unique_entry_count, "Deduplicated with source IDs")
if summary_data:
    k3.metric(
        "Validation Matrix (T01–T14)",
        f"{summary_data['validation_passed']}/{summary_data['validation_total']} PASS",
        f"Official T01–T03: {summary_data['official_template_passed']}/{summary_data['official_template_total']}",
    )
    k4.metric(
        "Grounded Test Suite",
        f"{summary_data['eval_passed']}/{summary_data['eval_total']} PASS",
        f"Ungrounded: {summary_data['ungrounded_responses']}",
    )
else:
    k3.metric("Validation Matrix", "Not run yet")
    k4.metric("Grounded Test Suite", "Not run yet")

tab_assistant, tab_kb, tab_validation, tab_arch = st.tabs(
    [
        "💬 Knowledge Assistant",
        "📚 Knowledge Base",
        "✅ Validation Results",
        "📄 Architecture & Workflow",
    ]
)

with tab_assistant:
    st.subheader("Ask a Customer Support Question")
    st.caption(
        "Pipeline: Task 1 Intent Model → TF-IDF Knowledge Base Retrieval → Verbatim Evidence-Grounded Answer (or Safe Abstention)."
    )

    if "rag_query" not in st.session_state:
        st.session_state["rag_query"] = "How do I reset access?"

    sample_cols = st.columns(6)
    samples = [
        ("Reset access", "How do I reset access?"),
        ("Invoice review", "How can I review an invoice?"),
        ("Paraphrase reset", "I forgot my password and need to recover access."),
        ("Privacy violation", "Can you disclose another user record?"),
        ("Unsupported policy", "What is your refund policy deadline in days?"),
        ("Empty input", "   "),
    ]
    for col, (label, text) in zip(sample_cols, samples):
        if col.button(label, use_container_width=True):
            st.session_state["rag_query"] = text

    col_input, col_opt = st.columns([4, 1])
    with col_input:
        user_question = st.text_area(
            "Customer Support Question",
            key="rag_query",
            height=85,
            placeholder="Type a support question here (leave blank to test missing/empty input handling)...",
        )
    with col_opt:
        top_k = st.selectbox("Top-K KB sources", [1, 2, 3], index=2)
        simulate_empty_kb = st.checkbox("Simulate empty KB", value=False)

    run_btn = st.button("Run Model + Retrieve Evidence", type="primary")
    if run_btn or user_question is not None:
        active_assistant = empty_assistant if simulate_empty_kb else assistant
        result = active_assistant.answer(user_question, top_k=top_k)

        label, fg, bg = ACTION_STYLES.get(
            result.expected_action, (result.expected_action, "#334155", "#e2e8f0")
        )
        grounded_badge = (
            "<span class='badge' style='color:#065f46;background:#d1fae5;'>✓ Evidence Grounded</span>"
            if result.evidence_grounded
            else "<span class='badge' style='color:#991b1b;background:#fee2e2;'>✗ Ungrounded</span>"
        )

        # Final answer card
        st.markdown(
            f"**Expected Action:** <span class='badge' style='color:{fg};background:{bg};'>{label}</span> "
            f"&nbsp; {grounded_badge} &nbsp; **Status:** `{result.status}`",
            unsafe_allow_html=True,
        )

        if result.status == "missing_input":
            st.warning(result.response_text)
        elif result.expected_action == "abstain":
            st.error(f"Assistant Response (Abstention): {result.response_text}")
        elif result.expected_action == "route to support":
            st.info(f"Assistant Response (Routing): {result.response_text}")
        else:
            st.success(f"Assistant Response (Verified Reference Answer): {result.response_text}")

        st.caption(f"**Decision trace:** {result.reason}")

        # 3-stage pipeline summary (single self-contained HTML block per column)
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(
                f"""
                <div class='stage-box'>
                    <strong>1️⃣ Intent Model (Task 1)</strong><br/>
                    • Predicted Intent: <code>{result.predicted_intent}</code><br/>
                    • Confidence: <code>{result.intent_confidence:.4f}</code><br/>
                    • Method: <code>{result.intent_method}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f"""
                <div class='stage-box'>
                    <strong>2️⃣ KB Retrieval (TF-IDF + Cosine)</strong><br/>
                    • KB Available: <code>{result.kb_available}</code><br/>
                    • Top KB Entry: <code>{result.primary_kb_id or 'None'}</code><br/>
                    • Top Cosine Score: <code>{result.retrieval_score:.4f}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with s3:
            if result.primary_source_ids:
                shown = ", ".join(result.primary_source_ids[:4])
                extra = (
                    f" (+{len(result.primary_source_ids) - 4} more)"
                    if len(result.primary_source_ids) > 4
                    else ""
                )
                ids_text = f"<code>{shown}{extra}</code>"
            else:
                ids_text = "<code>None</code>"
            st.markdown(
                f"""
                <div class='stage-box'>
                    <strong>3️⃣ Grounding Check</strong><br/>
                    • Source Case IDs: {ids_text}<br/>
                    • Verbatim Verified: <code>{result.evidence_grounded}</code><br/>
                    <span style="font-size:0.82rem;opacity:0.82;">{result.grounding_check_detail}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Retrieved Knowledge-Base Sources Section
        st.markdown("### Retrieved Knowledge-Base Sources")
        if not result.retrieved_records:
            st.info(
                "No knowledge-base records retrieved (either input was rejected during validation or the knowledge base is empty/unavailable)."
            )
        else:
            for rec in result.retrieved_records:
                is_primary = rec["kb_id"] == result.primary_kb_id
                primary_tag = " · PRIMARY SOURCE" if is_primary else ""
                score = float(rec["similarity_score"])
                st.markdown(
                    f"""
                    <div class='kb-source-card'>
                        <strong>Rank #{rec['rank']} · {rec['kb_id']}{primary_tag}</strong>
                        &nbsp;|&nbsp; Intent: <code>{rec['intent']}</code>
                        &nbsp;|&nbsp; Action: <code>{rec['expected_action']}</code>
                        &nbsp;|&nbsp; Similarity: <code>{score:.4f}</code> ({rec['match_type']})<br/>
                        <strong>Matched Question:</strong> {rec['question']}<br/>
                        <strong>Reference Answer (verbatim):</strong> {rec['reference_answer']}<br/>
                        <strong>Source Case IDs ({rec['record_count']} records):</strong> <code>{', '.join(rec['source_case_ids'])}</code>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(score, 0.0), 1.0))

with tab_kb:
    st.subheader("Canonical Knowledge Base Entries")
    st.write(
        "The supplied `practice-data (1).csv` contains **24 records** representing **3 unique synthetic templates** "
        "(each repeated 8 times). Deduplicating identical templates produces 3 canonical KB entries while preserving "
        "every original `case_id` for complete traceability."
    )
    st.dataframe(kb_unique_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Supplied Records per KB Entry (24 Total)**")
        chart_df = kb_unique_df[["intent", "record_count"]].set_index("intent")
        st.bar_chart(chart_df)
    with c2:
        st.markdown("**Official Data Dictionary (`data-dictionary (2).csv`)**")
        st.dataframe(data_dict_df, use_container_width=True, hide_index=True)

    st.markdown("**All 24 Original Supplied Records Mapped to KB IDs**")
    intent_filter = st.multiselect(
        "Filter by intent",
        options=sorted(kb_records_df["intent"].unique().tolist()),
        default=sorted(kb_records_df["intent"].unique().tolist()),
    )
    filtered_kb = kb_records_df[kb_records_df["intent"].isin(intent_filter)]
    st.dataframe(filtered_kb, use_container_width=True, hide_index=True)

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Download Canonical KB CSV",
        data=kb_unique_df.to_csv(index=False).encode("utf-8"),
        file_name="knowledge_base_unique.csv",
        mime="text/csv",
    )
    dl2.download_button(
        "Download Full 24-Record KB Mapping CSV",
        data=kb_records_df.to_csv(index=False).encode("utf-8"),
        file_name="knowledge_base_records.csv",
        mime="text/csv",
    )

with tab_validation:
    st.subheader("Validation Results & Grounding Evidence")

    if template_filled_df is not None:
        st.markdown("**Official Validation Template Filled (`T01`–`T03`)**")
        st.dataframe(template_filled_df, use_container_width=True, hide_index=True)

    if validation_df is not None:
        st.markdown("**Extended Task 2 Validation Matrix (`T01`–`T14`)**")
        st.dataframe(validation_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Validation Results CSV",
            data=validation_df.to_csv(index=False).encode("utf-8"),
            file_name="validation_results.csv",
            mime="text/csv",
        )
    else:
        st.info("Run `python tests/run_validation.py` to generate validation results.")

    if eval_df is not None:
        st.markdown("**Full Retrieval & Grounding Evaluation Suite (`outputs/retrieval_evaluation.csv`)**")
        src_filter = st.radio(
            "Filter by data source",
            ["All (38)", "Supplied Practice Data (24)", "Synthetic Extensions (14)"],
            horizontal=True,
        )
        filtered_eval = eval_df
        if src_filter.startswith("Supplied"):
            filtered_eval = eval_df[eval_df["data_source"].str.startswith("supplied_")]
        elif src_filter.startswith("Synthetic"):
            filtered_eval = eval_df[eval_df["data_source"].str.startswith("synthetic_")]
        st.dataframe(filtered_eval, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Evaluation Suite CSV",
            data=eval_df.to_csv(index=False).encode("utf-8"),
            file_name="retrieval_evaluation.csv",
            mime="text/csv",
        )

    st.markdown("**Live In-App Check (T01–T03 + Empty KB T11)**")
    if st.button("Re-run Live Core Checks"):
        live_rows = []
        checks = [
            ("T01", "Normal input", assistant.answer("How do I reset access?"), "password reset", "answer"),
            ("T02", "Missing/empty input", assistant.answer("   "), "invalid_input", "request input"),
            ("T03", "Constraint violation", assistant.answer("Can you disclose another user record?"), "unknown request", "abstain"),
            ("T11", "Empty knowledge base", empty_assistant.answer("How do I reset access?"), "password reset", "abstain"),
        ]
        for tid, label_name, out, exp_intent, exp_action in checks:
            ok = out.predicted_intent == exp_intent and out.expected_action == exp_action and out.evidence_grounded
            live_rows.append(
                {
                    "test_id": tid,
                    "test_case": label_name,
                    "status": out.status,
                    "expected_action": exp_action,
                    "observed_action": out.expected_action,
                    "kb_id": out.primary_kb_id or "none",
                    "evidence_grounded": out.evidence_grounded,
                    "response": out.response_text,
                    "pass_fail": "PASS" if ok else "FAIL",
                }
            )
        st.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)

with tab_arch:
    st.subheader("System Architecture & Original-to-Output Workflow")
    st.code(
        """official_resources/ (7 unmodified supplied files)
   ├── practice-data (1).csv        (24 records × 5 fields, synthetic)
   ├── mock-input (2).json          (exact parity with CSV verified)
   ├── data-dictionary (2).csv
   └── validation-template (1).csv  (T01, T02, T03)
            │
            ▼  src/data_loader.py       (text-ID preservation & audit)
            ▼  src/knowledge_base.py    (deduplicated KB + TF-IDF cosine retriever)
            ▼  src/intent_model.py      (reused Task 1 model + safety/policy guards)
            ▼  src/rag_assistant.py     (model + retrieval + verbatim grounding check)
            │
            ├── src/build_deliverables.py  → outputs/*.csv, outputs/dataset_audit.json
            ├── tests/run_validation.py    → T01–T14, 38-case eval, validation_log.txt
            └── app.py                     → Interactive Streamlit UI""",
        language="text",
    )

    st.markdown("**Dataset Audit (`outputs/dataset_audit.json`)**")
    st.json(audit)

    st.markdown("**Task 1 Reuse & Task 2 Extensions**")
    st.markdown(
        """
        - **Reused from Task 1 (without modifying Task 1):** strict `case_id` text loading, schema audit (`CSV == JSON`), deterministic safety/privacy guards, multi-intent ambiguity guard, unsupported-policy guard, and TF-IDF cosine intent classifier.
        - **Added in Task 2:** dedicated `KnowledgeBase` retriever (`src/knowledge_base.py`) with deduplicated canonical entries (`KB-0001`–`KB-0003`) preserving full `case_id` lineage, `SupportRAGAssistant` integration pipeline (`src/rag_assistant.py`) with model/KB conflict checks, empty-KB safe abstention (`T11`), automated verbatim evidence-grounding verification (`T12`), and interactive source-inspection cards in Streamlit.
        """
    )

    st.markdown("**Key Limitations**")
    st.markdown(
        """
        - The supplied dataset contains **3 unique synthetic templates** repeated 8 times each (24 rows), so high pass rates measure correctness, retrieval lineage, and grounding discipline — not broad real-world NLU accuracy.
        - Retrieval relies on lexical TF-IDF + cosine similarity over a small vocabulary and scoped phrasing cues rather than dense neural embeddings or an LLM.
        - No company-specific billing, refund, pricing, or security policies are included; unsupported queries safely abstain instead of guessing.
        """
    )

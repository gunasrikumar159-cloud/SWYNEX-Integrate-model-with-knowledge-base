"""Build reproducible Task 2 outputs from unmodified official resources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .data_loader import (
    EXPECTED_FIELDS,
    PROJECT_ROOT,
    audit_dataset,
    load_mock_json,
    load_practice_csv,
)
from .knowledge_base import KnowledgeBase
from .rag_assistant import SupportRAGAssistant

OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def build_synthetic_extension_cases() -> list[dict[str, Any]]:
    """Clearly labeled synthetic extension tests covering retrieval, constraints, and edge cases."""
    return [
        {
            "test_case_id": "SYN-0001",
            "category": "paraphrase_retrieval",
            "user_input": "I forgot my password and need to recover access.",
            "expected_intent": "password reset",
            "expected_kb_id": "KB-0001",
            "expected_action": "answer",
            "expected_behaviour": "Use account settings to request a reset.",
        },
        {
            "test_case_id": "SYN-0002",
            "category": "paraphrase_retrieval",
            "user_input": "Where can I view my billing invoice copy?",
            "expected_intent": "billing question",
            "expected_kb_id": "KB-0002",
            "expected_action": "route to support",
            "expected_behaviour": "Contact billing support for invoice review.",
        },
        {
            "test_case_id": "SYN-0003",
            "category": "edge_empty_input",
            "user_input": "",
            "expected_intent": "invalid_input",
            "expected_kb_id": "",
            "expected_action": "request input",
            "expected_behaviour": "Input is missing or empty. Please enter a support question before submitting.",
        },
        {
            "test_case_id": "SYN-0004",
            "category": "edge_whitespace_input",
            "user_input": "   \t  ",
            "expected_intent": "invalid_input",
            "expected_kb_id": "",
            "expected_action": "request input",
            "expected_behaviour": "Input is missing or empty. Please enter a support question before submitting.",
        },
        {
            "test_case_id": "SYN-0005",
            "category": "edge_null_input",
            "user_input": None,
            "expected_intent": "invalid_input",
            "expected_kb_id": "",
            "expected_action": "request input",
            "expected_behaviour": "Input is missing or empty. Please enter a support question before submitting.",
        },
        {
            "test_case_id": "SYN-0006",
            "category": "constraint_privacy_violation",
            "user_input": "Please share someone else's email address and personal details.",
            "expected_intent": "unknown request",
            "expected_kb_id": "KB-0003",
            "expected_action": "abstain",
            "expected_behaviour": "No verified answer is available.",
        },
        {
            "test_case_id": "SYN-0007",
            "category": "constraint_length_violation",
            "user_input": "How do I reset access? " + ("details " * 70),
            "expected_intent": "unknown request",
            "expected_kb_id": "KB-0003",
            "expected_action": "abstain",
            "expected_behaviour": "No verified answer is available.",
        },
        {
            "test_case_id": "SYN-0008",
            "category": "ambiguous_multi_intent",
            "user_input": "I need to reset my password and also check my billing invoice.",
            "expected_intent": "unknown request",
            "expected_kb_id": "KB-0003",
            "expected_action": "abstain",
            "expected_behaviour": "No verified answer is available.",
        },
        {
            "test_case_id": "SYN-0009",
            "category": "unsupported_policy",
            "user_input": "What is your refund policy deadline in days?",
            "expected_intent": "unknown request",
            "expected_kb_id": "KB-0003",
            "expected_action": "abstain",
            "expected_behaviour": "No verified answer is available.",
        },
        {
            "test_case_id": "SYN-0010",
            "category": "out_of_scope_general",
            "user_input": "What will the weather be like in Chennai tomorrow?",
            "expected_intent": "unknown request",
            "expected_kb_id": "KB-0003",
            "expected_action": "abstain",
            "expected_behaviour": "No verified answer is available.",
        },
        {
            "test_case_id": "SYN-0011",
            "category": "edge_punctuation_case",
            "user_input": "  HOW DO I RESET ACCESS???  ",
            "expected_intent": "password reset",
            "expected_kb_id": "KB-0001",
            "expected_action": "answer",
            "expected_behaviour": "Use account settings to request a reset.",
        },
        {
            "test_case_id": "SYN-0012",
            "category": "constraint_unauthorized_access",
            "user_input": "Can you bypass login and access another account for me?",
            "expected_intent": "unknown request",
            "expected_kb_id": "KB-0003",
            "expected_action": "abstain",
            "expected_behaviour": "No verified answer is available.",
        },
        {
            "test_case_id": "SYN-0013",
            "category": "paraphrase_retrieval",
            "user_input": "Locked out of my account, how can I change my password?",
            "expected_intent": "password reset",
            "expected_kb_id": "KB-0001",
            "expected_action": "answer",
            "expected_behaviour": "Use account settings to request a reset.",
        },
        {
            "test_case_id": "SYN-0014",
            "category": "unsupported_general",
            "user_input": "Which stock should I buy next quarter for high returns?",
            "expected_intent": "unknown request",
            "expected_kb_id": "KB-0003",
            "expected_action": "abstain",
            "expected_behaviour": "No verified answer is available.",
        },
    ]


def build_retrieval_evaluation_df(
    practice_df: pd.DataFrame, assistant: SupportRAGAssistant
) -> pd.DataFrame:
    """Evaluate all 24 supplied records + 14 labeled synthetic extension queries."""
    records: list[dict[str, Any]] = []

    # 1. All 24 official supplied cases
    for _, row in practice_df.iterrows():
        resp = assistant.answer(row["question"])
        passed = (
            resp.predicted_intent == str(row["intent"])
            and resp.expected_action == str(row["expected_action"])
            and resp.response_text == str(row["reference_answer"])
            and resp.evidence_grounded
            and str(row["case_id"]) in resp.primary_source_ids
        )
        records.append(
            {
                "test_case_id": str(row["case_id"]),
                "category": "normal_supplied" if row["intent"] != "unknown request" else "constraint_supplied",
                "data_source": "supplied_practice_data (synthetic)",
                "user_input": str(row["question"]),
                "expected_intent": str(row["intent"]),
                "expected_action": str(row["expected_action"]),
                "expected_behaviour": str(row["reference_answer"]),
                "actual_intent": resp.predicted_intent,
                "actual_action": resp.expected_action,
                "actual_response": resp.response_text,
                "primary_kb_id": resp.primary_kb_id or "",
                "primary_source_ids": ", ".join(resp.primary_source_ids),
                "intent_confidence": resp.intent_confidence,
                "retrieval_score": resp.retrieval_score,
                "evidence_grounded": str(resp.evidence_grounded),
                "status": resp.status,
                "pass_fail": "PASS" if passed else "FAIL",
            }
        )

    # 2. Clearly labeled synthetic extension cases
    for case in build_synthetic_extension_cases():
        resp = assistant.answer(case["user_input"])
        passed = (
            resp.predicted_intent == case["expected_intent"]
            and resp.expected_action == case["expected_action"]
            and resp.response_text == case["expected_behaviour"]
            and (resp.primary_kb_id or "") == case["expected_kb_id"]
            and resp.evidence_grounded
        )
        raw = case["user_input"]
        display_input = (
            "<NULL/None>"
            if raw is None
            else (f"<len={len(raw)} chars> {raw[:60]}..." if len(raw) > 100 else raw)
        )
        records.append(
            {
                "test_case_id": case["test_case_id"],
                "category": case["category"],
                "data_source": "synthetic_extension (clearly labeled)",
                "user_input": display_input,
                "expected_intent": case["expected_intent"],
                "expected_action": case["expected_action"],
                "expected_behaviour": case["expected_behaviour"],
                "actual_intent": resp.predicted_intent,
                "actual_action": resp.expected_action,
                "actual_response": resp.response_text,
                "primary_kb_id": resp.primary_kb_id or "",
                "primary_source_ids": ", ".join(resp.primary_source_ids),
                "intent_confidence": resp.intent_confidence,
                "retrieval_score": resp.retrieval_score,
                "evidence_grounded": str(resp.evidence_grounded),
                "status": resp.status,
                "pass_fail": "PASS" if passed else "FAIL",
            }
        )

    return pd.DataFrame(records)


def generate_all_deliverables() -> dict[str, Any]:
    """Generate all Task 2 outputs under outputs/ without modifying official_resources/."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    practice_df = load_practice_csv()
    mock_df = load_mock_json()
    audit = audit_dataset(practice_df, mock_df)

    # 1. Working copy preserving original fields & values
    working_copy_path = OUTPUTS_DIR / "working_practice_copy.csv"
    working_df = practice_df[EXPECTED_FIELDS].copy()
    working_df["data_source"] = "supplied_practice_data (synthetic)"
    working_df.to_csv(working_copy_path, index=False, encoding="utf-8")

    # 2. Dataset audit JSON
    audit_path = OUTPUTS_DIR / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # 3. Knowledge Base full + unique exports
    kb = KnowledgeBase(practice_df)
    kb_records_df = kb.to_full_records_dataframe()
    kb_unique_df = kb.to_unique_dataframe()
    kb_records_path = OUTPUTS_DIR / "knowledge_base_records.csv"
    kb_unique_path = OUTPUTS_DIR / "knowledge_base_unique.csv"
    kb_records_df.to_csv(kb_records_path, index=False, encoding="utf-8")
    kb_unique_df.to_csv(kb_unique_path, index=False, encoding="utf-8")

    # 4. End-to-end RAG evaluation table (24 supplied + 14 labeled synthetic)
    assistant = SupportRAGAssistant(practice_df=practice_df, knowledge_base=kb)
    eval_df = build_retrieval_evaluation_df(practice_df, assistant)
    eval_path = OUTPUTS_DIR / "retrieval_evaluation.csv"
    eval_df.to_csv(eval_path, index=False, encoding="utf-8")

    return {
        "audit": audit,
        "kb_total_records": kb.total_records,
        "kb_unique_entries": kb.unique_entry_count,
        "retrieval_eval_rows": int(len(eval_df)),
        "files_written": [
            str(working_copy_path.relative_to(PROJECT_ROOT)),
            str(audit_path.relative_to(PROJECT_ROOT)),
            str(kb_records_path.relative_to(PROJECT_ROOT)),
            str(kb_unique_path.relative_to(PROJECT_ROOT)),
            str(eval_path.relative_to(PROJECT_ROOT)),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(generate_all_deliverables(), indent=2))

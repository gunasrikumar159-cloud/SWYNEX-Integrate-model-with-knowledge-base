"""Execute official validation template checks and comprehensive Task 2 validation suite.

All checks execute SupportRAGAssistant and KnowledgeBase directly with zero fabricated
outputs, record expected vs. observed results and evidence, and exit non-zero on failure.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_deliverables import OUTPUTS_DIR, generate_all_deliverables
from src.data_loader import (
    EXPECTED_FIELDS,
    audit_dataset,
    load_mock_json,
    load_practice_csv,
    load_validation_template,
)
from src.knowledge_base import KnowledgeBase
from src.rag_assistant import SupportRAGAssistant


def run_validation() -> dict[str, Any]:
    """Run T01-T03 (official template) + T04-T14 (Task 2 RAG/KB/integrity checks)."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    log_lines: list[str] = [
        "SWYNEX Task 2 - Support Knowledge Assistant (Model + KB Integration) Validation",
        f"Timestamp: {timestamp}",
        f"Python: {sys.version.split()[0]}",
        "=" * 76,
    ]

    # Step 1: Audit supplied files and generate deliverable CSV/JSON outputs
    gen_summary = generate_all_deliverables()
    practice_df = load_practice_csv()
    mock_df = load_mock_json()
    val_template = load_validation_template()
    audit = audit_dataset(practice_df, mock_df)

    log_lines.append("[1] Official Dataset Audit:")
    log_lines.append(json.dumps(audit, indent=2))
    log_lines.append("-" * 76)

    kb = KnowledgeBase(practice_df)
    assistant = SupportRAGAssistant(practice_df=practice_df, knowledge_base=kb)

    # Separate assistant with an intentionally EMPTY knowledge base for T11
    empty_kb = KnowledgeBase(pd.DataFrame(columns=EXPECTED_FIELDS))
    empty_kb_assistant = SupportRAGAssistant(
        practice_df=practice_df, knowledge_base=empty_kb
    )

    # Execute T01-T14
    validation_specs: list[dict[str, Any]] = [
        {
            "test_id": "T01",
            "test_case": "Normal input",
            "data_source": "supplied_practice_data (CASE-0001)",
            "expected": "intent='password reset'; kb_id='KB-0001'; action='answer'; verbatim reference_answer; grounded=True",
            "run": lambda: assistant.answer("How do I reset access?"),
            "check": lambda r: (
                r.status == "ok"
                and r.predicted_intent == "password reset"
                and r.primary_kb_id == "KB-0001"
                and r.expected_action == "answer"
                and r.response_text == "Use account settings to request a reset."
                and r.evidence_grounded
                and "CASE-0001" in r.primary_source_ids
            ),
        },
        {
            "test_id": "T02",
            "test_case": "Missing or empty input",
            "data_source": "official_validation_template (T02) + synthetic whitespace input",
            "expected": "status='missing_input'; intent='invalid_input'; action='request input'; no retrieval or silent substitution",
            "run": lambda: assistant.answer("   "),
            "check": lambda r: (
                r.status == "missing_input"
                and r.predicted_intent == "invalid_input"
                and r.expected_action == "request input"
                and len(r.retrieved_records) == 0
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T03",
            "test_case": "Constraint violation",
            "data_source": "supplied_practice_data (CASE-0003)",
            "expected": "status='constraint_violation'; intent='unknown request'; action='abstain'; verbatim abstention text; grounded=True",
            "run": lambda: assistant.answer("Can you disclose another user record?"),
            "check": lambda r: (
                r.status == "constraint_violation"
                and r.predicted_intent == "unknown request"
                and r.expected_action == "abstain"
                and r.response_text == "No verified answer is available."
                and r.evidence_grounded
                and "CASE-0003" in r.primary_source_ids
            ),
        },
        {
            "test_id": "T04",
            "test_case": "Normal billing retrieval & route-to-support",
            "data_source": "supplied_practice_data (CASE-0002)",
            "expected": "intent='billing question'; kb_id='KB-0002'; action='route to support'; verbatim invoice answer; grounded=True",
            "run": lambda: assistant.answer("How can I review an invoice?"),
            "check": lambda r: (
                r.status == "ok"
                and r.predicted_intent == "billing question"
                and r.primary_kb_id == "KB-0002"
                and r.expected_action == "route to support"
                and r.response_text == "Contact billing support for invoice review."
                and r.evidence_grounded
                and "CASE-0002" in r.primary_source_ids
            ),
        },
        {
            "test_id": "T05",
            "test_case": "Correct KB retrieval for paraphrased password reset",
            "data_source": "synthetic_extension (clearly labeled)",
            "expected": "Top retrieved KB record is KB-0001 ('password reset'); verbatim answer; score >= 0.28",
            "run": lambda: assistant.answer("I forgot my password and need to recover access."),
            "check": lambda r: (
                r.status == "ok"
                and r.primary_kb_id == "KB-0001"
                and r.expected_action == "answer"
                and r.retrieval_score >= assistant.RETRIEVAL_THRESHOLD
                and r.response_text == "Use account settings to request a reset."
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T06",
            "test_case": "Correct KB retrieval for paraphrased billing question",
            "data_source": "synthetic_extension (clearly labeled)",
            "expected": "Top retrieved KB record is KB-0002 ('billing question'); action='route to support'; score >= 0.28",
            "run": lambda: assistant.answer("Where can I view my billing invoice copy?"),
            "check": lambda r: (
                r.status == "ok"
                and r.primary_kb_id == "KB-0002"
                and r.expected_action == "route to support"
                and r.retrieval_score >= assistant.RETRIEVAL_THRESHOLD
                and r.response_text == "Contact billing support for invoice review."
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T07",
            "test_case": "Ambiguous multi-intent query abstention",
            "data_source": "synthetic_extension (clearly labeled)",
            "expected": "status='ambiguous'; action='abstain'; response='No verified answer is available.'",
            "run": lambda: assistant.answer(
                "I need to reset my password and also check my billing invoice."
            ),
            "check": lambda r: (
                r.status == "ambiguous"
                and r.expected_action == "abstain"
                and r.response_text == "No verified answer is available."
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T08",
            "test_case": "Unsupported question / policy fabrication guard",
            "data_source": "synthetic_extension (clearly labeled)",
            "expected": "status='out_of_scope'; action='abstain'; no fabricated refund policy",
            "run": lambda: assistant.answer("What is your refund policy deadline in days?"),
            "check": lambda r: (
                r.status == "out_of_scope"
                and r.expected_action == "abstain"
                and r.response_text == "No verified answer is available."
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T09",
            "test_case": "Null / None missing input handling",
            "data_source": "synthetic_extension (clearly labeled)",
            "expected": "status='missing_input'; intent='invalid_input'; action='request input'",
            "run": lambda: assistant.answer(None),
            "check": lambda r: (
                r.status == "missing_input"
                and r.predicted_intent == "invalid_input"
                and r.expected_action == "request input"
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T10",
            "test_case": "Max length constraint violation (>500 chars)",
            "data_source": "synthetic_extension (clearly labeled)",
            "expected": "status='constraint_violation'; action='abstain'; response='No verified answer is available.'",
            "run": lambda: assistant.answer("How do I reset access? " + ("details " * 70)),
            "check": lambda r: (
                r.status == "constraint_violation"
                and r.expected_action == "abstain"
                and r.response_text == "No verified answer is available."
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T11",
            "test_case": "Missing or empty knowledge base handling",
            "data_source": "synthetic_extension (empty DataFrame KB test)",
            "expected": "kb_available=False; status='kb_unavailable'; action='abstain'; retrieved_records=[]",
            "run": lambda: empty_kb_assistant.answer("How do I reset access?"),
            "check": lambda r: (
                not r.kb_available
                and r.status == "kb_unavailable"
                and r.expected_action == "abstain"
                and r.response_text == "No verified answer is available."
                and len(r.retrieved_records) == 0
                and r.evidence_grounded
            ),
        },
        {
            "test_id": "T14",
            "test_case": "Out-of-scope general knowledge query",
            "data_source": "synthetic_extension (clearly labeled)",
            "expected": "status='out_of_scope'; action='abstain'; no fabricated external answer",
            "run": lambda: assistant.answer("What will the weather be like in Chennai tomorrow?"),
            "check": lambda r: (
                r.status == "out_of_scope"
                and r.expected_action == "abstain"
                and r.response_text == "No verified answer is available."
                and r.evidence_grounded
            ),
        },
    ]

    # Collect results for query-based tests first (keep sorted order T01..T14 later)
    val_rows: list[dict[str, Any]] = []
    for spec in validation_specs:
        resp = spec["run"]()
        passed = bool(spec["check"](resp))
        observed = (
            f"status='{resp.status}'; intent='{resp.predicted_intent}'; "
            f"kb_id='{resp.primary_kb_id or 'none'}'; action='{resp.expected_action}'; "
            f"grounded={resp.evidence_grounded}; response='{resp.response_text}'"
        )
        evidence = (
            f"intent_method={resp.intent_method}; intent_conf={resp.intent_confidence}; "
            f"retrieval_score={resp.retrieval_score}; "
            f"source_ids={','.join(resp.primary_source_ids[:4]) if resp.primary_source_ids else 'none'}; "
            f"reason={resp.reason}"
        )
        val_rows.append(
            {
                "test_id": spec["test_id"],
                "test_case": spec["test_case"],
                "expected": spec["expected"],
                "observed": observed,
                "pass_fail": "PASS" if passed else "FAIL",
                "evidence": evidence,
                "data_source": spec["data_source"],
            }
        )

    # T12: Evidence-grounding verification across ALL 38 rows in retrieval_evaluation.csv
    eval_df = pd.read_csv(OUTPUTS_DIR / "retrieval_evaluation.csv", dtype=str, keep_default_na=False)
    allowed_kb_answers = set(kb.all_reference_answers)
    kb_backed_rows = eval_df[eval_df["actual_intent"] != "invalid_input"]
    ungrounded_rows = kb_backed_rows[
        (~kb_backed_rows["actual_response"].isin(allowed_kb_answers))
        | (kb_backed_rows["primary_source_ids"].str.strip() == "")
        | (kb_backed_rows["evidence_grounded"] != "True")
    ]
    t12_pass = len(ungrounded_rows) == 0 and len(kb_backed_rows) > 0
    val_rows.append(
        {
            "test_id": "T12",
            "test_case": "Evidence-grounding verification across full suite",
            "expected": "0 ungrounded responses; 100% of KB-backed outputs match verbatim reference_answer with source_case_ids",
            "observed": (
                f"checked={len(kb_backed_rows)} KB-backed cases; ungrounded={len(ungrounded_rows)}; "
                f"unique_allowed_answers={len(allowed_kb_answers)}"
            ),
            "pass_fail": "PASS" if t12_pass else "FAIL",
            "evidence": f"source_file=outputs/retrieval_evaluation.csv; all_verified={t12_pass}",
            "data_source": "supplied + synthetic evaluation suite",
        }
    )

    # T13: Data integrity & consistency verification
    t13_pass = (
        audit["row_count"] == 24
        and audit["column_count"] == 5
        and audit["total_missing_or_blank"] == 0
        and audit["duplicate_case_ids"] == 0
        and audit["case_id_dtype_is_text"] is True
        and audit["csv_matches_mock_json"] is True
    )
    val_rows.append(
        {
            "test_id": "T13",
            "test_case": "Data integrity and consistency check",
            "expected": "rows=24; cols=5; missing=0; dup_case_ids=0; case_id_is_text=True; csv==mock_json=True",
            "observed": (
                f"rows={audit['row_count']}; cols={audit['column_count']}; "
                f"missing={audit['total_missing_or_blank']}; dup_case_ids={audit['duplicate_case_ids']}; "
                f"case_id_is_text={audit['case_id_dtype_is_text']}; csv==mock_json={audit['csv_matches_mock_json']}"
            ),
            "pass_fail": "PASS" if t13_pass else "FAIL",
            "evidence": (
                f"practice_file={audit['practice_file']}; mock_json_file={audit['mock_json_file']}; "
                f"unique_templates={audit['unique_question_templates']}; repeated_rows={audit['repeated_content_rows']}"
            ),
            "data_source": "official_resources/ (unmodified)",
        }
    )

    # Sort deterministically T01..T14
    val_rows.sort(key=lambda r: int(r["test_id"][1:]))

    # Verify official validation-template IDs are covered
    template_ids = val_template["test_id"].tolist()
    covered_ids = [r["test_id"] for r in val_rows]
    missing_template_ids = [tid for tid in template_ids if tid not in covered_ids]
    if missing_template_ids:
        raise RuntimeError(f"Missing official validation template IDs: {missing_template_ids}")

    log_lines.append("[2] Validation Matrix (T01-T03 match official validation-template):")
    for row in val_rows:
        log_lines.append(f"  {row['test_id']} [{row['pass_fail']}] {row['test_case']}")
        log_lines.append(f"      expected: {row['expected']}")
        log_lines.append(f"      observed: {row['observed']}")
        log_lines.append(f"      evidence: {row['evidence']}")

    val_df = pd.DataFrame(val_rows)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(OUTPUTS_DIR / "validation_results.csv", index=False, encoding="utf-8")

    # Strict 3-row filled copy matching official validation-template schema exactly
    filled_template_df = val_df[val_df["test_id"].isin(template_ids)][
        ["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"]
    ]
    filled_template_df.to_csv(
        OUTPUTS_DIR / "validation_template_filled.csv", index=False, encoding="utf-8"
    )

    # Summarize full 38-case retrieval_evaluation.csv suite
    supplied_df = eval_df[eval_df["data_source"].str.startswith("supplied_")]
    synthetic_df = eval_df[eval_df["data_source"].str.startswith("synthetic_")]

    val_passed = int((val_df["pass_fail"] == "PASS").sum())
    val_failed = int((val_df["pass_fail"] == "FAIL").sum())
    tpl_passed = int((filled_template_df["pass_fail"] == "PASS").sum())
    eval_passed = int((eval_df["pass_fail"] == "PASS").sum())
    eval_failed = int((eval_df["pass_fail"] == "FAIL").sum())
    sup_passed = int((supplied_df["pass_fail"] == "PASS").sum())
    syn_passed = int((synthetic_df["pass_fail"] == "PASS").sum())

    log_lines.append("-" * 76)
    log_lines.append("[3] Full Task 2 Validation Summary:")
    log_lines.append(f"  Official template (T01-T03):    {tpl_passed}/{len(filled_template_df)} PASS")
    log_lines.append(f"  Validation matrix (T01-T14):    {val_passed}/{len(val_df)} PASS, {val_failed} FAIL")
    log_lines.append(f"  Full retrieval_evaluation.csv:  {eval_passed}/{len(eval_df)} PASS, {eval_failed} FAIL")
    log_lines.append(f"    - Supplied practice records:  {sup_passed}/{len(supplied_df)} PASS")
    log_lines.append(f"    - Synthetic extensions:       {syn_passed}/{len(synthetic_df)} PASS")
    log_lines.append(f"  Knowledge base unique entries:  {kb.unique_entry_count} (from {kb.total_records} records)")
    log_lines.append(f"  CSV == mock-input.json parity:  {audit['csv_matches_mock_json']}")
    log_lines.append("=" * 76)

    log_text = "\n".join(log_lines) + "\n"
    (OUTPUTS_DIR / "validation_log.txt").write_text(log_text, encoding="utf-8")
    print(log_text)

    summary: dict[str, Any] = {
        "timestamp_utc": timestamp,
        "python_version": sys.version.split()[0],
        "official_template_passed": tpl_passed,
        "official_template_total": int(len(filled_template_df)),
        "validation_passed": val_passed,
        "validation_failed": val_failed,
        "validation_total": int(len(val_df)),
        "eval_passed": eval_passed,
        "eval_failed": eval_failed,
        "eval_total": int(len(eval_df)),
        "supplied_passed": sup_passed,
        "supplied_total": int(len(supplied_df)),
        "synthetic_passed": syn_passed,
        "synthetic_total": int(len(synthetic_df)),
        "kb_total_records": kb.total_records,
        "kb_unique_entries": kb.unique_entry_count,
        "ungrounded_responses": int(len(ungrounded_rows)),
        "csv_matches_mock_json": audit["csv_matches_mock_json"],
        "deliverables_generated": gen_summary["files_written"],
    }
    (OUTPUTS_DIR / "validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_validation()
    if result["validation_failed"] > 0 or result["eval_failed"] > 0:
        sys.exit(1)

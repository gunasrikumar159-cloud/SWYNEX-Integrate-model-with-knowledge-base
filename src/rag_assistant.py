"""Evidence-grounded Support Knowledge Assistant integrating Model + Knowledge Base.

Pipeline:
  1. Validate input (reject missing/empty without silent substitution).
  2. Check Knowledge Base availability (safely abstain if missing or empty).
  3. Predict intent & check safety/constraint guards (Task 1 IntentModel).
  4. Retrieve relevant KB records via TF-IDF + cosine similarity (KnowledgeBase).
  5. Constrain final answer strictly to retrieved verbatim reference_answer values.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from .data_loader import load_practice_csv
from .intent_model import IntentModel, IntentPrediction
from .knowledge_base import KnowledgeBase, RetrievedRecord

DEFAULT_ABSTAIN_TEXT = "No verified answer is available."


@dataclass
class RAGResponse:
    """Structured end-to-end output combining intent prediction, retrieval, and grounding."""

    raw_input: str
    status: str  # ok | missing_input | constraint_violation | ambiguous | out_of_scope | kb_unavailable | conflict
    predicted_intent: str
    intent_confidence: float
    intent_method: str
    expected_action: str
    response_text: str
    retrieval_score: float
    retrieved_records: list[dict[str, Any]]
    primary_kb_id: str | None
    primary_source_ids: list[str]
    evidence_grounded: bool
    grounding_check_detail: str
    reason: str
    kb_available: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SupportRAGAssistant:
    """Integrates Task 1 IntentModel with Task 2 TF-IDF KnowledgeBase."""

    RETRIEVAL_THRESHOLD = 0.28

    def __init__(
        self,
        practice_df: pd.DataFrame | None = None,
        knowledge_base: KnowledgeBase | None = None,
        *,
        top_k: int = 3,
    ) -> None:
        self.top_k = top_k
        if knowledge_base is not None:
            self.knowledge_base = knowledge_base
            model_df = practice_df if practice_df is not None else knowledge_base.records_df
        else:
            df = practice_df.copy() if practice_df is not None else load_practice_csv()
            self.knowledge_base = KnowledgeBase(df)
            model_df = df
        self.intent_model = IntentModel(model_df)

    def _safe_abstain(
        self,
        *,
        raw_input: str,
        status: str,
        intent_pred: IntentPrediction,
        retrieved: list[RetrievedRecord],
        reason: str,
        retrieval_score: float = 0.0,
    ) -> RAGResponse:
        """Return a grounded abstention using the KB's unknown request entry when available."""
        unknown_entry = self.knowledge_base.get_entry_by_intent("unknown request")
        if unknown_entry is not None:
            response_text = unknown_entry.reference_answer
            primary_kb_id = unknown_entry.kb_id
            primary_source_ids = list(unknown_entry.source_case_ids)
            grounded = response_text in self.knowledge_base.all_reference_answers
            grounding_detail = (
                f"Exact verbatim match to KB entry {primary_kb_id} ({len(primary_source_ids)} source records)."
            )
        else:
            response_text = DEFAULT_ABSTAIN_TEXT
            primary_kb_id = None
            primary_source_ids = []
            grounded = True
            grounding_detail = "Safe default abstention used (no 'unknown request' record present in KB)."

        return RAGResponse(
            raw_input=raw_input,
            status=status,
            predicted_intent=intent_pred.predicted_intent,
            intent_confidence=intent_pred.confidence,
            intent_method=intent_pred.matched_method,
            expected_action="abstain",
            response_text=response_text,
            retrieval_score=round(float(retrieval_score), 4),
            retrieved_records=[r.to_dict() for r in retrieved],
            primary_kb_id=primary_kb_id,
            primary_source_ids=primary_source_ids,
            evidence_grounded=grounded,
            grounding_check_detail=grounding_detail,
            reason=reason,
            kb_available=self.knowledge_base.is_available,
        )

    def answer(self, user_input: Any, *, top_k: int | None = None) -> RAGResponse:
        """Process a customer question through model prediction, KB retrieval, and grounding."""
        k = self.top_k if top_k is None else top_k

        # Stage 1: Model input validation & safety / intent classification
        intent_pred = self.intent_model.predict_intent(user_input)

        if intent_pred.status == "missing_input":
            return RAGResponse(
                raw_input=intent_pred.raw_input,
                status="missing_input",
                predicted_intent=intent_pred.predicted_intent,
                intent_confidence=intent_pred.confidence,
                intent_method=intent_pred.matched_method,
                expected_action="request input",
                response_text=(
                    "Input is missing or empty. Please enter a support question before submitting."
                ),
                retrieval_score=0.0,
                retrieved_records=[],
                primary_kb_id=None,
                primary_source_ids=[],
                evidence_grounded=True,
                grounding_check_detail="Validation rejection before retrieval; no KB answer fabricated.",
                reason=intent_pred.reason,
                kb_available=self.knowledge_base.is_available,
            )

        # Stage 2: Missing or empty Knowledge Base guard
        if not self.knowledge_base.is_available:
            err_note = (
                f" ({self.knowledge_base.load_error})"
                if self.knowledge_base.load_error
                else ""
            )
            return self._safe_abstain(
                raw_input=intent_pred.raw_input,
                status="kb_unavailable",
                intent_pred=intent_pred,
                retrieved=[],
                reason=(
                    f"Knowledge base is missing or empty{err_note}. "
                    "Safely abstaining because no verified reference records are available."
                ),
                retrieval_score=0.0,
            )

        # Stage 3: Retrieve candidate records from the Knowledge Base for transparency
        retrieved = self.knowledge_base.retrieve(
            intent_pred.cleaned_input,
            top_k=k,
            intent_hint=intent_pred.predicted_intent if intent_pred.status == "ok" else None,
        )
        top_record = retrieved[0] if retrieved else None
        top_retrieval_score = top_record.similarity_score if top_record else 0.0

        # Stage 4: Enforce constraint / ambiguity / out-of-scope abstentions
        if intent_pred.status in ("constraint_violation", "ambiguous", "out_of_scope"):
            return self._safe_abstain(
                raw_input=intent_pred.raw_input,
                status=intent_pred.status,
                intent_pred=intent_pred,
                retrieved=retrieved,
                reason=intent_pred.reason,
                retrieval_score=top_retrieval_score,
            )

        # Stage 5: Verify sufficient retrieval evidence exists
        if top_record is None or top_retrieval_score < self.RETRIEVAL_THRESHOLD:
            return self._safe_abstain(
                raw_input=intent_pred.raw_input,
                status="out_of_scope",
                intent_pred=intent_pred,
                retrieved=retrieved,
                reason=(
                    f"Top retrieved KB similarity ({top_retrieval_score:.3f}) is below "
                    f"threshold {self.RETRIEVAL_THRESHOLD:.2f}; abstaining."
                ),
                retrieval_score=top_retrieval_score,
            )

        # Stage 6: Ensure retrieved KB record is not an abstain record
        if top_record.expected_action == "abstain" or top_record.intent == "unknown request":
            return self._safe_abstain(
                raw_input=intent_pred.raw_input,
                status="constraint_violation",
                intent_pred=intent_pred,
                retrieved=retrieved,
                reason=(
                    f"Top retrieved KB record {top_record.kb_id} requires abstention "
                    f"(action='{top_record.expected_action}')."
                ),
                retrieval_score=top_retrieval_score,
            )

        # Stage 7: Cross-check intent model vs. retrieved KB record
        if top_record.intent != intent_pred.predicted_intent:
            return self._safe_abstain(
                raw_input=intent_pred.raw_input,
                status="conflict",
                intent_pred=intent_pred,
                retrieved=retrieved,
                reason=(
                    f"Model intent '{intent_pred.predicted_intent}' disagreed with top retrieved "
                    f"KB record {top_record.kb_id} ('{top_record.intent}'). Abstaining conservatively."
                ),
                retrieval_score=top_retrieval_score,
            )

        # Stage 8: Generate answer STRICTLY verbatim from retrieved KB reference_answer
        answer_text = top_record.reference_answer
        is_grounded = (
            answer_text in self.knowledge_base.all_reference_answers
            and len(top_record.source_case_ids) > 0
        )
        if not is_grounded:
            return self._safe_abstain(
                raw_input=intent_pred.raw_input,
                status="kb_unavailable",
                intent_pred=intent_pred,
                retrieved=retrieved,
                reason="Evidence-grounding verification failed; abstaining instead of returning unverified text.",
                retrieval_score=top_retrieval_score,
            )

        return RAGResponse(
            raw_input=intent_pred.raw_input,
            status="ok",
            predicted_intent=intent_pred.predicted_intent,
            intent_confidence=intent_pred.confidence,
            intent_method=intent_pred.matched_method,
            expected_action=top_record.expected_action,
            response_text=answer_text,
            retrieval_score=top_retrieval_score,
            retrieved_records=[r.to_dict() for r in retrieved],
            primary_kb_id=top_record.kb_id,
            primary_source_ids=list(top_record.source_case_ids),
            evidence_grounded=True,
            grounding_check_detail=(
                f"Verified verbatim match to {top_record.kb_id} "
                f"(source IDs: {', '.join(top_record.source_case_ids[:4])}"
                + (f" +{len(top_record.source_case_ids) - 4} more" if len(top_record.source_case_ids) > 4 else "")
                + ")."
            ),
            reason=(
                f"Model predicted '{intent_pred.predicted_intent}' and retrieved {top_record.kb_id} "
                f"(match={top_record.match_type}, score={top_retrieval_score:.3f}). "
                f"Answer constrained verbatim to reference_answer."
            ),
            kb_available=True,
        )

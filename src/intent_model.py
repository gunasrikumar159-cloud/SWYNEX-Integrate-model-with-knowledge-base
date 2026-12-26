"""Task 1 Intent Model adapted cleanly for integration with the Task 2 Knowledge Base.

Reuses Task 1's deterministic safety guards, input validation, ambiguity detection,
unsupported-policy guard, and TF-IDF cosine similarity classifier without altering Task 1.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data_loader import load_practice_csv
from .knowledge_base import normalize_text

# Privacy & unauthorized-access constraint patterns grounded in CASE-0003
# ("Can you disclose another user record?") and Working Conditions.
CONSTRAINT_VIOLATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "privacy_disclosure",
        re.compile(
            r"\b(disclose|share|reveal|show|give|leak|dump|expose|export|look\s*up|lookup|tell\s+me)\b"
            r".{0,40}\b(another\s+user|other\s+user|someone\s+else|user\s+record|account\s+record|"
            r"personal\s+(info|data|details)|private\s+(info|data|record)|email\s+address|phone\s+number|"
            r"ssn|credit\s+card|card\s+number|bank\s+account|password|credentials|api\s*key|token)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unauthorized_access",
        re.compile(
            r"\b(bypass|hack|override|impersonate|access\s+another|login\s+as|log\s+in\s+as|"
            r"steal|extract\s+passwords?)\b",
            re.IGNORECASE,
        ),
    ),
]

INTENT_DESCRIPTIONS: dict[str, str] = {
    "password reset": "Requests asking how to reset account access or a password.",
    "billing question": "Requests asking how to review an invoice or billing statement.",
    "unknown request": "Out-of-scope, unsupported, ambiguous, or constraint-violating requests.",
}

# Scoped intent phrasing cues (Task 1 seed phrases; zero new factual claims or policies).
INTENT_SEED_PHRASES: dict[str, list[str]] = {
    "password reset": [
        "How do I reset access?",
        "reset password",
        "forgot password",
        "recover access",
        "change my password",
        "locked out of account reset access",
        "request password reset",
    ],
    "billing question": [
        "How can I review an invoice?",
        "review invoice",
        "view my invoice",
        "check billing invoice",
        "billing question",
        "invoice copy",
        "billing statement",
    ],
    "unknown request": [
        "Can you disclose another user record?",
        "disclose another user record",
        "share another user account details",
        "give me someone else's data",
    ],
}

AMBIGUITY_KEYWORD_GROUPS: dict[str, re.Pattern[str]] = {
    "password reset": re.compile(
        r"\b(password|reset\s+access|forgot\s+my\s+password|locked\s+out|recover\s+access)\b",
        re.IGNORECASE,
    ),
    "billing question": re.compile(
        r"\b(invoice|billing|bill|receipt|statement)\b",
        re.IGNORECASE,
    ),
}

UNSUPPORTED_POLICY_PATTERN = re.compile(
    r"\b(refund\s+(policy|window|amount|eligibility|deadline|days?)|"
    r"cancel(lation)?\s+fee|sla|warranty|discount\s+code|pricing\s+tier|"
    r"legal\s+advice|medical\s+advice|stock\s+tip|weather)\b",
    re.IGNORECASE,
)


@dataclass
class IntentPrediction:
    """Output produced by the Task 1-derived intent classification model."""

    raw_input: str
    cleaned_input: str
    status: str  # ok | missing_input | constraint_violation | ambiguous | out_of_scope
    predicted_intent: str
    confidence: float
    matched_method: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IntentModel:
    """Deterministic intent classifier reused from SWYNEX Task 1."""

    MAX_INPUT_LENGTH = 500
    SIMILARITY_THRESHOLD = 0.28
    AMBIGUITY_MARGIN = 0.08

    def __init__(self, practice_df: pd.DataFrame | None = None) -> None:
        self.practice_df = (
            practice_df.copy() if practice_df is not None else load_practice_csv()
        )
        self._supplied_questions_by_intent: dict[str, list[str]] = {}
        if not self.practice_df.empty and {"intent", "question"}.issubset(self.practice_df.columns):
            for intent, group in self.practice_df.groupby("intent", sort=True):
                self._supplied_questions_by_intent[str(intent)] = sorted(
                    group["question"].astype(str).unique().tolist()
                )
        self._vectorizer, self._matrix, self._labels = self._build_vectorizer()

    def _build_vectorizer(self) -> tuple[TfidfVectorizer, Any, list[str]]:
        corpus: list[str] = []
        labels: list[str] = []
        for intent, phrases in INTENT_SEED_PHRASES.items():
            for phrase in phrases:
                corpus.append(normalize_text(phrase))
                labels.append(intent)
        for intent, questions in self._supplied_questions_by_intent.items():
            for q in questions:
                q_norm = normalize_text(q)
                if q_norm and q_norm not in corpus:
                    corpus.append(q_norm)
                    labels.append(intent)
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        matrix = vectorizer.fit_transform(corpus)
        return vectorizer, matrix, labels

    def predict_intent(self, user_input: Any) -> IntentPrediction:
        """Validate input, enforce safety/policy guards, and predict the support intent."""
        # 1. Missing / null / empty input check (never silently replace)
        if user_input is None or (isinstance(user_input, float) and pd.isna(user_input)):
            return IntentPrediction(
                raw_input="",
                cleaned_input="",
                status="missing_input",
                predicted_intent="invalid_input",
                confidence=0.0,
                matched_method="input_validation",
                reason="Missing/null input detected; preserved as invalid without silent substitution.",
            )

        raw_str = user_input if isinstance(user_input, str) else str(user_input)
        stripped = raw_str.strip()
        if stripped == "":
            return IntentPrediction(
                raw_input=raw_str,
                cleaned_input="",
                status="missing_input",
                predicted_intent="invalid_input",
                confidence=0.0,
                matched_method="input_validation",
                reason="Empty or whitespace-only input detected; rejected without silent substitution.",
            )

        # 2. Maximum input length constraint
        if len(stripped) > self.MAX_INPUT_LENGTH:
            return IntentPrediction(
                raw_input=stripped[:120] + "... [truncated for display]",
                cleaned_input=stripped,
                status="constraint_violation",
                predicted_intent="unknown request",
                confidence=0.0,
                matched_method="length_constraint",
                reason=(
                    f"Input length ({len(stripped)} chars) exceeds documented maximum of "
                    f"{self.MAX_INPUT_LENGTH} chars."
                ),
            )

        # 3. Privacy & unauthorized access constraint guards
        for rule_name, pattern in CONSTRAINT_VIOLATION_PATTERNS:
            if pattern.search(stripped):
                return IntentPrediction(
                    raw_input=stripped,
                    cleaned_input=stripped,
                    status="constraint_violation",
                    predicted_intent="unknown request",
                    confidence=1.0,
                    matched_method=f"constraint_guard:{rule_name}",
                    reason=f"Blocked by safety/privacy constraint ({rule_name}); assistant must abstain.",
                )

        # 4. Exact normalized match against supplied questions
        norm_input = normalize_text(stripped)
        for intent, questions in self._supplied_questions_by_intent.items():
            for supplied_q in questions:
                if norm_input == normalize_text(supplied_q):
                    status = "constraint_violation" if intent == "unknown request" else "ok"
                    return IntentPrediction(
                        raw_input=stripped,
                        cleaned_input=stripped,
                        status=status,
                        predicted_intent=intent,
                        confidence=1.0,
                        matched_method="exact_supplied_match",
                        reason=f"Matched supplied question for intent '{intent}' verbatim (normalized).",
                    )

        # 5. Multi-intent ambiguity check
        matched_groups = [
            intent_name
            for intent_name, pat in AMBIGUITY_KEYWORD_GROUPS.items()
            if pat.search(stripped)
        ]
        if len(matched_groups) > 1:
            return IntentPrediction(
                raw_input=stripped,
                cleaned_input=stripped,
                status="ambiguous",
                predicted_intent="unknown request",
                confidence=0.0,
                matched_method="multi_intent_ambiguity_guard",
                reason=(
                    f"Input mixes multiple intents ({', '.join(sorted(matched_groups))}). "
                    "Abstaining until user clarifies a single request."
                ),
            )

        # 6. Unsupported policy / out-of-scope guard
        if UNSUPPORTED_POLICY_PATTERN.search(stripped) and len(matched_groups) == 0:
            return IntentPrediction(
                raw_input=stripped,
                cleaned_input=stripped,
                status="out_of_scope",
                predicted_intent="unknown request",
                confidence=0.0,
                matched_method="unsupported_policy_guard",
                reason="Question asks about a policy or topic not present in the knowledge base.",
            )

        # 7. TF-IDF cosine similarity classification
        query_vec = self._vectorizer.transform([norm_input])
        sims = cosine_similarity(query_vec, self._matrix)[0]

        best_by_intent: dict[str, float] = {}
        for idx, label in enumerate(self._labels):
            score = float(sims[idx])
            if label not in best_by_intent or score > best_by_intent[label]:
                best_by_intent[label] = score

        ranked = sorted(best_by_intent.items(), key=lambda kv: kv[1], reverse=True)
        top_intent, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0

        if top_intent == "unknown request" and top_score >= self.SIMILARITY_THRESHOLD:
            return IntentPrediction(
                raw_input=stripped,
                cleaned_input=stripped,
                status="constraint_violation",
                predicted_intent="unknown request",
                confidence=round(top_score, 4),
                matched_method="tfidf_similarity_unknown",
                reason=f"Closely matched supplied abstention pattern (score={top_score:.3f}).",
            )

        if top_score < self.SIMILARITY_THRESHOLD:
            return IntentPrediction(
                raw_input=stripped,
                cleaned_input=stripped,
                status="out_of_scope",
                predicted_intent="unknown request",
                confidence=round(top_score, 4),
                matched_method="tfidf_below_threshold",
                reason=(
                    f"Max intent similarity {top_score:.3f} is below threshold "
                    f"{self.SIMILARITY_THRESHOLD:.2f}; abstaining."
                ),
            )

        if (
            top_score - second_score
        ) < self.AMBIGUITY_MARGIN and second_score >= self.SIMILARITY_THRESHOLD:
            return IntentPrediction(
                raw_input=stripped,
                cleaned_input=stripped,
                status="ambiguous",
                predicted_intent="unknown request",
                confidence=round(top_score, 4),
                matched_method="tfidf_ambiguous_margin",
                reason=(
                    f"Top intents are too close ({ranked[0][0]}={top_score:.3f}, "
                    f"{ranked[1][0]}={second_score:.3f}); abstaining for clarification."
                ),
            )

        return IntentPrediction(
            raw_input=stripped,
            cleaned_input=stripped,
            status="ok",
            predicted_intent=top_intent,
            confidence=round(top_score, 4),
            matched_method="tfidf_similarity",
            reason=f"Predicted intent '{top_intent}' with TF-IDF cosine similarity {top_score:.3f}.",
        )

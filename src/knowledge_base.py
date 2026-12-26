"""TF-IDF + Cosine Similarity Knowledge Base for SWYNEX Task 2.

Indexes supplied practice records without modifying their original content or
fabricating new policy answers. Supports safe handling of missing or empty KBs.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data_loader import EXPECTED_FIELDS, load_practice_csv

# Retrieval phrasing cues scoped strictly to the supplied intents.
# NOTE: These cues ONLY assist matching paraphrased user questions to supplied KB entries.
# They do NOT introduce new factual claims, rules, or company policies.
SYNTHETIC_RETRIEVAL_CUES: dict[str, list[str]] = {
    "password reset": [
        "reset password",
        "forgot password",
        "recover access",
        "change my password",
        "locked out of account",
        "request a reset",
    ],
    "billing question": [
        "review invoice",
        "view my invoice",
        "check billing invoice",
        "invoice copy",
        "billing statement",
        "billing question",
    ],
    "unknown request": [
        "disclose another user record",
        "share another user account details",
        "give me someone else data",
    ],
}


def normalize_text(text: str) -> str:
    """Normalize text for deterministic matching while preserving tokens."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s?]", " ", text.lower())).strip()


@dataclass
class KBEntry:
    """Canonical deduplicated knowledge-base entry linked to all source case_ids."""

    kb_id: str
    intent: str
    question: str
    reference_answer: str
    expected_action: str
    source_case_ids: list[str]
    record_count: int
    data_source: str = "supplied_practice_data (synthetic)"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RetrievedRecord:
    """Single knowledge-base retrieval result with similarity score and lineage."""

    rank: int
    kb_id: str
    intent: str
    question: str
    reference_answer: str
    expected_action: str
    source_case_ids: list[str]
    record_count: int
    similarity_score: float
    match_type: str  # exact_question | tfidf_cosine
    data_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KnowledgeBase:
    """Retrieval-backed knowledge base powered by TF-IDF and cosine similarity."""

    def __init__(
        self,
        records_df: pd.DataFrame | None = None,
        *,
        include_synthetic_cues: bool = True,
    ) -> None:
        self.include_synthetic_cues = include_synthetic_cues
        self.load_error: str | None = None

        if records_df is None:
            try:
                self.records_df = load_practice_csv().copy()
            except Exception as exc:  # Graceful handling when KB file is missing/corrupt
                self.records_df = pd.DataFrame(columns=EXPECTED_FIELDS)
                self.load_error = str(exc)
        else:
            missing_cols = [c for c in EXPECTED_FIELDS if c not in records_df.columns]
            if missing_cols:
                self.records_df = pd.DataFrame(columns=EXPECTED_FIELDS)
                self.load_error = f"Knowledge base missing required columns: {missing_cols}"
            else:
                self.records_df = records_df[EXPECTED_FIELDS].copy()

        self.entries: list[KBEntry] = self._build_canonical_entries()
        self.all_reference_answers: set[str] = {
            e.reference_answer for e in self.entries if e.reference_answer.strip() != ""
        }
        self._vectorizer, self._matrix, self._doc_entry_indices = self._build_index()

    @property
    def is_available(self) -> bool:
        """True when the knowledge base loaded cleanly and holds at least one entry."""
        return self.load_error is None and len(self.entries) > 0

    @property
    def total_records(self) -> int:
        return int(len(self.records_df))

    @property
    def unique_entry_count(self) -> int:
        return int(len(self.entries))

    def _build_canonical_entries(self) -> list[KBEntry]:
        """Deduplicate identical supplied templates while keeping all source case_ids."""
        if self.records_df.empty:
            return []

        grouped: dict[tuple[str, str, str, str], list[str]] = {}
        for _, row in self.records_df.iterrows():
            key = (
                str(row["intent"]),
                str(row["question"]),
                str(row["reference_answer"]),
                str(row["expected_action"]),
            )
            grouped.setdefault(key, []).append(str(row["case_id"]))

        entries: list[KBEntry] = []
        for idx, ((intent, question, ref_answer, action), case_ids) in enumerate(
            grouped.items(), start=1
        ):
            entries.append(
                KBEntry(
                    kb_id=f"KB-{idx:04d}",
                    intent=intent,
                    question=question,
                    reference_answer=ref_answer,
                    expected_action=action,
                    source_case_ids=case_ids,
                    record_count=len(case_ids),
                    data_source="supplied_practice_data (synthetic)",
                )
            )
        return entries

    def _build_index(self) -> tuple[TfidfVectorizer | None, Any, list[int]]:
        """Build TF-IDF index over unique KB entries (and optional phrasing cues)."""
        if not self.entries:
            return None, None, []

        corpus: list[str] = []
        doc_entry_indices: list[int] = []
        for entry_idx, entry in enumerate(self.entries):
            # Primary document: supplied question + intent label
            primary_text = normalize_text(f"{entry.question} {entry.intent}")
            corpus.append(primary_text)
            doc_entry_indices.append(entry_idx)

            # Secondary question-only document so exact questions score cleanly
            q_only = normalize_text(entry.question)
            if q_only and q_only != primary_text:
                corpus.append(q_only)
                doc_entry_indices.append(entry_idx)

            # Optional scoped retrieval cues (do not alter stored reference_answer)
            if self.include_synthetic_cues:
                for cue in SYNTHETIC_RETRIEVAL_CUES.get(entry.intent, []):
                    cue_norm = normalize_text(cue)
                    if cue_norm:
                        corpus.append(cue_norm)
                        doc_entry_indices.append(entry_idx)

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        matrix = vectorizer.fit_transform(corpus)
        return vectorizer, matrix, doc_entry_indices

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        intent_hint: str | None = None,
    ) -> list[RetrievedRecord]:
        """Retrieve top-k distinct KB entries ordered by cosine similarity.

        Exact normalized matches to a supplied question are scored 1.0.
        Returns an empty list when KB is empty/unavailable or query is blank.
        """
        if not self.is_available or self._vectorizer is None or self._matrix is None:
            return []

        norm_query = normalize_text(query)
        if not norm_query:
            return []

        query_vec = self._vectorizer.transform([norm_query])
        raw_sims = cosine_similarity(query_vec, self._matrix)[0]

        best_score_by_entry: dict[int, float] = {}
        for doc_idx, entry_idx in enumerate(self._doc_entry_indices):
            score = float(raw_sims[doc_idx])
            if entry_idx not in best_score_by_entry or score > best_score_by_entry[entry_idx]:
                best_score_by_entry[entry_idx] = score

        scored: list[tuple[float, str, KBEntry]] = []
        for entry_idx, entry in enumerate(self.entries):
            if norm_query == normalize_text(entry.question):
                score = 1.0
                match_type = "exact_question"
            else:
                score = best_score_by_entry.get(entry_idx, 0.0)
                match_type = "tfidf_cosine"
            scored.append((score, match_type, entry))

        # Sort by similarity descending; break ties preferring the model's predicted intent.
        scored.sort(
            key=lambda item: (
                round(item[0], 6),
                1 if (intent_hint and item[2].intent == intent_hint) else 0,
                -int(item[2].kb_id.split("-")[1]),
            ),
            reverse=True,
        )

        results: list[RetrievedRecord] = []
        for rank, (score, match_type, entry) in enumerate(scored[: max(1, top_k)], start=1):
            results.append(
                RetrievedRecord(
                    rank=rank,
                    kb_id=entry.kb_id,
                    intent=entry.intent,
                    question=entry.question,
                    reference_answer=entry.reference_answer,
                    expected_action=entry.expected_action,
                    source_case_ids=list(entry.source_case_ids),
                    record_count=entry.record_count,
                    similarity_score=round(float(score), 4),
                    match_type=match_type,
                    data_source=entry.data_source,
                )
            )
        return results

    def get_entry_by_intent(self, intent: str) -> KBEntry | None:
        """Return the first canonical KB entry matching an intent label, if present."""
        for entry in self.entries:
            if entry.intent == intent:
                return entry
        return None

    def to_unique_dataframe(self) -> pd.DataFrame:
        """Return deduplicated KB entries with aggregated source_case_ids."""
        rows = [
            {
                "kb_id": e.kb_id,
                "intent": e.intent,
                "question": e.question,
                "reference_answer": e.reference_answer,
                "expected_action": e.expected_action,
                "record_count": e.record_count,
                "source_case_ids": ", ".join(e.source_case_ids),
                "data_source": e.data_source,
            }
            for e in self.entries
        ]
        return pd.DataFrame(rows)

    def to_full_records_dataframe(self) -> pd.DataFrame:
        """Return all original supplied records mapped to their canonical kb_id."""
        if self.records_df.empty:
            return pd.DataFrame(columns=["kb_id"] + EXPECTED_FIELDS + ["data_source"])

        key_to_kbid = {
            (e.intent, e.question, e.reference_answer, e.expected_action): e.kb_id
            for e in self.entries
        }
        df = self.records_df[EXPECTED_FIELDS].copy()
        df.insert(
            0,
            "kb_id",
            df.apply(
                lambda r: key_to_kbid.get(
                    (
                        str(r["intent"]),
                        str(r["question"]),
                        str(r["reference_answer"]),
                        str(r["expected_action"]),
                    ),
                    "UNMAPPED",
                ),
                axis=1,
            ),
        )
        df["data_source"] = "supplied_practice_data (synthetic)"
        return df

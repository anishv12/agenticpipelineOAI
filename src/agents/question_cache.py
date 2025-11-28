from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Set

from src.data.transcript_store import TranscriptRecord


@dataclass
class CachedContext:
    """Represents cached context for an ongoing question + follow-ups."""

    root_question: str
    last_question: str
    chunks: List[str] = field(default_factory=list)
    reasoning: List[str] = field(default_factory=list)
    answers: List[str] = field(default_factory=list)
    follow_up_count: int = 0


class QuestionCache:
    """Simple cache that stores context for the latest question and follow-ups."""

    def __init__(self, follow_up_limit: int = 5) -> None:
        self.follow_up_limit = follow_up_limit
        self._context: Optional[CachedContext] = None
        self._root_tokens: Set[str] = set()
        self._stopwords: Set[str] = {
            "the",
            "a",
            "an",
            "why",
            "what",
            "how",
            "when",
            "where",
            "who",
            "did",
            "does",
            "is",
            "are",
            "in",
            "on",
            "for",
            "to",
            "of",
            "and",
            "or",
            "with",
            "it",
            "this",
            "that",
        }

    def has_context(self) -> bool:
        return self._context is not None and bool(self._context.chunks)

    def should_use_cache(self, query: str) -> bool:
        """Determine if the current query appears to be a follow-up."""
        if not self._context:
            return False
        if self._context.follow_up_count >= self.follow_up_limit:
            return False
        tokens = self._tokenize(query)
        if not tokens:
            return False
        overlap = len(tokens & self._root_tokens)
        follow_up_keywords = {
            "follow",
            "follow-up",
            "followup",
            "same",
            "again",
            "that",
            "those",
            "previous",
            "continue",
            "more",
            "details",
        }
        keyword_hit = any(word in query.lower() for word in follow_up_keywords)
        short_query = len(tokens) <= 6
        return overlap > 0 or keyword_hit or short_query

    def start_session(self, question: str, chunks: List[str], reasoning: List[str], answer: str) -> None:
        """Begin a new cached session for a fresh root question."""
        self._context = CachedContext(
            root_question=question,
            last_question=question,
            chunks=list(chunks),
            reasoning=list(reasoning),
            answers=[answer],
            follow_up_count=0,
        )
        self._root_tokens = self._tokenize(question)

    def extend_session(self, question: str, chunks: List[str], reasoning: List[str], answer: str) -> None:
        """Append additional context for a follow-up question."""
        if not self._context:
            self.start_session(question, chunks, reasoning, answer)
            return
        self._context.last_question = question
        dedup_chunks = self._dedup(self._context.chunks, chunks)
        self._context.chunks = dedup_chunks
        self._context.reasoning.extend(reasoning)
        self._context.answers.append(answer)
        self._context.follow_up_count += 1

    def clear(self) -> None:
        self._context = None
        self._root_tokens = set()

    def get_cached_records(self) -> List[TranscriptRecord]:
        if not self._context:
            return []
        records: List[TranscriptRecord] = []
        for idx, chunk in enumerate(self._context.chunks, start=1):
            records.append(
                TranscriptRecord(
                    call_id=f"cache-{idx}",
                    transcript=chunk,
                    metadata={
                        "source": "cache",
                        "root_question": self._context.root_question,
                        "follow_up_count": str(self._context.follow_up_count),
                    },
                )
            )
        return records

    def summary(self) -> Optional[dict]:
        if not self._context:
            return None
        return {
            "root_question": self._context.root_question,
            "follow_ups": self._context.follow_up_count,
            "chunks": len(self._context.chunks),
        }

    def _tokenize(self, text: str) -> Set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", text.lower())
            if token and token not in self._stopwords
        }

    def _dedup(self, existing: List[str], new_chunks: List[str]) -> List[str]:
        seen = set(existing)
        for chunk in new_chunks:
            if chunk not in seen:
                existing.append(chunk)
                seen.add(chunk)
        return existing


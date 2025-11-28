from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Set

from src.data.transcript_store import TranscriptRecord
from src.tools.base import ToolResult


@dataclass
class FactEntry:
    question: str
    answer: str
    tokens: Set[str]


class FastFactStore:
    """Session-scoped fact store that remembers concise answers to prior queries."""

    def __init__(self, max_entries: int = 50, min_overlap: int = 2) -> None:
        self.max_entries = max_entries
        self.min_overlap = min_overlap
        self._entries: Deque[FactEntry] = deque()

    def add_fact(self, question: str, answer: str) -> None:
        tokens = self._tokenize(f"{question} {answer}")
        if not tokens:
            return
        self._entries.append(FactEntry(question=question, answer=answer, tokens=tokens))
        while len(self._entries) > self.max_entries:
            self._entries.popleft()

    def search(self, query: str) -> List[FactEntry]:
        tokens = self._tokenize(query)
        if not tokens:
            return []
        matches: List[tuple[int, FactEntry]] = []
        for entry in self._entries:
            overlap = len(tokens & entry.tokens)
            if overlap >= self.min_overlap:
                matches.append((overlap, entry))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [entry for _, entry in matches]

    def has_match(self, query: str) -> bool:
        return bool(self.search(query))

    def __len__(self) -> int:
        return len(self._entries)

    def _tokenize(self, text: str) -> Set[str]:
        return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token}


class FastFactTool:
    """Retrieves previously stored facts when they overlap with the query."""

    description = "Fast lookup of prior answered facts within this session."

    def __init__(self, store: FastFactStore) -> None:
        self.store = store

    def run(self, query: str) -> ToolResult:
        matches = self.store.search(query)
        if not matches:
            return ToolResult(
                tool_name="fast_fact",
                chunks=[],
                reasoning="No cached facts matched this query.",
            )
        records: List[TranscriptRecord] = []
        for idx, entry in enumerate(matches, start=1):
            records.append(
                TranscriptRecord(
                    call_id=f"fast-fact-{idx}",
                    transcript=entry.answer,
                    metadata={"source": "fast_fact", "question": entry.question},
                )
            )
        reasoning = f"Returned {len(records)} fact(s) from session cache."
        return ToolResult(tool_name="fast_fact", chunks=records, reasoning=reasoning)


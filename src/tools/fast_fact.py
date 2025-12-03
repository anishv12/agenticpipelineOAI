from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Set

from src.data.transcript_store import TranscriptRecord
from src.tools.base import ToolResult


@dataclass
class FactEntry:
    content: str
    tokens: Set[str]
    metadata: dict


class FastFactStore:
    """Session-scoped fact store that remembers retrieved chunks and facts."""

    def __init__(self, max_entries: int = 100, min_overlap: int = 2) -> None:
        self.max_entries = max_entries
        self.min_overlap = min_overlap
        self._entries: Deque[FactEntry] = deque()

    def add_chunks(self, chunks: List[str], metadata: dict | None = None) -> None:
        for chunk in chunks:
            tokens = self._tokenize(chunk)
            if not tokens:
                continue
            self._entries.append(FactEntry(content=chunk, tokens=tokens, metadata=metadata or {}))
            while len(self._entries) > self.max_entries:
                self._entries.popleft()

    def add_fact(self, question: str, answer: str) -> None:
        """Legacy support for Q&A pairs, stored as chunks."""
        content = f"Question: {question}\nAnswer: {answer}"
        self.add_chunks([content], metadata={"type": "qa", "question": question})

    def search(self, query: str, top_k: int = 5) -> List[str]:
        tokens = self._tokenize(query)
        if not tokens:
            return []
        matches: List[tuple[int, FactEntry]] = []
        for entry in self._entries:
            overlap = len(tokens & entry.tokens)
            if overlap >= self.min_overlap:
                matches.append((overlap, entry))
        
        # Sort by overlap count descending
        matches.sort(key=lambda item: item[0], reverse=True)
        
        # Return unique content from top matches
        seen = set()
        results = []
        for _, entry in matches:
            if entry.content not in seen:
                results.append(entry.content)
                seen.add(entry.content)
            if len(results) >= top_k:
                break
        return results

    def has_match(self, query: str) -> bool:
        return bool(self.search(query, top_k=1))

    def __len__(self) -> int:
        return len(self._entries)

    def _tokenize(self, text: str) -> Set[str]:
        return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token}


class FastFactTool:
    """Retrieves previously stored facts/chunks when they overlap with the query."""

    description = "Fast lookup of prior retrieved information within this session."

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
        for idx, content in enumerate(matches, start=1):
            records.append(
                TranscriptRecord(
                    call_id=f"fast-fact-{idx}",
                    transcript=content,
                    metadata={"source": "fast_fact"},
                )
            )
        reasoning = f"Returned {len(records)} chunk(s) from session cache."
        return ToolResult(tool_name="fast_fact", chunks=records, reasoning=reasoning)

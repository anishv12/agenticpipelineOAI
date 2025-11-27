from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from src.tools.base import ToolResult


@dataclass
class MemoryEntry:
    query: str
    tool_name: str
    chunk_ids: List[str]
    summary: str


class MemoryAgent:
    """Stores retrieved chunks for follow-up queries."""

    def __init__(self) -> None:
        self.entries: List[MemoryEntry] = []

    def store(self, query: str, result: ToolResult) -> None:
        chunk_ids = [chunk.call_id for chunk in result.chunks]
        summary = result.reasoning
        self.entries.append(MemoryEntry(query=query, tool_name=result.tool_name, chunk_ids=chunk_ids, summary=summary))

    def lookup(self, query: str) -> List[MemoryEntry]:
        query_tokens = set(query.lower().split())
        matched: List[MemoryEntry] = []
        for entry in self.entries:
            if query_tokens & set(entry.query.lower().split()):
                matched.append(entry)
        return matched

    def summarize(self) -> List[Dict[str, str]]:
        return [entry.__dict__ for entry in self.entries]

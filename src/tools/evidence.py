from __future__ import annotations

from src.data.transcript_store import TranscriptStore
from src.tools.base import ToolResult


class EvidenceTool:
    """Placeholder evidence gathering tool."""

    def __init__(self, store: TranscriptStore) -> None:
        self.store = store

    def run(self, query: str) -> ToolResult:
        chunks = self.store.search(query, top_k=3)
        reasoning = "Retrieved chunks via keyword overlap (evidence stub)."
        return ToolResult(tool_name="evidence", chunks=chunks, reasoning=reasoning)

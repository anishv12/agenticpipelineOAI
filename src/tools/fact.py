from __future__ import annotations

from src.data.transcript_store import TranscriptStore
from src.tools.base import ToolResult


class FactTool:
    """Placeholder fact retrieval tool."""

    def __init__(self, store: TranscriptStore) -> None:
        self.store = store

    def run(self, query: str) -> ToolResult:
        chunks = self.store.search(query, top_k=2)
        reasoning = "Simulated fact extraction against transcripts."
        return ToolResult(tool_name="fact", chunks=chunks, reasoning=reasoning)

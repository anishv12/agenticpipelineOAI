from __future__ import annotations

from src.data.transcript_store import TranscriptStore
from src.tools.base import ToolResult


class NumericalTool:
    """Placeholder numerical analysis tool."""

    def __init__(self, store: TranscriptStore) -> None:
        self.store = store

    def run(self, query: str) -> ToolResult:
        chunks = self.store.search(query, top_k=1)
        reasoning = "Mocked numerical aggregation over transcript metadata."
        return ToolResult(tool_name="numerical", chunks=chunks, reasoning=reasoning)

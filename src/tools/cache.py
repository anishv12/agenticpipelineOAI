from __future__ import annotations

from src.agents.question_cache import QuestionCache
from src.tools.base import ToolResult


class CacheTool:
    """Serves cached context for follow-up queries."""

    description = "Fast cache lookup of the previous question's context."

    def __init__(self, cache: QuestionCache) -> None:
        self.cache = cache

    def run(self, query: str) -> ToolResult:
        records = self.cache.get_cached_records()
        if records:
            reasoning = "Returned cached context from previous question."
        else:
            reasoning = "No cached context available."
        return ToolResult(tool_name="cache", chunks=records, reasoning=reasoning)


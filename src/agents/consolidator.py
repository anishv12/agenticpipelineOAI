from __future__ import annotations

from dataclasses import dataclass
from typing import List

from src.tools.base import ToolResult


@dataclass
class ConsolidatedOutput:
    chunks: List[str]
    reasoning: List[str]
    sufficient: bool


class Consolidator:
    """Merges tool outputs and decides if more evidence is needed."""

    def __init__(self, sufficiency_threshold: int = 3) -> None:
        self.sufficiency_threshold = sufficiency_threshold

    def merge(self, results: List[ToolResult]) -> ConsolidatedOutput:
        chunk_texts: List[str] = []
        reasoning: List[str] = []
        seen_ids: set[str] = set()
        for result in results:
            reasoning.append(result.reasoning)
            for chunk in result.chunks:
                if chunk.call_id in seen_ids:
                    continue
                seen_ids.add(chunk.call_id)
                chunk_texts.append(chunk.transcript)
        sufficient = len(chunk_texts) >= self.sufficiency_threshold
        return ConsolidatedOutput(chunks=chunk_texts, reasoning=reasoning, sufficient=sufficient)

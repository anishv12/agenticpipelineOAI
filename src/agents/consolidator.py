from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Optional

from src.tools.base import ToolResult
from src.utils.llm_client import GeminiClient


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

    def assess_sufficiency(
        self, query: str, chunks: List[str], llm: GeminiClient
    ) -> Tuple[bool, str]:
        """
        Uses LLM to check if the gathered chunks are sufficient to answer the query.
        Returns (is_sufficient, refined_query).
        If not sufficient, refined_query contains the missing information to search for.
        """
        if not chunks:
            return False, query

        context = "\n\n".join(chunks)
        prompt = (
            "System: You are a critical analyst. Determine if the provided context is sufficient "
            "to fully answer the user's query.\n"
            "If YES, respond with exactly 'SUFFICIENT'.\n"
            "If NO, respond with a concise search query to find the MISSING information.\n\n"
            f"User Query: {query}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )
        
        response = llm.generate(prompt).strip()
        
        if "SUFFICIENT" in response.upper():
            return True, ""
        
        # If not sufficient, the response is the refined query
        refined_query = response.replace("Search for:", "").strip()
        return False, refined_query

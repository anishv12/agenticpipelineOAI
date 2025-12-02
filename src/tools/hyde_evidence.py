from __future__ import annotations

from pathlib import Path
from src.tools.base import ToolResult
from src.tools.hyde_evidence_rag import HyDEEvidenceRAGRetriever


class HyDEEvidenceTool:
    """Evidence gathering tool using RAG-based retrieval with multi-HyDE."""

    description = "Retrieves relevant conversation evidence using semantic search and multi-HyDE"

    def __init__(self, data_path: str | Path) -> None:
        """
        Initialize the evidence tool with RAG retriever.

        Args:
            data_path: Path to the evidence dataset JSON file
        """
        self.retriever = HyDEEvidenceRAGRetriever(data_path)

    def run(self, query: str) -> ToolResult:
        """
        Retrieve evidence for the given query.

        Args:
            query: User query

        Returns:
            ToolResult with retrieved chunks
        """
        return self.retriever.run(query, top_k=5)


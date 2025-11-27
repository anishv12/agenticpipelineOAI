from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol

from src.data.transcript_store import TranscriptRecord


@dataclass
class ToolResult:
    tool_name: str
    chunks: List[TranscriptRecord]
    reasoning: str


class ToolInterface(Protocol):
    def run(self, query: str) -> ToolResult:  # pragma: no cover - interface only
        ...

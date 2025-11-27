from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List
import json


@dataclass
class TranscriptRecord:
    call_id: str
    transcript: str
    metadata: Dict[str, str]


class TranscriptStore:
    """In-memory store for call-centre transcripts with naive keyword search."""

    def __init__(self) -> None:
        self.records: List[TranscriptRecord] = []

    def load_jsonl(self, path: str | Path) -> None:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Transcript file not found: {file_path}")
        with file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                payload = json.loads(line)
                record = TranscriptRecord(
                    call_id=str(payload.get("call_id", "")),
                    transcript=str(payload.get("transcript", "")),
                    metadata={k: str(v) for k, v in payload.items() if k not in {"call_id", "transcript"}},
                )
                self.records.append(record)

    def search(self, query: str, top_k: int = 5) -> List[TranscriptRecord]:
        """Return top_k records by naive keyword overlap."""
        if not query:
            return []
        tokens = set(query.lower().split())
        scored: List[tuple[int, TranscriptRecord]] = []
        for record in self.records:
            transcript_tokens = set(record.transcript.lower().split())
            score = len(tokens & transcript_tokens)
            if score:
                scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [record for _, record in scored[:top_k]]

    def add_records(self, records: Iterable[TranscriptRecord]) -> None:
        self.records.extend(records)

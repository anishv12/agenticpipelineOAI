from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console

from src.agents.question_cache import QuestionCache
from src.data.transcript_store import TranscriptRecord, TranscriptStore
from src.pipeline import AgenticPipeline
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.cache import CacheTool
from src.tools.evidence import EvidenceTool
from src.tools.fact import FactTool
from src.tools.numerical import NumericalTool

console = Console()


def bootstrap_store(transcript_file: str | None) -> TranscriptStore:
    store = TranscriptStore()
    if transcript_file:
        store.load_jsonl(transcript_file)
        return store
    default_path = Path("data/transcripts/transcripts.jsonl")
    if default_path.exists():
        store.load_jsonl(default_path)
        return store
    # fallback synthetic record so the pipeline can run end-to-end
    store.add_records(
        [
            TranscriptRecord(
                call_id="stub-001",
                transcript="Customer reported billing spike in Q3 leading to cancellation despite retention offer.",
                metadata={"sentiment": "negative", "issue": "billing"},
            )
        ]
    )
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agentic pipeline")
    parser.add_argument("--query", required=True, help="User question")
    parser.add_argument("--transcript-file", help="Path to transcripts JSONL", default=None)
    args = parser.parse_args()

    store = bootstrap_store(args.transcript_file)
    question_cache = QuestionCache()
    fast_fact_store = FastFactStore()
    tools = {
        "evidence": EvidenceTool(store),
        "fact": FactTool(store),
        "numerical": NumericalTool(store),
        "cache": CacheTool(question_cache),
        "fast_fact": FastFactTool(fast_fact_store),
    }
    pipeline = AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )
    result = pipeline.run(args.query)

    console.rule("Answer")
    console.print(result["answer"])
    console.rule("Telemetry")
    console.print(f"Planned queries: {len(result['telemetry'].plans)}")
    console.print(f"Decisions made: {len(result['telemetry'].decisions)}")
    console.print(f"Consolidation rounds: {len(result['telemetry'].consolidation_rounds)}")
    console.print(f"Memory entries: {len(result['telemetry'].memory_snapshots)}")
    cache_summary = result["telemetry"].cache_summary or {}
    if cache_summary:
        console.print(
            f"Cache: root='{cache_summary.get('root_question')}' "
            f"(chunks={cache_summary.get('chunks')}, follow-ups={cache_summary.get('follow_ups')})"
        )
    console.print(f"Fast facts stored: {len(fast_fact_store)}")


if __name__ == "__main__":
    main()

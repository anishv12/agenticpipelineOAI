from __future__ import annotations

from pathlib import Path
from rich.console import Console

# Force load environment variables from .env file (override system env vars)
import os
from dotenv import load_dotenv
if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']
load_dotenv(override=True)

from src.agents.question_cache import QuestionCache
from src.data.transcript_store import TranscriptRecord, TranscriptStore
from src.pipeline import AgenticPipeline
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.cache import CacheTool
from src.tools.evidence import EvidenceTool
from src.tools.fact import FactTool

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
    console.print("\n[bold cyan]═══════════════════════════════════════════════════════════════[/bold cyan]")
    console.print("[bold cyan]     Interactive Agentic Pipeline - Multi-Query Session        [/bold cyan]")
    console.print("[bold cyan]═══════════════════════════════════════════════════════════════[/bold cyan]\n")
    
    console.print("[yellow]Note: This pipeline cannot perform calculations or numeric aggregations.[/yellow]")
    console.print("[yellow]Numeric queries (how many, count, etc.) will retrieve relevant evidence.[/yellow]\n")
    
    console.print("[dim]Type 'stop' to exit the session.[/dim]\n")

    # Initialize shared stores that persist across queries
    store = bootstrap_store(None)
    question_cache = QuestionCache()
    fast_fact_store = FastFactStore()
    
    # Evidence tool uses RAG retriever with dedicated dataset
    evidence_data_path = Path("data/evidence/proprocessed_20kdata.json")
    
    # Note: Removed numerical tool - numeric queries route to evidence/fact
    tools = {
        "evidence": EvidenceTool(evidence_data_path),
        "fact": FactTool(),  # CRAG-based fact tool with ChromaDB
        "cache": CacheTool(question_cache),
        "fast_fact": FastFactTool(fast_fact_store),
    }
    
    pipeline = AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )
    
    query_count = 0
    
    while True:
        # Get user input
        console.print(f"\n[bold green]Query #{query_count + 1}[/bold green]", end=" ")
        user_query = input("❯ ").strip()
        
        if not user_query:
            console.print("[dim]Please enter a question or 'stop' to exit.[/dim]")
            continue
            
        if user_query.lower() == "stop":
            console.print("\n[bold cyan]Session ended.[/bold cyan]")
            console.print(f"[dim]Total queries processed: {query_count}[/dim]")
            console.print(f"[dim]Fast facts stored: {len(fast_fact_store)}[/dim]")
            break
        
        query_count += 1
        
        # Run pipeline
        console.print()
        result = pipeline.run(user_query, verbose_tools=True)
        
        # Display answer
        console.rule("[bold]Answer[/bold]", style="blue")
        console.print(result["answer"])
        
        # Display evidence if available
        if result.get("evidence"):
            console.rule("[bold]Evidence[/bold]", style="blue")
            for idx, ev in enumerate(result["evidence"], 1):
                speaker = ev.get("speaker", "Unknown")
                text = ev.get("text", "")
                console.print(f"[cyan]{idx}. [{speaker}][/cyan] {text}")
        
        # Display session stats
        console.rule("[bold]Session Stats[/bold]", style="dim")
        console.print(f"[dim]Fast facts stored: {len(fast_fact_store)}[/dim]")
        cache_summary = result["telemetry"].cache_summary or {}
        if cache_summary:
            console.print(
                f"[dim]Cache: root='{cache_summary.get('root_question', 'N/A')}' "
                f"(follow-ups={cache_summary.get('follow_ups', 0)})[/dim]"
            )


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
from rich.console import Console

# Force load environment variables from .env file (override system env vars)
import os
from dotenv import load_dotenv

# Build path to .env file (assuming it's in the same directory as this script)
BASE_DIR = Path(__file__).parent
env_path = BASE_DIR / ".env"

if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']

# Load explicitly from the path
load_dotenv(dotenv_path=env_path, override=True)

# FORCE SET API KEY
os.environ["GEMINI_API_KEY"] = "AIzaSyAlD02IjdSdaSnHS68wcV-uZjkJM4A6h10"

# Fallback: Manually read .env if load_dotenv failed
if not os.getenv("GEMINI_API_KEY"):
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("GEMINI_API_KEY="):
                    key = line.strip().split("=", 1)[1].strip()
                    os.environ["GEMINI_API_KEY"] = key
                    break
    except Exception as e:
        print(f"Error manually loading .env: {e}")

from src.agents.question_cache import QuestionCache
from src.data.transcript_store import TranscriptRecord, TranscriptStore
from src.pipeline import AgenticPipeline
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.cache import CacheTool
from src.tools.evidence_orthogonal import OrthogonalEvidenceRetriever
from src.tools.fact import FactTool

import sys
# Force UTF-8 for Windows consoles
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

console = Console()


def bootstrap_store(transcript_file: str | None) -> TranscriptStore:
    store = TranscriptStore()
    if transcript_file:
        store.load_jsonl(transcript_file)
        return store
        
    # Try loading from the new corrected transcripts file
    transcript_path = BASE_DIR / "data/transcripts/final_transcripts_domain_corrected.json"
    if transcript_path.exists():
        import json
        try:
            with open(transcript_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                records = []
                for call in data:
                    call_id = call.get("transcript_id", "unknown")
                    base_meta = {
                        "domain": call.get("domain", ""),
                        "intent": call.get("intent", ""),
                        "reason": call.get("reason_for_call", "")
                    }
                    # Flatten conversation into turns
                    for turn in call.get("conversation", []):
                        records.append(TranscriptRecord(
                            call_id=call_id,
                            transcript=f"{turn.get('speaker', 'Unknown')}: {turn.get('text', '')}",
                            metadata=base_meta
                        ))
                store.add_records(records)
                console.print(f"[green]Loaded {len(records)} turns from {transcript_path.name}[/green]")
                return store
        except Exception as e:
            console.print(f"[red]Error loading transcripts: {e}[/red]")

    # Fallback to evidence metadata if the above fails
    evidence_path = BASE_DIR / "data/evidence/orthogonal/metadata_combined.json"

    # fallback synthetic record so the pipeline can run end-to-end
    console.print("[yellow]Warning: Using synthetic fallback data (transcripts not found).[/yellow]")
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
    
    # Evidence tool uses Orthogonal Retriever
    evidence_vector_path = BASE_DIR / "data/evidence/orthogonal/turns_embeddings_combined.npy"
    evidence_meta_path = BASE_DIR / "data/evidence/orthogonal/metadata_combined.json"
    
    tools = {
        "evidence": OrthogonalEvidenceRetriever(
            vector_file=str(evidence_vector_path),
            meta_file=str(evidence_meta_path)
        ),
        "fact": FactTool(store),  # CRAG-based fact tool with ChromaDB
        "cache": CacheTool(question_cache),
        "fast_fact": FastFactTool(fast_fact_store),
    }
    
    pipeline = AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )
    
    key_status = "Found" if os.getenv("GEMINI_API_KEY") else "Missing"
    console.print(f"[dim]API Key Status: {key_status}[/dim]")
    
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
        with console.status("[bold green]Processing...[/bold green]", spinner="dots"):
            result = pipeline.run(user_query)
        
        # Display answer
        console.rule("[bold]Answer[/bold]", style="blue")
        console.print(result["answer"])
        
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

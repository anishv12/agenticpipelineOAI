#!/usr/bin/env python3
"""
Standalone script to inspect which tool(s) would be selected for a given query.
This helps debug the pipeline's tool selection logic without actually running the tools.

Usage:
    python inspect_tool.py --query "Why did the customer cancel?"
    python inspect_tool.py --query "What percentage of calls mention billing?" --simple
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

# Force load environment variables from .env file
if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']
load_dotenv(override=True)

from src.agents.question_cache import QuestionCache
from src.data.transcript_store import TranscriptStore
from src.pipeline import GeminiClient
from src.agents.tool_router import ToolRouter
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.cache import CacheTool
from src.tools.evidence import EvidenceTool
from src.tools.fact import FactTool
from src.tools.numerical import NumericalTool
from src.utils.tool_inspector import inspect_tool_selection, inspect_tool_selection_simple


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect which tool(s) would be selected for a query"
    )
    parser.add_argument("--query", required=True, help="User question to inspect")
    parser.add_argument(
        "--simple",
        action="store_true",
        help="Use simple output format instead of rich table"
    )
    args = parser.parse_args()

    # Initialize the same tools as the main pipeline
    store = TranscriptStore()
    question_cache = QuestionCache()
    fast_fact_store = FastFactStore()
    evidence_data_path = Path("data/evidence/proprocessed_20kdata.json")
    
    tools = {
        "evidence": EvidenceTool(evidence_data_path),
        "fact": FactTool(),
        "numerical": NumericalTool(store),
        "cache": CacheTool(question_cache),
        "fast_fact": FastFactTool(fast_fact_store),
    }
    
    # Create the tool router with LLM selector
    llm = GeminiClient()
    tool_descriptions = {
        name: getattr(tool, "description", f"{name} tool")
        for name, tool in tools.items()
    }
    
    router = ToolRouter(
        tools,
        selector=llm.choose_tools,
        tool_descriptions=tool_descriptions,
    )
    
    # Inspect the tool selection
    if args.simple:
        inspect_tool_selection_simple(args.query, router)
    else:
        decisions = inspect_tool_selection(args.query, router, verbose=True)
        
        # Also show what the available tools are
        print("\n[Available Tools]")
        for name, desc in tool_descriptions.items():
            print(f"  • {name}: {desc}")


if __name__ == "__main__":
    main()

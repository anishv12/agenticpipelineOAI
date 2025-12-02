"""
Test script with detailed logging to verify tool selection in the pipeline.
Includes delays to avoid API rate limits.
"""

import time
from pathlib import Path
from src.agents.question_cache import QuestionCache
from src.data.transcript_store import TranscriptStore
from src.pipeline import AgenticPipeline
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.cache import CacheTool
from src.tools.evidence import EvidenceTool
from src.tools.fact import FactTool
from src.tools.numerical import NumericalTool

# Force load environment variables from .env file
import os
from dotenv import load_dotenv
if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']
load_dotenv(override=True)


def test_with_logging():
    """Test pipeline with detailed logging of tool selection."""
    
    print("=" * 80)
    print("Testing Pipeline Tool Selection")
    print("=" * 80)
    
    from pathlib import Path
    
    # Initialize stores and pipeline
    store = TranscriptStore()
    question_cache = QuestionCache()
    fast_fact_store = FastFactStore()
    
    # Evidence tool uses RAG retriever with dedicated dataset
    evidence_data_path = Path("data/evidence/proprocessed_20kdata.json")
    
    tools = {
        "evidence": EvidenceTool(evidence_data_path),
        "fact": FactTool(),  # CRAG-based fact tool with ChromaDB
        "numerical": NumericalTool(store),
        "cache": CacheTool(question_cache),
        "fast_fact": FastFactTool(fast_fact_store),
    }
    
    pipeline = AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )
    
    # Test Query 1: Initial question
    print("\n" + "=" * 80)
    print("QUERY 1: Initial Question")
    print("=" * 80)
    query1 = "What are common customer complaints?"
    print(f"Question: {query1}\n")
    
    # Check fast_fact store before query
    print(f"Fast facts before query: {len(fast_fact_store)}")
    has_match_before = fast_fact_store.has_match(query1)
    print(f"Has fast_fact match: {has_match_before}")
    
    try:
        result1 = pipeline.run(query1)
        
        # Analyze which tools were used
        tools_used_1 = [d.tool_name for d in result1["telemetry"].decisions]
        print(f"\nTools selected: {tools_used_1}")
        
        # Show rationale for each tool
        for decision in result1["telemetry"].decisions:
            print(f"  - {decision.tool_name}: {decision.rationale}")
        
        print(f"\nAnswer (first 200 chars): {result1['answer'][:200]}...")
        print(f"Fast facts after query: {len(fast_fact_store)}")
        
        # Verify expectations for Query 1
        print("\n--- Query 1 Verification ---")
        if "evidence" in tools_used_1 or "fact" in tools_used_1:
            print("PASS: Evidence or Fact tool was used for initial query")
        else:
            print(f"FAIL: Neither evidence nor fact tool was used. Tools: {tools_used_1}")
        
        if "fast_fact" not in tools_used_1:
            print("PASS: Fast fact tool was NOT used (expected for first query)")
        else:
            print("FAIL: Fast fact tool was used on first query (unexpected)")
        
    except Exception as e:
        print(f"ERROR during Query 1: {e}")
        return
    
    # Wait to avoid rate limits
    print("\n[Waiting 15 seconds to avoid API rate limits...]")
    time.sleep(15)
    
    # Test Query 2: Related follow-up question
    print("\n" + "=" * 80)
    print("QUERY 2: Related Follow-up Question")
    print("=" * 80)
    query2 = "Tell me more about customer complaints"
    print(f"Question: {query2}\n")
    
    # Check fast_fact store before query
    print(f"Fast facts before query: {len(fast_fact_store)}")
    has_match_before = fast_fact_store.has_match(query2)
    print(f"Has fast_fact match: {has_match_before}")
    
    if has_match_before:
        matches = fast_fact_store.search(query2)
        print(f"Matching facts: {len(matches)}")
        for match in matches[:3]:  # Show first 3 matches
            print(f"  - {match.question}")
    
    try:
        result2 = pipeline.run(query2)
        
        # Analyze which tools were used
        tools_used_2 = [d.tool_name for d in result2["telemetry"].decisions]
        print(f"\nTools selected: {tools_used_2}")
        
        # Show rationale for each tool
        for decision in result2["telemetry"].decisions:
            print(f"  - {decision.tool_name}: {decision.rationale}")
        
        print(f"\nAnswer (first 200 chars): {result2['answer'][:200]}...")
        print(f"Fast facts after query: {len(fast_fact_store)}")
        
        # Verify expectations for Query 2
        print("\n--- Query 2 Verification ---")
        if "fast_fact" in tools_used_2:
            print("PASS: Fast fact tool was used for related follow-up query")
        else:
            print(f"FAIL: Fast fact tool was NOT used. Tools: {tools_used_2}")
            print(f"  (Expected fast_fact because query is related to previous query)")
        
        if "evidence" not in tools_used_2 and "fact" not in tools_used_2:
            print("PASS: Evidence/Fact tools were NOT used (fast_fact was used instead)")
        else:
            print(f"INFO: Evidence or Fact tool was also used alongside fast_fact")
        
    except Exception as e:
        print(f"ERROR during Query 2: {e}")
        return
    
    # Final Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Total fast facts cached: {len(fast_fact_store)}")
    
    cache_summary = question_cache.summary()
    if cache_summary:
        print(f"Question cache: Root='{cache_summary.get('root_question')}' "
              f"with {cache_summary.get('follow_ups')} follow-ups")
    else:
        print("Question cache: Empty")
    
    print("\n" + "=" * 80)
    print("Expected Behavior:")
    print("  Query 1 (initial): Should use 'evidence' or 'fact' tool")
    print("  Query 2 (related): Should use 'fast_fact' tool")
    print("=" * 80)


if __name__ == "__main__":
    test_with_logging()

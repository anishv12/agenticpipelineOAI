"""
Debug script to check why fast facts are not being stored.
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


def debug_fast_fact_storage():
    """Debug why fast facts are not being stored."""
    
    print("=" * 80)
    print("Debugging Fast Fact Storage")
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
    
    # Test Query 1
    print("\n" + "=" * 80)
    print("QUERY 1")
    print("=" * 80)
    query1 = "What are common customer complaints?"
    print(f"Question: {query1}\n")
    
    print(f"fast_fact_store id in test: {id(fast_fact_store)}")
    print(f"Fast facts BEFORE query: {len(fast_fact_store)}")
    
    try:
        result1 = pipeline.run(query1)
        
        print(f"\nFast facts AFTER query: {len(fast_fact_store)}")
        print(f"\nAnswer type: {type(result1['answer'])}")
        print(f"Answer length: {len(result1['answer'])}")
        print(f"Answer (first 500 chars):\n{result1['answer'][:500]}")
        print(f"\nAnswer is truthy: {bool(result1['answer'])}")
        
        # Manually test adding to fast fact store
        print("\n--- Manual Test of add_fact ---")
        test_answer = "This is a test answer"
        print(f"Before manual add: {len(fast_fact_store)}")
        fast_fact_store.add_fact("test question", test_answer)
        print(f"After manual add: {len(fast_fact_store)}")
        
        # Try adding the actual answer
        print("\n--- Adding actual answer ---")
        fast_fact_store.add_fact(query1, result1['answer'])
        print(f"After adding actual answer: {len(fast_fact_store)}")
        
        # Check what's in the store
        print("\n--- Contents of fast_fact_store ---")
        for i, entry in enumerate(fast_fact_store._entries, 1):
            print(f"{i}. Question: {entry.question[:50]}...")
            print(f"   Answer: {entry.answer[:100]}...")
            print(f"   Tokens: {len(entry.tokens)} tokens")
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_fast_fact_storage()

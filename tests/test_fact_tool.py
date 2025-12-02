"""
Test script for the new CRAG-based Fact Tool.

This script tests the fact tool independently to ensure it works correctly
with the ChromaDB database and can retrieve and cluster facts.
"""

import sys
import traceback
from pathlib import Path

# Force load environment variables from .env file (override system env vars)
import os
from dotenv import load_dotenv
if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']
load_dotenv(override=True)


def test_fact_tool_initialization():
    """Test that the fact tool can be initialized."""
    print("\n" + "=" * 80)
    print("TEST 1: Fact Tool Initialization")
    print("=" * 80)
    
    try:
        from src.tools.fact import FactTool
        
        print("Initializing FactTool...")
        tool = FactTool()
        
        print(f"[OK] FactTool initialized successfully")
        print(f"[OK] ChromaDB collection loaded")
        print(f"[OK] BGE encoder loaded")
        print(f"[OK] CrossEncoder loaded")
        print(f"[OK] Gemini model initialized")
        
        # Check collection size
        count = tool.collection.count()
        print(f"[OK] ChromaDB contains {count} documents")
        
        return tool, True
    except Exception as e:
        print(f"[ERROR] Initialization failed: {e}")
        traceback.print_exc()
        return None, False


def test_fact_tool_retrieval(tool):
    """Test basic retrieval functionality."""
    print("\n" + "=" * 80)
    print("TEST 2: Basic Retrieval")
    print("=" * 80)
    
    try:
        query = "What are customer complaints?"
        print(f"Query: {query}")
        
        # Test simple retrieval
        print("\nRetrieving chunks...")
        chunks = tool.simple_retrieve(query, top_k=10)
        
        print(f"[OK] Retrieved {len(chunks)} chunks")
        
        if chunks:
            print(f"\nSample chunk:")
            print(f"  - ID: {chunks[0]['id']}")
            print(f"  - Distance: {chunks[0]['distance']:.4f}")
            print(f"  - Document (first 100 chars): {chunks[0]['document'][:100]}...")
            
            metadata = chunks[0].get('metadata', {})
            print(f"  - Metadata: {metadata}")
        
        return True
    except Exception as e:
        print(f"[ERROR] Retrieval failed: {e}")
        traceback.print_exc()
        return False


def test_fact_tool_run(tool):
    """Test the full CRAG pipeline via the run method."""
    print("\n" + "=" * 80)
    print("TEST 3: Full CRAG Pipeline (run method)")
    print("=" * 80)
    
    try:
        query = "What promo codes were mentioned?"
        print(f"Query: {query}")
        print("\nRunning CRAG pipeline...")
        print("(This may take a minute as it retrieves, clusters, and extracts facts)\n")
        
        result = tool.run(query)
        
        print(f"[OK] Pipeline completed successfully")
        print(f"[OK] Tool name: {result.tool_name}")
        print(f"[OK] Number of chunks: {len(result.chunks)}")
        print(f"[OK] Reasoning length: {len(result.reasoning)} chars")
        
        if result.chunks:
            print(f"\nAnswer (first 500 chars):")
            print(result.chunks[0][:500])
            print("...")
        
        print(f"\nReasoning summary (first 300 chars):")
        print(result.reasoning[:300])
        print("...")
        
        return True
    except Exception as e:
        print(f"[ERROR] Pipeline execution failed: {e}")
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 80)
    print("CRAG-BASED FACT TOOL TEST SUITE")
    print("=" * 80)
    print("\nNOTE: This test requires:")
    print("  1. ChromaDB data in data/chroma_db_local_bge/")
    print("  2. Dependencies: chromadb==1.3.5, scikit-learn, sentence-transformers")
    print("  3. GEMINI_API_KEY environment variable set")
    print("=" * 80)
    
    # Test 1: Initialization
    tool, success = test_fact_tool_initialization()
    if not success:
        print("\n[ERROR] TESTS FAILED: Could not initialize fact tool")
        sys.exit(1)
    
    # Test 2: Retrieval
    if not test_fact_tool_retrieval(tool):
        print("\n[ERROR] TESTS FAILED: Retrieval test failed")
        sys.exit(1)
    
    # Test 3: Full pipeline
    if not test_fact_tool_run(tool):
        print("\n[ERROR] TESTS FAILED: Pipeline test failed")
        sys.exit(1)
    
    # Success
    print("\n" + "=" * 80)
    print("[SUCCESS] ALL TESTS PASSED")
    print("=" * 80)
    print("\nThe CRAG-based fact tool is working correctly!")
    print("You can now use it in the pipeline via:")
    print("  - python main.py --query 'Your question here'")
    print("  - python interactive_session.py")


if __name__ == "__main__":
    main()

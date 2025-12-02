"""
Quick test script to verify the evidence retriever loads the cache correctly.
"""

from src.tools.evidence import EvidenceTool
from pathlib import Path

def main():
    print("=" * 70)
    print("Testing Evidence Retriever with Pre-computed Cache")
    print("=" * 70)
    print()
    
    # Initialize the evidence tool
    data_path = Path("data/evidence/proprocessed_20kdata.json")
    print(f"Initializing EvidenceTool with data_path: {data_path}")
    print()
    
    evidence_tool = EvidenceTool(data_path)
    
    print()
    print("=" * 70)
    print("Cache loaded successfully! Testing a sample query...")
    print("=" * 70)
    print()
    
    # Test query
    test_query = "What are common customer complaints about billing?"
    print(f"Query: {test_query}")
    print()
    
    result = evidence_tool.run(test_query)
    
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"Reasoning: {result.reasoning}")
    print(f"Number of chunks retrieved: {len(result.chunks)}")
    print()
    
    for i, chunk in enumerate(result.chunks, 1):
        print(f"\n--- Chunk {i} ---")
        print(f"Call ID: {chunk.call_id}")
        print(f"Metadata: {chunk.metadata}")
        print(f"Transcript (first 200 chars): {chunk.transcript[:200]}...")
    
    print()
    print("=" * 70)
    print("Test completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    main()

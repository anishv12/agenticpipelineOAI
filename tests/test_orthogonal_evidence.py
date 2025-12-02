"""
Test script for the new Orthogonal Causal Evidence Retrieval
"""
from pathlib import Path
from src.tools.evidence import EvidenceTool

def test_orthogonal_evidence():
    """Test the new orthogonal evidence retrieval implementation."""
    
    print("=" * 60)
    print("Testing Orthogonal Causal Evidence Retrieval")
    print("=" * 60)
    
    # Initialize the evidence tool
    evidence_vector_path = Path("data/evidence/orthogonal/turns_embeddings_combined.npy")
    evidence_meta_path = Path("data/evidence/orthogonal/metadata_combined.json")
    
    print(f"\nInitializing Evidence Tool...")
    print(f"Vector path: {evidence_vector_path}")
    print(f"Metadata path: {evidence_meta_path}")
    
    try:
        evidence_tool = EvidenceTool(
            data_path=evidence_meta_path.parent,
            vector_path=evidence_vector_path,
            meta_path=evidence_meta_path
        )
        print("[OK] Evidence tool initialized successfully!")
    except Exception as e:
        print(f"[ERROR] Error initializing evidence tool: {e}")
        return
    
    # Test with a sample query
    test_query = "What are the main complaints filed by customers?"
    
    print(f"\n{'=' * 60}")
    print(f"Test Query: {test_query}")
    print(f"{'=' * 60}\n")
    
    try:
        result = evidence_tool.run(test_query)
        
        print(f"\n{'=' * 60}")
        print("RESULTS")
        print(f"{'=' * 60}")
        print(f"\nReasoning: {result.reasoning}")
        print(f"\nNumber of chunks retrieved: {len(result.chunks)}")
        
        for i, chunk in enumerate(result.chunks[:3], 1):  # Show first 3 chunks
            print(f"\n--- Chunk {i} ---")
            print(f"Call ID: {chunk.call_id}")
            print(f"Domain: {chunk.metadata.get('domain', 'N/A')}")
            print(f"Intent: {chunk.metadata.get('intent', 'N/A')}")
            print(f"Score: {chunk.metadata.get('score', 'N/A')}")
            print(f"\nTranscript Preview:")
            print(chunk.transcript[:300] + "..." if len(chunk.transcript) > 300 else chunk.transcript)
        
        print(f"\n{'=' * 60}")
        print("[OK] Test completed successfully!")
        print(f"{'=' * 60}\n")
        
    except Exception as e:
        print(f"\n[ERROR] Error running query: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_orthogonal_evidence()

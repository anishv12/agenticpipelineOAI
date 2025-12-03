import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

os.environ["GEMINI_API_KEY"] = "AIzaSyAlD02IjdSdaSnHS68wcV-uZjkJM4A6h10"

from src.pipeline import AgenticPipeline
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.fact import FactTool
from src.agents.question_cache import QuestionCache
from src.tools.cache import CacheTool
from src.tools.evidence_orthogonal import OrthogonalEvidenceRetriever
from pathlib import Path

def test_memory_context():
    print("Initializing Pipeline...")
    
    # Mock tools (we just need them to exist)
    evidence_vector_path = Path("data/evidence/orthogonal/turns_embeddings_combined.npy")
    evidence_meta_path = Path("data/evidence/orthogonal/metadata_combined.json")
    
    from src.data.transcript_store import TranscriptStore
    store = TranscriptStore()
    
    tools = {
        "evidence": OrthogonalEvidenceRetriever(
            vector_file=str(evidence_vector_path),
            meta_file=str(evidence_meta_path)
        ),
        "fact": FactTool(store), 
        "cache": CacheTool(QuestionCache()),
        "fast_fact": FastFactTool(FastFactStore()),
    }
    
    pipeline = AgenticPipeline(tools=tools)
    
    # Turn 1
    q1 = "What billing issues were reported?"
    print(f"\n--- Turn 1: {q1} ---")
    result1 = pipeline.run(q1)
    print(f"Answer 1: {result1['answer'][:100]}...")
    
    # Turn 2 (Context dependent)
    q2 = "How many of them were fraudulent?"
    print(f"\n--- Turn 2: {q2} ---")
    
    # We want to see if the pipeline simplifies this. 
    # Since we can't easily spy on the internal state without modifying code, 
    # we'll judge by the answer. If it answers about "fraudulent billing issues", it worked.
    # If it asks "How many of what?", it failed.
    
    result2 = pipeline.run(q2)
    print(f"Answer 2: {result2['answer']}")
    
    if "fraud" in result2['answer'].lower() or "billing" in result2['answer'].lower():
        print("\nSUCCESS: Context was likely used.")
    else:
        print("\nFAILURE: Context seems missing.")

if __name__ == "__main__":
    test_memory_context()

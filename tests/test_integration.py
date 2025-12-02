"""Full integration test simulating main.py execution."""
import sys
from pathlib import Path

def test_full_pipeline():
    """Test the complete pipeline as main.py would use it."""
    print("=" * 60)
    print("FULL INTEGRATION TEST")
    print("=" * 60)
    
    try:
        from src.data.transcript_store import TranscriptRecord, TranscriptStore
        from src.pipeline import AgenticPipeline
        from src.tools.evidence import EvidenceTool
        from src.tools.fact import FactTool
        from src.tools.numerical import NumericalTool
        from src.tools.cache import CacheTool
        from src.tools.fast_fact import FastFactTool, FastFactStore
        from src.agents.question_cache import QuestionCache
        
        # Simulate bootstrap_store
        store = TranscriptStore()
        store.add_records([
            TranscriptRecord(
                call_id="call-001",
                transcript="Customer reported billing spike in Q3 leading to cancellation despite retention offer.",
                metadata={"sentiment": "negative", "issue": "billing", "quarter": "Q3"},
            ),
            TranscriptRecord(
                call_id="call-002",
                transcript="Agent attempted to resolve technical issue but customer requested refund.",
                metadata={"sentiment": "neutral", "issue": "technical"},
            ),
            TranscriptRecord(
                call_id="call-003",
                transcript="Churn rate increased by 15% in Q3 compared to Q2.",
                metadata={"metric": "churn", "change": "+15%", "quarter": "Q3"},
            ),
        ])
        
        from pathlib import Path
        
        # Create tools
        question_cache = QuestionCache()
        fast_fact_store = FastFactStore()
        evidence_data_path = Path("data/evidence/proprocessed_20kdata.json")
        
        tools = {
            "evidence": EvidenceTool(evidence_data_path),
            "fact": FactTool(),  # CRAG-based fact tool with ChromaDB
            "numerical": NumericalTool(store),
            "cache": CacheTool(question_cache),
            "fast_fact": FastFactTool(fast_fact_store),
        }
        
        # Create pipeline
        pipeline = AgenticPipeline(
            tools=tools,
            question_cache=question_cache,
            fast_fact_store=fast_fact_store,
        )
        
        # Test multiple query types
        test_queries = [
            "Why did customer churn increase in Q3?",
            "What percentage increase in churn occurred?",
            "Explain the billing issues and technical problems",
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n--- Test Query {i} ---")
            print(f"Query: {query}")
            result = pipeline.run(query, max_rounds=2)
            
            # Validate result structure
            assert "answer" in result, "Missing 'answer' in result"
            assert "telemetry" in result, "Missing 'telemetry' in result"
            assert hasattr(result["telemetry"], "plans"), "Telemetry missing plans"
            assert hasattr(result["telemetry"], "decisions"), "Telemetry missing decisions"
            assert hasattr(result["telemetry"], "consolidation_rounds"), "Telemetry missing consolidation_rounds"
            assert hasattr(result["telemetry"], "memory_snapshots"), "Telemetry missing memory_snapshots"
            
            print(f"✓ Answer generated ({len(result['answer'])} chars)")
            print(f"✓ Plans: {len(result['telemetry'].plans)}")
            print(f"✓ Tool decisions: {len(result['telemetry'].decisions)}")
            print(f"✓ Consolidation rounds: {len(result['telemetry'].consolidation_rounds)}")
            print(f"✓ Memory entries: {len(result['telemetry'].memory_snapshots)}")
            
            # Check that tools were actually called
            if len(result['telemetry'].decisions) == 0:
                print("  ⚠ Warning: No tool decisions made")
            
            # Check that memory was populated
            if len(result['telemetry'].memory_snapshots) == 0:
                print("  ⚠ Warning: No memory entries stored")
        
        print("\n" + "=" * 60)
        print("✓ ALL INTEGRATION TESTS PASSED")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n✗ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_full_pipeline()
    sys.exit(0 if success else 1)


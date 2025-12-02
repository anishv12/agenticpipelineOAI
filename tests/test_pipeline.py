"""Test script to validate the pipeline architecture."""
import sys
import traceback

def test_imports():
    """Test all imports."""
    print("Testing imports...")
    try:
        from src.pipeline import AgenticPipeline, GeminiClient
        from src.agents.query_planner import QueryPlanner
        from src.agents.tool_router import ToolRouter
        from src.agents.memory_agent import MemoryAgent
        from src.agents.consolidator import Consolidator
        from src.tools.evidence import EvidenceTool
        from src.tools.fact import FactTool
        from src.tools.numerical import NumericalTool
        from src.tools.cache import CacheTool
        from src.tools.fast_fact import FastFactTool
        from src.agents.question_cache import QuestionCache
        from src.tools.fast_fact import FastFactStore
        from src.data.transcript_store import TranscriptStore
        print("✓ All imports successful")
        return True
    except Exception as e:
        print(f"✗ Import error: {e}")
        traceback.print_exc()
        return False

def test_pipeline_creation():
    """Test pipeline initialization."""
    print("\nTesting pipeline creation...")
    try:
        from src.data.transcript_store import TranscriptStore, TranscriptRecord
        from src.pipeline import AgenticPipeline
        from src.tools.evidence import EvidenceTool
        from src.tools.fact import FactTool
        from src.tools.numerical import NumericalTool
        from src.tools.cache import CacheTool
        from src.tools.fast_fact import FastFactTool, FastFactStore
        from src.agents.question_cache import QuestionCache
        
        store = TranscriptStore()
        store.add_records([
            TranscriptRecord(
                call_id="test-001",
                transcript="Customer reported billing issues in Q3 leading to cancellation.",
                metadata={"test": "true"}
            )
        ])
        
        from pathlib import Path
        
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
        
        pipeline = AgenticPipeline(
            tools=tools,
            question_cache=question_cache,
            fast_fact_store=fast_fact_store,
        )
        print("✓ Pipeline created successfully")
        return pipeline, True
    except Exception as e:
        print(f"✗ Pipeline creation error: {e}")
        traceback.print_exc()
        return None, False

def test_query_execution(pipeline):
    """Test running a query."""
    print("\nTesting query execution...")
    try:
        query = "Why did customer churn increase in Q3?"
        print(f"Query: {query}")
        result = pipeline.run(query, max_rounds=1)
        
        print(f"✓ Query executed successfully")
        print(f"  - Answer length: {len(result.get('answer', ''))} chars")
        print(f"  - Plans: {len(result.get('telemetry', {}).plans)}")
        print(f"  - Decisions: {len(result.get('telemetry', {}).decisions)}")
        print(f"  - Memory entries: {len(result.get('telemetry', {}).memory_snapshots)}")
        return True
    except Exception as e:
        print(f"✗ Query execution error: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("=" * 60)
    print("PIPELINE ARCHITECTURE TEST")
    print("=" * 60)
    
    if not test_imports():
        sys.exit(1)
    
    pipeline, success = test_pipeline_creation()
    if not success:
        sys.exit(1)
    
    if not test_query_execution(pipeline):
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED")
    print("=" * 60)

if __name__ == "__main__":
    main()


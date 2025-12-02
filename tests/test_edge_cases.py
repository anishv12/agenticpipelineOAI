"""Test edge cases and potential issues."""
import sys
import traceback


def build_pipeline(store):
    from src.pipeline import AgenticPipeline
    from src.agents.question_cache import QuestionCache
    from src.tools.fast_fact import FastFactStore, FastFactTool
    from src.tools.cache import CacheTool
    from src.tools.evidence import EvidenceTool
    from src.tools.fact import FactTool
    from src.tools.numerical import NumericalTool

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
    return AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )

def test_empty_query():
    """Test with empty query."""
    print("\n1. Testing empty query...")
    try:
        from src.data.transcript_store import TranscriptStore, TranscriptRecord
        store = TranscriptStore()
        store.add_records([TranscriptRecord(call_id="t1", transcript="test", metadata={})])
        pipeline = build_pipeline(store)
        result = pipeline.run("", max_rounds=1)
        print(f"   ✓ Empty query handled (plans: {len(result['telemetry'].plans)})")
        return True
    except Exception as e:
        print(f"   ✗ Error: {e}")
        traceback.print_exc()
        return False

def test_no_tools():
    """Test with no tools registered."""
    print("\n2. Testing pipeline with no tools...")
    try:
        from src.pipeline import AgenticPipeline
        pipeline = AgenticPipeline(tools={})
        result = pipeline.run("test query", max_rounds=1)
        print(f"   ✓ No tools handled (decisions: {len(result['telemetry'].decisions)})")
        return True
    except Exception as e:
        print(f"   ✗ Error: {e}")
        traceback.print_exc()
        return False

def test_multiple_subqueries():
    """Test query decomposition with 'and'."""
    print("\n3. Testing query with multiple sub-queries...")
    try:
        from src.data.transcript_store import TranscriptStore, TranscriptRecord
        store = TranscriptStore()
        store.add_records([TranscriptRecord(call_id="t1", transcript="test data", metadata={})])
        pipeline = build_pipeline(store)
        result = pipeline.run("What happened in Q3 and why did churn increase?", max_rounds=1)
        print(f"   ✓ Multiple sub-queries handled (plans: {len(result['telemetry'].plans)})")
        return True
    except Exception as e:
        print(f"   ✗ Error: {e}")
        traceback.print_exc()
        return False

def test_llm_fallback():
    """Test LLM selector fallback to heuristics."""
    print("\n4. Testing LLM selector fallback...")
    try:
        from src.data.transcript_store import TranscriptStore, TranscriptRecord
        store = TranscriptStore()
        store.add_records([TranscriptRecord(call_id="t1", transcript="test", metadata={})])
        pipeline = build_pipeline(store)
        result = pipeline.run("Why did numbers increase?", max_rounds=1)
        print(f"   ✓ LLM fallback handled (decisions: {len(result['telemetry'].decisions)})")
        return True
    except Exception as e:
        print(f"   ✗ Error: {e}")
        traceback.print_exc()
        return False

def test_insufficient_evidence():
    """Test consolidation with insufficient evidence."""
    print("\n5. Testing insufficient evidence handling...")
    try:
        from src.data.transcript_store import TranscriptStore, TranscriptRecord
        # Empty store to force insufficient evidence
        store = TranscriptStore()
        pipeline = build_pipeline(store)
        result = pipeline.run("test query", max_rounds=2)
        rounds = len(result['telemetry'].consolidation_rounds)
        print(f"   ✓ Insufficient evidence handled (consolidation rounds: {rounds})")
        return True
    except Exception as e:
        print(f"   ✗ Error: {e}")
        traceback.print_exc()
        return False

def test_memory_storage():
    """Test memory agent storage and retrieval."""
    print("\n6. Testing memory agent...")
    try:
        from src.agents.memory_agent import MemoryAgent
        from src.tools.base import ToolResult
        from src.data.transcript_store import TranscriptRecord
        
        memory = MemoryAgent()
        result = ToolResult(
            tool_name="test",
            chunks=[TranscriptRecord(call_id="m1", transcript="memory test", metadata={})],
            reasoning="test reasoning"
        )
        memory.store("test query", result)
        entries = memory.lookup("test")
        print(f"   ✓ Memory storage/retrieval works (entries: {len(entries)})")
        return True
    except Exception as e:
        print(f"   ✗ Error: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all edge case tests."""
    print("=" * 60)
    print("EDGE CASE & ERROR HANDLING TESTS")
    print("=" * 60)
    
    tests = [
        test_empty_query,
        test_no_tools,
        test_multiple_subqueries,
        test_llm_fallback,
        test_insufficient_evidence,
        test_memory_storage,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"   ✗ Unexpected error: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed > 0:
        sys.exit(1)

if __name__ == "__main__":
    main()


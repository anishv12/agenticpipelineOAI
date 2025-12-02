"""
Simple test to verify tool selection logic without running the full pipeline.
This tests the fast_fact matching logic directly.
"""

from pathlib import Path
from src.agents.question_cache import QuestionCache
from src.tools.fast_fact import FastFactStore, FastFactTool

# Test the fast fact store matching logic
def test_fast_fact_matching():
    """Test that fast_fact store correctly identifies related queries."""
    
    print("=" * 80)
    print("Testing Fast Fact Matching Logic")
    print("=" * 80)
    
    fast_fact_store = FastFactStore(min_overlap=2)
    
    # Simulate first query and answer
    query1 = "What are common customer complaints about billing?"
    answer1 = "Common billing complaints include unexpected charges, unclear invoicing, and payment processing issues."
    
    print(f"\nQuery 1: {query1}")
    print(f"Answer 1: {answer1}")
    
    # Add to fast fact store
    fast_fact_store.add_fact(query1, answer1)
    print(f"\nFast facts stored: {len(fast_fact_store)}")
    
    # Test related query
    query2 = "Tell me more about billing complaints"
    print(f"\n--- Testing Related Query ---")
    print(f"Query 2: {query2}")
    
    has_match = fast_fact_store.has_match(query2)
    print(f"Has match: {has_match}")
    
    if has_match:
        matches = fast_fact_store.search(query2)
        print(f"Number of matches: {len(matches)}")
        for i, match in enumerate(matches, 1):
            print(f"  Match {i}: {match.question}")
            print(f"    Tokens overlap: {len(fast_fact_store._tokenize(query2) & match.tokens)}")
    
    # Test unrelated query
    query3 = "What are the most common technical issues?"
    print(f"\n--- Testing Unrelated Query ---")
    print(f"Query 3: {query3}")
    
    has_match = fast_fact_store.has_match(query3)
    print(f"Has match: {has_match}")
    
    if has_match:
        matches = fast_fact_store.search(query3)
        print(f"Number of matches: {len(matches)}")
        for i, match in enumerate(matches, 1):
            print(f"  Match {i}: {match.question}")
            print(f"    Tokens overlap: {len(fast_fact_store._tokenize(query3) & match.tokens)}")
    
    # Add more facts
    query4 = "What are technical support issues?"
    answer4 = "Technical issues include login problems, app crashes, and connectivity errors."
    fast_fact_store.add_fact(query4, answer4)
    
    print(f"\n--- After Adding Second Fact ---")
    print(f"Fast facts stored: {len(fast_fact_store)}")
    
    # Re-test query 3
    print(f"\nRe-testing Query 3: {query3}")
    has_match = fast_fact_store.has_match(query3)
    print(f"Has match: {has_match}")
    
    if has_match:
        matches = fast_fact_store.search(query3)
        print(f"Number of matches: {len(matches)}")
        for i, match in enumerate(matches, 1):
            print(f"  Match {i}: {match.question}")
            print(f"    Tokens overlap: {len(fast_fact_store._tokenize(query3) & match.tokens)}")
    
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print("Expected behavior:")
    print("  - Query 2 (related to billing) should match Query 1")
    print("  - Query 3 (about technical issues) should NOT match Query 1")
    print("  - Query 3 should match Query 4 after it's added")
    print("=" * 80)


if __name__ == "__main__":
    test_fast_fact_matching()

"""
Test script for the Causal RAG Evidence Retriever

This script demonstrates how to use the causal_rag_evidence tool
independently without integrating it into the main pipeline.
"""

from src.tools.causal_rag_evidence import CausalRAGEvidenceRetriever

def main():
    print("=" * 80)
    print("Causal RAG Evidence Retriever - Standalone Test")
    print("=" * 80)
    print()

    # Initialize the retriever
    print("Initializing Causal RAG Evidence Retriever...")
    retriever = CausalRAGEvidenceRetriever(
        data_dir="data/causal_rag",
        embedding_model="all-MiniLM-L6-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        llm_model="models/gemini-2.5-pro",
    )
    print()

    # Test queries
    test_queries = [
        "Why did customers cancel their subscriptions?",
        "What exact phrase triggered the customer to demand a supervisor?",
        "Why did the agent refuse to waive the late fee?",
    ]

    for i, query in enumerate(test_queries, start=1):
        print("=" * 80)
        print(f"Test Query {i}: {query}")
        print("=" * 80)
        print()

        # Run the retriever (using the run() method for ToolInterface compatibility)
        result = retriever.run(query, top_k=8)

        print(f"Tool Name: {result.tool_name}")
        print(f"Number of Chunks: {len(result.chunks)}")
        print()
        print("Reasoning:")
        print(result.reasoning)
        print()

        if result.chunks:
            print("Evidence Chunks:")
            for j, chunk in enumerate(result.chunks, start=1):
                print(f"\n  [{j}] Call ID: {chunk.call_id}")
                print(f"      Transcript: {chunk.transcript[:200]}...")
                print(f"      Metadata: {chunk.metadata}")

        print("\n" + "=" * 80 + "\n")

    # Test multi-turn conversation
    print("=" * 80)
    print("Multi-Turn Conversation Test")
    print("=" * 80)
    print()

    # First query
    query1 = "Find calls where the agent was rude."
    print(f"User: {query1}")
    result1 = retriever.run(query1, top_k=5)
    print(f"Assistant: {result1.reasoning}\n")

    # Follow-up query with coreference
    query2 = "Why did he act that way?"
    print(f"User: {query2}")
    result2 = retriever.run(query2, top_k=5)
    print(f"Assistant: {result2.reasoning}\n")

    print("=" * 80)
    print("Test Complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()

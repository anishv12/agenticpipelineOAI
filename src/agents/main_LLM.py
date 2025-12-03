from memory_agent import ConversationMemory, ContextAwareQuerySimplifier
from tool_router import ToolRouter  # you said this already exists


def main():
    api_key = "AIzaSyDw7c22vNHZ93pKvexuezyYnOODUsPzTIY"  
    memory = ConversationMemory()
    simplifier = ContextAwareQuerySimplifier(api_key=api_key, memory=memory)
    router = ToolRouter()

    while True:
        user_query = input("\nQuery: ").strip()

        if user_query.lower() in ["quit", "exit", "q"]:
            break

        if not user_query:
            continue

        # 1. Simplify query with context-aware LLM
        simplified = simplifier.simplify(user_query)
        print(f"Simplified: {simplified}")

        # 2. Route to your tools / pipeline
        try:
            # If your ToolRouter.decide signature is different, adjust this call.
            assistant_response = router.decide(simplified)
        except Exception as e:
            print(f"Error in ToolRouter.decide: {e}")
            assistant_response = "Sorry, an error occurred in the tool routing pipeline."

        # 3. Show response to user
        print(f"Response: {assistant_response}")

        # 4. Store turn in memory
        simplifier.add_turn(user_query, assistant_response)
        print(f"✓ Added to context ({len(memory.turns)} turns)")


if __name__ == "__main__":
    main()


import os

from memory_agent import ContextAwareQuerySimplifier
from tool_router import ToolRouter  # you already have this implemented


def main() -> None:
    # Prefer environment variable, fallback to placeholder
    api_key = os.getenv("GEMINI_API_KEY", "your_api_key")

    if api_key == "your_api_key":
        print("⚠️  Warning: Using placeholder API key. Set GEMINI_API_KEY env var or edit main_LLM.py.")

    # Context-aware simplifier with hierarchical memory under the hood
    simplifier = ContextAwareQuerySimplifier(api_key=api_key)

    # Your existing tool routing / pipeline
    router = ToolRouter()

    while True:
        user_query = input("\nQuery: ").strip()

        if user_query.lower() in ["quit", "exit", "q"]:
            break

        if not user_query:
            continue

        # 1. Simplify query using hierarchical memory
        simplified = simplifier.simplify(user_query)
        print(f"Simplified: {simplified}")

        # 2. Route the simplified query through your tool pipeline
        try:
            # Adjust this call if your ToolRouter.decide signature is different
            assistant_response = router.decide(simplified)
        except Exception as e:
            print(f"Error in ToolRouter.decide: {e}")
            assistant_response = "Sorry, an error occurred in the tool routing pipeline."

        # 3. Show response to user
        print(f"Response: {assistant_response}")

        # 4. Store turn in hierarchical memory (may trigger summarization)
        simplifier.add_turn(user_query, assistant_response)
        # (Optional) Print count of remembered short-term turns
        # Access via simplifier.memory.short_term.turns if you want.


if __name__ == "__main__":
    main()


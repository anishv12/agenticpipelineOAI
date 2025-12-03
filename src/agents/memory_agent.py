from dataclasses import dataclass, field
from typing import List, Optional
import textwrap
import google.generativeai as genai


# -----------------------------
# 1. Conversation Memory
# -----------------------------

@dataclass
class Turn:
    user: str
    assistant: str


@dataclass
class ConversationMemory:
    """
    Stores previous queries and answers and can serialize them
    into a compact context for the LLM.
    """
    max_turns: int = 10  # keep only the latest N turns
    turns: List[Turn] = field(default_factory=list)

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append(Turn(user=user, assistant=assistant))
        # Trim to max_turns
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def to_context_string(self) -> str:
        """
        Convert stored turns into a compact text block.
        You can customize this format as needed.
        """
        lines = []
        for i, t in enumerate(self.turns, start=1):
            lines.append(f"Turn {i}:")
            lines.append(f"  User: {t.user}")
            lines.append(f"  Assistant: {t.assistant}")
        return "\n".join(lines)


# -----------------------------
# 2. Context-Aware Query Simplifier (Gemini 2.5 Flash)
# -----------------------------

class ContextAwareQuerySimplifier:
    """
    Uses an LLM (Gemini 2.5 Flash) to simplify a user query based
    on previous Q&A context.
    """

    SYSTEM_PROMPT = textwrap.dedent("""
        You are a query simplifier that uses conversation context.

        Your job:
        - Read the previous queries and answers.
        - Read the current user query.
        - Infer what the user actually means *in this context*.
        - Resolve vague/context-insensitive references such as:
            - "this", "that", "above", "same as before"
            - pronouns ("he", "she", "they", "it" referring to earlier entities)
            - elliptical phrases ("same filter", "previous constraints", etc.)
        - Output ONE single-line, explicit, simplified query that:
            - can be understood without the earlier context
            - includes all relevant constraints/filters/entities explicitly
            - keeps the user's intention and domain

        Rules:
        - Do NOT output explanations.
        - Do NOT mention that you used context.
        - Do NOT label sections.
        - Output ONLY the simplified query as plain text.
    """).strip()

    def __init__(
        self,
        api_key: str,
        memory: Optional[ConversationMemory] = None,
        model_name: str = "gemini-2.5-flash",
    ):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.memory = memory or ConversationMemory()

    def simplify(self, current_user_query: str) -> str:
        """
        Given the current user query, produce a context-aware simplified query.
        """
        context_text = self.memory.to_context_string()

        user_prompt = textwrap.dedent(f"""
            Conversation history (previous queries and answers):

            {context_text if context_text else "[No previous turns]"}

            Current user query:
            {current_user_query}

            Task:
            Based on the above history and the current query, output a single, explicit, simplified query.
        """).strip()

        # For Gemini, we can just concatenate system + user into one prompt.
        full_prompt = self.SYSTEM_PROMPT + "\n\n" + user_prompt

        try:
            response = self.model.generate_content(full_prompt)
            simplified_query = (response.text or "").strip()
            if not simplified_query:
                return current_user_query
            return simplified_query

        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            return current_user_query

    def add_turn(self, user_query: str, assistant_response: str) -> None:
        """
        Add a turn to conversation memory.
        """
        self.memory.add_turn(user=user_query, assistant=assistant_response)


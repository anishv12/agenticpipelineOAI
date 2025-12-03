from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import List, Optional

from src.utils.llm_client import GeminiClient


@dataclass
class Turn:
    user: str
    assistant: str


class MemoryAgent:
    """
    Manages conversation history and provides context-aware query simplification.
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

    def __init__(self, llm: GeminiClient | None = None, max_turns: int = 10) -> None:
        self.llm = llm
        self.max_turns = max_turns
        self.turns: List[Turn] = []

    def add_turn(self, user: str, assistant: str) -> None:
        self.turns.append(Turn(user=user, assistant=assistant))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def to_context_string(self) -> str:
        lines = []
        for i, t in enumerate(self.turns, start=1):
            lines.append(f"Turn {i}:")
            lines.append(f"  User: {t.user}")
            lines.append(f"  Assistant: {t.assistant}")
        return "\n".join(lines)

    def simplify_query(self, user_query: str) -> str:
        """
        Simplifies the user query using conversation context if available.
        """
        if not self.llm:
            return user_query

        context_text = self.to_context_string()
        if not context_text:
            return user_query

        user_prompt = textwrap.dedent(f"""
            Conversation history (previous queries and answers):

            {context_text}

            Current user query:
            {user_query}

            Task:
            Based on the above history and the current query, output a single, explicit, simplified query.
        """).strip()

        full_prompt = f"{self.SYSTEM_PROMPT}\n\n{user_prompt}"
        
        simplified = self.llm.generate(full_prompt).strip()
        
        # Fallback if LLM fails or returns empty
        if not simplified or "[Gemini Error" in simplified:
            return user_query
            
        return simplified

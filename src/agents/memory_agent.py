from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Any
import textwrap

from src.utils.llm_client import GeminiClient


# -----------------------------
# 1. Basic Turn + Short-Term Memory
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

    def clear(self) -> None:
        self.turns.clear()

    def to_context_string(self) -> str:
        """
        Convert stored turns into a compact text block.
        """
        lines = []
        for i, t in enumerate(self.turns, start=1):
            lines.append(f"Turn {i}:")
            lines.append(f"  User: {t.user}")
            lines.append(f"  Assistant: {t.assistant}")
        return "\n".join(lines)


# -----------------------------
# 2. Episodic (Long-Term) Memory
# -----------------------------

@dataclass
class EpisodeSummary:
    id: int
    summary: str


class EpisodicMemory:
    """
    Stores summaries of past conversation chunks.
    You can later score them for relevance to the current query.
    """

    def __init__(self) -> None:
        self.episodes: List[EpisodeSummary] = []
        self._next_id: int = 1

    def add_summary(self, summary_text: str) -> None:
        ep = EpisodeSummary(id=self._next_id, summary=summary_text)
        self._next_id += 1
        self.episodes.append(ep)

    def search(self, query: str, top_k: int = 3) -> List[EpisodeSummary]:
        """
        Very simple lexical relevance scoring.
        Later you can replace this with embeddings.
        """
        if not self.episodes:
            return []

        query_tokens = set(query.lower().split())
        scored: List[Any] = []

        for ep in self.episodes:
            text = ep.summary.lower()
            score = sum(1 for tok in query_tokens if tok in text)
            scored.append((score, ep))

        # Sort by score desc, filter out zero matches
        scored.sort(key=lambda x: x[0], reverse=True)
        non_zero = [ep for score, ep in scored if score > 0]

        return non_zero[:top_k]


# -----------------------------
# 3. Hierarchical Memory (Short-Term + Episodic)
# -----------------------------

class HierarchicalMemory:
    """
    Short-term memory = raw recent turns.
    Long-term (episodic) memory = summaries of older chunks.

    Workflow:
    - Add each turn into short-term.
    - Every `summary_every_n_turns`, summarize the short-term buffer
      with the LLM and store that in episodic memory.
    - Use both episodic (relevant summaries) and short-term for context.
    """

    def __init__(
        self,
        llm: GeminiClient,
        short_term_max_turns: int = 10,
        summary_every_n_turns: int = 8,
    ):
        self.short_term = ConversationMemory(max_turns=short_term_max_turns)
        self.episodic = EpisodicMemory()
        self.llm = llm
        self.summary_every_n_turns = summary_every_n_turns
        self._turns_since_last_summary = 0

    def add_turn(self, user: str, assistant: str) -> None:
        self.short_term.add_turn(user, assistant)
        self._turns_since_last_summary += 1

        # When enough turns accumulate, summarize them into long-term memory
        if self._turns_since_last_summary >= self.summary_every_n_turns:
            self._summarize_short_term()
            self._turns_since_last_summary = 0

    def _summarize_short_term(self) -> None:
        """
        Use the LLM to summarize recent short-term memory into an episode.
        Then clear (or partially clear) the short-term buffer.
        """
        recent_text = self.short_term.to_context_string()
        if not recent_text.strip():
            return

        prompt = textwrap.dedent(f"""
            You are summarizing a chunk of conversation for long-term memory.

            Conversation chunk:
            {recent_text}

            Task:
            - Produce a concise summary (3-6 bullet points or short paragraphs)
              capturing the key facts, decisions, user preferences, and
              important context that might be useful in future turns.
            - Do NOT include unimportant small talk.
        """).strip()

        try:
            summary_text = self.llm.generate(prompt).strip()
            if summary_text and "[Gemini Error" not in summary_text:
                self.episodic.add_summary(summary_text)
                # Strategy: keep a small tail of recent turns instead of wiping all
                self.short_term.turns = self.short_term.turns[-3:]
        except Exception as e:
            print(f"Error summarizing short-term memory: {e}")
            # If summarization fails, just keep the short-term as-is.

    def build_context(self, current_query: str) -> str:
        """
        Build hierarchical context for the current query:
        - relevant episodic summaries (long-term)
        - recent short-term turns
        """
        recent_ctx = self.short_term.to_context_string()
        relevant_eps = self.episodic.search(current_query, top_k=3)

        if relevant_eps:
            parts = []
            for ep in relevant_eps:
                parts.append(f"[Episode {ep.id}]\n{ep.summary}")
            long_term_block = "\n\n".join(parts)
        else:
            long_term_block = "[No relevant long-term memories]"

        short_term_block = recent_ctx if recent_ctx else "[No recent turns]"

        return textwrap.dedent(f"""
            Long-term (episodic) memory:
            {long_term_block}

            Short-term memory (recent turns):
            {short_term_block}
        """).strip()
    
    def to_context_string(self) -> str:
        """
        Compatibility method for Pipeline. 
        Returns the full context string (Short + Long term).
        """
        # We don't have the query here, so we just return everything or a default view.
        # Ideally, pipeline should pass query to to_context_string, but it doesn't currently.
        # For now, we'll just return short-term + all episodes (or last few).
        
        recent_ctx = self.short_term.to_context_string()
        
        # Just dump all episodes for now if no query provided
        if self.episodic.episodes:
            parts = []
            for ep in self.episodic.episodes[-3:]: # Last 3 episodes
                parts.append(f"[Episode {ep.id}]\n{ep.summary}")
            long_term_block = "\n\n".join(parts)
        else:
            long_term_block = "[No relevant long-term memories]"
            
        return textwrap.dedent(f"""
            Long-term (episodic) memory:
            {long_term_block}

            Short-term memory (recent turns):
            {recent_ctx}
        """).strip()


# -----------------------------
# 4. Memory Agent (formerly ContextAwareQuerySimplifier)
# -----------------------------

class MemoryAgent:
    """
    Uses an LLM (Gemini) to simplify a user query based
    on hierarchical memory (short-term + episodic summaries).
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
        llm: GeminiClient | None = None,
        memory: Optional[HierarchicalMemory] = None,
    ):
        self.llm = llm or GeminiClient()
        self.memory = memory or HierarchicalMemory(llm=self.llm)

    def simplify_query(self, current_user_query: str) -> str:
        """
        Given the current user query, produce a context-aware simplified query.
        """
        context_text = self.memory.build_context(current_user_query)

        user_prompt = textwrap.dedent(f"""
            Conversation memory:

            {context_text}

            Current user query:
            {current_user_query}

            Task:
            Based on the above memory and the current query, output a single,
            explicit, simplified query.
        """).strip()

        full_prompt = self.SYSTEM_PROMPT + "\n\n" + user_prompt

        try:
            simplified_query = self.llm.generate(full_prompt).strip()
            if not simplified_query or "[Gemini Error" in simplified_query:
                return current_user_query
            return simplified_query

        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            return current_user_query

    def add_turn(self, user: str, assistant: str) -> None:
        """
        Add a turn to hierarchical memory.
        """
        self.memory.add_turn(user=user, assistant=assistant)
    
    def to_context_string(self) -> str:
        """
        Delegates to memory's to_context_string.
        """
        return self.memory.to_context_string()

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import os

from dotenv import load_dotenv
from google import generativeai as genai

from src.agents.consolidator import Consolidator, ConsolidatedOutput
from src.agents.memory_agent import MemoryAgent
from src.agents.query_planner import PlannedQuery, QueryPlanner
from src.agents.tool_router import ToolDecision, ToolRouter
from src.tools.base import ToolInterface


class GeminiClient:
    """Lightweight wrapper around Gemini Pro 2.5 with graceful fallback."""

    def __init__(self, model_name: str = "gemini-pro-2.5") -> None:
        load_dotenv()
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.model_name = model_name
        self.client = None
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.client = genai.GenerativeModel(model_name)

    def generate(self, prompt: str) -> str:
        if not self.client:
            return f"[Gemini stub response]\n{prompt}"
        response = self.client.generate_content(prompt)
        return response.text or ""

    def choose_tools(self, query: str, tool_descriptions: Dict[str, str]) -> List[str]:
        """Ask Gemini which tools to invoke for the current query."""
        if not tool_descriptions:
            return []
        catalog = "\n".join(f"- {name}: {desc}" for name, desc in tool_descriptions.items())
        prompt = (
            "System: You decide which tools to call for the user query. "
            "Respond with a comma-separated list of tool names and nothing else.\n"
            f"Available tools:\n{catalog}\n\n"
            f"User query: {query}\n"
            "Answer:"
        )
        raw = self.generate(prompt)
        selections: List[str] = []
        for token in raw.replace("\n", ",").split(","):
            cleaned = token.strip().lower().strip("-• ")
            if cleaned and cleaned in tool_descriptions:
                selections.append(cleaned)
        return selections


@dataclass
class PipelineTelemetry:
    plans: List[PlannedQuery] = field(default_factory=list)
    decisions: List[ToolDecision] = field(default_factory=list)
    consolidation_rounds: List[ConsolidatedOutput] = field(default_factory=list)
    memory_snapshots: List[Dict[str, str]] = field(default_factory=list)


class AgenticPipeline:
    def __init__(
        self,
        tools: Dict[str, ToolInterface],
        planner: QueryPlanner | None = None,
        router: ToolRouter | None = None,
        consolidator: Consolidator | None = None,
        memory_agent: MemoryAgent | None = None,
        llm: GeminiClient | None = None,
    ) -> None:
        self.tools = tools
        self.planner = planner or QueryPlanner()
        self.llm = llm or GeminiClient()
        tool_descriptions = {
            name: getattr(tool, "description", f"{name} tool")
            for name, tool in tools.items()
        }
        self.router = router or ToolRouter(
            tools,
            selector=self.llm.choose_tools,
            tool_descriptions=tool_descriptions,
        )
        self.consolidator = consolidator or Consolidator()
        self.memory = memory_agent or MemoryAgent()

    def run(self, user_query: str, max_rounds: int = 2) -> Dict[str, object]:
        telemetry = PipelineTelemetry()
        plans = self.planner.decompose(user_query)
        telemetry.plans = plans

        consolidated_chunks: List[str] = []
        consolidated_reasoning: List[str] = []

        for plan in plans:
            round_idx = 0
            round_sufficient = False
            while round_idx < max_rounds and not round_sufficient:
                decisions = self.router.decide(plan.query)
                telemetry.decisions.extend(decisions)
                results = self.router.run_tools(plan.query, [d.tool_name for d in decisions])
                for result in results:
                    self.memory.store(plan.query, result)
                consolidated = self.consolidator.merge(results)
                telemetry.consolidation_rounds.append(consolidated)
                consolidated_chunks.extend(consolidated.chunks)
                consolidated_reasoning.extend(consolidated.reasoning)
                round_sufficient = consolidated.sufficient
                if not round_sufficient:
                    # ensure fact tool is attempted next
                    if not any(dec.tool_name == "fact" for dec in decisions):
                        fallback_results = self.router.run_tools(plan.query, ["fact"])
                        for result in fallback_results:
                            self.memory.store(plan.query, result)
                        consolidated = self.consolidator.merge(fallback_results)
                        telemetry.consolidation_rounds.append(consolidated)
                        consolidated_chunks.extend(consolidated.chunks)
                        consolidated_reasoning.extend(consolidated.reasoning)
                        round_sufficient = consolidated.sufficient
                round_idx += 1

        telemetry.memory_snapshots = self.memory.summarize()
        final_context = "\n".join(consolidated_chunks) or "No supporting chunks found."
        reasoning_section = "\n".join(consolidated_reasoning)
        prompt = (
            "System: You are an evidence-based analyst for call-centre operations.\n"
            f"Context:\n{final_context}\n\nReasoning log:\n{reasoning_section}\n\n"
            f"User question: {user_query}\nProvide a factual, numerical when relevant, grounded answer."
        )
        answer = self.llm.generate(prompt)

        return {
            "answer": answer,
            "telemetry": telemetry,
        }

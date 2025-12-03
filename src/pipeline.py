from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os

from dotenv import load_dotenv
from google import generativeai as genai

from src.agents.consolidator import Consolidator, ConsolidatedOutput
from src.agents.memory_agent import MemoryAgent
from src.agents.question_cache import QuestionCache
from src.agents.query_planner import PlannedQuery, QueryPlanner
from src.agents.tool_router import ToolDecision, ToolRouter
from src.tools.base import ToolInterface
from src.tools.fast_fact import FastFactStore


from src.utils.llm_client import GeminiClient


@dataclass
class PipelineTelemetry:
    plans: List[PlannedQuery] = field(default_factory=list)
    decisions: List[ToolDecision] = field(default_factory=list)
    consolidation_rounds: List[ConsolidatedOutput] = field(default_factory=list)
    memory_snapshots: List[Dict[str, str]] = field(default_factory=list)
    cache_summary: Optional[dict] = None


class AgenticPipeline:
    def __init__(
        self,
        tools: Dict[str, ToolInterface],
        planner: QueryPlanner | None = None,
        router: ToolRouter | None = None,
        consolidator: Consolidator | None = None,
        memory_agent: MemoryAgent | None = None,
        llm: GeminiClient | None = None,
        question_cache: QuestionCache | None = None,
        fast_fact_store: FastFactStore | None = None,
    ) -> None:
        self.tools = tools
        self.llm = llm or GeminiClient()
        self.memory = memory_agent or MemoryAgent(llm=self.llm)
        self.planner = planner or QueryPlanner()
        self.question_cache = question_cache or QuestionCache()
        self.fast_fact_store = fast_fact_store or FastFactStore()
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

    def run(self, user_query: str, max_rounds: int = 2) -> Dict[str, object]:
        telemetry = PipelineTelemetry()
        use_cache = self.question_cache.should_use_cache(user_query)
        has_fast_fact = self.fast_fact_store.has_match(user_query)
        
        # 1. Simplify Query (Context-Awareness) using MemoryAgent
        simplified_query = self.memory.simplify_query(user_query)
        
        # 2. Decompose (naive)
        plans = self.planner.decompose(simplified_query)
        telemetry.plans = plans

        consolidated_chunks: List[str] = []
        consolidated_reasoning: List[str] = []

        for plan in plans:
            current_query = plan.query
            iteration = 0
            round_sufficient = False
            
            # Keep track of all chunks collected for this plan
            collected_chunks: List[str] = []
            
            while iteration < max_rounds and not round_sufficient:
                # 1. Check Fast Fact first (for refined query or initial)
                # We search for chunks relevant to the current (possibly refined) query
                cached_chunks = self.fast_fact_store.search(current_query)
                if cached_chunks:
                    # If we found relevant chunks in cache, add them and re-assess
                    # We don't increment iteration here necessarily, or maybe we do to prevent infinite cache loops
                    # But if cache hits, we might avoid calling tools.
                    # Let's treat cache hit as a "step".
                    new_from_cache = [c for c in cached_chunks if c not in collected_chunks]
                    if new_from_cache:
                        collected_chunks.extend(new_from_cache)
                        telemetry.decisions.append(ToolDecision(tool_name="fast_fact", rationale="cache hit"))
                        
                        # Assess sufficiency after cache hit
                        round_sufficient, refined_query = self.consolidator.assess_sufficiency(
                            plan.query, collected_chunks, self.llm
                        )
                        if round_sufficient:
                            break
                        if refined_query:
                            current_query = refined_query
                        iteration += 1
                        continue

                # 2. If not sufficient from cache, use Router
                decisions = self.router.decide(current_query)
                telemetry.decisions.extend(decisions)
                
                # Execute tools
                results = self.router.run_tools(current_query, [d.tool_name for d in decisions])
                
                # 3. Store in Fast Fact immediately
                new_chunks = []
                for result in results:
                    # Log to conversation memory
                    self.memory.add_turn(user=current_query, assistant=str(result))
                    for chunk in result.chunks:
                        new_chunks.append(chunk.transcript)
                
                if new_chunks:
                    self.fast_fact_store.add_chunks(new_chunks, metadata={"query": current_query})
                    collected_chunks.extend(new_chunks)

                # 4. Assess Sufficiency
                # We check if ALL collected chunks answer the ORIGINAL plan query
                # But we use the refined query for the next search
                round_sufficient, refined_query = self.consolidator.assess_sufficiency(
                    plan.query, collected_chunks, self.llm
                )
                
                # Create a snapshot for telemetry
                telemetry.consolidation_rounds.append(
                    ConsolidatedOutput(chunks=collected_chunks[:], reasoning=[f"Iter {iteration}: {current_query}"], sufficient=round_sufficient)
                )
                
                if round_sufficient:
                    break
                
                # 5. Prepare for next iteration
                if refined_query:
                    current_query = refined_query
                
                iteration += 1

            consolidated_chunks.extend(collected_chunks)

        # Store memory context as a single snapshot
        memory_context = self.memory.to_context_string()
        telemetry.memory_snapshots = [{"context": memory_context}] if memory_context else []
        telemetry.cache_summary = self.question_cache.summary()
        final_context = "\n".join(consolidated_chunks) or "No supporting chunks found."
        reasoning_section = "\n".join(consolidated_reasoning)
        prompt = (
            "System: You are an evidence-based analyst for call-centre operations.\n"
            f"Context:\n{final_context}\n\nReasoning log:\n{reasoning_section}\n\n"
            f"User question: {user_query}\nProvide a factual, numerical when relevant, grounded answer."
        )
        answer = self.llm.generate(prompt)

        if consolidated_chunks or consolidated_reasoning:
            if use_cache and self.question_cache.has_context():
                self.question_cache.extend_session(user_query, consolidated_chunks, consolidated_reasoning, answer)
            else:
                self.question_cache.start_session(user_query, consolidated_chunks, consolidated_reasoning, answer)
        else:
            if not use_cache:
                self.question_cache.start_session(user_query, [], [], answer)

        if answer:
            self.fast_fact_store.add_fact(user_query, answer)

        return {
            "answer": answer,
            "telemetry": telemetry,
        }

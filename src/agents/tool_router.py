from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from src.tools.base import ToolInterface, ToolResult


@dataclass
class ToolDecision:
    tool_name: str
    rationale: str


class ToolRouter:
    """Selects appropriate tools based on heuristic keyword matches."""

    def __init__(self, tools: Dict[str, ToolInterface]) -> None:
        self.tools = tools

    def decide(self, query: str) -> List[ToolDecision]:
        decisions: List[ToolDecision] = []
        lowered = query.lower()
        if any(keyword in lowered for keyword in ["why", "explain", "because"]):
            decisions.append(ToolDecision(tool_name="evidence", rationale="causal/explanatory"))
        if any(keyword in lowered for keyword in ["number", "percent", "%", "increase", "decrease"]):
            decisions.append(ToolDecision(tool_name="numerical", rationale="quantitative"))
        if not decisions:
            decisions.append(ToolDecision(tool_name="fact", rationale="default factual"))
        return decisions

    def run_tools(self, query: str, tool_names: Iterable[str]) -> List[ToolResult]:
        results: List[ToolResult] = []
        for name in tool_names:
            tool = self.tools.get(name)
            if not tool:
                continue
            results.append(tool.run(query))
        return results

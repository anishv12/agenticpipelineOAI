from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List

from src.tools.base import ToolInterface, ToolResult


@dataclass
class ToolDecision:
    tool_name: str
    rationale: str


ToolSelector = Callable[[str, Dict[str, str]], List[str]]


class ToolRouter:
    """Selects appropriate tools based on LLM recommendations with heuristic fallback."""

    def __init__(
        self,
        tools: Dict[str, ToolInterface],
        selector: ToolSelector | None = None,
        tool_descriptions: Dict[str, str] | None = None,
    ) -> None:
        self.tools = tools
        self.selector = selector
        self.tool_descriptions = tool_descriptions or {}

    def decide(self, query: str) -> List[ToolDecision]:
        available = self._describe_tools()
        chosen: List[str] = []
        rationale = "LLM-selected"

        if self.selector:
            try:
                chosen = self.selector(query, available)
                if not chosen:
                    rationale = "LLM returned no tools; heuristic fallback"
            except Exception as exc:  # pragma: no cover - defensive path
                rationale = f"LLM selector error ({exc}); heuristic fallback"
                chosen = []

        if not chosen:
            chosen = self._heuristic(query)
            rationale = "heuristic fallback"

        return [
            ToolDecision(tool_name=name, rationale=rationale)
            for name in chosen
            if name in self.tools
        ]

    def run_tools(self, query: str, tool_names: Iterable[str]) -> List[ToolResult]:
        results: List[ToolResult] = []
        for name in tool_names:
            tool = self.tools.get(name)
            if not tool:
                continue
            results.append(tool.run(query))
        return results

    def _heuristic(self, query: str) -> List[str]:
        """Fallback keyword-based routing."""
        lowered = query.lower()
        decisions: List[str] = []
        if any(keyword in lowered for keyword in ["why", "explain", "because"]):
            decisions.append("evidence")
        if any(keyword in lowered for keyword in ["number", "percent", "%", "increase", "decrease"]):
            decisions.append("numerical")
        if not decisions:
            decisions.append("fact")
        return decisions

    def _describe_tools(self) -> Dict[str, str]:
        descriptions: Dict[str, str] = {}
        for name, tool in self.tools.items():
            descriptions[name] = self.tool_descriptions.get(name) or getattr(tool, "description", f"{name} tool")
        return descriptions

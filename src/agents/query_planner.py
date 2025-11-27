from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class PlannedQuery:
    description: str
    query: str


class QueryPlanner:
    """Naive query decomposition placeholder."""

    def decompose(self, user_query: str) -> List[PlannedQuery]:
        if not user_query:
            return []
        segments = [seg.strip() for seg in user_query.split(" and ") if seg.strip()]
        if not segments:
            segments = [user_query]
        return [PlannedQuery(description=f"Sub-query {idx+1}", query=segment) for idx, segment in enumerate(segments)]

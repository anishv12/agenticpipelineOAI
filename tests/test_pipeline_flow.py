import unittest
from unittest.mock import MagicMock, call
from src.pipeline import AgenticPipeline, ToolDecision
from src.tools.base import ToolResult, ToolInterface
from src.agents.memory_agent import MemoryAgent
from src.agents.consolidator import Consolidator, ConsolidatedOutput
from src.agents.tool_router import ToolRouter
from src.agents.query_planner import QueryPlanner, PlannedQuery
from src.tools.fast_fact import FastFactStore

class TestPipelineFlow(unittest.TestCase):
    def setUp(self):
        self.mock_tools = {"fact": MagicMock(spec=ToolInterface)}
        self.mock_planner = MagicMock(spec=QueryPlanner)
        self.mock_router = MagicMock(spec=ToolRouter)
        self.mock_consolidator = MagicMock(spec=Consolidator)
        self.mock_memory = MagicMock(spec=MemoryAgent)
        self.mock_llm = MagicMock()
        self.mock_fast_fact = MagicMock(spec=FastFactStore)

        self.pipeline = AgenticPipeline(
            tools=self.mock_tools,
            planner=self.mock_planner,
            router=self.mock_router,
            consolidator=self.mock_consolidator,
            memory_agent=self.mock_memory,
            llm=self.mock_llm,
            fast_fact_store=self.mock_fast_fact
        )

    def test_pipeline_flow_sequence(self):
        # Setup mocks
        query = "test query"
        self.mock_fast_fact.has_match.return_value = False
        self.mock_planner.decompose.return_value = [PlannedQuery("desc", query)]
        self.mock_router.decide.return_value = [ToolDecision("fact", "reason")]
        
        tool_result = ToolResult("fact", [], "reasoning")
        self.mock_router.run_tools.return_value = [tool_result]
        
        # Memory process returns same results
        self.mock_memory.process.return_value = [tool_result]
        
        # Consolidator returns sufficient result
        self.mock_consolidator.merge.return_value = ConsolidatedOutput([], [], True)
        
        self.mock_llm.generate.return_value = "Final Answer"

        # Run pipeline
        self.pipeline.run(query)

        # Verify Sequence
        # 1. Planner
        self.mock_planner.decompose.assert_called_once_with(query)
        
        # 2. Router Decide
        self.mock_router.decide.assert_called_once_with(query)
        
        # 3. Router Run Tools
        self.mock_router.run_tools.assert_called_once_with(query, ["fact"])
        
        # 4. Memory Store (called for each result)
        self.mock_memory.store.assert_called()
        
        # 5. Memory Process (The new hook!)
        self.mock_memory.process.assert_called_once_with(query, [tool_result])
        
        # 6. Consolidator Merge
        self.mock_consolidator.merge.assert_called_once_with([tool_result])
        
        # 7. LLM Generate
        self.mock_llm.generate.assert_called_once()
        
        # 8. Fast Fact Store Add
        self.mock_fast_fact.add_fact.assert_called_once_with(query, "Final Answer")

    def test_fast_fact_integration(self):
        # Test that fast fact tool is added if store has match
        query = "cached query"
        self.mock_fast_fact.has_match.return_value = True
        self.mock_planner.decompose.return_value = [PlannedQuery("desc", query)]
        self.mock_router.decide.return_value = [ToolDecision("fact", "reason")]
        self.mock_consolidator.merge.return_value = ConsolidatedOutput([], [], True)
        
        self.pipeline.run(query)
        
        # Verify fast_fact was added to decisions
        # The router.run_tools call should include "fast_fact"
        call_args = self.mock_router.run_tools.call_args
        self.assertIn("fast_fact", call_args[0][1])

if __name__ == "__main__":
    unittest.main()

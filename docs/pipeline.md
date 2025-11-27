# Pipeline Architecture

## High-level flow
1. **Main LLM (Gemini Pro 2.5)** receives the user query and performs query decomposition/expansion.
2. **Query Planner** maps decomposed intents into actionable sub-queries.
3. **Tool Router** selects one or more placeholder tools (Evidence, Fact Retrieval, Numerical Analysis) and invokes them against the transcript store.
4. **Consolidator Agent** merges tool responses. If evidence is insufficient, it loops back to the Tool Router for additional calls.
5. **Memory Agent** stores every retrieved chunk keyed by query context for fast follow-ups.
6. **Response Synthesizer** (Main LLM) reviews consolidated evidence + memory to craft the final answer.

## Components
- src/data/transcript_store.py: lightweight loader/search abstraction.
- src/tools/*.py: tool stubs with deterministic mocked responses until real integrations are available.
- src/agents/query_planner.py: keyword-based decomposition placeholder ready for LLM integration.
- src/agents/tool_router.py: scoring heuristic to decide which tools to call and when to retry.
- src/agents/memory_agent.py: simple in-memory key/value store with fuzzy lookup.
- src/agents/consolidator.py: dedupes chunks, evaluates sufficiency, and signals whether another tool pass is needed.
- src/pipeline.py: orchestrates the loop and surfaces telemetry for debugging.

## Future work
- Replace tool stubs with real retrieval / analytics services.
- Swap heuristic planner with actual Gemini function-calling or ReAct style prompting.
- Persist memory to a vector DB for multi-session continuity.
- Add evaluation harness for regression testing on reference questions.

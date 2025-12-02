# Tool Selection Inspector

This utility helps you understand which tool(s) the agentic pipeline would select for any given query **without actually running the tools**.

## Usage Methods

### Method 1: Standalone Inspector Script

Use the dedicated `inspect_tool.py` script to quickly check tool selection:

```bash
# Verbose output with rich formatting
python inspect_tool.py --query "Why did the customer cancel?"

# Simple output
python inspect_tool.py --query "What percentage of calls mention billing?" --simple
```

### Method 2: Verbose Mode in Main Pipeline

Run the main pipeline with the `--verbose-tools` flag to see tool selection during execution:

```bash
python main.py --query "Why did the customer cancel?" --verbose-tools
```

This will print tool selection information like:
```
[TOOL SELECTION] Query: Why did the customer cancel?
[TOOL SELECTION] Selected tools: evidence, fact
[TOOL SELECTION] Selection method: LLM-selected
```

### Method 3: Programmatic Usage

Use the helper functions directly in your Python code:

```python
from src.utils.tool_inspector import inspect_tool_selection, inspect_tool_selection_simple
from src.agents.tool_router import ToolRouter

# ... initialize your router ...

# Verbose inspection with rich table
decisions = inspect_tool_selection("Why did the customer cancel?", router, verbose=True)

# Simple inspection
inspect_tool_selection_simple("What percentage of calls mention billing?", router)

# Get decisions without printing
decisions = inspect_tool_selection("Your query here", router, verbose=False)
for decision in decisions:
    print(f"Tool: {decision.tool_name}, Rationale: {decision.rationale}")
```

## What It Shows

The inspector reveals:
- **Tool Name**: Which tool(s) were selected (e.g., `fact`, `evidence`, `numerical`)
- **Rationale**: How the tool was selected:
  - `LLM-selected`: The Gemini LLM chose this tool
  - `heuristic fallback`: Keyword-based fallback was used
  - `forced follow-up cache`: Cache tool was forced for follow-up queries
  - `fast-fact match`: Fast fact cache had a match

## Available Tools

The pipeline has the following tools:
- **evidence**: RAG-based evidence retrieval for "why" questions
- **fact**: CRAG-based fact retrieval for factual questions
- **numerical**: Numerical analysis for percentage/count queries
- **cache**: Session cache for follow-up questions
- **fast_fact**: Fast fact store for previously answered questions

## Examples

```bash
# Check what tool handles factual questions
python inspect_tool.py --query "What is the main reason for cancellations?"

# Check what tool handles numerical questions
python inspect_tool.py --query "What percentage of customers mention billing issues?"

# Check what tool handles explanatory questions
python inspect_tool.py --query "Why do customers prefer email support?"
```

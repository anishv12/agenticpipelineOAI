# 🤖 Agentic Call-Centre Analytics Pipeline

A sophisticated multi-tool retrieval system for call center analytics, powered by Gemini 2.5 Pro and specialized evidence retrieval tools.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 🎯 Overview

This project implements an **agentic retrieval pipeline** specifically designed for call center transcript analysis. It intelligently routes queries to specialized tools, retrieves relevant evidence, and generates grounded answers with citations.

### Key Features

- 🧠 **Intelligent Tool Routing** - LLM-based tool selection with heuristic fallback
- 🔍 **Multi-Tool Architecture** - Evidence, Fact (CRAG), Cache, and Fast Fact tools
- 💬 **Session Memory** - Caches context for follow-up questions
- 📊 **Structured Output** - JSON format with answer and evidence citations
- 🎨 **Multiple Interfaces** - CLI, Web (Gradio), and Interactive modes
- 🚀 **Advanced Retrieval** - Orthogonal evidence, CRAG, and Causal RAG options

---

## 🏗️ Architecture

```mermaid
graph TB
    User[User Query] --> Memory[Memory Agent<br/>Context & Simplification]
    Memory --> Planner[Query Planner<br/>Decomposition]
    Planner --> LoopStart{Iterative Loop}
    
    LoopStart --> FastFact[Fast Fact Store<br/>Cache Check]
    FastFact -- Hit --> Consolidator
    FastFact -- Miss --> Router[Tool Router]
    
    Router --> Evidence[Orthogonal Evidence<br/>Retriever]
    Router --> Fact[Fact Tool<br/>CRAG]
    
    Evidence --> Consolidator[Consolidator<br/>Sufficiency Check]
    Fact --> Consolidator
    
    Consolidator -- Insufficient --> Refine[Refine Query]
    Refine --> LoopStart
    
    Consolidator -- Sufficient --> Generator[Gemini 2.5 Pro<br/>Final Answer]
    Generator --> Output[Structured Output]
```

---

## 📁 Project Structure

```
agenticpipelineOAI-1/
├── main.py                   # CLI entry point
├── app.py                    # Gradio web interface
├── app_streamlit.py          # Streamlit web interface (Recommended)
├── interactive_session.py    # Interactive multi-turn mode (Terminal)
├── requirements.txt          # Python dependencies
│
├── src/                      # Source code
│   ├── pipeline.py           # Main orchestrator
│   ├── agents/               # Agent components
│   │   ├── tool_router.py    # Tool selection
│   │   ├── consolidator.py   # Result merging
│   │   ├── query_planner.py  # Query decomposition
│   │   ├── question_cache.py # Session caching
│   │   └── memory_agent.py   # Memory management & Query Simplification
│   └── tools/                # Tool implementations
│       ├── evidence_orthogonal.py # Orthogonal evidence retrieval (Primary)
│       ├── fact.py           # Fact extraction
│       ├── cache.py          # Session cache
│       └── fast_fact.py      # Fast fact lookup
│
├── data/                     # Data organized by use case
│   ├── evidence/             # Evidence retrieval data (Orthogonal embeddings)
│   └── transcripts/          # Call transcripts
│
├── tests/                    # Test suite
├── scripts/                  # Utility scripts
├── notebooks/                # Jupyter notebooks
└── docs/                     # Documentation
```

See [`docs/DIRECTORY_STRUCTURE.md`](docs/DIRECTORY_STRUCTURE.md) for complete structure.

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd agenticpipelineOAI-1

# Create virtual environment (Python 3.11+)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the Pipeline

#### Interactive Terminal Session (Recommended for Testing)
Run the interactive session directly in your terminal. This mode supports multi-turn conversations and live logging.

```bash
python interactive_session.py
```

#### Streamlit Web Interface
A modern, chat-based web interface with sidebar logs.

```bash
python -m streamlit run app_streamlit.py
```

#### Gradio Web Interface
Legacy web interface.

```bash
python app.py
```

#### CLI Single Query
```bash
python main.py --query "Why did customers cancel their subscriptions?"
```

---

## 🔧 Available Tools

### 1. **Evidence Tool** (`evidence.py`)
- **Method**: Orthogonal causal evidence retrieval
- **Best for**: "Why" questions, explanations, causality
- **Data**: Pre-computed embeddings with dual-hypothesis projection

### 2. **Fact Tool** (`fact.py`)
- **Method**: CRAG (Clustering-based RAG) with ChromaDB
- **Best for**: Specific facts, entities, error codes
- **Pipeline**: Retrieve (100) → Cluster (6) → Extract → Aggregate

### 3. **Cache Tool** (`cache.py`)
- **Method**: Session context lookup
- **Best for**: Follow-up questions
- **Trigger**: Token overlap, follow-up keywords, short queries

### 4. **Fast Fact Tool** (`fast_fact.py`)
- **Method**: Token-based matching of prior Q&A
- **Best for**: Similar questions asked before
- **Storage**: Last 50 Q&A pairs

### 5. **Causal RAG Tool** (`causal_rag_evidence.py`) - NEW! 🆕
- **Method**: Motif-based patterns + velocity scoring
- **Best for**: Causal triggers, "why" questions
- **Features**: Coreference resolution, multi-turn support
- **Status**: Standalone (not in pipeline yet)

See [`docs/CAUSAL_RAG_README.md`](docs/CAUSAL_RAG_README.md) for details.

---

## 📊 Example Usage

### Basic Query
```bash
$ python main.py --query "What are the main customer complaints?"

═══════════════════════════════════════════════════════════
Answer
═══════════════════════════════════════════════════════════
Based on the call transcripts, the primary customer complaints are:
1. Billing errors (15 cases of duplicate charges)
2. Long wait times (average 12 minutes)
3. Unresolved technical issues (8 cases)

═══════════════════════════════════════════════════════════
Telemetry
═══════════════════════════════════════════════════════════
Planned queries: 1
Decisions made: 2
Tools selected: evidence, fact
Consolidation rounds: 1
Memory entries: 2
Fast facts stored: 1
```

### Multi-Turn Conversation
```bash
$ python interactive_session.py

> What billing issues occurred?
[System retrieves evidence and facts]

> Why did that happen?
[System uses cache + new evidence for context-aware answer]
```

---

## 🧪 Testing

### Run All Tests
```bash
# Using pytest
pytest tests/

# Or run individual tests
python tests/test_pipeline.py
python tests/test_tool_selection.py
python tests/test_causal_rag_evidence.py
```

### Test Coverage
- ✅ Pipeline integration
- ✅ Tool selection logic
- ✅ Evidence retrieval
- ✅ Fact extraction
- ✅ Cache behavior
- ✅ Interactive flow
- ✅ Edge cases

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [`docs/DIRECTORY_STRUCTURE.md`](docs/DIRECTORY_STRUCTURE.md) | Complete project structure |
| [`docs/CAUSAL_RAG_README.md`](docs/CAUSAL_RAG_README.md) | Causal RAG tool guide |
| [`docs/GRADIO_README.md`](docs/GRADIO_README.md) | Web interface documentation |
| [`docs/INTERACTIVE_SESSION.md`](docs/INTERACTIVE_SESSION.md) | Interactive mode guide |
| [`docs/pipeline.md`](docs/pipeline.md) | Pipeline architecture |

---

## 🛠️ Advanced Usage

### Custom Tool Configuration

```python
from src.tools.evidence import EvidenceTool
from src.tools.fact import FactTool
from src.pipeline import AgenticPipeline

# Initialize tools with custom settings
tools = {
    "evidence": EvidenceTool(
        data_path="data/evidence/orthogonal",
        top_k=10
    ),
    "fact": FactTool(
        chroma_db_path="data/fact/chroma_db_local_bge",
        initial_k=150,
        num_clusters=8
    ),
}

# Create pipeline
pipeline = AgenticPipeline(tools=tools)

# Run query
result = pipeline.run("Your query here", verbose_tools=True)
```

### Adding the Causal RAG Tool

```python
from src.tools.causal_rag_evidence import CausalRAGEvidenceRetriever

tools["causal_rag"] = CausalRAGEvidenceRetriever(
    data_dir="data/causal_rag"
)
```

---

## 🎛️ Configuration

### Environment Variables
```env
GEMINI_API_KEY=your_key_here
```

### Pipeline Settings
- `max_rounds`: Maximum retrieval rounds (default: 2)
- `verbose_tools`: Print tool selection details (default: False)

### Tool Parameters
- **Evidence**: `top_k=5` (number of conversation turns)
- **Fact**: `initial_k=100`, `num_clusters=6` (CRAG parameters)
- **Cache**: `follow_up_limit=5` (max follow-ups)
- **Fast Fact**: `max_entries=50`, `min_overlap=2` (storage limits)

---

## 📈 Performance

| Metric | Value |
|--------|-------|
| Query Time | ~5-10 seconds |
| Evidence Retrieval | ~2-3 seconds |
| Fact Extraction | ~3-5 seconds |
| Memory Usage | ~2-3 GB (with indices loaded) |
| Supported Queries | Unlimited |
| Session Caching | Up to 5 follow-ups |

---

## 🔍 Tool Routing Logic

### LLM-Based Selection (Primary)
Gemini analyzes the query and selects appropriate tools based on:
- Query intent (why, what, how many)
- Information type needed (evidence, facts, context)
- Tool descriptions and capabilities

### Heuristic Fallback (Backup)
If LLM fails, keyword-based routing:
- "why", "explain", "because" → **evidence**
- "how many", "count", "total" → **evidence**
- Default → **fact**

### Forced Injection
System automatically adds:
- **cache** - If follow-up question detected
- **fast_fact** - If similar question answered before

---

## 🐛 Troubleshooting

### Common Issues

**"GEMINI_API_KEY not found"**
- Ensure `.env` file exists with valid API key
- Check environment variable is loaded

**"No cached context available"**
- First query in session (expected behavior)
- Cache clears after 5 follow-ups

**"ChromaDB not found"**
- Extract `data/fact/chroma_db_local_bge.zip`
- Verify path in `src/tools/fact.py`

**Slow performance**
- First query loads models (expected)
- Subsequent queries are faster
- Consider GPU for embeddings

See [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) for more.

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Update documentation
5. Submit a pull request

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **Gemini 2.5 Pro** - Primary LLM for reasoning and generation
- **FAISS** - Fast similarity search
- **ChromaDB** - Vector database for fact retrieval
- **Sentence Transformers** - Embedding models
- **Gradio** - Web interface framework

---

## 📞 Support

- **Documentation**: See `docs/` directory
- **Issues**: Open a GitHub issue
- **Questions**: Check existing documentation first

---

## 🗺️ Roadmap

- [ ] Add more specialized tools (numerical, temporal)
- [ ] Implement streaming responses
- [ ] Add multi-language support
- [ ] GPU acceleration for embeddings
- [ ] Custom motif creation for Causal RAG
- [ ] API endpoint deployment
- [ ] Real-time analytics dashboard

---

## 📊 Project Stats

- **Lines of Code**: ~5,000+
- **Tools**: 5 (+ 1 standalone)
- **Agents**: 5
- **Tests**: 11
- **Documentation**: 8 files
- **Supported Query Types**: Why, What, How many, Follow-ups

---

**Built with ❤️ for call center analytics**

Last Updated: 2025-12-02

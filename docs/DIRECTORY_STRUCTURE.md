# 📁 Project Directory Structure

## Root Directory
```
agenticpipelineOAI-1/
├── .env                        # Environment variables (API keys)
├── .gitattributes             # Git configuration
├── README.md                  # Main project documentation
├── requirements.txt           # Python dependencies
├── pyproject.toml            # Project metadata
├── main.py                   # Main entry point for CLI
├── app.py                    # Gradio web interface
├── interactive_session.py    # Interactive multi-turn session
│
├── src/                      # Source code
│   ├── __init__.py
│   ├── pipeline.py           # Main pipeline orchestrator
│   ├── agents/               # Agent components
│   ├── tools/                # Tool implementations
│   ├── data/                 # Data handling utilities
│   └── utils/                # Utility functions
│
├── data/                     # Data files organized by use case
│   ├── causal_rag/           # Causal RAG evidence data
│   ├── evidence/             # Evidence retrieval data
│   ├── fact/                 # Fact tool data (ChromaDB)
│   └── transcripts/          # Call transcript data
│
├── tests/                    # Test files
├── scripts/                  # Utility scripts
├── notebooks/                # Jupyter notebooks
└── docs/                     # Documentation
```

---

## 📂 Detailed Structure

### `src/` - Source Code

#### `src/agents/` - Agent Components
```
src/agents/
├── __init__.py
├── consolidator.py           # Merges tool outputs
├── memory_agent.py           # Memory management
├── query_planner.py          # Query decomposition
├── question_cache.py         # Session context caching
└── tool_router.py            # Tool selection and routing
```

#### `src/tools/` - Tool Implementations
```
src/tools/
├── __init__.py
├── base.py                   # ToolInterface protocol
├── cache.py                  # Cache tool
├── causal_rag_evidence.py    # Causal RAG evidence retriever (NEW)
├── evidence.py               # Orthogonal evidence retriever
├── evidence_orthogonal.py    # Orthogonal evidence implementation
├── evidence_rag.py           # RAG-based evidence retriever
├── fact.py                   # CRAG-based fact retrieval
├── fast_fact.py              # Fast fact lookup
├── hyde_evidence.py          # HyDE evidence (legacy)
├── hyde_evidence_rag.py      # HyDE RAG evidence (legacy)
└── numerical.py              # Numerical tool (placeholder)
```

#### `src/data/` - Data Utilities
```
src/data/
├── __init__.py
└── transcript_store.py       # Transcript storage and loading
```

#### `src/utils/` - Utility Functions
```
src/utils/
├── __init__.py
└── (utility modules)
```

---

### `data/` - Data Files by Use Case

#### `data/causal_rag/` - Causal RAG Evidence Data
```
data/causal_rag/
├── span_index.json           # Dialogue span metadata (1.2 GB)
├── span_index.npy            # Span embeddings (1.0 GB)
├── motif_index.json          # Motif descriptions (1.3 MB)
└── motif_index.npy           # Motif embeddings (3.1 MB)
```

**Purpose**: Data for the Causal RAG Evidence Retriever tool
**Used by**: `src/tools/causal_rag_evidence.py`

#### `data/evidence/` - Evidence Retrieval Data
```
data/evidence/
├── orthogonal/
│   ├── turns_embeddings_combined.npy
│   └── metadata_combined.json
└── cache/
    ├── faiss_index.bin
    ├── embeddings.npy
    └── chunks.pkl
```

**Purpose**: Data for evidence retrieval tools
**Used by**: `src/tools/evidence.py`, `src/tools/evidence_rag.py`

#### `data/fact/` - Fact Tool Data
```
data/fact/
├── chroma_db_local_bge.zip   # ChromaDB archive (746 MB)
└── chroma_db_local_bge/      # Extracted ChromaDB (after unzip)
```

**Purpose**: ChromaDB database for CRAG-based fact retrieval
**Used by**: `src/tools/fact.py`

#### `data/transcripts/` - Call Transcript Data
```
data/transcripts/
├── transcripts.jsonl         # Main transcript file (if exists)
└── proprocessed_20kdata.json # Preprocessed 20k dataset (149 MB)
```

**Purpose**: Raw call transcript data
**Used by**: All tools for retrieval

---

### `tests/` - Test Files
```
tests/
├── test_api_key.py           # API key validation
├── test_causal_rag_evidence.py  # Causal RAG tool tests
├── test_edge_cases.py        # Edge case testing
├── test_evidence_retriever.py   # Evidence retriever tests
├── test_fact_tool.py         # Fact tool tests
├── test_integration.py       # Integration tests
├── test_interactive_flow.py  # Interactive session tests
├── test_orthogonal_evidence.py  # Orthogonal evidence tests
├── test_pipeline.py          # Pipeline tests
├── test_structured_output.py # Output format tests
└── test_tool_selection.py    # Tool routing tests
```

---

### `scripts/` - Utility Scripts
```
scripts/
├── build_index_gpu.py        # Build FAISS index on GPU
├── debug_fast_fact.py        # Debug fast fact store
├── evidence_retriever_extracted.py  # Extracted evidence code
├── extract_notebook.py       # Extract code from notebooks
├── fix_and_test_api.py       # API testing utilities
├── inspect_tool.py           # Tool inspection utilities
└── quick_api_test.py         # Quick API validation
```

---

### `notebooks/` - Jupyter Notebooks
```
notebooks/
├── causal_rag_notebook.ipynb           # Causal RAG implementation
├── decompose-query-and-hyde (1).ipynb  # Query decomposition + HyDE
├── Eigne_vector_difference_pipeline.ipynb  # Eigenvector analysis
├── notebookd1751aee97.ipynb            # Misc notebook
├── test_tool_router.ipynb              # Tool router experiments
├── tool_routing_experiment.ipynb       # Tool routing experiments
└── notebook_content.json               # Notebook metadata
```

---

### `docs/` - Documentation
```
docs/
├── CAUSAL_RAG_README.md      # Causal RAG tool documentation
├── CAUSAL_RAG_SUMMARY.md     # Causal RAG quick reference
├── GRADIO_README.md          # Gradio interface documentation
└── INTERACTIVE_SESSION.md    # Interactive session guide
```

---

## 🔧 Configuration Files

### `.env` - Environment Variables
```
GEMINI_API_KEY=your_api_key_here
```

### `requirements.txt` - Python Dependencies
```
sentence-transformers
faiss-cpu
google-generativeai
python-dotenv
rich
(and more...)
```

---

## 🚀 Entry Points

### Command Line Interface
```bash
# Main pipeline
python main.py --query "Your question here"

# With verbose tool selection
python main.py --query "Your question" --verbose-tools

# Interactive session
python interactive_session.py
```

### Web Interface
```bash
# Gradio app
python app.py
```

---

## 📊 Data Flow

```
User Query
    ↓
main.py / app.py / interactive_session.py
    ↓
src/pipeline.py (AgenticPipeline)
    ↓
src/agents/tool_router.py (ToolRouter)
    ↓
src/tools/* (Various Tools)
    ↓
data/* (Data Sources)
    ↓
Response
```

---

## 🎯 Tool → Data Mapping

| Tool | Data Directory | Files Used |
|------|---------------|------------|
| `causal_rag_evidence.py` | `data/causal_rag/` | span_index.*, motif_index.* |
| `evidence.py` | `data/evidence/orthogonal/` | turns_embeddings_combined.npy, metadata_combined.json |
| `evidence_rag.py` | `data/evidence/cache/` | faiss_index.bin, embeddings.npy, chunks.pkl |
| `fact.py` | `data/fact/` | chroma_db_local_bge/ |
| All tools | `data/transcripts/` | *.jsonl, *.json |

---

## 📝 Notes

### Clean Structure Benefits
- ✅ All tests in `tests/`
- ✅ All notebooks in `notebooks/`
- ✅ All scripts in `scripts/`
- ✅ All docs in `docs/`
- ✅ Data organized by use case
- ✅ Clean root directory

### Migration Notes
- All file paths in code remain valid (relative imports)
- Data paths are configurable in tool constructors
- No breaking changes to existing functionality

---

## 🔍 Finding Files

### By Purpose
- **Run the pipeline**: `main.py`
- **Web interface**: `app.py`
- **Test a tool**: `tests/test_<tool_name>.py`
- **Build indices**: `scripts/build_index_gpu.py`
- **Documentation**: `docs/`
- **Experiments**: `notebooks/`

### By Tool
- **Evidence retrieval**: `src/tools/evidence*.py` + `data/evidence/`
- **Fact retrieval**: `src/tools/fact.py` + `data/fact/`
- **Causal analysis**: `src/tools/causal_rag_evidence.py` + `data/causal_rag/`
- **Caching**: `src/tools/cache.py`, `src/tools/fast_fact.py`

---

**Last Updated**: 2025-12-02  
**Structure Version**: 2.0 (Reorganized)

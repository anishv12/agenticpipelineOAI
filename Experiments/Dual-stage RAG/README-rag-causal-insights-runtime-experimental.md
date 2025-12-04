**Dual-Stage Causal RAG — Experimental Runtime**

This repository file `rag-causal-insights-runtime-experimental.py` implements a dual-stage, causal-aware RAG pipeline that:
- rewrites queries with history, extracts filter metadata with an LLM,
- retrieves motif-level and span-level candidates from precomputed embedding indices,
- computes a hybrid "velocity + lexical" causal scoring to find causal windows,
- reranks candidate spans with a Cross-Encoder, and
- generates a structured causal report using the Google GenAI/Gemini model.

This README documents requirements, setup, expected inputs, runtime options, and troubleshooting guidance tailored for running the script on a capable machine.

**Location**: `Experiments/Dual-stage RAG/rag-causal-insights-runtime-experimental.py`

---

**What this script expects**
- Precomputed span dataset files under `INDICES_DIR` (default `./dataset`). Specifically:
  - `span_index.json` — a JSON array of span objects. Each object must include keys: `span_id`, `transcript_id`, `turn_start`, `turn_end`, `text`, and `metadata` (a dict).
  - `span_index.npy` — a 2D NumPy array with shape `(n_spans, dim)` containing float32 embeddings aligned in index order with the JSON array.
  - (Optional) `motif_index.json` and `motif_index.npy` for motif-level retrieval.

**High-level flow**
1. Load spans and embeddings into an `EmbeddingIndex` (FAISS IndexFlatIP).
2. Rewrite query using conversation history (LLM).
3. Extract likely metadata filters (topic/event) using the LLM.
4. Retrieve motif candidates and synthetic queries.
5. Retrieve span candidates for synthetic queries.
6. Compute hybrid causal scores across contiguous turns (velocity-based + lexical boosting).
7. Rerank using a CrossEncoder and call Gemini to generate a structured JSON report.

---

## Requirements
See `requirements.txt` in the same folder. Key packages:
- `numpy` — numeric arrays and `.npy` loading
- `faiss-cpu` (or platform-specific `faiss`) — vector index
- `sentence-transformers` + `torch` — embedding encoder and CrossEncoder (heavy)
- `google-genai` — Gemini client
- `python-dotenv` — loads `.env` (for `GEMINI_API_KEY`)

Platform notes:
- On Windows, installing `faiss`/`faiss-cpu` with pip can be tricky — prefer `conda install -c conda-forge faiss-cpu` if pip fails.
- For PyTorch on Windows, use the CPU wheel to avoid GPU drivers and reduce memory pressure:
  ```powershell
  pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
  pip install sentence-transformers
  ```

---

## Configuration
- Set your Gemini (GenAI) API key in a `.env` file at the repository root (script resolves `env_path = script_dir.parent.parent / ".env"`). Example:

```
GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE
```

- Edit `INDICES_DIR` inside the script if your dataset is in a different location.
- Model names are configured in the file constants (change `EMBED_MODEL_NAME`, `RERANKER_MODEL_NAME`, `LLM_MODEL_NAME` as needed).

---

## Installation & Setup (recommended)
1. Create and activate a virtual environment (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

2. Install required packages (Linux/macOS):

```bash
pip install -r Experiments/Dual-stage\ RAG/requirements.txt
```

Windows / CPU-specific PyTorch & sentence-transformers (recommended on Windows):

```powershell
pip install --upgrade pip
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers
pip install google-genai numpy python-dotenv faiss-cpu
```

If `faiss-cpu` is not available via pip on your platform, use conda:

```powershell
conda install -c conda-forge faiss-cpu
```

---

## Running the script
1. Ensure `.env` contains `GEMINI_API_KEY`.
2. Place `span_index.json` and `span_index.npy` under `./dataset` (or adjust `INDICES_DIR`).
3. Run:

```powershell
python "Experiments/Dual-stage RAG/rag-causal-insights-runtime-experimental.py"
```

The script runs a few internal stress-test scenarios when executed directly; to integrate into a larger pipeline, import the `answer_query(...)` function.

---

## Input data format (span JSON)
Expect each element in `span_index.json` to look like:

```json
{
  "span_id": "s1",
  "transcript_id": "call-abc-123",
  "turn_start": 0,
  "turn_end": 1,
  "text": "Customer: I need help with my bill",
  "metadata": {"topic": "billing", "event": "complaint"}
}
```

Embeddings saved in `span_index.npy` must align (same ordering) and be float32.

---

## Best practices & recommendations
- Normalize embeddings before indexing if you intend to use cosine similarity with `IndexFlatIP` (use `faiss.normalize_L2()` or `sklearn.preprocessing.normalize`).
- If your indices are large (> hundreds of MBs), prefer streaming/mmap loading (use `np.load(..., mmap_mode='r')` and add to FAISS in batches) to avoid MemoryError on machines with limited RAM.
- Use a CPU-only `torch` wheel on Windows to reduce DLL/paging issues.
- If you do not want to run heavy local models, add a fallback to hosted embeddings (Gemini/OpenAI) and disable `sentence-transformers` usage.

---

## Troubleshooting

- "cannot import name 'genai' from 'google'":
  - Ensure `google-genai` is installed: `pip show google-genai`.
  - Ensure there is no local `google` package/folder shadowing the installed package:
    ```python
    python -c "import google; print(getattr(google,'__file__',None))"
    ```

- `OSError` / DLL / paging-file errors while importing `torch`:
  - Install CPU-only torch wheel as suggested above or increase Windows pagefile.

- `MemoryError` when loading JSON / .npy:
  - Use streaming JSON parsing (`ijson`) and `np.load(..., mmap_mode='r')`.

- LLM returns non-JSON text:
  - Script attempts to strip code fences and parse JSON; if model still returns invalid output, reduce `max_output_tokens` or adjust prompt to force JSON-only output.

---

## Integration points (for developers)
- `answer_query(...)` is the main function to integrate — it accepts a user query, history, and the loaded indices and returns a structured report dict.
- `build_indices_from_saved(indices_dir)` loads indices from disk and returns `(span_index, spans, motif_index, motifs)`.
- The code is intentionally modular: you can replace `EmbeddingIndex` with an external vector DB (Milvus, Pinecone, Weaviate) by providing an object with `.search(query, top_k)`.

---

If you want, I can:
- add a `--test` mode to create a tiny sample `dataset` and run the script as a smoke-test,
- implement streaming/mmap loading to make the script robust for medium machines,
- add a CLI flag to use GenAI-hosted embeddings as a fallback.

Tell me which of those you'd like and I'll apply it.

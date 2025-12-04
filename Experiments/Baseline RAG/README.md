**Baseline RAG — `rag-baseline.py`**

Short description
-----------------
This script is a minimal baseline Retrieval-Augmented-Generation (RAG) pipeline. It:
- loads a precomputed span index (`span_index.json` + `span_index.npy`) from `INDICES_DIR` (default `./dataset`),
- builds a FAISS index over the stored embeddings,
- uses a SentenceTransformer encoder to embed a query,
- retrieves top-k spans and sends them to Gemini (Google GenAI) to generate a final answer.

This README explains how to prepare the environment, required files, how to run the script, and common troubleshooting steps.

Contents & expectations
-----------------------
- Location: `Experiments/Baseline RAG/rag-baseline.py`
- Data files (expected under `INDICES_DIR`, default `./dataset`):
  - `span_index.json` — a JSON array of span metadata objects (order must match the numpy embeddings). Each object should include keys: `span_id`, `transcript_id`, `turn_start`, `turn_end`, `text`, `metadata`.
  - `span_index.npy` — 2-D NumPy array of float embeddings with shape `(n_spans, dim)` (float32 recommended).

Environment & Dependencies
--------------------------
Primary Python packages (see `requirements.txt` in this folder):
- `numpy` — numeric arrays
- `faiss-cpu` or `faiss-gpu` — FAISS vector index (use `faiss-cpu` if no GPU)
- `sentence-transformers` + `torch` — for local embedding encoder
- `google-genai` — Google GenAI (Gemini) client
- `python-dotenv` — `.env` loader (script looks for `.env` two levels up)
- `ijson` (optional) — streaming JSON parsing for extremely large JSON files

Windows notes
- On Windows, use the CPU PyTorch wheel to avoid driver issues:
  ```powershell
  pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
  pip install sentence-transformers
  ```
- If `faiss-cpu` is problematic, consider installing `faiss` via conda: `conda install -c conda-forge faiss-cpu`.

Install (PowerShell)
--------------------
Create venv and install packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r "Experiments/Baseline RAG/requirements.txt"
```

If you prefer a direct install (CPU-only torch example):

```powershell
pip install numpy python-dotenv faiss-cpu sentence-transformers
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install google-genai
```

Configuration
-------------
- Provide a `.env` file at the repository root (script expects it at `script_dir.parent.parent / '.env'`). The file must contain:

```
GEMINI_API_KEY=YOUR_API_KEY_HERE
```

- If your data is in a different location, update `INDICES_DIR` in the script or run the script from the folder where `./dataset` exists.

Running the script
------------------
From the `Experiments/Baseline RAG` folder run:

```powershell
python rag-baseline.py
```

Behavior
--------
- The script prints the `.env` load confirmation and attempts to construct a `genai.Client` using `GEMINI_API_KEY`.
- It checks for `span_index.json` and `span_index.npy` in `INDICES_DIR` and attempts to load both files into memory, build a FAISS index, then run a sample retrieval and generation.

Quick smoke test (create a minimal dataset)
-----------------------------------------
Create a small dataset to verify operation without heavy files. Save this as `make_small_dataset.py` and run it from `Experiments/Baseline RAG`:

```python
import json, numpy as np, os
os.makedirs('dataset', exist_ok=True)
spans = [
  {"span_id":"s1","transcript_id":"t1","turn_start":0,"turn_end":1,"text":"This is span one.","metadata":{}},
  {"span_id":"s2","transcript_id":"t1","turn_start":1,"turn_end":2,"text":"This is span two.","metadata":{}}
]
with open('dataset/span_index.json','w',encoding='utf-8') as f:
  json.dump(spans,f)
arr = np.random.rand(2,384).astype('float32')
np.save('dataset/span_index.npy', arr)
print('created sample dataset')
```

Then run `python rag-baseline.py` to validate flow (you may need a valid `GEMINI_API_KEY` or temporarily bypass generation).

Important caveats and recommended fixes
--------------------------------------
- Memory usage: the script currently does `f.read()` + `json.load()` and `np.load()` without streaming or mmap. Large files can cause MemoryError. If your dataset is large, use streaming JSON (`ijson`) and memory-map `.npy` with `np.load(..., mmap_mode='r')` and add embeddings to FAISS in batches.
- FAISS metric: the script uses `IndexFlatIP` (inner product). For cosine similarity you must L2-normalize stored vectors. `sentence-transformers` is called with `normalize_embeddings=True` for queries, but if your on-disk vectors are not normalized, results will differ. Normalize embeddings before adding to FAISS or during creation.
- Google GenAI SDK: SDK versions differ. If `from google import genai` fails, install `google-genai` and ensure no local `google` package/folder shadows it. Verify runtime calls match SDK: some versions use `genai.Client(api_key=...)`, others use `genai.configure(...)` and different model APIs.

Common errors & fixes
---------------------
- `ImportError: cannot import name 'genai' from 'google'`: run `pip show google-genai` and check `python -c "import google; print(getattr(google,'__file__',None))"` to ensure you're importing the right package.
- `MemoryError` while reading `span_index.json`: either reduce file size, run on a machine with more memory, or update the code to stream JSON and mmap `.npy` (I can patch this for you).
- `OSError` while importing `torch` with large wheel / DLL issues: install CPU-only torch wheel or increase Windows pagefile.

Optional improvements (I can implement)
------------------------------------
- Streaming/mmap loading to support large indices without OOM.
- Add a `--use-api-embeddings` fallback to call GenAI embeddings (avoid installing torch locally).
- Add CLI flags (`--indices-dir`, `--batch-size`, `--embedding-model`) using `argparse` so you don't need to edit the script.

If you want, I can apply any of the above improvements (streaming, CLI, hosted embeddings). Tell me which and I'll implement it.

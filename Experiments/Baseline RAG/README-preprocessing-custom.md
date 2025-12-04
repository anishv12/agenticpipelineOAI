Preprocessing (GPU clustering) — `preprocessing-custom.py`
=========================================================

This script prepares turn-/span-level embeddings and discovers motifs (clusters) from transcript data. It is designed for a GPU + RAPIDS environment and uses cuML HDBSCAN + CuPy + faiss (GPU) together with SentenceTransformers for encoding.

Important: this implementation expects an NVIDIA GPU and RAPIDS-compatible stack. On a machine without GPU you must adapt the script (see "CPU fallback" below).

What this script does
- Loads transcripts from `TRANSCRIPTS_PATH` (default: `./dataset/final_transcripts_domain_corrected.json`).
- Extracts sliding-window dialogue spans and computes topic/event semantic tags via a sentence-transformer.
- Embeds spans and clusters them using `cuHDBSCAN` (RAPIDS) to produce motif representatives (medoids).
- Builds FAISS indices for spans and motifs and saves them to disk as `*.npy` (vectors) and `*.json` (metadata).

Where files are written (defaults)
- `OUTPUT_DIR` (default `./dataset`) — contains:
  - `span_index.npy` and `span_index.json` — span vectors and metadata
  - `motif_index.npy` and `motif_index.json` — motif vectors and metadata

Quick notes about the code
- The script attempts to import GPU libraries at module import-time and will raise if they are missing. That is intentional: the pipeline is GPU-first and depends on RAPIDS/cuPy/cuML.
- Models are loaded on `cuda` by default. The code uses inner-product FAISS (`IndexFlatIP`) with `normalize_embeddings=True` so vector similarity is cosine-like.

Requirements & Installation
---------------------------
This script depends on GPU-specific packages that are best installed via `conda`. Below are recommended steps for an environment with CUDA 11.8 (adjust for your CUDA version).

1) Create conda environment (recommended)

```bash
conda create -n preprocessing python=3.10 -y
conda activate preprocessing
```

2) Install RAPIDS (example for CUDA 11.8) — change `23.12` and `cuda11.8` to match supported combo for your system. See https://rapids.ai/start.html for exact commands.

```bash
# Example (Linux) - adapt for your OS + CUDA version
conda install -c rapidsai -c nvidia -c conda-forge \
  rapids=23.12 python=3.10 cudatoolkit=11.8 -y
```

3) Install PyTorch and sentence-transformers

```bash
pip install --upgrade pip
# CPU-only wheel (Windows recommended if you don't have GPU drivers)
# pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers
pip install tqdm python-dotenv
```

4) Install faiss-gpu (if not included) or use faiss-cpu as fallback

```bash
# If using conda and RAPIDS, faiss-gpu may already be available. Otherwise:
conda install -c pytorch faiss-gpu -y
```

See `requirements.txt` in this folder for a summary of packages and notes.

CPU-only fallback (if you cannot use RAPIDS)
------------------------------------------------
If you do not have an NVIDIA GPU or cannot install RAPIDS, you can adapt the script to run on CPU by:
- Installing `faiss-cpu` and `hdbscan` (pip or conda):
  - `pip install faiss-cpu hdbscan` (or via conda-forge)
- Replace `cuHDBSCAN` with `hdbscan.HDBSCAN` (scikit-learn-compatible) and replace `cupy` usage with NumPy.
- Change SentenceTransformer device to `'cpu'` and remove `.cuda()` tensors.

I can prepare a CPU-adapted branch if you want — it requires a few changes but is straightforward.

Running the script
------------------
The script is not CLI-driven — it uses constants at the top of the file. Edit the following values before running:

- `TRANSCRIPTS_PATH` — path to input transcripts JSON
- `OUTPUT_DIR` — output directory for `span_index*` and `motif_index*` files
- `EMBED_MODEL_NAME` — embedding model name (default `all-MiniLM-L6-v2`)

Then run:

```bash
python preprocessing-custom.py
```

Example: small-data smoke test
-----------------------------
If you want to verify the pipeline quickly, create a tiny transcripts JSON with one or two short conversations and set `TRANSCRIPTS_PATH` accordingly. Example minimal content:

```json
[
  {
    "transcript_id": "t1",
    "domain": "customer_service",
    "conversation": [
      {"speaker":"Customer","text":"I need help with my bill"},
      {"speaker":"Agent","text":"I can help — can you share your account number?"}
    ]
  }
]
```

Troubleshooting
---------------
- "❌ CRITICAL ERROR: Missing GPU libraries": this script requires RAPIDS/cuPy/cuML — ensure you installed RAPIDS matching your CUDA version.
- `torch` / DLL load errors on Windows: try installing CPU-only torch wheel or increase Windows pagefile.
- MemoryErrors: reduce batch sizes in `build_dialogue_spans()` or increase GPU memory.
- `faiss` import errors: prefer conda installation for `faiss-gpu`.

Outputs
-------
- `span_index.npy` — float32 array of span vectors
- `span_index.json` — array of serialized `DialogueSpan` objects (metadata included)
- `motif_index.npy` and `motif_index.json` — motif vectors and metadata

Next steps I can help with
-------------------------
- Add a CLI interface (argparse) to set paths and modes.
- Implement a CPU-compatible branch that uses `hdbscan` and `faiss-cpu`.
- Add a `--test` mode that creates a minimal transcript dataset and runs the pipeline for smoke testing.

Tell me which of those you want and I will implement it.

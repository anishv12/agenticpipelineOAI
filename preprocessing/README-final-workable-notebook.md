Qwen 2.5 AWQ vLLM Numerical Extraction Notebook
================================================

Overview
--------
This notebook builds prompts for numeric/identifier extraction from call-center transcripts and runs a local LLM (Qwen 2.5 AWQ) via `vLLM` to extract structured numeric facts. It was designed to run on Kaggle using a utility script to install `vLLM` (see below).

Important: vLLM + AWQ install (Kaggle)
------------------------------------
- This notebook expects `vLLM` to be available. On Kaggle, use the community utility notebook to install `vllm` and supporting binaries:
  https://www.kaggle.com/code/richolson/vllm-0-6-3-install
- The author found the easiest way to get `vllm` and its dependencies working is to run that installer on Kaggle. Outside Kaggle you may be able to install `vllm` locally, but compatibility and CUDA requirements make Kaggle the supported environment for this notebook.

What I changed
--------------
- File paths in the notebook were converted from Kaggle-specific locations (`/kaggle/input`, `/kaggle/working`) to a local `dataset/` layout so you can keep inputs and outputs under the repository.
- Inputs are expected under `preprocessing/dataset/` (relative to the repository root). Outputs are written to `preprocessing/dataset/output/`.

Files in this folder
--------------------
- `final-workable-notebook (3).ipynb` — The notebook containing the end-to-end logic. It writes a helper script `build_fact_db_llm_new.py` and then runs it. The notebook was edited to use local `dataset/` paths.
- `requirements.txt` — Python package list needed to run the notebook. Note that `vllm` should be installed via the Kaggle utility (link above) when running on Kaggle.

Input / Output layout
---------------------
- Put all input files inside `preprocessing/dataset/`. Example filenames expected by the notebook:
  - `pipeline_outputs_fake.csv`
  - `all_transcripts_with_names.parquet`
  - `proprocessed_fakedata.json`
- Outputs will be placed in `preprocessing/dataset/output/`:
  - `factsnewnewfake.csv`
  - `factsnewnewfake.jsonl`
  - `factsnewnewfake.sqlite`

How to run (Kaggle)
---------------------
1. Open a Kaggle notebook and run the `vLLM 0.6.3 Install` utility linked above to install `vllm` and its binaries.
2. Upload or place the input files into Kaggle's dataset area (if you still prefer using Kaggle inputs) or copy them under `preprocessing/dataset/` in the repository.
3. Run the notebook; it will write `build_fact_db_llm_new.py` and then execute it using the configured paths.

How to run (Local / non-Kaggle)
-------------------------------
- If you want to run locally, install Python packages from `requirements.txt` and follow `vllm` installation instructions for your platform. Be aware `vllm` may require specific CUDA/tooling versions and is generally easier to run on Kaggle.

Notes and caveats
-----------------
- The notebook's tokenizer call uses a Qwen tokenizer via `transformers`. Make sure the model weights are available or that you have internet access to download weights when running.
- This script is focused on building prompts and driving `vllm`; it expects the heavy LLM inference to run via `vllm` (not via the OpenAI API or other remote LLM).

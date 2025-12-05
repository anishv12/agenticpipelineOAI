# Evaluation Pipeline

A modular Python pipeline for evaluating model outputs using RAGAS + LettuceDetect metrics and LLM-as-Judge comparative analysis.

## Quick Start

### Installation

**Requirements:**
* Python 3.10+
* **Core:** `pandas`, `numpy`, `PyYAML`, `datasets`
* **AI/LLM:** `google-generativeai`, `groq`, `langchain`, `langchain-groq`, `langchain-community`, `sentence-transformers`
* **Metrics:** `ragas`, `lettucedetect`

```bash
# Setup environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables

Before running the pipeline, you need to set up the required API keys as environment variables:

**On Linux/Mac:**
```bash
export GEMINI_API_KEY="your_gemini_api_key_here"
export GROK_API_KEY="your_grok_api_key_here"
export GROK_API_KEY_1="your_grok_api_key_1_here"
export GROK_API_KEY_2="your_grok_api_key_2_here"
```

**On Windows (Command Prompt):**
```cmd
set GEMINI_API_KEY=your_gemini_api_key_here
set GROK_API_KEY=your_grok_api_key_here
set GROK_API_KEY_1=your_grok_api_key_1_here
set GROK_API_KEY_2=your_grok_api_key_2_here
```

**On Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="your_gemini_api_key_here"
$env:GROK_API_KEY="your_grok_api_key_here"
$env:GROK_API_KEY_1="your_grok_api_key_1_here"
$env:GROK_API_KEY_2="your_grok_api_key_2_here"
```

**Note:** `GROK_API_KEY_1` and `GROK_API_KEY_2` should preferably be different API keys for load distribution, but can be set to the same value as `GROK_API_KEY` if you only have one key available.

## Running the Pipeline

```bash
# Standard run (uses configs/pipeline.yaml)
python -m src.main
```
-----

## ⚙️ Configuration

Control all settings via `configs/pipeline.yaml`:

  * **I/O:** Set `input_path` (CSV) and `output_dir`.
  * **Toggles:** Enable/disable subsystems (`enable_ragas`, `enable_lettuce`, `enable_llm_judge`).
  * **Parsing:** Set `gemini_fallback_enabled` and `gemini_api_key_env` for robust context extraction from unstructured outputs.
  * **Logging:**  Set `log_level: "DEBUG"` for debug info
  * **Debug:** Set `enable_debug_samples: true` to generate detailed JSON logs.

-----

## Data Specifications

### 1\. Input CSV Format

The pipeline automatically detects columns based on headers:

  * **Query Columns:** Must contain "Query" (case-insensitive, e.g., `Query`, `Query 1`).
  * **Model Columns:** Must contain "Model" (case-insensitive, e.g., `Model A`, `Model_GPT4`).
  * **Optional:** `id`, `Ground truth`.

### 2\. Model Output Format

For optimal parsing, model output cells should follow this structure:

```text
[ANSWER]
The model's answer text here.
---CONTEXT---
Context source 1...
Context source 2...
```

*If delimiters are missing, the system attempts to parse via Gemini API (if enabled).*

-----

## 📊 Outputs

| File | Description |
| :--- | :--- |
| **`results/model_report.csv`** | **Aggregated Results.** Contains `win_rate`, means/stds for all metrics, and `composite_score`. |
| **`results/ragas_results.txt`** | **RAGAS Deep Logs.** Very in-depth logging of all processed outputs for RAGAS and LettuceDetect metrics. |
| **`results/llm_judge_results.txt`** | **LLM Judge Deep Logs.** Very in-depth logging of all processed outputs for the LLM-as-Judge comparative analysis. |
| **`results/debug_samples.jsonl`** | **Debug JSON.** (Optional) Detailed per-sample JSON output including raw judge reasoning and intermediate RAGAS scores. |



-----

## 🔌 Integration Points

  * **RAGAS/Lettuce:** Implement external system calls in `src/ragas_client.py` inside the `call_ragas_lettuce()` function.
  * **LLM Judge:** Ensure `src/llm_judge.py` exists and exposes `run_llm_judge(row)`.
  * **Parsing Fallback:** Implement specific Gemini extraction logic in `src/parse_contexts.py`.

<!-- end list -->

```
```

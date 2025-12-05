**Causal Extraction + Semantic Re-Ranking + RAG Answer Generation**

This repository implements a complete Contact-Center Analytics Pipeline built using:

- **Gemini 2.5 Flash** (Causal extraction + RAG generation)  
- **CrossEncoder (MS-MARCO MiniLM)** for semantic re-ranking  
- **DistilBERT multilingual sentiment model**  
- **KaggleHub datasets**  
- **Torch GPU acceleration**

It processes transcripts, extracts causal triggers, semantically re-ranks them based on a user query, and produces a grounded natural-language answer citing evidence.

---

## 🚀 Pipeline Overview

```
Dataset
   ↓
Gemini Causal Analyzer
   ↓ (Causal pairs + sentiment extracted)
TranscriptRanker (Cross-Encoder + Sentiment Model)
   ↓ (Top-K transcripts)
Gemini RAGGenerator
   ↓
Final Answer (Evidence-backed)
```

The pipeline is designed for:

- Customer experience analytics  
- Agent behavior scoring  
- Root-cause understanding  
- Automated insights for support teams  

---

## 📦 Features

### ✅ 1. Data Loader
Loads:

- `inter-iit_data.json`  
- `pipeline_outputs_fixed.csv`  

Builds a clean `conversation_str` for LLM evaluation.

---

### ✅ 2. Causal Analyzer (Gemini 2.0 Flash)

For each transcript, Gemini extracts:

- Overall sentiment  
- Top 3 most important agent-trigger → customer-reaction causal pairs  

Example:

```json
{
  "general_sentiment of the call": "frustrated",
  "top_3_causal_pairs": [
    { "rank": 1, "agent_trigger": "Didn't resolve billing issue", "customer_reaction": "Became irritated" },
    { "rank": 2, "agent_trigger": "Put user on hold", "customer_reaction": "Complained" },
    { "rank": 3, "agent_trigger": "Incorrect info", "customer_reaction": "Asked for escalation" }
  ]
}
```

---

### ✅ 3. Semantic Transcript Re-Ranker

#### Uses two models:

- **CrossEncoder:**  
  `cross-encoder/ms-marco-MiniLM-L-6-v2`  

- **Sentiment Model:**  
  `lxyuan/distilbert-base-multilingual-cased-sentiments-student`  

Ranking formula:

```
score =
  0.5 * outcome_similarity +
  0.3 * issue_similarity +
  0.2 * sentiment_alignment
```

---

### ✅ 4. RAG Answer Generation (Gemini)

Gemini receives:

- Query  
- Top-K transcripts  
- Extracted causal pairs  
- Sentiment metadata  
- Truncated transcripts  

Outputs:

- Grounded, evidence-based answers  
- Transcript ID citations  
- Pattern summaries  

---

## 📂 Folder Structure

```
project/
│
├── main.py
├── dataset/
│   ├── inter-iit_data.json
│   └── pipeline_outputs_fixed.csv
└── README.md
```

---

## 🧰 Requirements

Install dependencies:

```bash
pip install torch transformers sentence-transformers google-generativeai kagglehub pandas
```

---

## 🔑 Environment Variables

Set your Gemini API key:

```bash
export GEMINI_API_KEY="your_key_here"
```

Used in code:

```python
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
```

---

## ▶️ Running the Pipeline

Run:

```bash
python main.py
```

Expected behavior:

- Loads dataset  
- Extracts causal pairs  
- Re-ranks transcripts  
- Produces Gemini-generated answer  

Example:

```
QUERY: can u list some of the instances the customers were happy

Transcript 3: customer was pleased after issue was resolved...
Transcript 7: customer thanked agent for proactive support...
```

---

## 🛠 Customization

Limit processed transcripts:

```python
processed_data = analyzer.process_batch(..., limit=10)
```

Change top-K ranking:

```python
top_results = ranker.rank_transcripts(..., top_k=5)
```

Modify weights:

```python
weights = {"outcome": 0.5, "issue": 0.3, "sentiment": 0.2}
```

Switch Gemini model:

```python
Config.GEMINI_MODEL = "gemini-2.5-flash"
```

---

## 📊 Models Used

| Module               | Model Name |
|---------------------|------------|
| Causal Extraction   | Gemini 2.5 Flash |
| Semantic Re-ranking | CrossEncoder MiniLM |
| Sentiment           | DistilBERT Multilingual |
| RAG Answering       | Gemini 2.5 Flash |

---

# 📘 Incremental ChromaDB Clustering + CRAG Summarization Pipeline

### **EraRAG + GMM Topic Discovery + Gemini Cluster Summarization**

This repository implements a **hybrid retrieval and summarization system** that combines:

- **BGE Embeddings** (vector retrieval)
- **Incremental ChromaDB Retrieval**
- **Gaussian Mixture Models (GMM)** for dynamic topic discovery
- **Cluster-level LLM summarization (Gemini 2.5 Flash)**
- **Final Answer Generation (CRAG-style consolidation)**

It is designed for **call-center transcript analytics**, **multi-topic retrieval**, and **high-precision summarization**.

---

## 🚀 High-Level Pipeline

```
User Query
   ↓
BGE Embedding
   ↓
Incremental ChromaDB Retriever
   ↓ (retrieve → cluster → check → repeat)
GMM Topic Clustering
   ↓ (for each cluster)
LLM Cluster Summaries (Gemini 2.5 Flash)
   ↓
CRAG Aggregation
   ↓
Final Analytic Answer
```

---

## 📦 Key Features

### ✅ 1. Incremental Retrieval (EraRAG-style)

Each iteration:
- Fetch a batch from ChromaDB  
- Expand dataset  
- Fit/update a GMM  
- Check diversity between clusters  

Stops when enough **diverse semantic topics** are found.

---

### ✅ 2. Gaussian Mixture Model Topic Discovery

GMM supports:
- Soft clustering  
- Confidence scores  
- Well-separated themes  

---

### ✅ 3. Cluster Summarization With Gemini (CRAG Step 1)

Each cluster produces:
- Condensed insights  
- Key entities  
- Topic summaries  

---

### ✅ 4. Final Answer Generation (CRAG Step 2)

Gemini aggregates all cluster summaries into a **single answer**, explaining:
- Themes  
- Evidence  
- Findings  

---


## ▶️ Running the Pipeline

```python
query = "What were the various promo codes mentioned?"
run_crag_pipeline(query)
```

---

## 🧰 Requirements

```bash
pip install chromadb sentence-transformers google-generativeai scikit-learn numpy pandas
```



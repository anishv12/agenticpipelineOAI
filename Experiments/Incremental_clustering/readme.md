# Incremental Clustering RAG System

## Overview

The `incremental_clustering.py` file implements a Retrieval-Augmented Generation (RAG) system that dynamically retrieves documents until achieving target topic diversity. Unlike traditional RAG systems that fetch a fixed number of documents (risking redundancy or missing perspectives), this system uses incremental retrieval with Gaussian Mixture Model clustering to ensure diverse topic coverage.

## Core Algorithm

The system operates through an iterative loop:
1. Fetch batch of N documents from ChromaDB
2. Cluster all documents retrieved so far using GMM
3. Check if target cluster diversity is achieved
4. Stop if achieved, otherwise repeat

This guarantees topic diversity while minimizing redundant retrieval.

## Key Components

### ClusterChunk (Data Class)
Structured container for text chunks with metadata:
- `text`: Content of the chunk
- `score`: Similarity score from vector search
- `cluster_id`: Topic cluster assignment
- `embedding`: Dense vector representation
- `cluster_confidence`: Probability of cluster membership

### IncrementalChromaGMM (Retriever)

**Initialization Parameters:**
- `embedding_model`: BGE model for query encoding (must match ChromaDB embeddings)
- `collection_name`: ChromaDB collection name (default: "transcripts_bge")
- `target_clusters`: Target number of diverse topics (default: 10)
- `batch_size`: Documents per iteration (default: 25)
- `max_chunks`: Maximum total documents (default: 200)
- `diversity_threshold`: Minimum cluster separation (default: 0.25)

**Main Method: `retrieve_and_cluster(query)`**
1. Encodes query using BGE model
2. Iteratively fetches batches from ChromaDB
3. Fits GMM on accumulated embeddings
4. Checks diversity between cluster centroids
5. Stops when target clusters achieved with sufficient diversity
6. Returns dictionary of `{cluster_id: [ClusterChunk]}`

**Diversity Check:**
Computes cosine similarity between cluster centroids. If minimum distance between any two clusters exceeds threshold, diversity is achieved.

### ClusterSummarizerLLM

Uses Google Gemini to process clusters in two stages:

**Stage 1 - Per-Cluster Summarization:**
- Selects top 5 chunks by cluster confidence
- Extracts query-relevant entities and information
- Produces concise, factual summaries

**Stage 2 - Final Answer Synthesis:**
- Combines all cluster summaries
- Generates comprehensive answer
- Resolves contradictions across clusters

## Pipeline Flow

```python
def run_crag_pipeline(query):
    retriever = IncrementalChromaGMM(embedding_model=bge_model, target_clusters=6)
    llm_engine = ClusterSummarizerLLM()
    
    # Retrieve and cluster dynamically
    clusters = retriever.retrieve_and_cluster(query)
    
    # Summarize each cluster
    summaries = llm_engine.summarize_clusters(clusters, query)
    
    # Generate final answer
    final_answer = llm_engine.generate_final_answer(query, summaries)
    return final_answer
```


## Technical Requirements

**Dependencies:**
- `numpy`: Array operations
- `chromadb`: Vector database
- `scikit-learn`: GMM clustering
- `sentence-transformers`: BGE embeddings
- `google-generativeai`: Gemini LLM

**Environment Variables:**
- `GEMINI_API_KEY`: Google Gemini API key

**Pre-requisites:**
- ChromaDB collection pre-populated with BGE embeddings
- Embedding model matching ChromaDB (BAAI/bge-small-en-v1.5)

## Configuration

**BGE Model:**
- Default: `BAAI/bge-small-en-v1.5` (384-dim)
- Alternatives: bge-base-en-v1.5 (768-dim), bge-large-en-v1.5 (1024-dim)
- Must match ChromaDB embeddings

**LLM:**
- Gemini 2.5 Flash for fast, cost-effective summarization

## Advantages Over Traditional RAG

| Feature | Traditional RAG | Incremental Clustering RAG |
|---------|----------------|---------------------------|
| Retrieval | Fixed-size | Dynamic, diversity-based |
| Organization | Flat list | Topic clusters |
| Summarization | Single-pass | Two-stage (cluster → synthesis) |
| Topic Coverage | May be redundant | Guaranteed diversity |
| Scalability | Context-limited | Compressed via clustering |

## Performance Tuning

**target_clusters:**
- Lower (3-5): Faster, broader topics
- Higher (10-15): Slower, more granular
- Recommended: 6-8

**batch_size:**
- Smaller (10-15): More precise, slower
- Larger (50-100): Faster, may overfetch
- Recommended: 20-30

**diversity_threshold:**
- Lower (0.1-0.15): Accepts similar clusters
- Higher (0.3-0.4): Enforces distinct topics
- Recommended: 0.2-0.25

## Use Cases

**Promo Code Discovery:**
```python
query = "What were the various promo codes mentioned?"
```
Retrieves and clusters different promo types, lists all unique codes.

**Issue Analysis:**
```python
query = "What technical errors did customers report?"
```
Clusters by error type (network, billing, device), categorizes issues.

**Sentiment Analysis:**
```python
query = "How did customers feel about the new pricing?"
```
Clusters by sentiment (positive, negative, neutral), presents balanced view.

## Limitations

1. **Computational Overhead**: Re-clustering each iteration
2. **Cluster Quality**: Results depend on GMM effectiveness
3. **ChromaDB Path**: Hardcoded path needs parameterization
4. **API Rate Limits**: Per-cluster Gemini calls may hit limits
5. **Model Mismatch**: BGE version must match ChromaDB embeddings

## Conclusion

This system provides diversity-aware retrieval through incremental clustering, ensuring comprehensive topic coverage while efficiently managing context windows. Best suited for exploratory analysis where diverse perspectives matter more than depth on a single topic.
# Clustering for Representative Transcript Selection & Query Generation

K-Means clustering implementation for selecting representative transcripts and generating multiple types of evaluation queries.

## Overview

This notebook uses clustering techniques to identify representative transcripts from the dataset, which are then used to generate various query types for RAG system evaluation:
- **Fact Retrieval Queries**: "What/which entities are the reasons for xyz"
- **Evidence-Based Queries**: "Why" questions based on final outcome of call
- **Numerical Retrieval Queries**: "How many", "What is the max", etc.
- **Fact Checker Queries**: Validation queries for extracted facts

## Contents

```
Clustering/
├── README.md
├── clustering.ipynb                # Main notebook
└── data/
    └── .gitkeep
```

## Dataset

> **Note**: The dataset files are not included in this repository due to GitHub's 100MB file size limit.
> 
> Required files (place in `data/` folder):
> - `final_transcripts_domain_corrected.csv` (~118 MB)
> - `final_transcripts_domain_corrected.json` (~106 MB)
>
> Contact the repository maintainers for access to the dataset.

## Notebook Sections

### 1. Clustering
- K-Means clustering on transcript embeddings
- Representative transcript selection from each cluster

### 2. JSON to CSV Conversion
- Converts nested JSON structure to flat CSV format
- Flattens 'samples' list and merges with 'metadata'
- Converts 'conversation' list into single string

### 3. Fact Retrieval Query Generation
- Generates "What/Which" style queries
- Uses Gemini API for query generation

### 4. Evidence-Based Retrieval
- **General Questions**: Standard evidence-based queries
- **Edge Case Questions**: Queries for unusual/boundary cases

## Methodology

### Clustering Pipeline
```
Raw Transcripts → Sentence Embeddings → K-Means Clustering → Centroid Selection → Representative Transcripts
```

### Query Generation Pipeline
```
Representative Transcripts → Gemini API → Fact Retrieval Queries
                          → Gemini API → Evidence-Based Queries
                          → Gemini API → Edge Case Queries
```

## Dependencies

```
pandas
numpy
scikit-learn
sentence-transformers
tqdm
requests
```

## Usage

```python
# 1. Place dataset files in data/ folder
# 2. Run clustering to get representative transcripts
# 3. Generate queries using Gemini API
# 4. Export queries for RAG evaluation
```

## Output Files

- `cluster_assignments.csv`: Cluster labels for each transcript
- `representative_transcripts.json`: Selected representative transcripts
- `fact_retrieval_queries.json`: Generated fact retrieval queries
- `evidence_queries.json`: Generated evidence-based queries

## API Requirements

This notebook uses the **Gemini API** for query generation. Ensure you have:
- Valid API key configured
- Sufficient API quota for batch generation

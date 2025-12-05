# GraphRAG Implementation

Graph-based Retrieval Augmented Generation for customer service conversation analysis using knowledge graphs and community detection.

## Overview

This experiment implements a GraphRAG approach that constructs knowledge graphs from conversation transcripts, detects communities using the Louvain algorithm, and enables structured retrieval and reasoning over customer service interactions.

## Contents

```
GraphRAG/
├── README.md
├── graphrag-implemenation.ipynb    # Main implementation notebook
└── data/
    └── [your dataset here]
```

## Pipeline Architecture

```
Text Chunks → Entity & Relationship Extraction → Graph Construction → Community Detection → Community Summaries → Query Answering
```

## Notebook Sections

### 1. Libraries & Setup
- Install required packages (transformers, bitsandbytes)
- Configure environment for GPU usage

### 2. LLM Access
- **HuggingFace LLM**: Uses `microsoft/Phi-3-mini-4k-instruct` model
- Configurable model selection based on GPU memory

### 3. Text Chunking
- Token counting using loaded tokenizer
- Text segmentation for processing

### 4. Entity & Relationship Extraction
- Extract entities (customers, agents, products, issues) from text chunks
- Identify relationships between entities

### 5. Graph Building
- Consolidate entities across chunks
- Build NetworkX graph from entities and relationships

### 6. Community Detection (Louvain Algorithm)
- Detect communities in the graph
- Group related nodes together
- Configurable resolution parameter

### 7. Community Summaries
- Generate summaries for each detected community
- Aggregate information from community nodes

### 8. Query Answering
- Generate answers based on community summaries
- Map questions to relevant graph structures

### 9. GraphRAG Pipeline Class
- End-to-end pipeline encapsulation
- Single class for complete workflow

## Key Features

- **Knowledge Graph Construction**: Build structured graphs from unstructured conversations
- **Louvain Community Detection**: Identify clusters of related entities
- **Community Summarization**: Generate high-level summaries for each community
- **HuggingFace Integration**: Uses Phi-3 model for text generation
- **Query Processing**: Answer questions using graph structure

## Dependencies

```
pandas
numpy
networkx
matplotlib
torch
transformers
bitsandbytes
python-louvain (community)
scikit-learn
```

## Installation

```bash
pip install transformers==4.36.0 --upgrade
pip install bitsandbytes>=0.43.0 --upgrade
pip install python-louvain
pip install networkx
```

## Usage

```python
# Initialize GraphRAG with HuggingFace model
graph_rag = GraphRAG(model_name="microsoft/Phi-3-mini-4k-instruct")

# Process text and build graph
graph_rag.process(text_chunks)

# Query the graph
answer = graph_rag.query("What are the main customer complaints?")
```

## Model Options

Based on your GPU memory:
| Model | Memory Required |
|-------|-----------------|
| `microsoft/Phi-3-mini-4k-instruct` | ~8GB |
| Other HuggingFace models | Varies |

## Notes

- This is an experimental implementation
- Requires GPU for optimal performance
- Performance may vary based on dataset characteristics
- Consider memory constraints for large graphs
- Louvain resolution parameter affects community granularity

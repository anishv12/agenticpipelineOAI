# Knowledge Graph Question Answering System

A semantic search and question answering pipeline designed for analyzing customer service transcripts. This system combines knowledge graph representations with large language models to provide contextual, evidence-backed answers to analytical questions about customer interactions.

## Overview

This project processes customer service call transcripts by representing them as knowledge graphs built from triplet structures (subject-relation-object). When you ask a question, the system identifies the most relevant transcripts, constructs semantic graphs from their triplets, and uses LLMs to generate comprehensive answers grounded in actual conversation evidence.

The pipeline is particularly useful for understanding patterns across multiple customer interactions, such as identifying common issues, analyzing agent responses, or exploring hypothetical scenarios based on actual call data.

## How It Works

The system follows a multi-stage pipeline:

1. **Query Embedding**: Your question is converted into a semantic vector representation using sentence transformers.

2. **Transcript Ranking**: The system scores all available transcript snippets against your query to identify the most relevant conversations.

3. **Triplet Retrieval**: For each relevant transcript, the system loads its knowledge graph triplets (entities and their relationships).

4. **Graph Construction**: Triplets from each transcript are assembled into a graph structure where nodes represent entities and edges represent relationships.

5. **Minimum Spanning Tree**: The graph is reduced to its most semantically important connections using MST algorithms, keeping edges with the highest relevance scores.

6. **Context Formatting**: The MST structure is converted into readable context blocks that include node types and evidence snippets.

7. **Summarization**: Context blocks are grouped and summarized using Google's Gemini model to extract key insights.

8. **Answer Generation**: All summaries are consolidated and passed to Groq's LLM to generate a final, comprehensive answer to your question.

## Project Structure

```
.
├── config.py                    # API keys and model configurations
├── main.py                      # Entry point and project structure setup
├── data/
│   ├── triplet_loader.py       # Loads and scores triplet vectors
│   ├── node_types.py           # Manages node type classifications
│   └── transcript_metadata.py  # Handles transcript metadata loading
├── embeddings/
│   ├── mpnet_encoder.py        # Query embedding using MPNet
│   └── transcript_ranker.py    # Ranks transcripts by relevance
├── graph/
|   ├── KG-Builder.ipynb        # Graph Construction
│   ├── mst_builder.py          # Builds graphs and computes MST
│   └── graph_formatter.py      # Formats graph output for LLMs
├── llm/
│   ├── gemini_summarizer.py    # Summarizes context groups with Gemini
│   └── groq_answerer.py        # Generates final answers with Groq
├── pipeline/
│   └── pipeline_runner.py      # Orchestrates the complete pipeline
└── utils/
    └── file_io.py              # File I/O utilities
```

## Installation

1. Clone this repository to your local machine.

2. Install the required Python packages:
```bash
pip install numpy pandas sentence-transformers google-generativeai groq
```

3. Configure your API keys in `config.py`:
   - Add your Groq API key for the final answer generation
   - Add your Google Gemini API key for summarization

## Configuration

Edit `config.py` to set your preferences:

```python
GROQ_MODEL = "moonshotai/kimi-k2-instruct"
GROQ_API_KEY = "your_groq_api_key_here"

GEMINI_MODEL = "gemini-2.5-flash"
# API key is set directly in gemini_summarizer.py

MPNET_MODEL = "sentence-transformers/all-mpnet-base-v2"
```

## Data Requirements

The pipeline expects the following data files:

- **triplet_vectors.npy**: Numpy array of embedded triplet representations
- **df_output.json**: Metadata for each triplet (source, relation, target, call_id)
- **turns_embeddings_combined.npy**: Embeddings for transcript snippets
- **metadata_combined.json**: Metadata for transcript snippets
- **all_nodes_with_types_updated.parquet**: Node type classifications
- **final_transcripts.json**: Original transcript data
- **removed_transcript_ids.csv**: List of transcript IDs to exclude

Update the file paths in `main.py` to match your data locations.

## Usage

The main script demonstrates how to run the pipeline on multiple questions:

```python
questions = [
    "What would have happened if the agent offered a 50% discount instead of 10%?",
    "How could the agent reduce customer frustration in this situation?",
    "What patterns appear across multiple transcripts related to billing issues?"
]
```

Run the pipeline:
```bash
python main.py
```

Results are saved in the `answers/` directory, with one text file per question containing:
- Group summaries from different context blocks
- A final comprehensive answer synthesized from all summaries

## Key Components

### Embedding and Ranking
The system uses MPNet sentence transformers to create semantic embeddings of both your query and transcript snippets. Similarity scores help identify the most relevant conversations.

### Graph Building
Each transcript's triplets form a weighted graph where edge weights are derived from relevance scores. Higher scores indicate stronger semantic connections to your query.

### Minimum Spanning Tree
Rather than using all triplets, the MST algorithm selects the most important semantic connections, creating a focused subgraph that captures key relationships without redundancy.

### Two-Stage LLM Processing
First, Gemini processes context in batches to create focused summaries. Then, Groq synthesizes these summaries into a coherent final answer, ensuring the response is grounded in actual evidence from the transcripts.

## Customization

You can modify the pipeline behavior by adjusting:

- **k value**: Number of top transcripts to retrieve (default: 50)
- **Batch size**: Number of context blocks per summary group (default: 5)
- **Temperature**: LLM temperature for answer generation (default: 0.2)
- **Models**: Swap different sentence transformers or LLM providers

## Notes

This system is designed for analytical queries about customer service interactions. It works best when:
- You have pre-computed triplet representations of your transcripts
- Questions focus on patterns, strategies, or insights rather than specific factual lookups
- The knowledge graph structure captures meaningful relationships between entities in conversations

The pipeline prioritizes interpretability and evidence tracing, making it suitable for business analysis and quality assurance tasks where understanding the reasoning behind answers is important.


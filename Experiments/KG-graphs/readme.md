# Knowledge Graph RAG (KG_RAG) System

## Overview

The KG_RAG.py file implements a sophisticated Retrieval-Augmented Generation (RAG) system that leverages knowledge graphs built from customer service call transcripts. The system combines semantic search, graph-based reasoning, and large language models to answer complex analytical questions about customer interactions.

## Architecture

The system operates through a multi-stage pipeline:

1. **Transcript Retrieval**: Identifies relevant call transcripts using semantic similarity
2. **Knowledge Graph Filtering**: Extracts causal relationships from selected transcripts
3. **Summarization**: Groups and summarizes context using Gemini AI
4. **Answer Generation**: Synthesizes final answers using Groq's language model

## Components

### Configuration and API Setup

The system requires two API keys:

- **GROQ_API_KEY**: For final answer generation using the Kimi K2 Instruct model
- **GEMINI_API_KEY**: For context summarization using Gemini 2.5 Flash

These should be set as environment variables or configured directly in the code.

### Models Used

- **Embedding Model**: `sentence-transformers/all-mpnet-base-v2` for encoding queries and transcript snippets
- **LLM for Summarization**: Google's `gemini-2.5-flash`
- **LLM for Final Answer**: Groq's `moonshotai/kimi-k2-instruct`

### Data Requirements

The system expects the following data files in a `./data` directory:

1. **turns_embeddings_combined.npy**: Precomputed embeddings for transcript snippets
2. **metadata_combined.json**: Metadata for each transcript snippet
3. **all_nodes_with_types_updated.parquet**: Node type classifications (entities in the knowledge graph)
4. **removed_transcript_ids.csv**: List of low-quality transcripts to exclude
5. **final_transcripts.json**: Complete transcript data with metadata
6. **triplet_vectors.npy**: Vector representations of knowledge graph triplets
7. **df_output.json**: Metadata for knowledge graph triplets (subject-relation-object)

## Core Functions

### Data Loading

**`load_data_resources()`**

Loads all necessary data into memory at startup:
- Normalizes snippet embeddings for efficient cosine similarity computation
- Creates lookup dictionaries for node types and transcript metadata
- Loads the knowledge graph triplets (subject-relation-object structures)
- Identifies transcripts to exclude based on quality filtering

### Retrieval and Scoring

**`get_ranked_transcript_ids(query, data_res, k=20)`**

Retrieves the top K most relevant transcripts:
- Encodes the user query using the sentence transformer model
- Computes cosine similarity between query and all transcript snippets
- Aggregates snippet scores by transcript using mean pooling
- Returns ranked list of transcript IDs

**`score_triplets_for_query(triplets, query)`**

Computes relevance scores for knowledge graph triplets:
- Encodes the query into vector space
- Calculates cosine similarity between query and triplet embeddings
- Updates each triplet record with its relevance score

### Context Processing

**`summarize_with_gemini(all_calls_context, query, n=5)`**

Processes retrieved transcripts in batches:
- Groups transcripts into chunks of size n (default: 5)
- Formats each group with metadata and causal edges
- Sends batched context to Gemini for summarization
- Enforces strict prompt engineering to avoid graph terminology in output
- Returns list of summaries focused on query-relevant insights

The function uses carefully crafted prompts to:
- Prevent hallucination by restricting the model to provided context only
- Convert graph structures into natural language descriptions
- Focus summaries on information relevant to the user's question
- Maintain transcript IDs for traceability

**`generate_final_answer_groq(context_summaries, query)`**

Synthesizes the final answer:
- Combines all Gemini summaries into a single context
- Uses Groq's model to generate a comprehensive answer
- Handles conflicting information across different summaries
- Provides nuanced explanations when appropriate

### Pipeline Orchestration

**`run_pipeline(query, data_res, k=100)`**

Coordinates the entire retrieval and generation process:

1. Retrieves top K transcripts based on semantic similarity to query
2. Filters out low-quality transcripts using the exclusion list
3. Scores all knowledge graph triplets for potential relevance
4. Builds context by extracting triplets for each valid transcript
5. Formats triplets with node type information (e.g., entity types)
6. Includes transcript metadata (domain, intent, reason for call)
7. Batches context and sends to Gemini for summarization
8. Aggregates summaries and generates final answer with Groq

## Knowledge Graph Structure

The system represents call transcripts as knowledge graphs where:

- **Nodes**: Represent entities mentioned in conversations (customers, products, issues, etc.)
- **Edges**: Represent causal or relational connections between entities
- **Node Types**: Classify entities (stored in the parquet file)
- **Triplets**: Subject-Relation-Object structures capturing semantic meaning

Example triplet format:
```
customer_frustrated (emotion) -- 'caused_by' --> long_wait_time (issue)
agent_offered_discount (action) -- 'resolves' --> billing_complaint (issue)
```

## Usage

### Basic Execution

```python
if __name__ == "__main__":
    questions = [
        "What would have happened if the agent had offered a 50% discount instead of 10%?"
    ]
    
    data_resources = load_data_resources()
    
    for q in questions:
        summaries, final_ans = run_pipeline(q, data_resources)
        # Process and save results
```

### Output

Results are saved to the `./answers` directory with:
- Sanitized filename based on the question
- Two sections: SUMMARIES (Gemini outputs) and FINAL ANSWER (Groq synthesis)

## Key Features

### Semantic Search

Uses dense vector embeddings to find transcripts semantically similar to the query, even when exact keyword matches don't exist.

### Graph-Based Context

Leverages causal relationships extracted from transcripts to provide structured, reasoned answers rather than simple text retrieval.

### Two-Stage LLM Processing

1. **Gemini** summarizes batches of transcripts, converting graph structures to natural language
2. **Groq** synthesizes these summaries into a coherent final answer

### Quality Filtering

Automatically excludes low-quality transcripts identified during preprocessing, ensuring answer quality.

### Scalability

Processes embeddings and similarity computations efficiently using NumPy, allowing analysis of large transcript collections.

## Error Handling

The system includes:
- Validation warnings if API keys are not configured
- Try-catch blocks around LLM API calls
- Graceful degradation when transcripts cannot be processed
- File path existence checks

## Limitations and Considerations

1. **API Dependencies**: Requires active API keys for both Groq and Gemini services
2. **Memory Requirements**: Loads all embeddings and triplets into memory at startup
3. **Preprocessing Required**: Assumes data files are already generated from transcripts
4. **Context Window**: Batches summaries to avoid exceeding LLM context limits
5. **Hallucination Prevention**: Strict prompting attempts to prevent LLMs from inventing information

## Future Enhancements

Potential improvements could include:
- Streaming responses for real-time feedback
- Dynamic batch sizing based on transcript length
- Caching of frequently asked questions
- Support for multi-turn conversations
- Confidence scoring for answers
- Citation tracking to specific transcript segments

## Dependencies

```
numpy
pandas
sentence-transformers
groq
google-generativeai
```

See `requirements.txt` for complete dependency list with versions.

## Data Preparation

Before using this system, ensure you have:
1. Processed call transcripts into the required format
2. Generated embeddings for transcript snippets
3. Extracted knowledge graph triplets from transcripts
4. Created vector representations of triplets
5. Compiled metadata for transcripts and nodes

Refer to the preprocessing pipeline documentation for data preparation steps.

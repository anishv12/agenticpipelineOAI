# Preprocessing Module

This standalone preprocessing module generates data artifacts for the agentic pipeline from raw transcript JSON files.

## Features

- **Knowledge Graph Generation**: Extracts causal graphs using Groq API
- **Vector Embeddings**: Generates embeddings using SentenceTransformer models
- **Standalone Operation**: Runs independently from the main pipeline
- **Flexible CLI**: Choose what to generate and configure models

## Installation

Install required dependencies:

```bash
pip install groq networkx json-repair sentence-transformers tqdm
```

## Usage

### Generate Both Graphs and Embeddings

```bash
python preprocessing/preprocess.py \
    --mode both \
    --input data/transcripts/final_transcripts_domain_corrected.json \
    --output-dir preprocessing/output
```

### Generate Only Embeddings

```bash
python preprocessing/preprocess.py \
    --mode embeddings \
    --input data/transcripts/final_transcripts_domain_corrected.json \
    --embedding-model all-mpnet-base-v2
```

### Generate Only Graphs

```bash
python preprocessing/preprocess.py \
    --mode graphs \
    --input data/transcripts/final_transcripts_domain_corrected.json \
    --groq-api-key YOUR_API_KEY
```

### With CSV Enrichment

```bash
python preprocessing/preprocess.py \
    --mode graphs \
    --input data/transcripts/final_transcripts_domain_corrected.json \
    --csv-enrichment data/feature_extraction_cleaned.csv
```

## Configuration

### Environment Variables

- `GROQ_API_KEY`: Your Groq API key for graph generation

### Command Line Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | `both` | What to generate: `graphs`, `embeddings`, or `both` |
| `--input` | Required | Input transcript JSON file path |
| `--output-dir` | `preprocessing/output` | Output directory for generated files |
| `--embedding-model` | `all-mpnet-base-v2` | SentenceTransformer model name |
| `--batch-size` | `32` | Batch size for embedding generation |
| `--groq-model` | `openai/gpt-oss-120b` | Groq model for graph generation |
| `--groq-api-key` | - | Groq API key (or use env var) |
| `--csv-enrichment` | - | Optional CSV file for graph enrichment |

## Output Structure

```
preprocessing/output/
├── graphs/
│   ├── graph_<transcript_id>.json       # NetworkX node-link format
│   └── graph_<transcript_id>.pkl        # GraphDocument pickle
└── embeddings/
    ├── vectors.npy                      # Shape: (N_turns, 768)
    └── metadata.json                    # Turn-level metadata
```

## Input Format

The script expects JSON files with the following structure:

```json
{
  "transcripts": [
    {
      "transcript_id": "abc-123",
      "domain": "customer_service",
      "intent": "billing_issue",
      "conversation": [
        {
          "speaker": "Customer",
          "text": "I have a problem with my bill"
        },
        {
          "speaker": "Agent",
          "text": "I'd be happy to help with that"
        }
      ]
    }
  ]
}
```

Or a flat list of transcript objects.

## Examples

### Quick Test with Sample Data

```bash
# Set API key
export GROQ_API_KEY="your_key_here"

# Run preprocessing
python preprocessing/preprocess.py \
    --mode both \
    --input data/transcripts/final_transcripts_domain_corrected.json
```

### Custom Embedding Model

```bash
# Use a smaller, faster model
python preprocessing/preprocess.py \
    --mode embeddings \
    --input data/transcripts/final_transcripts_domain_corrected.json \
    --embedding-model all-MiniLM-L6-v2
```

### Large Dataset Processing

```bash
# Increase batch size for faster processing
python preprocessing/preprocess.py \
    --mode embeddings \
    --input data/transcripts/final_transcripts_domain_corrected.json \
    --batch-size 64
```

## Notes

- **Graph generation** requires a Groq API key and makes API calls (costs may apply)
- **Embedding generation** runs locally and requires sufficient RAM for the model
- The script uses `tqdm` for progress bars
- All outputs are saved with detailed logging

## Troubleshooting

### "GROQ_API_KEY not found"
Set the environment variable or pass it via `--groq-api-key`

### Out of Memory
Reduce `--batch-size` for embedding generation

### JSON Parsing Errors
Ensure input file matches the expected format (see Input Format section)

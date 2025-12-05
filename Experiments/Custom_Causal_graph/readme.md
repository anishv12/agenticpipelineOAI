# Custom Causal Graph - Contact Center Analytics

A sophisticated AI-powered system for analyzing customer service transcripts to identify causal relationships between agent actions and customer reactions.

## 🎯 Features

- **Causal Pair Extraction**: Uses Google Gemini AI to identify key cause-effect patterns in conversations
- **Intelligent Re-ranking**: GPU-accelerated semantic ranking using CrossEncoder
- **Sentiment Analysis**: Multi-lingual sentiment detection for query understanding
- **RAG-based Q&A**: Retrieval-Augmented Generation for answering analytical queries

## 📋 Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, but recommended)
- Google Gemini API key
- Kaggle account (if downloading dataset)

## 🚀 Installation

1. **Clone or download the script**

2. **Install dependencies**:
```bash
pip install torch pandas google-generativeai transformers sentence-transformers kagglehub
```

3. **Set up your API key**:
```bash
export GEMINI_API_KEY='your_gemini_api_key_here'
```

## 📁 Dataset Structure

Place your dataset files in the configured path (default: `/kaggle/input/dataset`):
- `inter-iit_data.json` - Transcript conversations
- `pipeline_outputs_fixed.csv` - Feature extractions

Or set `download_if_missing=True` in the DataLoader to auto-download from Kaggle.

## 💻 Usage

### Basic Usage
```python
python custom_causal_graph.py
```

### Customize Query
Edit the `user_query` variable in `main()`:
```python
user_query = "What were the main reasons for customer dissatisfaction?"
```

### Adjust Processing Limit
Modify the batch processing limit (default: 10 transcripts):
```python
processed_data = analyzer.process_batch(df_transcripts, df_features, limit=50)
```

### Configure Paths
Update `Config.DATASET_PATH` for local datasets:
```python
Config.DATASET_PATH = "/path/to/your/dataset"
```

## 🔧 Configuration

Key settings in the `Config` class:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model version |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranking model |
| `SENTIMENT_MODEL` | `lxyuan/distilbert-base-multilingual-cased-sentiments-student` | Sentiment analysis model |
| `DEVICE` | Auto-detected | `cuda` or `cpu` |

## 📊 Output Format

The system provides:
1. **Ranked Transcripts**: Top-K most relevant conversations with scores
2. **Generated Answer**: AI-synthesized response with evidence citations
3. **Causal Pairs**: Agent triggers → Customer reactions for each transcript

## 🛡️ Security Note

⚠️ **Never commit API keys to version control!** Always use environment variables:
```bash
export GEMINI_API_KEY='your_key'
```

## 🐛 Troubleshooting

**Import Errors**: Install missing packages
```bash
pip install <package-name>
```

**CUDA Out of Memory**: Reduce batch size or use CPU
```python
Config.DEVICE = "cpu"
```

**Dataset Not Found**: Check path or enable auto-download
```python
loader = DataLoader(download_if_missing=True)
```

**API Rate Limits**: Add delays between requests or reduce processing limit

## 📝 Example Queries

- "List instances where customers were happy"
- "What causes customer frustration?"
- "Show me examples of effective agent responses"
- "Find patterns in escalated calls"

## 🔄 Workflow

1. **Data Loading** → Loads transcripts and features
2. **Causal Extraction** → Gemini identifies trigger-reaction pairs
3. **Query Processing** → User asks analytical question
4. **Re-ranking** → Finds most relevant transcripts
5. **Generation** → Creates comprehensive answer with evidence

## 📄 License

Ensure compliance with Google Gemini API terms and dataset licensing.

## 🤝 Contributing

Contributions welcome! Consider:
- Adding caching for processed data
- Implementing batch API calls
- Adding visualization capabilities
- Supporting additional languages
# Causal RAG Evidence Retriever

A sophisticated evidence retrieval tool that uses causal analysis, motif-based patterns, and conversation velocity to identify key moments in call transcripts.

## 🎯 Overview

The Causal RAG Evidence Retriever implements a multi-stage pipeline that goes beyond simple semantic search to identify **causal triggers** in conversations. It's designed to answer "why" questions by finding the exact moments when conversations shifted toward specific outcomes.

## 🔬 Key Innovations

### 1. **Motif-Based Retrieval**
- Uses pre-identified causal patterns (motifs) to guide retrieval
- Filters by event type (escalation, complaint, churn risk, etc.)
- Generates synthetic queries from motif descriptions

### 2. **Hybrid Velocity Scoring**
- **Semantic Velocity**: Tracks how conversation embeddings change over time
- **Lexical Boosting**: Rewards exact keyword matches for compliance
- **Causal Window Detection**: Uses Kadane's algorithm to find maximum velocity windows
- **Pivot Identification**: Tags the specific turn that triggered the outcome

### 3. **Coreference Resolution**
- Rewrites follow-up questions using conversation history
- Example: "Why did he say that?" → "Why did Agent Mike say he couldn't process the refund?"
- Enables natural multi-turn conversations

### 4. **Cross-Encoder Reranking**
- Fine-grained relevance scoring after initial retrieval
- Uses `cross-encoder/ms-marco-MiniLM-L-6-v2`

### 5. **Causal Chain-of-Thought**
- Structured JSON output with:
  - `key_contributing_factors`: List of causal factors
  - `underlying_causal_mechanism`: Explanation of the causal chain
  - `evidential_references`: Quotes with source citations

## 📁 Data Requirements

The tool requires four files in the `data/causal_rag/` directory:

```
data/causal_rag/
├── span_index.json       # Dialogue span metadata (1.2 GB)
├── span_index.npy        # Span embeddings (1.0 GB)
├── motif_index.json      # Motif descriptions (1.3 MB)
└── motif_index.npy       # Motif embeddings (3.1 MB)
```

### Span Index Format
```json
{
  "span_id": "transcript_123_span_5",
  "transcript_id": "transcript_123",
  "turn_start": 10,
  "turn_end": 15,
  "text": "Combined text of turns 10-15",
  "metadata": {
    "event": "escalation",
    "topic": "billing",
    "expanded_context": "Full conversation context..."
  }
}
```

### Motif Index Format
```json
{
  "motif_id": "motif_billing_dispute",
  "description": "Customer disputes billing charge after multiple failed resolution attempts",
  "metadata": {
    "event": "complaint",
    "topic": "billing"
  }
}
```

## 🚀 Usage

### Standalone Usage (Without Pipeline)

```python
from src.tools.causal_rag_evidence import CausalRAGEvidenceRetriever

# Initialize
retriever = CausalRAGEvidenceRetriever(
    data_dir="data/causal_rag",
    embedding_model="all-MiniLM-L6-v2",
    reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    llm_model="models/gemini-2.5-pro",
)

# Single query
result = retriever.run("Why did customers cancel?", top_k=8)

print(f"Reasoning: {result.reasoning}")
for chunk in result.chunks:
    print(f"Evidence: {chunk.transcript}")
```

### Multi-Turn Conversation

```python
# First query
result1 = retriever.run("Find calls where the agent was rude.")

# Follow-up (coreference resolution happens automatically)
result2 = retriever.run("Why did he act that way?")

# Clear history when starting a new conversation
retriever.clear_history()
```

### Advanced Usage (Direct Access)

```python
# Use the retrieve() method for full causal analysis
report = retriever.retrieve(
    user_query="Why did the agent refuse to waive the late fee?",
    top_spans_after_rerank=10,
    use_history=True
)

# Access structured output
print(report["key_contributing_factors"])
print(report["underlying_causal_mechanism"])
for ref in report["evidential_references"]:
    print(f"Quote: {ref['quote']}")
    print(f"Source: {ref['span_id']}")
```

## 🔧 Integration with Pipeline (Future)

When you're ready to add this tool to the main pipeline:

```python
# In main.py
from src.tools.causal_rag_evidence import CausalRAGEvidenceRetriever

# Add to tools dictionary
tools = {
    "evidence": EvidenceTool(...),
    "fact": FactTool(...),
    "cache": CacheTool(...),
    "fast_fact": FastFactTool(...),
    "causal_rag": CausalRAGEvidenceRetriever(  # NEW
        data_dir="data/causal_rag"
    ),
}

# The tool router will automatically be able to select it
```

## 🧪 Testing

Run the standalone test script:

```bash
python test_causal_rag_evidence.py
```

This will test:
- Single query retrieval
- Multi-turn conversation with coreference resolution
- Different query types (why, what, negation)

## 📊 Performance Characteristics

- **Initialization Time**: ~10-15 seconds (loading indices)
- **Query Time**: ~5-10 seconds (includes LLM calls)
- **Memory Usage**: ~2.5 GB (loaded indices)
- **Accuracy**: Optimized for causal "why" questions

## 🎛️ Configuration Parameters

```python
CausalRAGEvidenceRetriever(
    data_dir="data/causal_rag",              # Data directory
    embedding_model="all-MiniLM-L6-v2",      # Sentence transformer
    reranker_model="cross-encoder/...",      # Cross-encoder
    llm_model="models/gemini-2.5-pro",       # Gemini model
)

# In retrieve() method:
retrieve(
    user_query="...",
    top_spans_after_rerank=8,    # Final number of spans
    use_history=True              # Enable coreference resolution
)
```

## 🔍 How It Works

### Pipeline Flow

```mermaid
graph TB
    A[User Query] --> B[Query Rewriting<br/>Coreference Resolution]
    B --> C[Motif Retrieval<br/>Find Causal Patterns]
    C --> D[Synthetic Query Generation<br/>From Motifs]
    D --> E[Span Retrieval<br/>Initial Candidates]
    E --> F[Hybrid Velocity Scoring<br/>Find Causal Windows]
    F --> G[Cross-Encoder Reranking<br/>Fine-grained Relevance]
    G --> H[Causal Chain-of-Thought<br/>Generate Analysis]
    H --> I[Structured Output<br/>Factors + Mechanism + Evidence]
```

### Velocity Scoring Example

```
Turn 1: "Hello, how can I help?"        [embedding_1]
Turn 2: "I have a billing issue"        [embedding_2]
Turn 3: "I was charged twice!"          [embedding_3] ← PIVOT (max velocity)
Turn 4: "Let me check that..."          [embedding_4]
Turn 5: "I want to cancel"              [embedding_5]

Velocity = embedding[i+2] - embedding[i]
Causal Window = Turns 2-5 (maximum subarray)
Pivot = Turn 3 (highest contribution)
```

## 🐛 Troubleshooting

### "GEMINI_API_KEY not found"
- Ensure `.env` file exists with `GEMINI_API_KEY=your_key_here`

### "Could not load span_index.json"
- Verify data files are in `data/causal_rag/`
- Check file permissions

### "JSON parsing failed"
- LLM returned invalid JSON
- Check Gemini API quota/rate limits
- Tool will fallback gracefully with error message

### Slow Performance
- First query is slower (model loading)
- Subsequent queries are faster
- Consider using GPU for embeddings (not required)

## 📝 Output Format

### ToolResult (Pipeline Compatible)
```python
ToolResult(
    tool_name="causal_rag_evidence",
    chunks=[
        TranscriptRecord(
            call_id="span_id_123",
            transcript="Quoted evidence text",
            metadata={
                "source": "causal_rag",
                "span_id": "span_id_123",
                "causal_analysis": True
            }
        ),
        ...
    ],
    reasoning="Causal RAG Analysis:\nContributing Factors: ...\nCausal Mechanism: ..."
)
```

### Direct Retrieve Output
```json
{
  "key_contributing_factors": [
    "Agent refused to waive late fee despite customer's payment history",
    "Customer felt policy was unfairly applied"
  ],
  "underlying_causal_mechanism": "The agent's strict adherence to policy without considering customer context led to escalation...",
  "evidential_references": [
    {
      "quote": "I've been a customer for 5 years and you won't waive a $5 fee?",
      "span_id": "transcript_456_span_12"
    }
  ]
}
```

## 🎯 Best Use Cases

✅ **Excellent For:**
- "Why did X happen?" questions
- Identifying causal triggers in conversations
- Understanding escalation patterns
- Finding policy violation moments
- Analyzing customer churn reasons

⚠️ **Not Ideal For:**
- Simple factual lookups ("What is error code E401?")
- Counting/aggregation ("How many calls...")
- Recent conversation context (use cache tool instead)

## 🔮 Future Enhancements

- [ ] GPU acceleration for embeddings
- [ ] Streaming output for long analyses
- [ ] Custom motif creation from user feedback
- [ ] Multi-language support
- [ ] Confidence scores for causal claims

## 📚 References

- Based on: `rag-causal-insights-runtime-experiment.ipynb`
- Velocity scoring inspired by latent trajectory analysis
- Motif-based retrieval from causal pattern mining
- Hybrid scoring addresses semantic + compliance buckets

---

**Status**: ✅ Standalone tool ready for testing  
**Pipeline Integration**: ❌ Not integrated (by design)  
**Data Files**: ✅ Copied to `data/causal_rag/`

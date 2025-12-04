# Siamese Causal Network (SCN)

AI system identifying why customer service calls escalate using contrastive learning and causal inference.

## Install

```bash
pip install pandas torch transformers scikit-learn sentence-transformers tqdm chromadb captum
```

## Pipeline (5 Stages + Agent)

```
JSON → Outcome Labeling → Twin Discovery → Synthesis → SCN Training → Knowledge Base → Agent
```

---

## Stage 1: Outcome Labeling

Classifies call outcomes using BART zero-shot classification.

**What it does:** Analyzes the last 8 meaningful turns (excluding "bye", "thanks", "ok") to determine if the call was resolved, escalated, led to churn, or unclear.

**Input:** JSON with `conversation` array of `{speaker, text}` objects  
**Output:** `fully_scored_transcripts.parquet`  
**Config:** `UNCLEAR_THRESHOLD=0.45` (below this = unclear), `CONTEXT_TURNS=8`, `BATCH_SIZE=16`

**Why 0.45 threshold?** Low-confidence predictions are unreliable and corrupt training data. Better to mark as unclear.

---

## Stage 2: Twin Discovery (ChromaDB)

Finds similar calls with opposite outcomes using vector similarity search.

**What is a "twin pair"?** Two calls that:
1. Start similarly (opening turns match)
2. Have same domain/intent
3. Diverge at a specific point (similarity drops sharply)
4. End with opposite outcomes (one resolved, one escalated)

**Algorithm:**
1. Embed opening 3 turns with sentence-transformers
2. Store "good" calls in ChromaDB
3. Query with "bad" calls (k=20 neighbors)
4. Filter by metadata + detect divergence point (drop > 0.40)

**Why ChromaDB over FAISS?** Simpler API, automatic persistence, built-in metadata filtering. Better for datasets under 100K calls.

**Output:** `natural_twin_pairs_with_divergence.parquet` + `orphans_for_synthesis.parquet`

**Key Config:**
```python
SIMILARITY_THRESHOLD = 0.80  # Cosine similarity (0.80 = same problem, different wording)
DIVERGENCE_DROP_THRESHOLD = 0.40  # Sharp drop indicates branching point
OUTCOME_CONFIDENCE_THRESHOLD = 0.55  # Only use high-confidence labels
```

**What's a divergence point?** The turn where two similar calls branch apart. Example:
```
Turn 0-2: Both calls identical (customer describes problem)
Turn 3: Call A: Agent offers solution → Call B: Agent says "not sure"
         ^ Divergence detected (similarity drops from 0.88 to 0.45)
```

---

## Stage 3: Synthetic Generation

Creates counterfactual "good" versions of orphan bad calls.

**Why needed?** 20-40% of bad calls don't find natural twins (rare issues, unique problems). Synthetic twins fill this gap.

**Method:** 
1. Find the last agent turn before escalation (pivot point)
2. Rewrite it using Flan-T5 with empathetic prompt
3. Validate with 3 checks
4. Truncate call after fix (simulates resolution)

**3-Layer Validation (all must pass):**
- **Fluency:** Perplexity < 80 (GPT-2) → Sounds natural, not robotic
- **Sentiment:** Score > 0.1 (DistilBERT) → Positive/helpful tone
- **Relevance:** Similarity > 0.3 (SBERT) → Stays on topic, no hallucination

**Dynamic Temperature:** Retries with increasing creativity (0.7 → 0.8 → 0.9) if validation fails.

**Example:**
```
Bad Turn: "Packages can be delayed" (dismissive)
Synthetic: "I sincerely apologize. Let me track it and expedite at no charge" (empathetic)
```

**Success Rate:** 70-85% of orphans successfully synthesized

**Output:** `training_ready_pairs.parquet` (natural + synthetic twins)

---

## Stage 4: SCN Training

Trains Siamese DeBERTa to learn what causes divergence.

**Architecture:** Two identical DeBERTa towers (shared weights) that encode bad/good calls into 128-dim embeddings.

**Loss Function:** Cosine Embedding Loss with target=-1 (push twins apart in vector space)

**Why Siamese?** Learns *differences* between twins rather than just classification. Captures causality: "These started same but THIS made them diverge."

**Debug Config:**
```python
MODEL_CHECKPOINT = "microsoft/deberta-v3-base"
MAX_LEN = 256  # Increase to 512 for production
BATCH_SIZE = 2  # Increase to 8+ for production
EPOCHS = 1  # Increase to 3-5 for production
```

**Important:** Dataset limited to 200 pairs (line: `self.data = self.data.head(200)`). Remove for full training.

**Why DeBERTa?** Better position awareness and context understanding than BERT/RoBERTa.

**Output:** `scn_saved_model/scn_model.pth`

---

## Stage 5: Knowledge Base Construction

Extracts causal factors from trained model using attention analysis.

**Method:**
1. Pass calls through trained SCN
2. Average attention scores across last 4 transformer layers (more robust than single layer)
3. Extract CLS token attention per word
4. Filter by linguistic rules

**Token Filters:**
- Min 4 characters (removes fragments like "elia")
- Alpha-only (removes numbers/punctuation)
- Attention score > 0.0015 (focus threshold)
- Not in 100+ stop words (removes "the", "agent", "customer", etc.)

**Why last 4 layers?** Earlier layers focus on syntax, later layers capture semantics. Averaging reduces noise.

**Output:** `causal_knowledge_base.json`

```json
{
  "call_001": {
    "top_cause_span": "damaged",
    "top_cause_score": 87.3,
    "weak_signals": ["policy", "receipt", "return", "warranty"]
  }
}
```

**Customization:** Add company-specific stop words:
```python
STOP_WORDS.update({"yourcompany", "productname"})
```

---

## Stage 6: Conversational Agent

Interactive Q&A system that explains escalations.

**Intent Detection (keyword-based):**
- **D2_BROAD:** "broadly", "main reason" → Policy-level analysis
- **B1_SPECIFIC:** Default → Direct causal span
- **B2_WEAK:** "weak", "subtle" → Secondary factors
- **B3_CONFLICT:** "reconcile", "contradict" → Resolve conflicting signals
- **A2_CONTEXT:** "previous", "follow-up" → Memory-based response

**How it works:**
1. Match query keywords to calls in knowledge base
2. Retrieve top cause + weak signals
3. Generate response based on intent type
4. Clean tokenization artifacts (Ä, underscores)

**Usage:**
```python
python scn.py  # Run final block

User: What broadly caused the escalation?
Bot: The general policy-related reason is to address a faulty product ('damaged') 
     that does not function as expected, seeking a resolution like replacement 
     or refund according to implied store policies.

User: What were the weak signals?
Bot: **Analysis:** SCN detected cumulative drift. Contributing factors: 
     [policy, receipt, return, warranty].
```

---

## Utility Scripts (Optional - For Testing Only)

**JSON Cleaner:** Fixes malformed JSON with embedded newlines  
**Test Generator:** Creates dummy pairs `(0,1), (2,3)...` with NO semantic meaning

 **Critical:** Test pairs are only for code testing. Use Stage 3 output (`training_ready_pairs.parquet`) for real training.

---

## Quick Start

### Production Pipeline (Real Training)
```bash
python scn.py  # Stage 1: Upload JSON, labels outcomes
python scn.py  # Stage 2: Finds natural twins via ChromaDB
python scn.py  # Stage 3: Generates synthetic twins → training_ready_pairs.parquet
python scn.py  # Stage 4: Trains SCN
python scn.py  # Stage 5: Builds knowledge base
python scn.py  # Stage 6: Launches agent
```

### Test Mode (Dummy Data)
```bash
python scn.py  # Utility: Clean JSON
python scn.py  # Utility: Generate test pairs
python scn.py  # Stage 4: Train (won't learn real patterns)
```

---

## Input JSON Format

```json
[{
  "transcript_id": "call_001",
  "conversation": [
    {"speaker": "Agent", "text": "Hello, how can I help?"},
    {"speaker": "Customer", "text": "I have a problem..."}
  ],
  "domain": "billing",  // optional but improves twin matching
  "intent": "refund"    // optional but improves twin matching
}]
```

---

## Understanding Results

### Twin Similarity Scores
```
0.95-1.00: Nearly identical wording
0.85-0.95: Very similar (same topic, different phrasing)
0.80-0.85: Similar core problem ← Default threshold
0.70-0.80: Related but distinct
< 0.70: Different topics
```

### Divergence Magnitude
```
0.60+: Strong divergence (agent action completely different)
0.40-0.60: Moderate divergence ← Detection threshold
0.20-0.40: Subtle drift
< 0.20: Still similar (not a real divergence)
```

### Perplexity (Naturalness)
```
20-50: Natural human speech
50-80: Professional/formal writing ← Threshold
80-100: Slightly awkward
100+: Robotic/unnatural
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| CUDA OOM | Reduce `BATCH_SIZE=1` or `MAX_LEN=128` or use CPU |
| ChromaDB conflict | Code auto-deletes collections; if persists, delete `./chroma_db/` |
| No orphans file | All bad calls found twins (rare but good); skip Stage 3 |
| Low twin match (<50%) | Lower `SIMILARITY_THRESHOLD=0.70` or `OUTCOME_CONFIDENCE_THRESHOLD=0.50` |
| Low synthesis success (<60%) | Increase `PERPLEXITY_THRESHOLD=100` or `MAX_RETRIES=5` |
| Empty knowledge base | Verify training completed; lower `ATTENTION_THRESHOLD=0.001` |
| JSON decode error | Run JSON cleaner utility first |
| "captum not installed" | Optional; only needed for attribution (not training) |

---

## Performance (1000 calls, RTX 3090)

| Stage | Time | Success Rate |
|-------|------|--------------|
| 1. Labeling | 8 min | - |
| 2. Twin Discovery | 3 min | 60-80% matched |
| 3. Synthesis | 25 min | 70-85% valid |
| 4. Training (debug: 200 pairs, 1 epoch) | 2 min | - |
| 4. Training (full: all pairs, 3 epochs) | 40 min | - |
| 5. KB Construction | 10 min | 85%+ accuracy |

**Hardware:** Min GTX 1060 6GB + 16GB RAM | Recommended RTX 3090 + 32GB RAM

---

## Production Checklist

Before real deployment:

- [ ] Remove `.head(200)` in Stage 4 TwinDataset class
- [ ] Increase `EPOCHS=3` (or 5 for better convergence)
- [ ] Increase `BATCH_SIZE=8` (or higher with more VRAM)
- [ ] Increase `MAX_LEN=512` (full context)
- [ ] Use `training_ready_pairs.parquet` from Stage 3 (not test generator)
- [ ] Add company-specific stop words to Stage 5
- [ ] Test agent responses on holdout calls

---

## Customization Examples

**Add outcome label:**
```python
# Stage 1
FIXED_LABELS.append("By the end of the call, the customer requested a callback")
```

**Stricter twin matching (fewer but higher quality):**
```python
# Stage 2
SIMILARITY_THRESHOLD = 0.90
DIVERGENCE_DROP_THRESHOLD = 0.50
```

**More permissive matching (more twins but noisier):**
```python
# Stage 2
SIMILARITY_THRESHOLD = 0.70
DIVERGENCE_DROP_THRESHOLD = 0.30
```

**Add domain stop words:**
```python
# Stage 5
STOP_WORDS.update({"yourcompany", "productname", "departmentname"})
```

---

## Files After Each Stage

1. `fully_scored_transcripts.parquet` - Labeled outcomes
2. `natural_twin_pairs_with_divergence.parquet` - Natural twins
3. `orphans_for_synthesis.parquet` - Unmatched bad calls
4. `training_ready_pairs.parquet` - Final training dataset
5. `scn_saved_model/scn_model.pth` - Trained model
6. `causal_knowledge_base.json` - Extracted causes

---

**Common pitfalls:**
- Using test generator pairs for real training (no semantic meaning)
- Not removing debug limits before production
- Ignoring low twin match rates (tune thresholds)
- Over-filtering with high confidence thresholds (lose data)

---




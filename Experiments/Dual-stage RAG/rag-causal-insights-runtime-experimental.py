from google import genai
from google.genai import types
import inspect
import os
import json
import traceback
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv
from pathlib import Path
from collections import defaultdict
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================

script_dir = Path(__file__).resolve().parent
env_path = script_dir.parent.parent / ".env"

if env_path.exists():
    load_dotenv(dotenv_path=env_path)
    print(f"✅ Loaded .env from: {env_path}")
else:
    print(f"⚠️ Warning: Could not find .env at {env_path}")

# 2. Get the Key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
print(f"GEMINI_API_KEY from .env: {os.getenv('GEMINI_API_KEY')}")
if not GEMINI_API_KEY:
    print("❌ ERROR: GEMINI_API_KEY not found. Check your .env file.")
    exit(1)

# !!! UPDATE THIS PATH !!!
INDICES_DIR = "./dataset"

# Model Configurations
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
MOTIF_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL_NAME = "models/gemini-2.5-pro" # Updated to a standard stable version name

# Initialize Gemini Client
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(LLM_MODEL_NAME)

print(f"✅ Model initialized: {LLM_MODEL_NAME}")
@dataclass
class DialogueSpan:
    span_id: str
    transcript_id: str
    turn_start: int
    turn_end: int
    text: str
    metadata: Dict[str, Any]

@dataclass
class Motif:
    motif_id: str
    description: str
    metadata: Dict[str, Any]

# ==========================================
# HELPER CLASSES
# ==========================================

class EmbeddingIndex:
    def __init__(self, encoder: SentenceTransformer, vectors: np.ndarray, items: List[Any]):
        self.encoder = encoder
        self.vectors = vectors.astype("float32")
        self.dim = self.vectors.shape[1]

        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(self.vectors)
        self.items = items

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Any, float]]:
        q_vec = self.encoder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, idxs = self.index.search(q_vec, top_k)
        results: List[Tuple[Any, float]] = []
        for i, s in zip(idxs[0], scores[0]):
            if i == -1:
                continue
            results.append((self.items[i], float(s)))
        return results

class SpanReranker:
    def __init__(self, model_name: str = RERANKER_MODEL_NAME):
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        spans: List[DialogueSpan],
        top_k: int = 10,
    ) -> List[Tuple[DialogueSpan, float]]:
        if not spans:
            return []
        pairs = [(query, span.text) for span in spans]
        scores = self.model.predict(pairs)
        scored = list(zip(spans, scores))
        scored.sort(key=lambda x: float(x[1]), reverse=True)
        return scored[:top_k]
    
def load_spans_and_embeddings(indices_dir: str) -> Tuple[List[DialogueSpan], np.ndarray]:
    spans_path = os.path.join(indices_dir, "span_index.json")
    emb_path = os.path.join(indices_dir, "span_index.npy")

    with open(spans_path, "r", encoding="utf-8") as f:
        spans_raw = json.load(f)

    spans: List[DialogueSpan] = []
    for s in spans_raw:
        spans.append(
            DialogueSpan(
                span_id=s["span_id"],
                transcript_id=s["transcript_id"],
                turn_start=s["turn_start"],
                turn_end=s["turn_end"],
                text=s["text"],
                metadata=s["metadata"],
            )
        )

    embeddings = np.load(emb_path).astype("float32")
    return spans, embeddings


def load_motifs_and_embeddings(indices_dir: str) -> Tuple[List[Motif], np.ndarray]:
    motifs_path = os.path.join(indices_dir, "motif_index.json")
    emb_path = os.path.join(indices_dir, "motif_index.npy")

    with open(motifs_path, "r", encoding="utf-8") as f:
        motifs_raw = json.load(f)

    motifs: List[Motif] = []
    for m in motifs_raw:
        motifs.append(
            Motif(
                motif_id=m["motif_id"],
                description=m["description"],
                metadata=m["metadata"],
            )
        )

    embeddings = np.load(emb_path).astype("float32")
    return motifs, embeddings

def build_indices_from_saved(indices_dir: str):
    spans, span_embs = load_spans_and_embeddings(indices_dir)
    motifs, motif_embs = load_motifs_and_embeddings(indices_dir)

    span_encoder = SentenceTransformer(EMBED_MODEL_NAME)
    motif_encoder = SentenceTransformer(MOTIF_EMBED_MODEL_NAME)

    span_index = EmbeddingIndex(span_encoder, span_embs, spans)
    motif_index = EmbeddingIndex(motif_encoder, motif_embs, motifs)

    return span_index, spans, motif_index, motifs

def rewrite_query_with_history(current_query: str, history: List[Dict[str, str]]) -> str:
    """
    Fixes coreferences (Bucket A2).
    """
    if not history:
        return current_query

    # Use last 2 turns
    history_text = "\n".join([
        f"User: {h.get('user','')}\nAI: {h.get('assistant','')}"
        for h in history[-2:]
    ])

    prompt = (
        "You are a query resolver. Rewrite the 'Current Question' to be a standalone question, "
        "resolving any pronouns (he, it, that) using the History.\n\n"
        f"History:\n{history_text}\n\n"
        f"Current Question: {current_query}\n"
        "Standalone Question:"
    )

    global model
    try:
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.0,
                "max_output_tokens": 128,
            },
        )
        return response.text.strip()
    except Exception as e:
        print(f"⚠️ rewrite_query_with_history failed: {e}")
        return current_query

def extract_query_filters(user_query: str) -> Dict[str, str]:
    """
    Uses the LLM to decide which metadata filters to apply.
    """
    system_prompt = (
        "You are a search query optimizer. Analyze the user's question and extract the most likely "
        "TOPIC and EVENT filters from the allowed lists.\n"
        "Allowed TOPICS: [billing, technical support, policy inquiry, loyalty program, product info, cancellation]\n"
        "Allowed EVENTS: [escalation, complaint, purchase, refund request, churn risk, general inquiry]\n"
        "If unsure, return null.\n"
        "Output JSON: {\"topic\": \"...\", \"event\": \"...\"}"
    )
    try:
        prompt_content = f"{system_prompt}\n\nUser Query: {user_query}"
        
        # Using Gemini instead of OpenAI's 'client'
        response = model.generate_content(
            prompt_content,
            generation_config={"response_mime_type": "application/json", "temperature": 0}
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"⚠️ Filter extraction failed: {e}")
        return {"topic": None, "event": None}
    
def motif_retrieval(
    query: str,
    motif_index: EmbeddingIndex,
    motifs: List[Motif],
    event_filter: Optional[str] = None,
    topic_filter: Optional[str] = None,
    top_k: int = 5,
) -> List[Motif]:
    candidates = motif_index.search(query, top_k=top_k * 2)  # oversample

    filtered: List[Tuple[Motif, float]] = []
    for motif, score in candidates:
        ev = motif.metadata.get("event")
        tp = motif.metadata.get("topic")
        if event_filter and ev != event_filter:
            continue
        if topic_filter and tp != topic_filter:
            continue
        filtered.append((motif, score))

    filtered.sort(key=lambda x: x[1], reverse=True)
    return [m for m, _ in filtered[:top_k]]

def generate_synthetic_queries_from_motifs(
    user_query: str,
    motifs: List[Motif],
    max_queries: int = 5,
) -> List[str]:
    queries: List[str] = []
    for motif in motifs[:max_queries]:
        short_q = (
            f"Examples of: {motif.description} "
            f"Question: {user_query}"
        )
        queries.append(short_q)
    return queries

def span_retrieval_from_synthetic(
    synthetic_queries: List[str],
    span_index: EmbeddingIndex,
    top_k_per_query: int = 5,
    max_total: int = 20,
) -> List[DialogueSpan]:
    seen_ids = set()
    all_results: List[Tuple[DialogueSpan, float]] = []

    for q in synthetic_queries:
        candidates = span_index.search(q, top_k=top_k_per_query)
        for span, score in candidates:
            if span.span_id in seen_ids:
                continue
            seen_ids.add(span.span_id)
            all_results.append((span, score))

    all_results.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in all_results[:max_total]]

def calculate_hybrid_score(
    velocity_score: float, 
    span_text: str, 
    query_terms: set
) -> float:
    """
    Fuses Latent Velocity (Causal) with Lexical Overlap (Compliance).
    """
    # 1. Semantic Velocity Score (The 'Flow')
    final_score = velocity_score
    
    # 2. Keyword Boosting (The 'Anchor')
    tokens = set(span_text.lower().split())
    overlap = len(query_terms.intersection(tokens))
    
    if overlap > 0:
        final_score += (overlap * 0.15) # Boost per keyword
        
    return final_score


def max_subarray_with_pivot(scores: np.ndarray) -> Tuple[float, int, int, int]:
    """
    Returns: (max_sum, start_idx, end_idx, pivot_idx)
    """
    max_so_far = float('-inf')
    current_max = 0
    start_index = 0
    end_index = 0
    temp_start_index = 0

    for i, x in enumerate(scores):
        current_max += x
        if current_max > max_so_far:
            max_so_far = current_max
            start_index = temp_start_index
            end_index = i
        if current_max < 0:
            current_max = 0
            temp_start_index = i + 1
            
    # Find Pivot (The 'Trigger' turn inside the best window)
    if start_index <= end_index:
        window = scores[start_index : end_index + 1]
        pivot_offset = np.argmax(window)
        pivot_index = start_index + pivot_offset
    else:
        pivot_index = start_index

    return max_so_far, start_index, end_index, pivot_index


def refine_with_hybrid_trajectory(
    candidate_spans: List[DialogueSpan],
    user_query: str,
    encoder: SentenceTransformer,
    window_size: int = 2 # Look 2 turns ahead for trend
) -> List[DialogueSpan]:
    
    print(f"⚡ Running Smoothed Velocity Search...")
    
    # 1. Setup
    groups = defaultdict(list)
    for s in candidate_spans:
        groups[s.transcript_id].append(s)
    
    final_chain = []
    q_vec = encoder.encode([user_query], convert_to_numpy=True, normalize_embeddings=True)[0]
    query_terms = set(user_query.lower().split())

    for tid, spans in groups.items():
        sorted_spans = sorted(spans, key=lambda x: x.turn_start)
        if len(sorted_spans) < window_size + 1:
            final_chain.extend(sorted_spans)
            continue

        # 2. Embed & Smooth
        texts = [s.text for s in sorted_spans]
        embeddings = encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        
        # Velocity: Change from Turn i to Turn i+window
        velocities = embeddings[window_size:] - embeddings[:-window_size]
        
        # Normalize
        norms = np.linalg.norm(velocities, axis=1, keepdims=True)
        norms[norms == 0] = 1e-10
        normalized_velocities = velocities / norms
        
        # 3. Calculate Scores
        semantic_scores = np.dot(normalized_velocities, q_vec)
        
        # Hybridize Scores
        hybrid_scores = []
        for i, score in enumerate(semantic_scores):
            # Check text of the *start* of the shift
            txt = sorted_spans[i].text 
            h_score = calculate_hybrid_score(score, txt, query_terms)
            hybrid_scores.append(h_score)
            
        # 4. Find Causal Window
        _, start, end, pivot = max_subarray_with_pivot(hybrid_scores)
        
        # 5. Select & Tag Spans
        best_sequence = sorted_spans[start : end + window_size + 1]
        
        # Tag the Pivot (Crucial for Bucket D1)
        actual_pivot_span = sorted_spans[pivot]
        actual_pivot_span.metadata['is_causal_pivot'] = True
    
        final_chain.extend(best_sequence)
        
    return final_chain

def build_grounded_cot_prompt(
    user_query: str,
    top_spans: List[DialogueSpan],
    motifs: List[Motif],
) -> str:
    evidence_blocks = []
    for i, span in enumerate(top_spans, start=1):
        context_text = span.metadata.get("expanded_context", span.text)
        
        # D1 Scorer Optimization: Highlight the Pivot
        tag = "[EVIDENCE]"
        if span.metadata.get('is_causal_pivot'):
            tag = "[***PRIMARY_CAUSAL_TRIGGER***]"
            
        evidence_blocks.append(
            f"{tag}_{i}\n"
            f"SPAN_ID: {span.span_id}\n"
            f"CALL_ID: {span.transcript_id}\n"
            f"TEXT: {context_text}\n"
        )

    motif_block = "\n".join([f"- {m.motif_id}: {m.description}" for m in motifs])
    evidence_text = "\n\n".join(evidence_blocks)

    prompt = f"""
You are a Causal Insight Analyst.

USER QUESTION:
{user_query}

CAUSAL MOTIF DESCRIPTIONS:
{motif_block}

EVIDENCE SPANS:
{evidence_text}

INSTRUCTIONS:
1. Prioritize evidence marked [***PRIMARY_CAUSAL_TRIGGER***] as it represents the moment the conversation velocity shifted towards the outcome.
2. Construct a causal chain linking the Motifs -> Primary Triggers -> Outcome.
3. JSON Output keys: "key_contributing_factors", "underlying_causal_mechanism", "evidential_references" (quote + span_id).
"""
    return prompt.strip()


def call_llm_for_causal_report(
    prompt: str,
    history: Optional[List[Dict[str, str]]] = None
) -> Dict[str, Any]:
    """
    Call Gemini to generate a causal report, with optional conversational context.
    """
    global model  # Ensure we're using the global model instance

    # 1. Build a textual context from history (if provided)
    convo_context = ""
    if history:
        turns = []
        for i, turn in enumerate(history, start=1):
            user_msg = turn.get("user", "").strip()
            assistant_msg = turn.get("assistant", "").strip()
            if not user_msg and not assistant_msg:
                continue
            turns.append(
                f"Turn {i}:\n"
                f"User: {user_msg}\n"
                f"Assistant: {assistant_msg}"
            )
        if turns:
            convo_context = "Previous conversation:\n" + "\n\n".join(turns) + "\n\n"

    # 2. Force JSON output and prepend context if any
    json_prompt = (
        "You are an AI assistant that produces structured causal analysis as JSON.\n"
        "You MUST respond ONLY with valid JSON. "
        "No explanations, no markdown, no code blocks.\n\n"
    )

    if convo_context:
        json_prompt += convo_context

    json_prompt += (
        "Now answer the CURRENT request below based on the provided information.\n"
        "CURRENT REQUEST:\n"
        f"{prompt}"
    )

    # 3. Call Gemini
    response = model.generate_content(
        json_prompt,
        generation_config={
            "temperature": 0.05,
            "max_output_tokens": 4096,
        },
    )

    content = response.text
    text = content.strip()
    
    # 4. Strip markdown code blocks if present
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()

    # 5. Parse JSON safely
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        print(f"⚠️ Failed to decode JSON. Raw output: {text[:200]}...")
        return {
            "key_contributing_factors": ["Error parsing LLM response"],
            "underlying_causal_mechanism": "LLM returned invalid JSON",
            "evidential_references": []
        }


def answer_query(
    user_query: str,
    history: List[Dict[str, str]], 
    span_index: EmbeddingIndex,
    spans: List[DialogueSpan],
    motif_index: EmbeddingIndex,
    motifs: List[Motif],
    top_spans_after_rerank: int = 8,
) -> Dict[str, Any]:
    """
    Full causal-RAG pipeline for a single query.
    """

    # 1. History Rewrite (Bucket A2)
    refined_query = rewrite_query_with_history(user_query, history)
    print(f"Original: {user_query} -> Refined: {refined_query}")

    # 2. Negative Constraint Logic
    negation_keywords = ["refuse", "denied", "reject", "decline", "fail", "unable"]
    is_negative_query = any(w in refined_query.lower() for w in negation_keywords)
    
    # 3. Filter Extraction
    filters = extract_query_filters(refined_query)
    detected_topic = filters.get("topic")
    detected_event = filters.get("event")
    
    if is_negative_query and not detected_event:
        detected_event = "complaint"

    # 4. Motif Retrieval
    filtered_motifs = motif_retrieval(refined_query, motif_index, motifs, detected_event, detected_topic)
    unfiltered_motifs = motif_retrieval(refined_query, motif_index, motifs)
    combined_map = {m.motif_id: m for m in filtered_motifs + unfiltered_motifs}
    retrieved_motifs = list(combined_map.values())

    # 5. Synthetic Queries
    synthetic_queries = generate_synthetic_queries_from_motifs(refined_query, retrieved_motifs)
    
    # 6. Span Retrieval
    retrieval_limit = 80 if is_negative_query else 50
    candidate_spans = span_retrieval_from_synthetic(
        synthetic_queries,
        span_index,
        max_total=retrieval_limit
    )
    
    # 7. HYBRID VELOCITY REFINEMENT (Bucket B + C)
    candidate_spans = refine_with_hybrid_trajectory(
        candidate_spans, 
        refined_query, 
        span_index.encoder,
        window_size=2,
    )
    
    # 8. Reranking
    reranker = SpanReranker()
    reranked = reranker.rerank(
        refined_query,
        candidate_spans,
        top_k=top_spans_after_rerank
    )
    top_spans = [s for s, _ in reranked]

    if not candidate_spans:
        return {
            "key_contributing_factors": ["No relevant causal patterns found."],
            "underlying_causal_mechanism": "The system could not identify a causal trajectory matching your query in the dataset.",
            "evidential_references": []
        }

    # 9. Generation (Bucket D1)
    prompt = build_grounded_cot_prompt(refined_query, top_spans, retrieved_motifs)
    report = call_llm_for_causal_report(prompt, history=history)

    return report


# ==========================================
# MAIN EXECUTION / TESTING
# ==========================================

if __name__ == "__main__":
    print("🚀 Initializing Pipeline...")

    # 1. Build indices
    try:
        span_index, spans, motif_index, motifs = build_indices_from_saved(INDICES_DIR)
        print("✅ Indices loaded successfully.")
    except Exception as e:
        print(f"❌ CRITICAL ERROR: Could not load indices. Check your path: {INDICES_DIR}")
        print(f"Error: {e}")
        exit(1)

    # 2. STRESS TEST SCENARIOS
    test_scenarios = [
        {
            "id": "B-2 (Sudden Death)",
            "history": [],
            "query": "What exact phrase triggered the customer to demand a supervisor?"
        },
        {
            "id": "B-3 (Negation / Failure)",
            "history": [],
            "query": "Why did the agent refuse to waive the late fee?"
        },
        {
            "id": "A-1 (Context Resolution)",
            "history": [
                {
                    "user": "Find calls where the agent was rude.",
                    "assistant": "Found 3 calls involving Agent Steve."
                },
            ],
            "query": "Why did he act that way?"
        }
    ]

    print(f"\n🚀 STARTING STRESS TEST ON {len(test_scenarios)} SCENARIOS\n")

    for scenario in test_scenarios:
        print(f"🔹 TEST ID: {scenario['id']}")
        print(f"   History: {len(scenario['history'])} turns")
        print(f"   Query:   {scenario['query']}")
        print("-" * 40)
        
        try:
            # Call the pipeline
            report = answer_query(
                user_query=scenario['query'],
                history=scenario['history'],
                span_index=span_index,
                spans=spans,
                motif_index=motif_index,
                motifs=motifs,
                top_spans_after_rerank=8
            )
            
            # Print Result
            if isinstance(report, str):
                 print(report)
            else:
                 print(json.dumps(report, indent=2))
            
            # Validation Checks
            if "evidential_references" in report and len(report["evidential_references"]) > 0:
                print(f"\n✅ SUCCESS: Retrieved {len(report['evidential_references'])} evidence citations.")
            else:
                print("\n⚠️ WARNING: No evidence citations returned.")

        except Exception as e:
            print(f"❌ CRASHED: {str(e)}")
            traceback.print_exc()

        print("=" * 60 + "\n")
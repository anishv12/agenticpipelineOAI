import os
import json
import gc
import numpy as np
import torch
import shutil
from typing import List, Dict, Any, Tuple, Type, Optional
from dataclasses import dataclass, asdict, is_dataclass, field
from collections import Counter

# --- ML & GPU Libraries ---
# NOTE: These require an NVIDIA GPU environment (RAPIDS AI)
try:
    import cupy as cp
    import faiss
    from cuml.cluster import HDBSCAN as cuHDBSCAN
    from sentence_transformers import SentenceTransformer, util
    print(f"✅ GPU Libraries imported. CuPy Version: {cp.__version__}")
except ImportError as e:
    print("❌ CRITICAL ERROR: Missing GPU libraries (cupy, cuml, or faiss-gpu).")
    print("This script requires an NVIDIA GPU environment with RAPIDS installed.")
    raise e

# ==========================================
# CONFIGURATION
# ==========================================

# !!! CHANGE THIS TO YOUR LOCAL TRANSCRIPT FILE !!!
TRANSCRIPTS_PATH = "./dataset/final_transcripts_domain_corrected.json"

# Output Directory
OUTPUT_DIR = "./dataset"

# Model Configs
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
MOTIF_EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

# Taxonomy Labels
TOPIC_LABELS = [
    "billing issue", 
    "technical support", 
    "policy inquiry", 
    "loyalty program", 
    "product info", 
    "cancellation request"
]

EVENT_LABELS = [
    "escalation to manager", 
    "customer complaint", 
    "purchase intent", 
    "refund request", 
    "threat to leave", 
    "general conversation"
]

# ==========================================
# DATA CLASSES
# ==========================================

@dataclass
class DialogueSpan:
    span_id: str
    transcript_id: str
    turn_start: int
    turn_end: int
    text: str
    raw_text: str          
    expanded_context: str 
    domain: str            
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Motif:
    motif_id: str
    description: str
    metadata: Dict[str, Any]

# ==========================================
# HELPER CLASSES
# ==========================================

class EmbeddingIndex:
    def __init__(self, encoder: SentenceTransformer, dim: int):
        self.encoder = encoder
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # Inner Product (Cosine Similarity if normalized)
        self.items: List[Any] = []

    def add_texts(self, texts: List[str], items: List[Any]):
        """Encodes texts and adds vectors to FAISS."""
        print(f"   -> Encoding {len(texts)} items...")
        vectors = self.encoder.encode(
            texts, 
            convert_to_numpy=True, 
            normalize_embeddings=True,
            batch_size=128,
            show_progress_bar=True
        )
        self.index.add(vectors.astype("float32"))
        self.items.extend(items)
    
    def save(self, filepath_prefix: str):
        """Saves vectors to .npy and metadata to .json"""
        # 1. Save Vectors
        if self.index.ntotal > 0:
            vectors = self.index.reconstruct_n(0, self.index.ntotal)
            np.save(f"{filepath_prefix}.npy", vectors)
        else:
            np.save(f"{filepath_prefix}.npy", np.array([]))

        # 2. Save Metadata
        serialized_items = [
            asdict(item) if is_dataclass(item) else item 
            for item in self.items
        ]
        
        with open(f"{filepath_prefix}.json", "w", encoding="utf-8") as f:
            json.dump(serialized_items, f, indent=2, ensure_ascii=False)
            
        print(f"   ✅ Saved to {filepath_prefix}.npy & .json")


# ==========================================
# PROCESSING FUNCTIONS
# ==========================================

def load_transcripts(path: str) -> List[Dict[str, Any]]:
    print(f"📂 Loading transcripts from: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Transcript file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Handle different JSON structures
    if isinstance(data, dict) and "transcripts" in data:
        return data["transcripts"]
    return data


def is_noise(text: str) -> bool:
    """Filters out short/useless phrases."""
    t = text.lower()
    triggers = [
        "anything else", "how can i help", "thank you", "bye", "take care",
        "hello", "goodbye", "have a good day", "welcome"
    ]
    return any(x in t for x in triggers)


def build_dialogue_spans(
    transcripts: List[Dict[str, Any]],
    window_size: int = 3,
    stride: int = 1,
    batch_size: int = 2048,
    similarity_threshold: float = 0.25
) -> List[DialogueSpan]:
    
    print(f"\n--- 1. Span Extraction & Semantic Tagging ({len(transcripts)} transcripts) ---")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   Loading Encoder on {device}...")
    encoder = SentenceTransformer(EMBED_MODEL_NAME, device=device)
    
    # Encode Reference Labels
    print("   Encoding Topic/Event taxonomies...")
    topic_embeddings = encoder.encode(TOPIC_LABELS, convert_to_tensor=True, device=device)
    event_embeddings = encoder.encode(EVENT_LABELS, convert_to_tensor=True, device=device)
    
    # Pre-process: Extract all text windows
    print("   Extracting raw text windows...")
    temp_candidates = []
    
    for t in transcripts:
        conv = t.get("conversation", [])
        tid = t.get("transcript_id", "unknown")
        domain = t.get("domain", "General")
        
        for i in range(0, len(conv), stride):
            j = min(i + window_size, len(conv))
            if j - i <= 0: continue
            
            turns = conv[i:j]
            raw_text = " ".join([f"{x['speaker']}: {x['text']}" for x in turns])
            
            # Context window
            ctx_start = max(0, i - 3)
            ctx_end = min(len(conv), j + 3)
            context_str = " ".join([f"{x['speaker']}: {x['text']}" for x in conv[ctx_start:ctx_end]])

            embed_text = f"[{domain}] {raw_text}"
            
            temp_candidates.append({
                "span_id": f"{tid}_{i}",
                "transcript_id": tid,
                "text": embed_text,
                "raw_text": raw_text,
                "context": context_str,
                "domain": domain
            })

    total_spans = len(temp_candidates)
    print(f"   Processing {total_spans} spans...")
    
    final_spans = []
    
    # Batch Processing to prevent OOM
    for i in range(0, total_spans, batch_size):
        batch = temp_candidates[i : i + batch_size]
        batch_texts = [c['raw_text'] for c in batch]
        
        # GPU Encoding
        span_embeddings = encoder.encode(batch_texts, convert_to_tensor=True, device=device, show_progress_bar=False)
        
        # Similarity Calculation
        topic_scores = util.cos_sim(span_embeddings, topic_embeddings)
        event_scores = util.cos_sim(span_embeddings, event_embeddings)
        
        # Get Max Scores
        best_topic_vals, best_topic_idxs = torch.max(topic_scores, dim=1)
        best_event_vals, best_event_idxs = torch.max(event_scores, dim=1)
        
        # Move to CPU
        best_topic_idxs = best_topic_idxs.cpu().numpy()
        best_topic_vals = best_topic_vals.cpu().numpy()
        best_event_idxs = best_event_idxs.cpu().numpy()
        best_event_vals = best_event_vals.cpu().numpy()
        
        # Create Span Objects
        for idx, candidate in enumerate(batch):
            pred_topic = TOPIC_LABELS[best_topic_idxs[idx]] if best_topic_vals[idx] > similarity_threshold else "general"
            pred_event = EVENT_LABELS[best_event_idxs[idx]] if best_event_vals[idx] > similarity_threshold else "none"
            
            final_spans.append(DialogueSpan(
                span_id=candidate['span_id'],
                transcript_id=candidate['transcript_id'],
                turn_start=0,
                turn_end=0,
                text=candidate['text'],
                raw_text=candidate['raw_text'],
                expanded_context=candidate['context'],
                domain=candidate['domain'],
                metadata={
                    "topic": pred_topic,
                    "event": pred_event,
                    "topic_conf": float(best_topic_vals[idx]),
                    "event_conf": float(best_event_vals[idx])
                }
            ))
            
        # Cleanup
        del span_embeddings, topic_scores, event_scores
        if i % 10000 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    print(f"✅ Generated {len(final_spans)} spans.")
    return final_spans


def build_motif_bank(spans: List[DialogueSpan]) -> List[Motif]:
    print("\n--- 2. Motif Discovery (HDBSCAN + Medoids) ---")
    if not spans: return []

    # 1. Embed on GPU
    print("   Embedding spans for clustering...")
    encoder = SentenceTransformer(EMBED_MODEL_NAME, device='cuda')
    texts = [s.text for s in spans]
    
    vectors = encoder.encode(
        texts, 
        batch_size=1024, 
        convert_to_numpy=True, 
        normalize_embeddings=True,
        show_progress_bar=True
    )
    
    vectors_gpu = cp.asarray(vectors)
    vectors_torch = torch.tensor(vectors, device='cuda')

    # 2. Cluster
    print("   Running cuHDBSCAN...")
    clusterer = cuHDBSCAN(
        min_cluster_size=7,
        min_samples=3,
        metric='euclidean',
        cluster_selection_method='leaf'
    )
    
    labels = clusterer.fit_predict(vectors_gpu)
    labels = labels.get() # Convert back to CPU numpy

    unique_labels = sorted(set(labels))
    if -1 in unique_labels: unique_labels.remove(-1)
    
    print(f"   Found {len(unique_labels)} valid clusters. Extracting representatives...")
    
    motifs = []
    
    for lab in unique_labels:
        idxs = [i for i, x in enumerate(labels) if x == lab]
        cluster_vectors = vectors_torch[idxs]
        
        # Centroid & Medoid
        centroid = torch.mean(cluster_vectors, dim=0).unsqueeze(0)
        scores = util.cos_sim(cluster_vectors, centroid)
        best_idx = torch.argmax(scores).item()
        representative_span = spans[idxs[best_idx]]
        
        if is_noise(representative_span.raw_text):
            continue

        # Metadata stats
        cluster_spans = [spans[i] for i in idxs]
        topics = [s.metadata.get("topic", "general") for s in cluster_spans]
        events = [s.metadata.get("event", "inquiry") for s in cluster_spans]
        common_topic = Counter(topics).most_common(1)[0][0]
        common_event = Counter(events).most_common(1)[0][0]

        clean_desc = f"[{representative_span.domain}] {representative_span.raw_text[:200]}"

        motifs.append(Motif(
            motif_id=f"motif_{lab}",
            description=clean_desc,
            metadata={
                "count": len(idxs),
                "topic": common_topic,
                "event": common_event,
                "examples": [s.span_id for s in cluster_spans[:5]]
            }
        ))
        
    print(f"✅ Created {len(motifs)} motifs.")
    return motifs


# ==========================================
# MAIN PIPELINE
# ==========================================

def run_pipeline():
    # 1. Setup
    if os.path.exists(OUTPUT_DIR):
        print(f"⚠️ Warning: Output directory {OUTPUT_DIR} exists. Files may be overwritten.")
    else:
        os.makedirs(OUTPUT_DIR)

    # 2. Load Data
    try:
        transcripts = load_transcripts(TRANSCRIPTS_PATH)
    except Exception as e:
        print(f"❌ Failed to load transcripts: {e}")
        return

    # 3. Process Spans
    spans = build_dialogue_spans(transcripts)

    # 4. Process Motifs
    motifs = build_motif_bank(spans)

    # 5. Build & Save Indices
    print("\n--- 3. Building & Saving FAISS Indices ---")
    
    # Initialize Encoders
    span_encoder = SentenceTransformer(EMBED_MODEL_NAME, device='cuda')
    motif_encoder = SentenceTransformer(MOTIF_EMBED_MODEL_NAME, device='cuda')
    
    span_index = EmbeddingIndex(span_encoder, dim=384)
    motif_index = EmbeddingIndex(motif_encoder, dim=384)

    # Add Data
    print("   Adding Spans to Index...")
    span_index.add_texts([s.text for s in spans], spans)
    
    print("   Adding Motifs to Index...")
    motif_index.add_texts([m.description for m in motifs], motifs)

    # Save to Disk
    print(f"   Saving to {OUTPUT_DIR}...")
    span_index.save(os.path.join(OUTPUT_DIR, "span_index"))
    motif_index.save(os.path.join(OUTPUT_DIR, "motif_index"))

    print("\n🎉 PIPELINE COMPLETE!")
    print(f"Data saved to: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    run_pipeline()
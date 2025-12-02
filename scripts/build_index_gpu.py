"""
GPU-accelerated script to build FAISS index and embeddings.
Run this on a machine with GPU to speed up embedding creation.

This will create three files in data/evidence/cache/:
- faiss_index.bin (FAISS index)
- embeddings.npy (numpy embeddings)
- chunks.pkl (chunk metadata)

Transfer these files to your target machine and the retriever will load them instantly.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def flatten_json_record(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten a conversation record into individual turns."""
    call_id = record["transcript_id"]

    base = {
        "call_id": call_id,
        "time_of_interaction": record.get("time_of_interaction"),
        "domain": record.get("domain"),
        "intent": record.get("intent"),
        "reason_for_call": record.get("reason_for_call"),
        "last_customer_sentiment_direction": record.get("last_customer_sentiment_direction"),
        "customer_agent_talk_ratio": record.get("customer_agent_talk_ratio"),
        "avg_agent_talk_length": record.get("avg_agent_talk_length"),
        "avg_customer_talk_length": record.get("avg_customer_talk_length"),
        "avg_customer_sentiment": record.get("avg_customer_sentiment"),
        "avg_agent_sentiment": record.get("avg_agent_sentiment"),
    }

    flat_turns = []
    for idx, turn in enumerate(record["conversation"]):
        row = {
            **base,
            "unique_id": f"{call_id}_turn_{idx}",
            "turn_id": idx,
            "speaker": turn.get("speaker"),
            "text": turn.get("text"),
            "sentiment_score": turn.get("sentiment_score"),
            "raw_turn": turn,
        }
        flat_turns.append(row)

    return flat_turns


def create_chunk_text(turn: Dict[str, Any]) -> str:
    """Create enriched text representation of a turn."""
    speaker = turn.get("speaker", "unknown")
    sentiment = turn.get("sentiment_score")
    sentiment = 0.0 if sentiment is None else float(sentiment)
    intent = turn.get("intent", "unknown")
    domain = turn.get("domain", "unknown")
    talk_ratio = turn.get("customer_agent_talk_ratio")
    talk_ratio = 0.0 if talk_ratio is None else float(talk_ratio)
    text = turn.get("text", "")

    return (
        f"[speaker={speaker}] "
        f"[sent={sentiment:.3f}] "
        f"[intent={intent}] "
        f"[domain={domain}] "
        f"[talk_ratio={talk_ratio:.2f}] "
        f"{text}"
    )


def build_chunks(flat_turns: List[Dict[str, Any]], window: int = 6, stride: int = 3) -> List[Dict[str, Any]]:
    """Build sliding window chunks from turns."""
    chunks = []
    n = len(flat_turns)

    for i in range(0, n, stride):
        window_slice = flat_turns[i : i + window]
        if not window_slice:
            continue

        combined_text = "\n".join(create_chunk_text(t) for t in window_slice)

        chunks.append(
            {
                "chunk_id": f"{window_slice[0]['call_id']}_chunk_{i}",
                "call_id": window_slice[0]["call_id"],
                "turn_range": (window_slice[0]["turn_id"], window_slice[-1]["turn_id"]),
                "domain": window_slice[0]["domain"],
                "intent": window_slice[0]["intent"],
                "text": combined_text,
                "raw_turns": window_slice,
            }
        )

    return chunks


def main():
    print("=" * 70)
    print("GPU-Accelerated Evidence Retriever Index Builder")
    print("=" * 70)
    print()

    # Configuration
    data_path = Path("data/evidence/proprocessed_20kdata.json")
    cache_dir = Path("data/evidence/cache")
    embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print(f"📂 Loading data from {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    print(f"   ✓ Loaded {len(records)} transcripts")

    # Flatten conversations
    print("📊 Flattening conversations...")
    all_turns = []
    for rec in tqdm(records, desc="Processing transcripts"):
        all_turns.extend(flatten_json_record(rec))
    print(f"   ✓ Created {len(all_turns)} turns")

    # Build chunks
    print("🔨 Building chunks...")
    chunks = build_chunks(all_turns, window=6, stride=3)
    print(f"   ✓ Created {len(chunks)} chunks")

    # Load embedding model
    print(f"🤖 Loading embedding model: {embedding_model}")
    embedder = SentenceTransformer(embedding_model, device="cuda")  # Use GPU
    print("   ✓ Model loaded on GPU")

    # Create embeddings
    print("⚡ Creating embeddings (using GPU)...")
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(
        texts, 
        show_progress_bar=True, 
        convert_to_numpy=True,
        batch_size=64  # Larger batch size for GPU
    ).astype("float32")

    # Normalize for cosine similarity
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    print(f"   ✓ Created embeddings with shape {embeddings.shape}")

    # Build FAISS index
    print("🔍 Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"   ✓ Index built with {index.ntotal} vectors")

    # Save to cache
    print("💾 Saving to cache...")
    
    # Save chunks
    chunks_path = cache_dir / "chunks.pkl"
    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)
    print(f"   ✓ Saved chunks to {chunks_path}")

    # Save embeddings
    embeddings_path = cache_dir / "embeddings.npy"
    np.save(embeddings_path, embeddings)
    print(f"   ✓ Saved embeddings to {embeddings_path}")

    # Save FAISS index
    index_path = cache_dir / "faiss_index.bin"
    faiss.write_index(index, str(index_path))
    print(f"   ✓ Saved FAISS index to {index_path}")

    print()
    print("=" * 70)
    print("✅ SUCCESS! Index built and cached.")
    print("=" * 70)
    print()
    print("📦 Cache files created:")
    print(f"   - {chunks_path} ({chunks_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"   - {embeddings_path} ({embeddings_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"   - {index_path} ({index_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print()
    print("🚀 Transfer these 3 files to your target machine at:")
    print(f"   data/evidence/cache/")
    print()
    print("Then the retriever will load them instantly!")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from google import generativeai as genai
from dotenv import load_dotenv
from tqdm import tqdm

from src.data.transcript_store import TranscriptRecord
from src.tools.base import ToolResult


class HyDEEvidenceRAGRetriever:
    """
    RAG-based evidence retriever using multi-HyDE and FAISS vector search.
    Supports loading pre-built cache for instant startup.
    """

    def __init__(
        self,
        data_path: str | Path,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        window: int = 6,
        stride: int = 3,
        cache_dir: str | Path | None = None,
    ) -> None:
        """
        Initialize the RAG retriever.

        Args:
            data_path: Path to the JSON dataset file
            embedding_model: Name of the sentence-transformer model
            window: Sliding window size for chunking
            stride: Stride for sliding window
            cache_dir: Directory containing pre-built cache files (default: data/evidence/cache)
        """
        self.data_path = Path(data_path)
        self.window = window
        self.stride = stride
        self.embedding_model_name = embedding_model
        
        # Set cache directory
        if cache_dir is None:
            self.cache_dir = self.data_path.parent / "cache"
        else:
            self.cache_dir = Path(cache_dir)
        
        # Cache file paths
        self.index_cache_path = self.cache_dir / "faiss_index.bin"
        self.embeddings_cache_path = self.cache_dir / "embeddings.npy"
        self.chunks_cache_path = self.cache_dir / "chunks.pkl"

        # Load environment for Gemini API
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)

        # Initialize embedding model (only needed if building from scratch)
        self.embedder: Optional[SentenceTransformer] = None

        # Load data and build index
        self.chunks: List[Dict[str, Any]] = []
        self.index: Optional[faiss.Index] = None
        self.embeddings: Optional[np.ndarray] = None

        self._load_and_index()

    def _load_and_index(self) -> None:
        """Load data, create chunks, and build FAISS index. Prefers loading from cache."""
        # Check if cache exists
        cache_exists = (
            self.index_cache_path.exists()
            and self.embeddings_cache_path.exists()
            and self.chunks_cache_path.exists()
        )

        if cache_exists:
            print("=" * 60)
            print("[CACHE] Loading pre-built cache...")
            print("=" * 60)
            try:
                # Load chunks
                with open(self.chunks_cache_path, "rb") as f:
                    self.chunks = pickle.load(f)
                print(f"[OK] Loaded {len(self.chunks)} chunks")

                # Load embeddings
                self.embeddings = np.load(self.embeddings_cache_path)
                print(f"[OK] Loaded embeddings with shape {self.embeddings.shape}")

                # Load FAISS index
                self.index = faiss.read_index(str(self.index_cache_path))
                print(f"[OK] Loaded FAISS index with {self.index.ntotal} vectors")
                
                print("=" * 60)
                print("[SUCCESS] Cache loaded successfully! Ready for queries.")
                print("=" * 60)
                return
            except Exception as e:
                print(f"[WARNING] Cache loading failed: {e}")
                print("Falling back to building from scratch...")

        # No cache - build from scratch
        print("=" * 60)
        print("[BUILD] Building index from scratch (no cache found)")
        print("=" * 60)
        print("[WARNING] This will take 1-2 hours. Consider using build_index_gpu.py on a GPU machine.")
        print()
        
        # Initialize embedding model
        print(f"Loading embedding model: {self.embedding_model_name}")
        self.embedder = SentenceTransformer(self.embedding_model_name)
        
        print(f"Loading data from {self.data_path}")
        with open(self.data_path, "r", encoding="utf-8") as f:
            records = json.load(f)

        print(f"Total transcripts: {len(records)}")

        # Flatten conversations into turns
        all_turns = []
        for rec in records:
            all_turns.extend(self._flatten_json_record(rec))

        print(f"Total turns: {len(all_turns)}")

        # Build chunks
        self.chunks = self._build_chunks(all_turns)
        print(f"Total chunks: {len(self.chunks)}")

        # Create embeddings
        print("Creating embeddings...")
        texts = [c["text"] for c in self.chunks]
        self.embeddings = self.embedder.encode(
            texts, show_progress_bar=True, convert_to_numpy=True
        ).astype("float32")

        # Normalize for cosine similarity
        self.embeddings /= np.linalg.norm(self.embeddings, axis=1, keepdims=True)

        # Build FAISS index
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product for cosine similarity
        self.index.add(self.embeddings)

        print(f"FAISS index built with {self.index.ntotal} vectors")

    def _flatten_json_record(self, record: Dict[str, Any]) -> List[Dict[str, Any]]:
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

    def _create_chunk_text(self, turn: Dict[str, Any]) -> str:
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

    def _build_chunks(self, flat_turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build sliding window chunks from turns."""
        chunks = []
        n = len(flat_turns)

        for i in range(0, n, self.stride):
            window_slice = flat_turns[i : i + self.window]
            if not window_slice:
                continue

            combined_text = "\n".join(self._create_chunk_text(t) for t in window_slice)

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

    def _hyde_generate(self, query: str) -> str:
        """Generate a hypothetical document for HyDE."""
        prompt = f"""Generate a hypothetical detailed answer explaining the following question.
Do NOT say 'this is hypothetical'. Just write a realistic plausible explanation.

Question:
{query}
"""
        try:
            model = genai.GenerativeModel("models/gemini-2.5-pro")
            resp = model.generate_content(prompt)
            return resp.text.strip()
        except Exception as e:
            print(f"Warning: HyDE generation failed: {e}")
            return query  # Fallback to original query

    def _hyde_generate_multi(self, query: str, n: int = 3) -> List[str]:
        """Generate multiple hypothetical documents."""
        hypos = []
        try:
            model = genai.GenerativeModel("models/gemini-2.5-pro")

            for i in range(n):
                prompt = f"""Write version {i+1} of a realistic hypothetical detailed answer 
to the following question:

{query}

Each version must be different in reasoning or style.
"""
                resp = model.generate_content(prompt)
                hypos.append(resp.text.strip())
        except Exception as e:
            print(f"Warning: Multi-HyDE generation failed: {e}")
            hypos = [query]  # Fallback to original query

        return hypos

    def multi_hyde_retrieve(
        self, query: str, n: int = 3, top_k: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Retrieve using multiple hypothetical documents (multi-HyDE).

        Args:
            query: User query
            n: Number of hypothetical documents to generate
            top_k: Number of results per hypothetical document

        Returns:
            List of retrieved chunks with scores
        """
        # Lazy load embedder if not already loaded (e.g., when using cache)
        if self.embedder is None:
            print(f"Loading embedding model for HyDE: {self.embedding_model_name}")
            self.embedder = SentenceTransformer(self.embedding_model_name)
        
        hypos = self._hyde_generate_multi(query, n=n)

        all_results: Dict[int, Dict[str, Any]] = {}

        for hypo in hypos:
            # Embed hypothetical document
            hypo_emb = self.embedder.encode([hypo], convert_to_numpy=True).astype("float32")
            hypo_emb /= np.linalg.norm(hypo_emb, axis=1, keepdims=True)

            # Search
            D, I = self.index.search(hypo_emb, top_k)

            for score, idx in zip(D[0], I[0]):
                if idx not in all_results:
                    all_results[idx] = {"score": float(score), **self.chunks[idx]}
                else:
                    # Keep max score across all hypo-runs
                    all_results[idx]["score"] = max(all_results[idx]["score"], float(score))

        # Convert dict → sorted list
        merged_results = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
        return merged_results

    def run(self, query: str, top_k: int = 5) -> ToolResult:
        """
        Run the evidence retriever.

        Args:
            query: User query
            top_k: Number of top results to return

        Returns:
            ToolResult with retrieved chunks
        """
        # Use multi-HyDE retrieval
        retrieved = self.multi_hyde_retrieve(query, n=3, top_k=20)

        # Take top_k results
        top_results = retrieved[:top_k]

        # Convert to TranscriptRecord format
        chunks = []
        for result in top_results:
            # Create a consolidated transcript from the chunk's raw turns
            transcript_text = "\n".join(
                f"[{t['speaker']}]: {t['text']}" for t in result["raw_turns"]
            )

            record = TranscriptRecord(
                call_id=result["call_id"],
                transcript=transcript_text,
                metadata={
                    "chunk_id": result["chunk_id"],
                    "domain": result.get("domain", "unknown"),
                    "intent": result.get("intent", "unknown"),
                    "score": f"{result['score']:.4f}",
                    "turn_range": str(result["turn_range"]),
                },
            )
            chunks.append(record)

        reasoning = (
            f"Retrieved {len(chunks)} chunks using multi-HyDE (3 hypothetical documents) "
            f"with FAISS vector search over {self.index.ntotal} indexed chunks."
        )

        return ToolResult(tool_name="evidence", chunks=chunks, reasoning=reasoning)

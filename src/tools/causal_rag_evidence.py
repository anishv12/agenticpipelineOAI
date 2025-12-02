"""
Causal RAG Evidence Retriever

This tool implements a sophisticated causal evidence retrieval system using:
- Motif-based retrieval for causal patterns
- Hybrid velocity scoring (semantic + lexical)
- Conversation history awareness with coreference resolution
- Cross-encoder reranking
- Causal chain-of-thought prompting

Based on the rag-causal-insights-runtime-experiment notebook.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
from dotenv import load_dotenv
from google import generativeai as genai
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.data.transcript_store import TranscriptRecord
from src.tools.base import ToolResult


@dataclass
class DialogueSpan:
    """Represents a span of dialogue turns from a conversation."""

    span_id: str
    transcript_id: str
    turn_start: int
    turn_end: int
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Motif:
    """Represents a causal motif (pattern) in conversations."""

    motif_id: str
    description: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class EmbeddingIndex:
    """FAISS-based embedding index for fast similarity search."""

    def __init__(
        self, encoder: SentenceTransformer, vectors: np.ndarray, items: List[Any]
    ) -> None:
        self.encoder = encoder
        self.vectors = vectors.astype("float32")
        self.dim = self.vectors.shape[1]

        # Use Inner Product for cosine similarity (vectors should be normalized)
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(self.vectors)
        self.items = items

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Any, float]]:
        """Search for top-k most similar items."""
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
    """Cross-encoder based reranker for dialogue spans."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        spans: List[DialogueSpan],
        top_k: int = 10,
    ) -> List[Tuple[DialogueSpan, float]]:
        """Rerank spans using cross-encoder."""
        if not spans:
            return []

        pairs = [(query, span.text) for span in spans]
        scores = self.model.predict(pairs)
        scored = list(zip(spans, scores))
        scored.sort(key=lambda x: float(x[1]), reverse=True)
        return scored[:top_k]


class CausalRAGEvidenceRetriever:
    """
    Causal RAG Evidence Retriever Tool.

    This retriever uses a sophisticated pipeline:
    1. Query rewriting with conversation history (coreference resolution)
    2. Motif-based retrieval (causal pattern matching)
    3. Synthetic query generation from motifs
    4. Span retrieval with hybrid velocity scoring
    5. Cross-encoder reranking
    6. Causal chain-of-thought generation
    """

    description = "Retrieves causal evidence using motif-based patterns, velocity scoring, and chain-of-thought reasoning"

    def __init__(
        self,
        data_dir: str | Path = "data/causal_rag",
        embedding_model: str = "all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        llm_model: str = "models/gemini-2.5-pro",
    ) -> None:
        """
        Initialize the Causal RAG Evidence Retriever.

        Args:
            data_dir: Directory containing span_index.* and motif_index.* files
            embedding_model: Sentence transformer model for embeddings
            reranker_model: Cross-encoder model for reranking
            llm_model: Gemini model for generation
        """
        self.data_dir = Path(data_dir)
        self.embedding_model_name = embedding_model
        self.reranker_model_name = reranker_model
        self.llm_model_name = llm_model

        # Load environment
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)
            self.llm_model = genai.GenerativeModel(llm_model)
        else:
            raise ValueError("GEMINI_API_KEY not found in environment")

        # Initialize models
        print(f"Loading embedding model: {embedding_model}")
        self.span_encoder = SentenceTransformer(embedding_model)
        self.motif_encoder = SentenceTransformer(embedding_model)

        print(f"Loading reranker: {reranker_model}")
        self.reranker = SpanReranker(reranker_model)

        # Load indices
        print("Loading span and motif indices...")
        self.span_index, self.spans = self._load_span_index()
        self.motif_index, self.motifs = self._load_motif_index()

        print(f"✅ Loaded {len(self.spans)} spans and {len(self.motifs)} motifs")

        # Conversation history for multi-turn support
        self.conversation_history: List[Dict[str, str]] = []

    def _load_span_index(self) -> Tuple[EmbeddingIndex, List[DialogueSpan]]:
        """Load dialogue span index from disk."""
        spans_path = self.data_dir / "span_index.json"
        emb_path = self.data_dir / "span_index.npy"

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
        index = EmbeddingIndex(self.span_encoder, embeddings, spans)

        return index, spans

    def _load_motif_index(self) -> Tuple[EmbeddingIndex, List[Motif]]:
        """Load motif index from disk."""
        motifs_path = self.data_dir / "motif_index.json"
        emb_path = self.data_dir / "motif_index.npy"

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
        index = EmbeddingIndex(self.motif_encoder, embeddings, motifs)

        return index, motifs

    def _rewrite_query_with_history(self, current_query: str) -> str:
        """
        Resolve coreferences using conversation history.

        Example:
            Input: "Why did he say that?"
            Output: "Why did Agent Mike say he couldn't process the refund?"
        """
        if not self.conversation_history:
            return current_query

        # Use last 2 turns
        history_text = "\n".join(
            [
                f"User: {h.get('user','')}\nAI: {h.get('assistant','')}"
                for h in self.conversation_history[-2:]
            ]
        )

        prompt = (
            "You are a query resolver. Rewrite the 'Current Question' to be a standalone question, "
            "resolving any pronouns (he, it, that) using the History.\n\n"
            f"History:\n{history_text}\n\n"
            f"Current Question: {current_query}\n"
            "Standalone Question:"
        )

        try:
            response = self.llm_model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.0,
                    "max_output_tokens": 128,
                },
            )
            return response.text.strip()
        except Exception as e:
            print(f"⚠️ Query rewrite failed: {e}")
            return current_query

    def _motif_retrieval(
        self,
        query: str,
        event_filter: Optional[str] = None,
        topic_filter: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Motif]:
        """Retrieve relevant motifs (causal patterns)."""
        candidates = self.motif_index.search(query, top_k=top_k * 2)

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

    def _generate_synthetic_queries(
        self, user_query: str, motifs: List[Motif], max_queries: int = 5
    ) -> List[str]:
        """Generate synthetic queries from motifs."""
        queries: List[str] = []
        for motif in motifs[:max_queries]:
            synthetic = f"Examples of: {motif.description} Question: {user_query}"
            queries.append(synthetic)
        return queries

    def _span_retrieval_from_synthetic(
        self,
        synthetic_queries: List[str],
        top_k_per_query: int = 5,
        max_total: int = 20,
    ) -> List[DialogueSpan]:
        """Retrieve spans using synthetic queries."""
        seen_ids = set()
        all_results: List[Tuple[DialogueSpan, float]] = []

        for q in synthetic_queries:
            candidates = self.span_index.search(q, top_k=top_k_per_query)
            for span, score in candidates:
                if span.span_id in seen_ids:
                    continue
                seen_ids.add(span.span_id)
                all_results.append((span, score))

        all_results.sort(key=lambda x: x[1], reverse=True)
        return [s for s, _ in all_results[:max_total]]

    def _calculate_hybrid_score(
        self, velocity_score: float, span_text: str, query_terms: set
    ) -> float:
        """
        Fuse semantic velocity with lexical overlap.

        This addresses the compliance bucket: boost spans that contain
        exact query terms while maintaining semantic relevance.
        """
        final_score = velocity_score

        # Keyword boosting
        tokens = set(span_text.lower().split())
        overlap = len(query_terms.intersection(tokens))

        if overlap > 0:
            final_score += overlap * 0.15  # Boost per keyword

        return final_score

    def _max_subarray_with_pivot(
        self, scores: np.ndarray
    ) -> Tuple[float, int, int, int]:
        """
        Find maximum subarray (Kadane's algorithm) and identify pivot.

        Returns: (max_sum, start_idx, end_idx, pivot_idx)
        pivot_idx is the turn with highest contribution in the window.
        """
        max_so_far = float("-inf")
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

        # Find pivot (trigger turn)
        if start_index <= end_index:
            window = scores[start_index : end_index + 1]
            pivot_offset = np.argmax(window)
            pivot_index = start_index + pivot_offset
        else:
            pivot_index = start_index

        return max_so_far, start_index, end_index, pivot_index

    def _refine_with_hybrid_trajectory(
        self,
        candidate_spans: List[DialogueSpan],
        user_query: str,
        window_size: int = 2,
    ) -> List[DialogueSpan]:
        """
        Apply hybrid velocity scoring to find causal trajectories.

        This is the core innovation: we look at conversation velocity
        (how embeddings change over time) to identify causal triggers.
        """
        print("⚡ Running Hybrid Velocity Search...")

        # Group spans by transcript
        groups = defaultdict(list)
        for s in candidate_spans:
            groups[s.transcript_id].append(s)

        final_chain = []
        q_vec = self.span_encoder.encode(
            [user_query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        query_terms = set(user_query.lower().split())

        for tid, spans in groups.items():
            sorted_spans = sorted(spans, key=lambda x: x.turn_start)
            if len(sorted_spans) < window_size + 1:
                final_chain.extend(sorted_spans)
                continue

            # Embed all spans
            texts = [s.text for s in sorted_spans]
            embeddings = self.span_encoder.encode(
                texts, convert_to_numpy=True, normalize_embeddings=True
            )

            # Calculate velocity (change from turn i to turn i+window)
            velocities = embeddings[window_size:] - embeddings[:-window_size]

            # Normalize
            norms = np.linalg.norm(velocities, axis=1, keepdims=True)
            norms[norms == 0] = 1e-10
            normalized_velocities = velocities / norms

            # Semantic scores
            semantic_scores = np.dot(normalized_velocities, q_vec)

            # Hybridize with lexical overlap
            hybrid_scores = []
            for i, score in enumerate(semantic_scores):
                txt = sorted_spans[i].text
                h_score = self._calculate_hybrid_score(score, txt, query_terms)
                hybrid_scores.append(h_score)

            # Find causal window using Kadane's algorithm
            _, start, end, pivot = self._max_subarray_with_pivot(hybrid_scores)

            # Select spans in the causal window
            best_sequence = sorted_spans[start : end + window_size + 1]

            # Tag the pivot (causal trigger)
            if pivot < len(sorted_spans):
                actual_pivot_span = sorted_spans[pivot]
                actual_pivot_span.metadata["is_causal_pivot"] = True

            final_chain.extend(best_sequence)

        return final_chain

    def _build_causal_prompt(
        self,
        user_query: str,
        top_spans: List[DialogueSpan],
        motifs: List[Motif],
    ) -> str:
        """Build chain-of-thought prompt with causal emphasis."""
        evidence_blocks = []
        for i, span in enumerate(top_spans, start=1):
            context_text = span.metadata.get("expanded_context", span.text)

            # Highlight causal pivots
            tag = "[EVIDENCE]"
            if span.metadata.get("is_causal_pivot"):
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

    def _call_llm_for_causal_report(self, prompt: str) -> Dict[str, Any]:
        """Generate causal report using Gemini."""
        # Build context from history
        convo_context = ""
        if self.conversation_history:
            turns = []
            for i, turn in enumerate(self.conversation_history, start=1):
                user_msg = turn.get("user", "").strip()
                assistant_msg = turn.get("assistant", "").strip()
                if not user_msg and not assistant_msg:
                    continue
                turns.append(
                    f"Turn {i}:\n" f"User: {user_msg}\n" f"Assistant: {assistant_msg}"
                )
            if turns:
                convo_context = (
                    "Previous conversation:\n" + "\n\n".join(turns) + "\n\n"
                )

        json_prompt = (
            "You are an AI assistant that produces structured causal analysis as JSON.\n"
            "You MUST respond ONLY with valid JSON. "
            "No explanations, no markdown, no code blocks.\n\n"
        )

        if convo_context:
            json_prompt += convo_context

        json_prompt += (
            "Now answer the CURRENT request below based on the provided information.\n"
            "CURRENT REQUEST:\n" f"{prompt}"
        )

        # Call Gemini
        response = self.llm_model.generate_content(
            json_prompt,
            generation_config={
                "temperature": 0.05,
                "max_output_tokens": 4096,
            },
        )

        content = response.text
        text = content.strip()

        # Strip markdown code blocks
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            print(f"⚠️ Failed to decode JSON. Raw output: {text[:200]}...")
            return {
                "key_contributing_factors": ["Error parsing LLM response"],
                "underlying_causal_mechanism": "LLM returned invalid JSON",
                "evidential_references": [],
            }

    def retrieve(
        self,
        user_query: str,
        top_spans_after_rerank: int = 8,
        use_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Full causal RAG pipeline.

        Args:
            user_query: User's question
            top_spans_after_rerank: Number of final spans to use
            use_history: Whether to use conversation history for rewriting

        Returns:
            Dict with causal analysis
        """
        # 1. Query rewriting with history
        if use_history:
            refined_query = self._rewrite_query_with_history(user_query)
            print(f"Original: {user_query} -> Refined: {refined_query}")
        else:
            refined_query = user_query

        # 2. Detect negation queries
        negation_keywords = ["refuse", "denied", "reject", "decline", "fail", "unable"]
        is_negative_query = any(w in refined_query.lower() for w in negation_keywords)

        # 3. Motif retrieval
        retrieved_motifs = self._motif_retrieval(refined_query, top_k=5)

        # 4. Generate synthetic queries
        synthetic_queries = self._generate_synthetic_queries(
            refined_query, retrieved_motifs
        )

        # 5. Span retrieval
        retrieval_limit = 80 if is_negative_query else 50
        candidate_spans = self._span_retrieval_from_synthetic(
            synthetic_queries, max_total=retrieval_limit
        )

        # 6. Hybrid velocity refinement
        candidate_spans = self._refine_with_hybrid_trajectory(
            candidate_spans, refined_query, window_size=2
        )

        # 7. Reranking
        reranked = self.reranker.rerank(
            refined_query, candidate_spans, top_k=top_spans_after_rerank
        )
        top_spans = [s for s, _ in reranked]

        if not top_spans:
            return {
                "key_contributing_factors": ["No relevant causal patterns found."],
                "underlying_causal_mechanism": "The system could not identify a causal trajectory matching your query in the dataset.",
                "evidential_references": [],
            }

        # 8. Generate causal report
        prompt = self._build_causal_prompt(refined_query, top_spans, retrieved_motifs)
        report = self._call_llm_for_causal_report(prompt)

        # 9. Update history
        if use_history:
            self.conversation_history.append(
                {"user": user_query, "assistant": json.dumps(report)}
            )

        return report

    def run(self, query: str, top_k: int = 8) -> ToolResult:
        """
        Run the causal RAG evidence retriever (ToolInterface implementation).

        Args:
            query: User query
            top_k: Number of top spans to retrieve

        Returns:
            ToolResult with causal evidence
        """
        try:
            # Run the full pipeline
            report = self.retrieve(query, top_spans_after_rerank=top_k)

            # Extract evidence references
            evidential_refs = report.get("evidential_references", [])

            # Convert to TranscriptRecord format
            chunks = []
            for i, ref in enumerate(evidential_refs, start=1):
                # Each reference should have quote and span_id
                quote = ref.get("quote", ref.get("text", ""))
                span_id = ref.get("span_id", f"causal-{i}")

                record = TranscriptRecord(
                    call_id=span_id,
                    transcript=quote,
                    metadata={
                        "source": "causal_rag",
                        "span_id": span_id,
                        "causal_analysis": True,
                    },
                )
                chunks.append(record)

            # Build reasoning
            factors = report.get("key_contributing_factors", [])
            mechanism = report.get("underlying_causal_mechanism", "")

            reasoning = (
                f"Causal RAG Analysis:\n"
                f"Contributing Factors: {', '.join(factors)}\n"
                f"Causal Mechanism: {mechanism}\n"
                f"Retrieved {len(chunks)} evidential references."
            )

            return ToolResult(tool_name="causal_rag_evidence", chunks=chunks, reasoning=reasoning)

        except Exception as e:
            error_msg = f"Error in Causal RAG pipeline: {str(e)}"
            print(error_msg)
            return ToolResult(
                tool_name="causal_rag_evidence", chunks=[], reasoning=error_msg
            )

    def clear_history(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []

"""
Orthogonal Causal Evidence Retrieval Pipeline
Based on Dual-Hypothesis Orthogonal Projection (Gram-Schmidt)
"""

import torch
import json
import os
import numpy as np
import heapq
import gc
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from typing import Optional, Set, List, Dict, Tuple
from pathlib import Path
from dotenv import load_dotenv

from src.data.transcript_store import TranscriptRecord
from src.tools.base import ToolResult


# Load environment variables
load_dotenv()

# Configure Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


def call_gemini_json(model_name: str, system_prompt: str, user_prompt: str) -> Optional[Dict]:
    """Call Gemini API and return JSON response."""
    try:
        model = genai.GenerativeModel(model_name, system_instruction=system_prompt)
        generation_config = {"response_mime_type": "application/json"}
        response = model.generate_content(
            user_prompt,
            generation_config=generation_config,
            safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE}
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"Gemini JSON Error: {e}")
        return None


def call_gemini_text(model_name: str, system_prompt: str, user_prompt: str) -> str:
    """Call Gemini API and return text response."""
    try:
        model = genai.GenerativeModel(model_name, system_instruction=system_prompt)
        response = model.generate_content(
            user_prompt,
            safety_settings={HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE}
        )
        return response.text
    except Exception as e:
        return f"Gemini Text Error: {e}"


class MPNetEncoder:
    """Encoder using MPNet sentence transformer model."""
    
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        print(f"Loading Embedding Model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device)

    def encode(self, text_list, convert_to_tensor=False):
        return self.model.encode(text_list, convert_to_numpy=True, normalize_embeddings=True)


class MPNetVectorDatabase:
    """Vector database for storing and retrieving turn-level embeddings."""
    
    def __init__(self, vector_path: str, meta_path: str):
        self.vector_path = vector_path
        self.meta_path = meta_path
        self._load()

    def _load(self):
        if not os.path.exists(self.meta_path) or not os.path.exists(self.vector_path):
            print("WARNING: Database files not found. Initializing empty DB.")
            self.metadata = []
            self.texts = []
            self.embeddings = np.zeros((1, 768), dtype=np.float32)
            return

        print(f"Loading Metadata from {self.meta_path}...")
        with open(self.meta_path, 'r') as f:
            self.metadata = json.load(f)

        self.texts = []
        for m in self.metadata:
            raw = f"{m.get('speaker', '?')}: {m.get('text', '')}"
            self.texts.append(raw)

        print(f"Loading Vectors from {self.vector_path}...")
        try:
            self.embeddings = np.load(self.vector_path, mmap_mode='r')
        except:
            self.embeddings = np.load(self.vector_path)

        print(f"DB Ready. Shape: {self.embeddings.shape}")


class DualHypothesisDecomposer:
    """Generates supporting and anti hypotheses for dual-hypothesis retrieval."""
    
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name

    def generate_dual_hypotheses(
        self,
        raw_query: str,
        chat_history: list = None,
        domain_hint: str = None
    ) -> Tuple[List[str], List[str]]:
        
        if chat_history is None:
            chat_history = []
            
        history_str = ""
        for turn in chat_history[-4:]:
            history_str += f"{turn['role'].upper()}: {turn['content']}\n"

        context_hint = ""
        if domain_hint:
            context_hint = f"CONTEXT: Dataset contains {domain_hint} call transcripts."

        system_prompt = f"""
        You are a Hypothesis Generator for Causal Retrieval.
        {context_hint}

        Goal: Decompose the user's query into two distinct sets of semantic vectors.

        CRITICAL INSTRUCTION: You MUST generate 20 to 25 unique variations for EACH list.

        1. SUPPORTING Hypotheses (H+):
           - Specific phrases providing EVIDENCE for the query.
           - Direct customer complaints or specific agent admissions.
           - SEMANTIC PARAPHRASING: Use passive voice, technical synonyms, and emotional variations.

        2. ANTI Hypotheses (H-) - Focus on HARD NEGATIVES:
           - Phrases that use similar keywords but imply NO ISSUE.
           - NEAR MISSES: Same topic, different outcome.
           - Generic definitions or polite chatter about the topic.

        IMPORTANT RULES:
        1. YOU ARE NOT ALLOWED TO FORM BIG AND COMPLEX QUERIES, ALL THE QUERIES IN BOTH SETS SHOULD BE SMALL AND CONCISE.
        2. DO NOT MAKE QUESTIONS, MAKE HYPOTHESES, MAKE EXAMPLE STATEMENTS.
        3. THE QUERIES WILL BE USED FOR EVIDENCE RETRIEVAL IN A CALL TRANSCRIPT DATASET.

        Output JSON:
        {{
            "supporting_queries": ["query1", "query2", ... "query25"],
            "anti_queries": ["query1", "query2", ... "query25"]
        }}
        """

        user_prompt = f"CHAT HISTORY:\n{history_str}\nNEW USER QUERY: {raw_query}"
        result = call_gemini_json(self.model_name, system_prompt, user_prompt)

        if result:
            supporting = result.get("supporting_queries", [raw_query])
            anti = result.get("anti_queries", ["generic conversation", "polite greeting"])

            if not supporting: supporting = [raw_query]
            if not anti: anti = ["irrelevant context"]

            # Fallback if LLM is lazy
            if len(supporting) < 10:
                supporting = supporting + [s + " variation" for s in supporting] + [s + " synonym" for s in supporting]

            return supporting, anti

        return [raw_query], ["irrelevant context"]


class OrthogonalCausalAnalyzer:
    """
    Uses Eigen-Subspace Projection with GAUSSIAN JITTERING, CONVEX INTERPOLATION (MIXUP), and S3 CUBIC METRIC.
    """
    
    def __init__(self, encoder):
        self.encoder = encoder

    def _augment_hypotheses(self, vectors, n_aug=50, noise_scale=0.02):
        """
        Combines Gaussian Jittering with Convex Interpolation (Mixup).
        """
        augmented = []
        vectors = np.array(vectors)
        n_vectors = len(vectors)

        # Standardize noise scale based on variance
        if n_vectors > 1:
            std_dev = np.std(vectors, axis=0)
            noise_scale = np.mean(std_dev) * 0.5

        for i, v in enumerate(vectors):
            augmented.append(v)  # Keep original

            # Technique A: Gaussian Jittering
            noise = np.random.normal(0, noise_scale, (n_aug // 2, v.shape[0]))
            augmented.append(v + noise)

            # Technique B: Convex Interpolation
            if n_vectors > 1:
                indices = np.random.choice(n_vectors, n_aug // 2)
                partners = vectors[indices]
                lambdas = np.random.beta(0.5, 0.5, size=(n_aug // 2, 1))
                interpolated = (lambdas * v) + ((1 - lambdas) * partners)
                augmented.append(interpolated)

        return np.vstack(augmented)

    def _compute_orthogonal_subspace(
        self,
        pos_queries: List[str],
        neg_queries: List[str],
        penalty_factor: float = 0.7,
        k_components: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:

        # 1. Encode Base Hypotheses
        X_pos_base = self.encoder.encode(pos_queries)
        X_neg_base = self.encoder.encode(neg_queries)

        # 2. AUGMENTATION (Jittering + Mixup)
        X_pos = self._augment_hypotheses(X_pos_base)
        X_neg = self._augment_hypotheses(X_neg_base)

        # 3. Compute Covariance Matrices
        C_pos = np.dot(X_pos.T, X_pos) / (X_pos.shape[0] + 1e-9)
        C_neg = np.dot(X_neg.T, X_neg) / (X_neg.shape[0] + 1e-9)

        # 4. Difference Matrix & Eigen Decomposition
        M = C_pos - (penalty_factor * C_neg)
        vals, vecs = np.linalg.eigh(M)

        # 5. Select Top-K Positive Eigenvectors
        sorted_indices = np.argsort(vals)[::-1]
        keep_indices = []
        for idx in sorted_indices:
            if vals[idx] > 0 or len(keep_indices) == 0:
                keep_indices.append(idx)
            if len(keep_indices) >= k_components:
                break

        W_subspace = vecs[:, keep_indices]
        pos_centroid = np.mean(X_pos_base, axis=0)

        return W_subspace.astype(np.float32), pos_centroid.astype(np.float32)

    def _scan_orthogonal_space(
        self,
        db_embeddings,
        db_ids,
        W_subspace,
        pos_centroid,
        top_k=5,
        min_len=3,
        max_len=30,
        scope_ids=None,
        boost_ids=None,
        boost_weight=1.5
    ):
        db_embeddings = np.asarray(db_embeddings, dtype=np.float32)
        n_embeddings = len(db_embeddings)
        _, id_codes = np.unique(db_ids, return_inverse=True)

        is_boosted_mask = np.zeros(n_embeddings, dtype=bool)
        in_scope_mask = np.ones(n_embeddings, dtype=bool)

        if boost_ids:
            boost_set = set(boost_ids)
            is_boosted_mask = np.array([tid in boost_set for tid in db_ids], dtype=bool)
        if scope_ids:
            scope_set = set(scope_ids)
            in_scope_mask = np.array([tid in scope_set for tid in db_ids], dtype=bool)

        # S3 CUBIC METRIC
        # 1. Project DB onto Subspace
        projections = np.dot(db_embeddings, W_subspace)
        proj_norms = np.linalg.norm(projections, axis=1)

        # 2. Vector Norms
        vec_norms = np.linalg.norm(db_embeddings, axis=1) + 1e-9

        # 3. Cubic Score Calculation
        eigen_sims = (proj_norms ** 3) / vec_norms

        # 4. Centroid Anchor Score
        abs_sims = np.dot(db_embeddings, pos_centroid)

        # Sliding Window Logic
        P_eigen = np.concatenate([[0], np.cumsum(eigen_sims)])
        P_abs = np.concatenate([[0], np.cumsum(abs_sims)])

        all_scores = []
        all_starts = []
        all_ends = []
        all_boosts = []

        actual_max_len = min(max_len, n_embeddings - 1)

        for length in range(min_len, actual_max_len + 1):
            seg_eigen = (P_eigen[length:] - P_eigen[:-length]) / length
            seg_abs = (P_abs[length:] - P_abs[:-length]) / length

            # Blend Cubic Metric with Anchor
            final_score = seg_eigen * (0.6 + 0.4 * np.maximum(seg_abs, 0.0))

            n_windows = final_score.shape[0]
            start_ids = id_codes[:n_windows]
            end_ids = id_codes[length-1 : length-1 + n_windows]

            valid_mask = (start_ids == end_ids)
            if scope_ids: valid_mask &= in_scope_mask[:n_windows]

            if not np.any(valid_mask): continue

            valid_indices = np.where(valid_mask)[0]
            valid_scores = final_score[valid_mask]

            current_boost = is_boosted_mask[valid_indices]
            valid_scores[current_boost] *= boost_weight

            all_scores.append(valid_scores)
            all_starts.append(valid_indices)
            all_ends.append(valid_indices + length)
            all_boosts.append(current_boost)

        if not all_scores: return []

        flat_scores = np.concatenate(all_scores)
        flat_starts = np.concatenate(all_starts)
        flat_ends = np.concatenate(all_ends)
        flat_boosts = np.concatenate(all_boosts)

        sort_idx = np.argsort(flat_scores)[::-1]
        occupied = np.zeros(n_embeddings, dtype=bool)
        top_heap = []

        for idx in sort_idx:
            if len(top_heap) >= top_k: break
            s, e = int(flat_starts[idx]), int(flat_ends[idx])
            if occupied[s:e].any(): continue
            occupied[s:e] = True
            top_heap.append((float(flat_scores[idx]), db_ids[s], s, e, bool(flat_boosts[idx]), "fwd"))

        return top_heap

    def _calc_spike(self, db, idx_a, idx_b):
        try:
            if idx_a < 0 or idx_b < 0: return 0.0
            return float(np.linalg.norm(db.embeddings[idx_a] - db.embeddings[idx_b]))
        except: return 0.0

    def find_causal_segments(self, pos_queries, neg_queries, db, top_k=5, min_len=3, max_len=12, scope_ids=None, boost_ids=None):
        print(f"    -> Computing Eigen-Subspace with Jittering & Mixup...")

        W_subspace, pos_centroid = self._compute_orthogonal_subspace(pos_queries, neg_queries)

        results = self._scan_orthogonal_space(
            db.embeddings,
            [m['transcript_id'] for m in db.metadata],
            W_subspace,
            pos_centroid,
            top_k, min_len, max_len,
            scope_ids, boost_ids
        )

        formatted_results = []
        t_ids = [m.get('transcript_id') for m in db.metadata]

        for score, t_id, s, e, boosted, _ in results:
            cause_text = "\n".join(db.texts[s:e])
            effect_text = "\n".join(db.texts[e:min(e+3, len(db.texts))])
            meta = db.metadata[s]
            spike = self._calc_spike(db, e-1, e)

            formatted_results.append({
                "score": score,
                "spike_score": spike,
                "transcript_id": t_id,
                "cause_text": cause_text,
                "effect_text": effect_text,
                "domain": meta.get("domain", ""),
                "intent": meta.get("intent", ""),
                "boosted": boosted
            })

        return sorted(formatted_results, key=lambda x: x['score'], reverse=True)


class OrthogonalEvidenceRetriever:
    """
    Main evidence retriever using Orthogonal Causal Analysis.
    """
    
    def __init__(
        self,
        vector_file: str,
        meta_file: str,
        embedding_model: str = "all-mpnet-base-v2",
        gemini_model: str = "gemini-2.5-flash"
    ):
        self.gemini_model = gemini_model
        
        # Initialize encoder
        self.encoder = MPNetEncoder(embedding_model)
        
        # Initialize database
        self.db = MPNetVectorDatabase(vector_file, meta_file)
        
        # Initialize decomposer and analyzer
        self.decomposer = DualHypothesisDecomposer(gemini_model)
        self.analyzer = OrthogonalCausalAnalyzer(self.encoder)
        
        # Clear memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, query: str, top_k: int = 5) -> ToolResult:
        """
        Run the orthogonal evidence retriever.
        
        Args:
            query: User query
            top_k: Number of top results to return
            
        Returns:
            ToolResult with retrieved chunks
        """
        print(f"\nProcessing query: {query}")
        print("=" * 60)
        
        # Step 1: Generate dual hypotheses
        print("\n1. Generating Dual Hypotheses...")
        pos_queries, neg_queries = self.decomposer.generate_dual_hypotheses(query)
        print(f"   H+ (Supporting): {len(pos_queries)} queries")
        print(f"   H- (Anti): {len(neg_queries)} queries")
        
        # Step 2: Find causal segments
        print("\n2. Running Orthogonal Subspace Search...")
        raw_spans = self.analyzer.find_causal_segments(
            pos_queries, neg_queries, self.db,
            top_k=top_k * 2,  # Get more candidates
            min_len=3,
            max_len=12
        )
        print(f"   Found {len(raw_spans)} candidate segments")
        
        # Step 3: Convert to TranscriptRecord format
        chunks = []
        for result in raw_spans[:top_k]:
            # Create transcript text from cause and effect
            transcript_text = f"CAUSE:\n{result['cause_text']}\n\nEFFECT:\n{result['effect_text']}"
            
            record = TranscriptRecord(
                call_id=result["transcript_id"],
                transcript=transcript_text,
                metadata={
                    "domain": result.get("domain", "unknown"),
                    "intent": result.get("intent", "unknown"),
                    "score": f"{result['score']:.4f}",
                    "spike_score": f"{result['spike_score']:.4f}",
                    "boosted": str(result.get("boosted", False))
                },
            )
            chunks.append(record)
        
        reasoning = (
            f"Retrieved {len(chunks)} chunks using Orthogonal Causal Analysis "
            f"with dual-hypothesis projection over {self.db.embeddings.shape[0]} indexed turns."
        )
        
        return ToolResult(tool_name="evidence", chunks=chunks, reasoning=reasoning)

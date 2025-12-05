import os
import numpy as np
import chromadb
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from sklearn.mixture import GaussianMixture
import google.generativeai as genai
from sentence_transformers import SentenceTransformer

# Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")
genai.configure(api_key=GEMINI_API_KEY)

# Initialize BGE Embedding Model
# BGE (BAAI General Embedding) is optimized for semantic search
BGE_MODEL_NAME = "BAAI/bge-en-v1.5"
print(f"Loading BGE Embedding Model: {BGE_MODEL_NAME}...")
bge_model = SentenceTransformer(BGE_MODEL_NAME)
print("BGE Model loaded successfully.")

@dataclass
class ClusterChunk:
    """Represents a text chunk with its clustering metadata."""
    text: str
    score: float
    cluster_id: int
    embedding: np.ndarray
    cluster_confidence: float


class IncrementalChromaGMM:
    def __init__(
        self, 
        embedding_model, # <--- Added BGE Model
        collection_name: str = "transcripts_bge",
        target_clusters: int = 10,
        batch_size: int = 25,
        max_chunks: int = 200,
        diversity_threshold: float = 0.25
    ):
        """
        Specialized Retriever that pulls from ChromaDB incrementally 
        until 'target_clusters' distinct topics are found.
        """
        self.encoder = embedding_model
        self.target_clusters = target_clusters
        self.batch_size = batch_size
        self.max_chunks = max_chunks
        self.diversity_threshold = diversity_threshold
        
        # Connect to Chroma
        # NOTE: Ensure this path matches where your DB is actually saved
        self.client = chromadb.PersistentClient(path="/kaggle/working/chroma_db_writable2")
        self.collection = self.client.get_collection(collection_name)
        
        # State
        self.gmm = None
        self.all_embeddings = []
        self.all_chunks = [] # List of (text, score)
        self.current_offset = 0

    def retrieve_and_cluster(self, query: str) -> Dict[int, List[ClusterChunk]]:
        """
        The Main Loop: Retrieve -> Cluster -> Check -> Repeat
        Returns: A dictionary of {cluster_id: [chunks]}
        """
        print(f"🚀 Starting Incremental Retrieval for: '{query}'")
        
        # 1. Embed Query using BGE (Critical for matching vector space)
        query_vec = self.encoder.encode([query], normalize_embeddings=True).tolist()
        
        self._reset_state()
        
        while len(self.all_chunks) < self.max_chunks:
            # 2. Fetch Batch using VECTOR
            batch = self._fetch_next_chroma_batch(query_vec)
            if not batch: 
                print("  ⚠️ No more data in Chroma.")
                break
                
            new_texts, new_scores, new_embs = batch
            
            # 3. Update Internal Storage
            self.all_chunks.extend(zip(new_texts, new_scores))
            self.all_embeddings.extend(new_embs)
            
            print(f"  📥 Fetched {len(new_texts)} chunks (Total: {len(self.all_chunks)})")
            
            # 4. Fit GMM
            n_samples = len(self.all_embeddings)
            # Heuristic: We need at least 2 samples per cluster to form a variance
            possible_clusters = min(self.target_clusters, n_samples // 3)
            
            if possible_clusters < 2:
                continue

            # Fit GMM on ALL data seen so far
            self.gmm = GaussianMixture(
                n_components=possible_clusters,
                covariance_type='diag', # 'diag' is faster/stable for high-dim vectors
                random_state=42
            )
            
            # Convert list to numpy array for sklearn
            embeddings_array = np.array(self.all_embeddings)
            self.gmm.fit(embeddings_array)
            
            # 5. Check Exit Conditions
            is_diverse, min_dist = self._check_diversity()
            current_k = self.gmm.n_components
            
            print(f"     🧩 Found {current_k} clusters. Diversity: {min_dist:.2f}")

            if current_k >= self.target_clusters and is_diverse:
                print(f"  ✅ Target reached! Found {current_k} distinct, diverse clusters.")
                break
        
        # 6. Final Assignment
        return self._assign_clusters()

    def _fetch_next_chroma_batch(self, query_vec):
        """Fetch next slice from Chroma using EMBEDDINGS"""
        results = self.collection.query(
            query_embeddings=query_vec, # <--- USING VECTOR
            n_results=self.current_offset + self.batch_size,
            include=['documents', 'distances', 'embeddings'] 
        )
        
        # Slicing because Chroma returns 0..N every time
        start = self.current_offset
        end = self.current_offset + self.batch_size
        
        # Check if we have data
        if not results['documents'][0][start:end]:
            return None
            
        texts = results['documents'][0][start:end]
        scores = results['distances'][0][start:end]
        embeddings = results['embeddings'][0][start:end]
        
        self.current_offset += len(texts)
        return texts, scores, embeddings

    def _check_diversity(self):
        """Ensure clusters aren't too close together (overlapping topics)"""
        if self.gmm is None: return False, 0.0
        
        means = self.gmm.means_
        # Simple dot product for approximate cosine sim (BGE is normalized)
        sims = np.inner(means, means)
        np.fill_diagonal(sims, -1) # Ignore self-similarity
        max_sim = np.max(sims)
        min_dist = 1.0 - max_sim
        
        return min_dist > self.diversity_threshold, min_dist

    def _assign_clusters(self) -> Dict[int, List[ClusterChunk]]:
        """Convert raw data into structured ClusterChunks"""
        if not self.gmm: return {}
        
        # Convert to numpy array for sklearn
        embeddings_array = np.array(self.all_embeddings)
        labels = self.gmm.predict(embeddings_array)
        probs = self.gmm.predict_proba(embeddings_array)
        
        clusters = {}
        for i, ((txt, score), emb) in enumerate(zip(self.all_chunks, self.all_embeddings)):
            cid = int(labels[i])
            conf = probs[i][cid]
            
            if cid not in clusters: clusters[cid] = []
            
            clusters[cid].append(ClusterChunk(
                text=txt, score=score, cluster_id=cid, 
                embedding=np.array(emb), cluster_confidence=conf
            ))
        return clusters
    
    def _reset_state(self):
        self.all_embeddings = []
        self.all_chunks = []
        self.current_offset = 0
        self.gmm = None


class ClusterSummarizerLLM:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.model = genai.GenerativeModel(model_name)

    def summarize_clusters(self, clusters: Dict[int, List[ClusterChunk]], query: str) -> str:
        """
        Summarizes each cluster individually and returns a consolidated context.
        """
        print(f"\n🤖 Summarizing {len(clusters)} clusters via LLM...")
        cluster_summaries = []

        for cid, chunks in sorted(clusters.items()):
            # Sort by confidence to get the "center" chunks of the topic
            top_chunks = sorted(chunks, key=lambda x: x.cluster_confidence, reverse=True)[:5]
            combined_text = "\n".join([f"- {c.text}" for c in top_chunks])
            
            prompt = f"""
You are a precise data extractor. 
Analyze the following group of call transcripts. 
Identify and list ALL specific information regarding: "{query}".

Rules:
- If you find specific entities (codes, names, errors), list them.
- Ignore duplicates within this text block.
- Be extremely concise.

TRANSCRIPTS:
{combined_text}

OUTPUT:
"""

            try:
                response = self.model.generate_content(prompt)
                summary = response.text.strip()
                cluster_summaries.append(f"**Cluster {cid} Insight:** {summary}")
                print(f"  ✓ Summarized Cluster {cid}")
            except Exception as e:
                print(f"  ❌ Failed to summarize Cluster {cid}: {e}")

        return "\n\n".join(cluster_summaries)

    def generate_final_answer(self, query: str, summaries: str):
        """
        Generates the final answer based on the cluster summaries.
        """
        print(f"\n📝 Generating Final Answer...")
        
        final_prompt = f"""
You are an expert analyst. Answer the user question based on the summarized findings below.
These findings were extracted from various clusters of call transcripts.

CONSOLIDATED FINDINGS:
{summaries}

USER QUESTION: {query}

ANSWER:
"""
        response = self.model.generate_content(final_prompt)
        return response.text


# --- MAIN EXECUTION FLOW ---

def run_crag_pipeline(query):
    # 1. Initialize Components
    # Pass BGE model to retriever
    retriever = IncrementalChromaGMM(embedding_model=bge_model, target_clusters=6) 
    llm_engine = ClusterSummarizerLLM()

    # 2. Retrieve & Cluster (The "EraRAG" Part)
    clusters = retriever.retrieve_and_cluster(query)
    
    if not clusters:
        return "No relevant data found."

    # 3. Summarize Clusters (The "CRAG" Part)
    summaries = llm_engine.summarize_clusters(clusters, query)
    
    # 4. Final Answer
    final_answer = llm_engine.generate_final_answer(query, summaries)
    
    print("\n" + "="*50)
    print("FINAL ANSWER")
    print("="*50)
    print(final_answer)
    
    return final_answer

# Example Usage
if __name__ == "__main__":
    query = "What were the various promo codes mentioned?"
    run_crag_pipeline(query)
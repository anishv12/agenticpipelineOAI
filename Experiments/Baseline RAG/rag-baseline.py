import os
import json
import time
import datetime
import numpy as np
import faiss
from typing import List, Dict, Any
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv
from pathlib import Path
from google.genai import types

script_dir = Path(__file__).resolve().parent
env_path = script_dir.parent.parent / ".env"

if env_path.exists():
    load_dotenv(dotenv_path=env_path)
    print(f"✅ Loaded .env from: {env_path}")
else:
    print(f"⚠️ Warning: Could not find .env at {env_path}")

# 2. Get the Key
GOOGLE_API_KEY = os.getenv("GEMINI_API_KEY")
print(f"GEMINI_API_KEY from .env: {os.getenv('GEMINI_API_KEY')}")
if not GOOGLE_API_KEY:
    print("❌ ERROR: GEMINI_API_KEY not found. Check your .env file.")
    exit(1)

# !!! 2. UPDATE THIS PATH TO YOUR LOCAL DATA FOLDER !!!
# This folder must contain 'span_index.json' and 'span_index.npy'
INDICES_DIR = "./dataset"

# Model Configurations
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "gemini-2.5-pro" # Updated to a widely available stable model alias

# Initialize Google Client
if GOOGLE_API_KEY == "YOUR_GOOGLE_API_KEY_HERE":
    print("⚠️ WARNING: You have not set your GOOGLE_API_KEY in the script.")
    
client = genai.Client(api_key=GOOGLE_API_KEY)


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
    metadata: Dict[str, Any]


# ==========================================
# FUNCTIONS
# ==========================================

def load_baseline_data(indices_dir: str):
    """Loads the JSON metadata and NPY vectors into a FAISS index."""
    print(f"📂 Loading baseline indices from: {indices_dir}")
    
    spans_path = os.path.join(indices_dir, "span_index.json")
    emb_path = os.path.join(indices_dir, "span_index.npy")

    if not os.path.exists(spans_path) or not os.path.exists(emb_path):
        raise FileNotFoundError(f"Missing index files in {indices_dir}. Ensure span_index.json and span_index.npy exist.")

    # Debug: Check JSON file contents
    with open(spans_path, "r", encoding="utf-8") as f:
        print("Contents of span_index.json:")
        print(f.read())
        f.seek(0)
        spans_raw = json.load(f)
    
    print("Loaded spans_raw from JSON:")
    print(spans_raw)

    spans = [
        DialogueSpan(
            span_id=s["span_id"],
            transcript_id=s["transcript_id"],
            turn_start=s["turn_start"],
            turn_end=s["turn_end"],
            text=s["text"],
            metadata=s["metadata"]
        ) for s in spans_raw
    ]

    # Debug: Check NPY file contents
    embeddings = np.load(emb_path).astype("float32")
    print("Loaded embeddings shape:")
    print(embeddings.shape)

    # Build FAISS Index (Inner Product / Cosine Sim)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    
    print(f"FAISS index dimension: {dim}")
    print(f"Number of embeddings added to FAISS: {index.ntotal}")
    
    print(f"✅ Loaded {len(spans)} spans into FAISS.")
    return index, spans

def naive_retrieval(
    query: str, 
    index: faiss.IndexFlatIP, 
    spans: List[DialogueSpan], 
    encoder: SentenceTransformer, 
    top_k: int = 10
) -> List[DialogueSpan]:
    """Encodes query and performs standard vector search."""
    print(f"🔎 Baseline Search for: '{query}'")
    
    # 1. Embed Query
    q_vec = encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    
    # 2. Standard Vector Search
    scores, idxs = index.search(q_vec.astype("float32"), top_k)
    
    retrieved = []
    for i, score in zip(idxs[0], scores[0]):
        if i == -1: continue
        retrieved.append(spans[i])
        
    return retrieved


def generate_baseline_response(query: str, retrieved_spans: List[DialogueSpan]):
    """Calls Gemini to summarize the findings."""
    evidence_text = ""
    for i, span in enumerate(retrieved_spans, 1):
        evidence_text += f"Source {i}: {span.text}\n"
        
    prompt = f"""
    You are a helpful assistant. Answer the user's question using ONLY the context below.
    
    Context:
    {evidence_text}
    
    Question: {query}
    
    Provide a summary of the key reasons found in the text.
    """
    
    try:
        response = client.models.generate_content(
            model=LLM_MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=4096
            )
        )
        return response.text
    except Exception as e:
        return f"❌ Error generating response: {e}"

# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # 1. Init
    print("🚀 Initializing Baseline RAG Pipeline...")
    encoder = SentenceTransformer(EMBED_MODEL_NAME)
    
    try:
        index, spans = load_baseline_data(INDICES_DIR)
    except Exception as e:
        print(f"❌ Critical Error loading data: {e}")
        exit(1)

    # 2. Define Query
    test_query = "Why escalation happen?"
    
    # 3. Start Timer
    start_time = time.time()
    print(f"\n⏱️  Starting execution at: {datetime.datetime.now()}")
    
    # 4. Run Retrieval & Generation
    results = naive_retrieval(test_query, index, spans, encoder, top_k=20)
    answer = generate_baseline_response(test_query, results)
    
    # 5. Output Results
    print("\n" + "="*40)
    print("🤖 BASELINE MODEL OUTPUT")
    print("="*40)
    print(answer)
    
    print("\n" + "="*40)
    print("📄 TOP 5 RETRIEVED SPANS")
    print("="*40)
    for i, s in enumerate(results[:5]):
        print(f"[{i+1}] {s.text[:200]}...") # Truncated for cleaner output
    
    # 6. Final Stats
    end_time = time.time()
    duration = end_time - start_time
    print("\n" + "-"*40)
    print(f"✅ Finished in {duration:.2f} seconds")
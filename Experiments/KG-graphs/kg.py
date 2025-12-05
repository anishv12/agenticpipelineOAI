import os
import json
import heapq
import re
import argparse
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
import google.generativeai as genai
from typing import List, Any, Dict

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================

# API CONFIGURATION
# NOTE: Set these in your environment variables or replace strings below (not recommended for sharing)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "YOUR_GROQ_API_KEY_HERE")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY_HERE")

# MODEL CONFIGURATION
GROQ_MODEL_NAME = "moonshotai/kimi-k2-instruct"
GEMINI_MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

# DATA PATHS (Assumes data is in a 'data' subfolder)
DATA_DIR = "./data"
PATH_TURN_EMBEDDINGS = os.path.join(DATA_DIR, "turns_embeddings_combined.npy")
PATH_TURN_METADATA = os.path.join(DATA_DIR, "metadata_combined.json")
PATH_NODE_TYPES = os.path.join(DATA_DIR, "all_nodes_with_types_updated.parquet")
PATH_REMOVED_IDS = os.path.join(DATA_DIR, "removed_transcript_ids.csv")
PATH_FULL_TRANSCRIPTS = os.path.join(DATA_DIR, "final_transcripts.json")
PATH_TRIPLET_VECTORS = os.path.join(DATA_DIR, "triplet_vectors.npy")
PATH_TRIPLET_METADATA = os.path.join(DATA_DIR, "df_output.json")
OUTPUT_DIR = "./answers"

# ==========================================
# INITIALIZATION
# ==========================================

# Initialize Clients
if GROQ_API_KEY == "YOUR_GROQ_API_KEY_HERE":
    print("WARNING: Groq API Key not set.")
client_groq = Groq(api_key=GROQ_API_KEY)

if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
    print("WARNING: Gemini API Key not set.")
genai.configure(api_key=GEMINI_API_KEY)

# Initialize Embedding Model
print("Loading Embedding Model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# ==========================================
# DATA LOADING FUNCTIONS
# ==========================================

def load_data_resources():
    """Loads all heavy datasets into memory once."""
    print("Loading data resources...")
    
    # 1. Load Snippet Embeddings & Metadata for Transcript Ranking
    snip_embeddings = np.load(PATH_TURN_EMBEDDINGS)
    with open(PATH_TURN_METADATA, "r") as f:
        snip_meta_list = json.load(f)
    snip_df = pd.DataFrame(snip_meta_list)
    
    # Normalize snippet embeddings for cosine similarity
    snip_emb_norm = snip_embeddings / np.linalg.norm(snip_embeddings, axis=1, keepdims=True)

    # 2. Load Node Types
    node_df = pd.read_parquet(PATH_NODE_TYPES)
    node_types = dict(zip(node_df["node_id"], node_df["node_type"]))

    # 3. Load Useless Transcripts Set
    useless_df = pd.read_csv(PATH_REMOVED_IDS)
    useless_ids = set(useless_df['removed_transcript_id'])

    # 4. Load Full Transcripts to build metadata dict
    with open(PATH_FULL_TRANSCRIPTS, "r") as f:
        trans_data = json.load(f)
    trans_df = pd.DataFrame(trans_data)
    
    # Create dictionary for quick metadata lookup
    # Only keeping relevant columns for context
    meta_cols = ["transcript_id", "domain", "intent", "reason_for_call"]
    # Ensure columns exist
    available_cols = [c for c in meta_cols if c in trans_df.columns]
    
    metadata_lookup = (
        trans_df[available_cols]
        .set_index("transcript_id")
        .to_dict(orient="index")
    )

    # 5. Load Triplet Vectors and Metadata
    triplet_vecs = np.load(PATH_TRIPLET_VECTORS)
    with open(PATH_TRIPLET_METADATA, "r") as f:
        triplet_meta = json.load(f)

    # Merge triplet vectors into a list of dicts
    triplets = []
    for i, meta in enumerate(triplet_meta):
        triplets.append({
            "s": meta["source_node"],
            "r": meta["relation"],
            "t": meta["target_node"],
            "call_id": meta["call_id"],
            "vec": triplet_vecs[i], # Already L2 normalized usually
            "score": None
        })

    print("Data resources loaded successfully.")
    return {
        "snip_df": snip_df,
        "snip_emb_norm": snip_emb_norm,
        "node_types": node_types,
        "useless_ids": useless_ids,
        "metadata_lookup": metadata_lookup,
        "triplets": triplets
    }

# ==========================================
# CORE LOGIC: RETRIEVAL & SCORING
# ==========================================

def get_ranked_transcript_ids(query: str, data_res: dict, k: int = 20) -> List[str]:
    """Finds top K transcripts based on snippet similarity."""
    
    # Encode query
    query_emb = embedding_model.encode(query, normalize_embeddings=True)
    
    # Compute similarity
    # (M x D) dot (D,) -> (M,)
    snip_scores = np.dot(data_res["snip_emb_norm"], query_emb)
    
    # Assign scores
    # We work on a copy to avoid SettingWithCopy warnings on global df if reused
    df_scores = data_res["snip_df"].copy()
    df_scores["score"] = snip_scores
    
    # Rank transcripts by mean snippet score
    transcript_scores = (
        df_scores.groupby("transcript_id")["score"]
        .mean()
        .sort_values(ascending=False)
    )
    
    return transcript_scores.index.tolist()[:k]

def score_triplets_for_query(triplets: List[Dict], query: str):
    """Computes cosine similarity between query and triplet vectors."""
    query_emb = embedding_model.encode(query, normalize_embeddings=True)
    
    for rec in triplets:
        # Dot product for cosine similarity (vectors assumed normalized)
        rec["score"] = float(np.dot(rec["vec"], query_emb))

# ==========================================
# FORMATTING & SUMMARIZATION (GEMINI)
# ==========================================

def _format_one_call_block(item: Any, idx_in_group: int) -> str:
    """Helper to format call context for Gemini."""
    if isinstance(item, (list, tuple)) and len(item) == 2:
        metadata, lines = item[0], item[1]
        
        # Format metadata
        if isinstance(metadata, dict):
            meta_text = ", ".join(f"{k}: {v}" for k, v in metadata.items())
        else:
            meta_text = str(metadata)
            
        # Format lines (triplets)
        if isinstance(lines, list):
            lines_text = "\n".join(lines)
        else:
            lines_text = str(lines)
            
        return f"--- Call {idx_in_group} ---\nMETADATA: {meta_text}\n\nCAUSAL EDGES:\n{lines_text}\n"
    
    return f"--- Call {idx_in_group} ---\n{str(item)}\n"

def summarize_with_gemini(all_calls_context: List[Any], query: str, n: int = 5) -> List[Dict]:
    """Groups calls and summarizes them using Gemini."""
    
    results = []
    total = len(all_calls_context)
    
    # System Instruction for Gemini
    system_instruction = (
        "You are an expert customer-service analyst. The CONTEXT provided is your only "
        "source of truth. Never invent facts or use external knowledge. If the context "
        "does not contain enough evidence to answer the user's question, reply exactly: "
        "\"Not enough evidence in the provided transcripts.\""
    )

    # Iterate in chunks of n
    for start in range(0, total, n):
        group = all_calls_context[start : start + n]
        
        # Build context text
        call_blocks = []
        for i, item in enumerate(group, start=1):
            call_blocks.append(_format_one_call_block(item, i))
            
        context_text = "These calls were retrieved as top-k relevant transcripts:\n\n" + "\n".join(call_blocks)

        # Prompt
        user_prompt = f"""
1. NO GRAPH LANGUAGE:
   Do not use words such as "node", "edge", "triplet", "link", or symbols like "->", "--", "[]".

2. NATURAL LANGUAGE ONLY:
   Transform all supplied information into clear, coherent sentences that sound like human reasoning.

3. NO RAW DATA EXPOSURE:
   Do not repeat or display the original structural format. Describe only the meaning you derive from it.

# REQUIRED OUTPUT BEHAVIOR

For each transcript, write a short, extremely clear interpretation of what is important
with respect to the user’s question. You must:

- Refer explicitly to each transcript using its transcript_id.
- Dont leave out the names and all and dont say call 1 ,call2.. say this transcript_id
- Keep each explanation minimal, direct, and focused only on the essential insights.
- Act like an expert summarizer who can identify which details matter for answering the question.
- Avoid unnecessary wording or long paragraphs. Only include information that helps answer the question.
- Your output will be used by another LLM for deeper inference, so clarity and brevity are critical.

USER QUESTION:
{query}

CONTEXT DATA:
{context_text}
"""
        try:
            gemini_model = genai.GenerativeModel(GEMINI_MODEL_NAME)
            # Depending on library version, system instruction might need to be passed in generation_config or constructor
            # For simplicity using standard generate_content
            full_prompt = system_instruction + "\n\n" + user_prompt
            
            response = gemini_model.generate_content(full_prompt)
            summary_text = response.text if hasattr(response, "text") else str(response)
            
            results.append({"summary": summary_text.strip()})
        except Exception as e:
            print(f"Error calling Gemini: {e}")
            results.append({"summary": "Error processing this batch."})
            
    return results

# ==========================================
# FINAL ANSWER GENERATION (GROQ)
# ==========================================

def generate_final_answer_groq(context_summaries: List[Dict], query: str):
    """Uses Groq to synthesize the final answer from Gemini summaries."""
    
    # Combine all summaries into one text block
    combined_summaries = "\n\n".join([item["summary"] for item in context_summaries])

    system_msg = (
        "You are an expert customer-service analyst. The CONTEXT provided is your only "
        "source of truth. Never invent facts or use external knowledge. If the context "
        "does not contain enough evidence to answer the user's question, reply exactly: "
        "\"Not enough evidence in the provided transcripts.\""
    )

    user_instructions = f"""
            You are an expert Call Center Analyst.

        I have analyzed hundreds of call transcripts and grouped them into distinct topics.
        Below are the summaries of these topic groups.

        User Question: "{query}"

        Consolidated Topic Summaries:
        {combined_summaries}

        Instructions:
        - Answer the user's question comprehensively.
        - use those summaries and explain what is happening suppose If different summaries
          show conflicting info (e.g., some happy, some angry), explain the nuance
        -address all the instances of summaries given to you and give a brief gist about the summary on why you gave that
        comment about that summary
        """
    
    try:
        resp = client_groq.chat.completions.create(
            model=GROQ_MODEL_NAME,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_instructions}
            ],
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"Error calling Groq: {str(e)}"

# ==========================================
# PIPELINE ORCHESTRATOR
# ==========================================

def run_pipeline(query: str, data_res: dict, k: int = 100):
    
    print(f"--- Processing Query: {query} ---")

    # 1. Retrieve top K transcripts based on snippets
    print("Retrieving Top-K transcripts...")
    ordered_call_ids = get_ranked_transcript_ids(query, data_res, k)
    
    # 2. Filter out useless transcripts
    # Only keep IDs that are NOT in the useless set
    valid_call_ids = [cid for cid in ordered_call_ids if cid not in data_res["useless_ids"]]
    
    # 3. Score all triplets (for filtering or weighting if needed, 
    # though the original code retrieves by call_id then just dumps the triplets)
    print("Scoring triplets...")
    score_triplets_for_query(data_res["triplets"], query)
    
    # 4. Build Context from Valid Calls
    all_calls_context = []
    
    for cid in valid_call_ids:
        # Get all triplets belonging to this call
        call_triplets = [t for t in data_res["triplets"] if t["call_id"] == cid]
        
        # Build text representation of the triplets (Graph/Edges)
        lines = [f"\n Context from Call {cid}:"]
        for rec in call_triplets:
            src, rel, tgt = rec["s"], rec["r"], rec["t"]
            src_type = data_res["node_types"].get(src, "unknown")
            tgt_type = data_res["node_types"].get(tgt, "unknown")
            
            lines.append(f"- {src} ({src_type}) -- '{rel}' --> {tgt} ({tgt_type})")
        
        # Get Metadata
        meta = data_res["metadata_lookup"].get(cid, {})
        formatted_meta = f"transcript_id: {cid}, domain: {meta.get('domain','')}, intent: {meta.get('intent','')}"
        
        all_calls_context.append([f"metadata {formatted_meta}", lines])

    if not all_calls_context:
        return [], "No relevant transcripts found after filtering."

    # 5. Summarize with Gemini
    print(f"Summarizing {len(all_calls_context)} transcripts using Gemini...")
    group_summaries = summarize_with_gemini(all_calls_context, query, n=5)
    
    # 6. Generate Final Answer with Groq
    print("Generating final answer with Groq...")
    answer = generate_final_answer_groq(group_summaries, query)
    
    return group_summaries, answer

# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    # Define your questions here
    questions = [
        "What would have happened if the agent had offered a 50% discount instead of 10%?"
    ]

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load data once
    data_resources = load_data_resources()

    for q in questions:
        try:
            summaries, final_ans = run_pipeline(q, data_resources)
            
            # Save output
            safe_filename = re.sub(r'[^\w\s-]', '', q).strip().replace(' ', '_')[:50] + ".txt"
            output_path = os.path.join(OUTPUT_DIR, safe_filename)
            
            file_content = f"--- SUMMARIES ---\n{str(summaries)}\n\n--- FINAL ANSWER ---\n{str(final_ans)}"
            
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(file_content)
                
            print(f"Saved result to: {output_path}")
            print("-" * 30)
            
        except Exception as e:
            print(f"Failed to process query '{q}': {e}")
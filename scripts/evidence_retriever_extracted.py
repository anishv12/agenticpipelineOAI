# Extracted from decompose-query-and-hyde (1).ipynb

# Cell 1
!pip install -q \
    numpy==1.26.4 \
    pandas==2.2.2 \
    fastapi==0.110.0 \
    uvicorn==0.29.0 \
    pydantic==1.10.14 \
    sentence-transformers==2.6.1 \
    transformers==4.39.3 \
    accelerate==0.28.0 \
    faiss-cpu==1.7.4 \
    requests==2.32.3 \
    tqdm==4.66.2 \
    orjson==3.10.0 \
    python-dotenv==1.0.1


# Cell 2
import os
import json
import argparse
import glob
import math
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer, CrossEncoder

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Cell 3
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EXTRACTOR_MODEL_NAME = "google/flan-t5-small"

# Cell 4
import json

DATA_PATH = "/kaggle/input/feature-extracted-20k/proprocessed_20kdata.json"   # <-- update if needed

with open(DATA_PATH, "r") as f:
    records = json.load(f)

print("Total transcripts:", len(records))
print("Type:", type(records))
print("First transcript keys:", records[0].keys())


# Cell 5
def flatten_json_record(record):
    call_id = record["transcript_id"]

    # Basic metadata
    base = {
        "call_id": call_id,
        "time_of_interaction": record.get("time_of_interaction"),
        "domain": record.get("domain"),
        "intent": record.get("intent"),
        "reason_for_call": record.get("reason_for_call"),

        # Transcript-level aggregate metrics (if present)
        "last_customer_sentiment_direction": record.get("last_customer_sentiment_direction"),
        "customer_agent_talk_ratio": record.get("customer_agent_talk_ratio"),
        "avg_agent_talk_length": record.get("avg_agent_talk_length"),
        "avg_customer_talk_length": record.get("avg_customer_talk_length"),
        "avg_customer_sentiment": record.get("avg_customer_sentiment"),
        "avg_agent_sentiment": record.get("avg_agent_sentiment")
    }

    flat_turns = []

    for idx, turn in enumerate(record["conversation"]):

        row = {
            **base,  # includes metadata + transcript-level aggregates

            "unique_id": f"{call_id}_turn_{idx}",
            "turn_id": idx,
            "speaker": turn.get("speaker"),
            "text": turn.get("text"),

            # Turn-level sentiment (if present)
            "sentiment_score": turn.get("sentiment_score"),

            # Store raw full turn object
            "raw_turn": turn
        }

        flat_turns.append(row)

    return flat_turns


# Flatten all transcripts
all_turns = []
for rec in records:
    all_turns.extend(flatten_json_record(rec))

len(all_turns)


# Cell 6
def create_chunk_text(t):
    speaker = t.get('speaker', 'unknown')
    
    # turn-level sentiment
    sentiment = t.get('sentiment_score')
    sentiment = 0.0 if sentiment is None else float(sentiment)

    intent = t.get('intent', 'unknown')
    domain = t.get('domain', 'unknown')

    # transcript-level talk ratio
    talk_ratio = t.get('customer_agent_talk_ratio')
    talk_ratio = 0.0 if talk_ratio is None else float(talk_ratio)

    text = t.get('text', '')

    return (
        f"[speaker={speaker}] "
        f"[sent={sentiment:.3f}] "
        f"[intent={intent}] "
        f"[domain={domain}] "
        f"[talk_ratio={talk_ratio:.2f}] "
        f"{text}"
    )


def build_chunks(flat_turns, window=6, stride=3):
    chunks = []
    n = len(flat_turns)

    for i in range(0, n, stride):
        window_slice = flat_turns[i:i + window]
        if not window_slice:
            continue

        combined_text = "\n".join(create_chunk_text(t) for t in window_slice)

        chunks.append({
            "chunk_id": f"{window_slice[0]['call_id']}_chunk_{i}",
            "call_id": window_slice[0]["call_id"],
            "turn_range": (window_slice[0]["turn_id"], window_slice[-1]["turn_id"]),
            "domain": window_slice[0]["domain"],
            "intent": window_slice[0]["intent"],
            "text": combined_text,
            "raw_turns": window_slice,  # full raw rows for downstream features
        })

    return chunks


# build chunks
chunks = build_chunks(all_turns)
print("Total chunks:", len(chunks))


# Cell 7
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

texts = [c["text"] for c in chunks]
embeddings = embedder.encode(texts, show_progress_bar=True).astype("float32")

# normalize (cosine similarity)
embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

print("FAISS index size:", index.ntotal)


# Cell 8
def search(query, top_k=5):
    q = embedder.encode([query]).astype("float32")
    q /= np.linalg.norm(q, keepdims=True)

    scores, ids = index.search(q, top_k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        chunk = chunks[idx]  # THIS contains raw_turns

        results.append({
            "score": float(score),
            "chunk_id": chunk["chunk_id"],
            "turn_range": chunk["turn_range"],
            "call_id": chunk["call_id"],
            "text": chunk["text"],

            # ✔ FIX: keep raw_turns for explanation
            "raw_turns": chunk["raw_turns"]
        })
    return results



# test retrieval
#search("why is the customer frustrated?", top_k=3)


# Cell 9
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, retrieved):
    pairs = [(query, c["text"]) for c in retrieved]
    scores = reranker.predict(pairs)

    for c, s in zip(retrieved, scores):
        c["rerank_score"] = float(s)

    return sorted(retrieved, key=lambda x: x["rerank_score"], reverse=True)


#reranked = rerank("why frustrated?", search("why frustrated?", top_k=10))
#reranked[:2]


# Cell 10
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
mdl = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

def explain(query, chunk):
    prompt = f"Explain the cause for: '{query}'.\nUse the following evidence:\n"
    
    for t in chunk["raw_turns"]:
        prompt += f"[{t['speaker']} sent={t['sentiment_score']}] {t['text']}\n"
    
    inp = tok(prompt, return_tensors="pt", truncation=True)
    out = mdl.generate(**inp, max_length=200)
    return tok.decode(out[0], skip_special_tokens=True)


#top = reranked[0]
#explain("why is the customer frustrated?", top)


# Cell 11
#reranked = rerank("what are the main reasons why customer is frustrated?", search("what are the main reasons why customer is frustrated?", top_k=10))
#reranked[:2]

# Cell 12
import google.generativeai as genai
import json

# Load API key from .env file
from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
else:
    raise ValueError("GEMINI_API_KEY not found in .env file")

def consolidate_and_answer_with_gemini(query, retrieved_chunks, top_n=6):
    """
    Agent that:
    1. consolidates top chunks
    2. sends to Gemini
    3. returns structured JSON answer
    """

    # use only the top_n most relevant chunks
    retrieved_chunks = retrieved_chunks[:top_n]

    # Build chunk text
    chunks_text = ""
    for i, c in enumerate(retrieved_chunks):
        chunks_text += f"\n--- CHUNK {i} ---\n"
        for t in c["raw_turns"]:
            chunks_text += (
                f"[turn={t['turn_id']} speaker={t['speaker']} "
                f"sentiment={t['sentiment_score']}] {t['text']}\n"
            )

    # Gemini Prompt
    prompt = f"""
You are an expert in conversation analysis and customer support intelligence.

Goal:
Given a user query and a set of relevant conversation chunks, 
analyze all evidence and produce a structured, grounded answer.

USER QUERY:
{query}

CONVERSATION EVIDENCE (multiple chunks):
{chunks_text}

TASK:
1. Understand the user's query.
2. Analyze **all chunks**, not just one.
3. Extract the specific conversation turns that explain or answer the query.
4. Identify the root cause.
5. Produce a final structured JSON response.

Return ONLY a JSON object with the following keys:
{{
  "summary": "1-2 sentence overall summary",
  "root_cause": "main reason grounded in text",
  "evidence": [
      {{
        "chunk_index": int,
        "turn_id": int,
        "speaker": "Agent or Customer",
        "text": "raw text",
        "sentiment": float
      }}
  ],
  "confidence": float
}}
Make sure evidence is real and directly quoted from the conversation.
"""

    # Call Gemini
    response = genai.GenerativeModel("models/gemini-2.5-pro").generate_content(prompt)

    # Try parsing JSON
    try:
        return json.loads(response.text)
    except:
        return {"raw_output": response.text}


# Cell 13
def hyde_generate(query):
    prompt = f"""
Generate a hypothetical detailed answer explaining the following question.
Do NOT say 'this is hypothetical'. Just write a realistic plausible explanation.

Question:
{query}
"""
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    resp = model.generate_content(prompt)
    return resp.text.strip()


# Cell 14
def hyde_retrieve(query, embedder, index, chunks, top_k=20):
    # 1. generate hypothetical answer
    hypo = hyde_generate(query)

    # 2. embed hypothetical doc
    hypo_emb = embedder.encode([hypo]).astype("float32")
    hypo_emb /= np.linalg.norm(hypo_emb, axis=1, keepdims=True)

    # 3. FAISS search
    D, I = index.search(hypo_emb, top_k)

    results = []
    for score, idx in zip(D[0], I[0]):
        c = chunks[idx]
        results.append({
            "score": float(score),
            **c
        })

    return results


# Cell 15
def hyde_generate_multi(query, n=3):
    hypos = []
    model = genai.GenerativeModel("models/gemini-2.5-flash")

    for i in range(n):
        prompt = f"""
Write version {i+1} of a realistic hypothetical detailed answer 
to the following question:

{query}

Each version must be different in reasoning or style.
"""
        resp = model.generate_content(prompt)
        hypos.append(resp.text.strip())

    return hypos


# Cell 16
def multi_hyde_retrieve(query, embedder, index, chunks, n=3, top_k=20):
    hypos = hyde_generate_multi(query, n=n)

    all_results = {}

    for hypo in hypos:
        # embed hypo
        hypo_emb = embedder.encode([hypo]).astype("float32")
        hypo_emb /= np.linalg.norm(hypo_emb, axis=1, keepdims=True)

        # search
        D, I = index.search(hypo_emb, top_k)

        for score, idx in zip(D[0], I[0]):
            if idx not in all_results:
                all_results[idx] = {
                    "score": float(score),
                    **chunks[idx]
                }
            else:
                # keep max score across all hypo-runs
                all_results[idx]["score"] = max(all_results[idx]["score"], float(score))

    # convert dict → sorted list
    merged_results = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
    return merged_results


# Cell 17
retrieved = multi_hyde_retrieve(query, embedder, index, chunks, n=3, top_k=20)


# Cell 18
def expand_query(query, n=4):
    prompt = f"""
Expand the following user query into {n} different phrasings
that capture the same underlying intent but use different wording.

Query:
{query}

Return each variation on a new line.
"""

    model = genai.GenerativeModel("models/gemini-2.5-flash")
    resp = model.generate_content(prompt)

    # split lines
    expansions = [line.strip("- ").strip() for line in resp.text.split("\n") if line.strip()]
    return expansions


# Cell 19
def multi_query_retrieve(original_query, embedder, index, chunks):

    expanded = expand_query(original_query, n=4)


    all_queries = [original_query] + expanded 

    all_results = {}

    for q in all_queries:
        q_emb = embedder.encode([q]).astype("float32")
        q_emb /= np.linalg.norm(q_emb)

        D, I = index.search(q_emb.reshape(1, -1), 10)

        for score, idx in zip(D[0], I[0]):
            if idx not in all_results:
                all_results[idx] = { "score": float(score), **chunks[idx] }
            else:
                # keep best score
                all_results[idx]["score"] = max(all_results[idx]["score"], float(score))

    # sorted merged results
    merged = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
    return merged


# Cell 20
def build_context_text(retrieved_chunks):
    """
    Builds a context string with:
    - CHUNK headers
    - raw_turns: speaker + text
    - (optional) quotes (if present)
    - (optional) sentiment or turn_id (if your pipeline adds them later)
    """

    chunks_text = ""

    for i, c in enumerate(retrieved_chunks):

        chunks_text += f"\n--- CHUNK {i} ---\n"

        # Raw turns
        if "raw_turns" in c and c["raw_turns"]:
            for t in c["raw_turns"]:
                speaker = t.get("speaker", "Unknown")
                text = t.get("text", "")

       
                meta = []
            

                # Build meta info
                meta_str = " ".join(meta)
                meta_str = f"[{meta_str}] " if meta_str else ""

                chunks_text += f"{meta_str}{speaker}: {text}\n"



    return chunks_text.strip()


# Cell 21
def classify_query_llm(query: str):
    """
    Uses LLM to classify the query into simple / medium / complex.
    Falls back to heuristics if LLM output is unclear.
    """

    model = genai.GenerativeModel("models/gemini-2.5-flash")

    prompt = f"""
Classify the following query into exactly one category:
- simple (short, direct, factual, lookup-type)
- medium (some reasoning, multi-part but not too deep)
- complex (long queries, causal analysis, multi-step reasoning)

Return only one word: simple, medium, or complex.

Query:
{query}
"""

    try:
        resp = model.generate_content(prompt)
        label = resp.text.strip().lower()

        if label in ["simple", "medium", "complex"]:
            return label

    except:
        pass  # if any API error, revert to fallback

    # Fallback to heuristic
    return classify_query_complexity_heuristic(query)


# Cell 22
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "microsoft/phi-3-mini-4k-instruct"   # small + accurate
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cuda", torch_dtype=torch.float16)

def classify_query_llm(query):
    prompt = f"""
Classify the following query into exactly one category:
- simple
- medium
- complex

Return ONLY the word (simple, medium, or complex).

Query:
{query}
"""

    #inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    #output = model.generate(**inputs, max_new_tokens=10)
    #ans = tokenizer.decode(output[0], skip_special_tokens=True).lower()

    # extract classification
    #if "simple" in ans:
     #   return "simple"
    #if "medium" in ans:
     #   return "medium"
    #if "complex" in ans:
     #   return "complex"

    return "medium"  # fallback


# Cell 23
def route_and_answer(query, embedder, index, chunks):

    # 1. classify with LLM
    complexity = classify_query_llm(query)
    print(f"[ROUTER] Query Complexity: {complexity}")

    # 2. choose route
    if complexity == "simple":
        print("[ROUTER] Retrieval Route: multi_query_retrieve")
        retrieved = multi_query_retrieve(query, embedder, index, chunks)

    elif complexity == "medium":
        print("[ROUTER] Retrieval Route: hyde_retrieve")
        retrieved = hyde_retrieve(query, embedder, index, chunks, top_k=20)

    else:
        print("[ROUTER] Retrieval Route: multi_hyde_retrieve")
        retrieved = multi_hyde_retrieve(query, embedder, index, chunks, n=3, top_k=30)

    # 3. keep top chunks
    retrieved_chunks = retrieved[:8]

    # 4. build context text based on your JSON
    context_text = build_context_text(retrieved_chunks)

    # 5. Answer synthesis
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    prompt = f"""
You are an expert in conversation analysis and customer support intelligence.

Goal:
Given a user query and a set of relevant conversation chunks, 
analyze all evidence and produce a structured, grounded answer.

USER QUERY:
{query}

CONVERSATION EVIDENCE (multiple chunks):
{context_text}

TASK:
1. Understand the user's query.
2. Analyze **all chunks**, not just one.
3. Extract the specific conversation turns that explain or answer the query.
4. Identify the root cause.
5. Produce a final structured JSON response.

Return ONLY a JSON object with the following keys:
{{
  "summary": "1-2 sentence overall summary",
  "root_cause": "main reason grounded in text",
  "evidence": [
      {{

        "speaker": "Agent" or "Customer" only,
        "text": "raw text",

      }}
  ],

}}
Make sure evidence is real and directly quoted from the conversation.
"""

    response = model.generate_content(prompt)

    return {
        "complexity": complexity,
        "route": (
            "multi_query_retrieve" if complexity == "simple"
            else "hyde_retrieve" if complexity == "medium"
            else "multi_hyde_retrieve"
        ),
        "chunks_used": retrieved_chunks,
        "context_used": context_text,
        "answer": response.text.strip()
    }


# Cell 24
q = "What booking error the customer reported led the agent to explain why fixing it takes longer than usual?"

# Cell 25
print("Question:",q)
result = route_and_answer(
    query=q,
    embedder=embedder,
    index=index,
    chunks=chunks
)

print(result["answer"])


# Cell 26



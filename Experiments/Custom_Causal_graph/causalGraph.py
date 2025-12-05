import os
import json
import logging
import torch
import pandas as pd
import google.generativeai as genai
from transformers import pipeline
from sentence_transformers import CrossEncoder
import kagglehub

# ==============================================================================
# CONFIGURATION
# ==============================================================================
class Config:
    # ⚠️ SECURITY NOTE: Set this in your environment variables: export GEMINI_API_KEY='your_key'
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") 
    
    # Models
    GEMINI_MODEL = "gemini-2.0-flash" # Updated to latest standard or use 'gemini-1.5-flash'
    RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    SENTIMENT_MODEL = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
    
    # Paths (Defaulting to Kaggle paths, adjustable via arguments)
    DATASET_PATH = "/kaggle/input/dataset" 
    
    # device
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ==============================================================================
# MODULE 1: DATA LOADER
# ==============================================================================
class DataLoader:
    def __init__(self, download_if_missing=False):
        self.download_if_missing = download_if_missing

    def load_dataset(self):
        """Downloads (optional) and loads the JSON and CSV data."""
        
        # Handle Kaggle Download if requested
        if self.download_if_missing:
            try:
                logger.info("Attempting to download dataset via kagglehub...")
                kagglehub.login()
                path = kagglehub.dataset_download('mayanksharmaee23b045/dataset')
                logger.info(f"Dataset downloaded to: {path}")
                # Update Config path dynamically if downloaded
                Config.DATASET_PATH = path
            except Exception as e:
                logger.warning(f"Could not download dataset: {e}. Assuming files exist locally.")

        json_path = os.path.join(Config.DATASET_PATH, "inter-iit_data.json")
        csv_path = os.path.join(Config.DATASET_PATH, "pipeline_outputs_fixed.csv")

        logger.info(f"Loading JSON from {json_path}")
        with open(json_path, "r") as read_file:
            data = json.load(read_file)
        df_transcripts = pd.DataFrame(data)

        # Pre-process conversation string
        df_transcripts["conversation_str"] = df_transcripts["conversation"].apply(
            lambda conv: " ".join(f"{turn['speaker'].lower()}: {turn['text']}" for turn in conv)
        )

        logger.info(f"Loading CSV from {csv_path}")
        df_features = pd.read_csv(csv_path)

        return df_transcripts, df_features

# ==============================================================================
# MODULE 2: CAUSAL ANALYZER (GEMINI)
# ==============================================================================
class CausalAnalyzer:
    def __init__(self, api_key):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(Config.GEMINI_MODEL)

    def _build_prompt(self, final_outcome, outcome_summary, issue, transcript):
        return f"""
        You are an expert Conversation Analyst. Identify the 3 MOST IMPORTANT cause-and-effect pairs.
        
        INPUT DATA:
        final_outcome: {final_outcome}
        outcome_summary: {outcome_summary}
        issue: {issue}
        transcript: {transcript}
        
        OUTPUT FORMAT (STRICT JSON):
        {{
         "general_sentiment of the call": "Eg: frustrated, happy, satisfied",
          "top_3_causal_pairs": [
            {{ "rank": 1, "agent_trigger": "...", "customer_reaction": "..." }},
            {{ "rank": 2, "agent_trigger": "...", "customer_reaction": "..." }},
            {{ "rank": 3, "agent_trigger": "...", "customer_reaction": "..." }}
          ]
        }}
        """

    def extract_pairs(self, final_outcome, outcome_summary, issue, transcript):
        prompt = self._build_prompt(final_outcome, outcome_summary, issue, transcript)
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={"response_mime_type": "application/json"}
            )
            return json.loads(response.text)
        except Exception as e:
            logger.error(f"Error parsing causal pairs: {e}")
            return None

    def process_batch(self, df_transcripts, df_features, limit=10):
        """Merges transcript and feature data, runs extraction, returns list of dicts."""
        processed_rows = []
        
        limit = min(limit, len(df_features))
        logger.info(f"Processing causal extraction for {limit} rows...")

        for index in range(limit):
            # Safe indexing
            if index >= len(df_transcripts): break
            
            final_outcome = df_features["primary_outcome"][index]
            outcome_summary = df_features["outcome_summary"][index]
            issue = df_features["reason_for_call"][index]
            transcript = df_transcripts["conversation_str"][index]
            transcript_id = df_transcripts["transcript_id"][index]

            causal_json = self.extract_pairs(final_outcome, outcome_summary, issue, transcript)

            # Flatten structure for the Re-ranker
            row = {
                "final_outcome": final_outcome,
                "outcome_summary": outcome_summary,
                "issue": issue,
                "transcript": transcript,
                "transcript_id": transcript_id,
                "sentiment": causal_json.get("general_sentiment of the call", "unknown") if causal_json else "unknown",
            }

            # Add pairs safely
            pairs = causal_json.get("top_3_causal_pairs", []) if causal_json else []
            for i in range(3):
                trigger = pairs[i]["agent_trigger"] if len(pairs) > i else None
                reaction = pairs[i]["customer_reaction"] if len(pairs) > i else None
                row[f"pair_{i+1}_trigger"] = trigger
                row[f"pair_{i+1}_reaction"] = reaction
            
            processed_rows.append(row)
            if index % 5 == 0: logger.info(f"Processed {index}/{limit}")

        return processed_rows

# ==============================================================================
# MODULE 3: RE-RANKER (GPU ACCELERATED)
# ==============================================================================
class TranscriptRanker:
    def __init__(self):
        logger.info(f"Loading Ranker on {Config.DEVICE}...")
        self.reranker = CrossEncoder(Config.RERANKER_MODEL, device=Config.DEVICE)
        
        logger.info("Loading Sentiment Pipeline...")
        self.sentiment_pipe = pipeline(
            "sentiment-analysis",
            model=Config.SENTIMENT_MODEL,
            truncation=True,
            max_length=512,
            device=0 if Config.DEVICE == "cuda" else -1
        )

    def _get_sentiment_label(self, text):
        if not text or len(text.strip()) < 2:
            return "neutral"
        # Truncate for speed
        result = self.sentiment_pipe(text[:2000])[0]
        return result['label'].lower()

    def rank_transcripts(self, data, query, top_k=5, weights=None):
        if not data: return []
        # Create a deep copy to avoid modifying original data
        data = [d.copy() for d in data]
        if weights is None:
            weights = {"outcome": 0.5, "issue": 0.3, "sentiment": 0.2}

        logger.info(f"Re-ranking {len(data)} transcripts for query: '{query}'")

        # Determine sentiment intent of query
        query_sentiment = self._get_sentiment_label(query)
        sentiment_query_map = {
            "negative": "Customer expressing frustration, complaints, anger",
            "positive": "Customer expressing satisfaction, gratitude, resolution",
            "neutral":  "Professional conversation, information exchange"
        }
        sentiment_query = sentiment_query_map.get(query_sentiment, f"Tone: {query_sentiment}")

        # Prepare pairs for CrossEncoder
        outcome_pairs = [[query, str(d.get('outcome_summary', ""))] for d in data]
        issue_pairs = [[f"Issue: {query}", str(d.get('issue', ""))] for d in data]
        sentiment_pairs = [[sentiment_query, str(d.get('sentiment', ""))] for d in data]

        # Batch predict
        out_scores = self.reranker.predict(outcome_pairs)
        iss_scores = self.reranker.predict(issue_pairs)
        sent_scores = self.reranker.predict(sentiment_pairs)

        # Normalize
        def normalize(score_list):
            if len(score_list) == 0: return []
            min_s, max_s = min(score_list), max(score_list)
            if max_s == min_s: return [0.5] * len(score_list)
            return [(s - min_s) / (max_s - min_s) for s in score_list]

        out_norm = normalize(out_scores)
        iss_norm = normalize(iss_scores)
        sent_norm = normalize(sent_scores)

        # Calculate Final Score
        for i in range(len(data)):
            final_score = (
                weights["outcome"] * out_norm[i] +
                weights["issue"] * iss_norm[i] +
                weights["sentiment"] * sent_norm[i]
            )
            data[i]["final_score"] = round(final_score, 3)

        # Sort and Slice
        sorted_data = sorted(data, key=lambda x: x["final_score"], reverse=True)
        return sorted_data[:top_k]

# ==============================================================================
# MODULE 4: GENERATION (RAG)
# ==============================================================================
class RAGGenerator:
    def __init__(self, api_key):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(Config.GEMINI_MODEL)

    def _build_prompt(self, top_k_rows, user_query):
        transcript_blocks = ""
        for idx, row in enumerate(top_k_rows, 1):
            # Truncate long transcripts to save tokens
            full_transcript = row.get('transcript', 'N/A')
            if len(full_transcript) > 1500:
                full_transcript = full_transcript[:1500] + "\n... [truncated]"

            block = f"""
            ────────────────────────────────────────────────────────────────
            TRANSCRIPT #{idx} [ID: {row.get('transcript_id', 'N/A')}]
            METADATA: Issue: {row.get('issue')} | Sentiment: {row.get('sentiment')}
            KEY INTERACTIONS:
            1) {row.get('pair_1_trigger')} -> {row.get('pair_1_reaction')}
            2) {row.get('pair_2_trigger')} -> {row.get('pair_2_reaction')}
            FULL TRANSCRIPT:
            {full_transcript}
            """
            transcript_blocks += block

        return f"""
        You are an Expert Contact Center Data Analyst.
        QUESTION: {user_query}
        INSTRUCTIONS: Extract answers, cite evidence (Transcript IDs), explain patterns.
        TRANSCRIPTS:
        {transcript_blocks}
        """

    def ask(self, top_k_rows, user_query):
        if not top_k_rows: return "No data available to answer."
        
        prompt = self._build_prompt(top_k_rows, user_query)
        logger.info(f"Generating answer using {Config.GEMINI_MODEL}...")

        try:
            response = self.model.generate_content(
                prompt,
                generation_config={"temperature": 0.1, "max_output_tokens": 8192}
            )
            
            # Basic Safety/Error Checking
            if response.candidates:
                if response.candidates[0].finish_reason == 1: # STOP
                    return response.text
                elif response.candidates[0].finish_reason == 2: # MAX TOKENS
                    return response.text + "\n[Truncated]"
            
            return "Error: No valid response generated."
            
        except Exception as e:
            return f"Generation Error: {str(e)}"

# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    # Validate API Key
    if not Config.GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY not found. Please set it in your environment variables.")
        logger.error("Run: export GEMINI_API_KEY='your_api_key_here'")
        return
    
    # 1. Load Data
    loader = DataLoader(download_if_missing=False) # Set True to download from Kaggle
    try:
        df_transcripts, df_features = loader.load_dataset()
    except FileNotFoundError:
        logger.error("Dataset not found. Please set correct path or enable download_if_missing.")
        return

    # 2. Extract Causal Pairs (Preprocessing Step)
    # In a real scenario, you might load this from a saved file instead of re-running costly API calls
    analyzer = CausalAnalyzer(Config.GEMINI_API_KEY)
    
    # Process first 10 rows for demo purposes (increase limit for full run)
    processed_data = analyzer.process_batch(df_transcripts, df_features, limit=10)

    # 3. User Query Loop
    ranker = TranscriptRanker()
    rag = RAGGenerator(Config.GEMINI_API_KEY)

    user_query = "can u list some of the instances the customers were happy"
    
    # 4. Rerank
    top_results = ranker.rank_transcripts(processed_data, user_query, top_k=5)
    
    # 5. Generate Answer
    answer = rag.ask(top_results, user_query)

    print("\n" + "="*80)
    print(f"QUERY: {user_query}")
    print("="*80)
    print(answer)
    print("="*80)

if __name__ == "__main__":
    main()
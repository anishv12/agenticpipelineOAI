import streamlit as st
import sys
import io
import time
import os
from pathlib import Path
from dotenv import load_dotenv

# Force load environment variables
if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']
load_dotenv(override=True)

from src.agents.question_cache import QuestionCache
from src.data.transcript_store import TranscriptRecord, TranscriptStore
from src.pipeline import AgenticPipeline
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.cache import CacheTool
from src.tools.evidence_orthogonal import OrthogonalEvidenceRetriever
from src.tools.fact import FactTool

# --- Page Config ---
st.set_page_config(
    page_title="Agentic Pipeline Chat",
    page_icon="🤖",
    layout="wide"
)

# --- Logging Capture ---
class StreamlitLogger(io.StringIO):
    def __init__(self):
        super().__init__()
        self.log_buffer = []
        self.placeholder = None

    def set_placeholder(self, placeholder):
        self.placeholder = placeholder

    def write(self, buf):
        self.log_buffer.append(buf)
        if self.placeholder:
            # Update the placeholder with the latest logs
            # We use a code block for better formatting
            self.placeholder.code("".join(self.log_buffer)[-2000:], language="text")

    def flush(self):
        pass
    
    def clear(self):
        self.log_buffer = []
        if self.placeholder:
            self.placeholder.empty()

# Initialize logger once
if "logger" not in st.session_state:
    st.session_state.logger = StreamlitLogger()
    sys.stdout = st.session_state.logger
    sys.stderr = st.session_state.logger

# --- Pipeline Initialization (Cached) ---
@st.cache_resource
def get_pipeline():
    # Bootstrap store
    store = TranscriptStore()
    default_path = Path("data/transcripts/transcripts.jsonl")
    if default_path.exists():
        store.load_jsonl(default_path)
    else:
        store.add_records([
            TranscriptRecord(
                call_id="stub-001",
                transcript="Customer reported billing spike in Q3 leading to cancellation despite retention offer.",
                metadata={"sentiment": "negative", "issue": "billing"},
            )
        ])
    
    question_cache = QuestionCache()
    fast_fact_store = FastFactStore()
    
    evidence_vector_path = Path("data/evidence/orthogonal/turns_embeddings_combined.npy")
    evidence_meta_path = Path("data/evidence/orthogonal/metadata_combined.json")
    
    tools = {
        "evidence": OrthogonalEvidenceRetriever(
            vector_file=str(evidence_vector_path),
            meta_file=str(evidence_meta_path)
        ),
        "fact": FactTool(store),
        "cache": CacheTool(question_cache),
        "fast_fact": FastFactTool(fast_fact_store),
    }
    
    pipeline = AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )
    
    return pipeline, fast_fact_store

pipeline, fast_fact_store = get_pipeline()

# --- UI Layout ---
st.title("🤖 Agentic Pipeline Chat")

# Sidebar for Logs & Stats
with st.sidebar:
    st.header("📊 Session Stats")
    st.metric("Fast Facts Cached", len(fast_fact_store.facts))
    
    st.divider()
    
    st.header("📜 Live Logs")
    log_placeholder = st.empty()
    # Link logger to this placeholder
    st.session_state.logger.set_placeholder(log_placeholder)
    
    if st.button("Clear Logs"):
        st.session_state.logger.clear()

# Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User Input
if prompt := st.chat_input("Ask a question..."):
    # Display user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Clear logs for new run
    st.session_state.logger.clear()
    
    # Run Pipeline
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # The logger will auto-update the sidebar placeholder as this runs
                result = pipeline.run(prompt)
                answer = result["answer"]
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Error: {e}")

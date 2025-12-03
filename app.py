from __future__ import annotations

import gradio as gr
from pathlib import Path
import json
import os
import sys
import io
import threading
import time
from dotenv import load_dotenv

# Force load environment variables from .env file (override system env vars)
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


# --- Logging Capture Setup ---
class StreamToLogger(io.StringIO):
    """
    Custom stream that writes to both the original stream (stdout/stderr)
    and a captured buffer for the UI.
    """
    def __init__(self, original_stream):
        super().__init__()
        self.original_stream = original_stream
        self.log_buffer = []

    def write(self, buf):
        self.original_stream.write(buf)
        self.log_buffer.append(buf)

    def flush(self):
        self.original_stream.flush()
    
    def get_logs(self):
        return "".join(self.log_buffer)
    
    def clear_logs(self):
        self.log_buffer = []

# Global loggers
stdout_capture = StreamToLogger(sys.stdout)
stderr_capture = StreamToLogger(sys.stderr)

# Redirect stdout/stderr
sys.stdout = stdout_capture
sys.stderr = stderr_capture


def bootstrap_store(transcript_file: str | None = None) -> TranscriptStore:
    store = TranscriptStore()
    if transcript_file:
        store.load_jsonl(transcript_file)
        return store
    default_path = Path("data/transcripts/transcripts.jsonl")
    if default_path.exists():
        store.load_jsonl(default_path)
        return store
    store.add_records(
        [
            TranscriptRecord(
                call_id="stub-001",
                transcript="Customer reported billing spike in Q3 leading to cancellation despite retention offer.",
                metadata={"sentiment": "negative", "issue": "billing"},
            )
        ]
    )
    return store


# Initialize pipeline components
store = bootstrap_store(None)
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


def format_evidence(evidence_list):
    if not evidence_list:
        return ""
    html = "<div style='margin-top: 15px; padding: 10px; background-color: #f0f0f0; border-radius: 5px;'>"
    html += "<strong>📋 Evidence:</strong><br/>"
    for idx, ev in enumerate(evidence_list, 1):
        if hasattr(ev, 'metadata'):
            speaker = ev.metadata.get("domain", "Unknown")
            text = ev.transcript[:200] + "..."
        else:
            speaker = ev.get("speaker", "Unknown")
            text = ev.get("text", "")
        html += f"<div style='margin: 8px 0; padding: 8px; background-color: white; border-left: 3px solid #4CAF50;'>"
        html += f"<strong>{idx}. [{speaker}]</strong> {text}"
        html += "</div>"
    html += "</div>"
    return html


def chat_interface(message, history):
    """
    Generator function to stream logs while processing.
    """
    if not message.strip():
        yield history, "", ""
        return

    # Clear previous logs
    stdout_capture.clear_logs()
    stderr_capture.clear_logs()
    
    # Append user message immediately
    history.append({"role": "user", "content": message})
    yield history, "", ""
    
    # Container for result
    result_container = {}
    
    def run_pipeline():
        try:
            result_container['data'] = pipeline.run(message)
        except Exception as e:
            result_container['error'] = str(e)

    # Start pipeline in a separate thread
    t = threading.Thread(target=run_pipeline)
    t.start()

    # While thread is running, yield logs
    while t.is_alive():
        logs = stdout_capture.get_logs() + stderr_capture.get_logs()
        yield history, "", logs
        time.sleep(0.2)
    
    # Final log update
    logs = stdout_capture.get_logs() + stderr_capture.get_logs()
    
    if 'error' in result_container:
        answer = f"❌ Error: {result_container['error']}"
    else:
        result = result_container.get('data', {})
        answer = result.get("answer", "No answer generated.")
    
    history.append({"role": "assistant", "content": answer})
    yield history, "", logs


def reset_session():
    global question_cache, fast_fact_store, pipeline
    question_cache = QuestionCache()
    fast_fact_store = FastFactStore()
    tools["cache"] = CacheTool(question_cache)
    tools["fast_fact"] = FastFactTool(fast_fact_store)
    pipeline = AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )
    stdout_capture.clear_logs()
    return [], "", "Session reset!"


# Create Gradio interface
with gr.Blocks(title="Agentic Pipeline Chat") as demo:
    gr.Markdown("# 🤖 Interactive Agentic Pipeline")
    
    with gr.Row():
        with gr.Column(scale=2):
            # Explicitly set type="messages" for Gradio 4.x
            chatbot = gr.Chatbot(label="Conversation", height=500, type="messages")
            with gr.Row():
                msg = gr.Textbox(label="Your Question", placeholder="Type here...", scale=4)
                submit = gr.Button("Send", variant="primary", scale=1)
            clear = gr.Button("🔄 Reset Session", variant="secondary")
            
        with gr.Column(scale=1):
            gr.Markdown("### 📜 Live Execution Logs")
            log_box = gr.Textbox(label="Pipeline Logs", interactive=False, lines=30)

    submit.click(
        chat_interface,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg, log_box]
    )
    
    msg.submit(
        chat_interface,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg, log_box]
    )
    
    clear.click(
        reset_session,
        outputs=[chatbot, msg, log_box]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)

from __future__ import annotations

import gradio as gr
from pathlib import Path
import json

# Force load environment variables from .env file (override system env vars)
import os
from dotenv import load_dotenv
if 'GEMINI_API_KEY' in os.environ:
    del os.environ['GEMINI_API_KEY']
load_dotenv(override=True)

from src.agents.question_cache import QuestionCache
from src.data.transcript_store import TranscriptRecord, TranscriptStore
from src.pipeline import AgenticPipeline
from src.tools.fast_fact import FastFactStore, FastFactTool
from src.tools.cache import CacheTool
from src.tools.evidence import EvidenceTool
from src.tools.fact import FactTool


def bootstrap_store(transcript_file: str | None = None) -> TranscriptStore:
    store = TranscriptStore()
    if transcript_file:
        store.load_jsonl(transcript_file)
        return store
    default_path = Path("data/transcripts/transcripts.jsonl")
    if default_path.exists():
        store.load_jsonl(default_path)
        return store
    # fallback synthetic record so the pipeline can run end-to-end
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


# Initialize pipeline components (shared across all sessions)
store = bootstrap_store(None)
question_cache = QuestionCache()
fast_fact_store = FastFactStore()

# Evidence tool uses RAG retriever with dedicated dataset
evidence_data_path = Path("data/evidence/proprocessed_20kdata.json")

# Note: Removed numerical tool - numeric queries route to evidence/fact
tools = {
    "evidence": EvidenceTool(evidence_data_path),
    "fact": FactTool(),  # CRAG-based fact tool with ChromaDB
    "cache": CacheTool(question_cache),
    "fast_fact": FastFactTool(fast_fact_store),
}

pipeline = AgenticPipeline(
    tools=tools,
    question_cache=question_cache,
    fast_fact_store=fast_fact_store,
)


def format_evidence(evidence_list):
    """Format evidence as HTML for better display."""
    if not evidence_list:
        return ""
    
    html = "<div style='margin-top: 15px; padding: 10px; background-color: #f0f0f0; border-radius: 5px;'>"
    html += "<strong>📋 Evidence:</strong><br/>"
    for idx, ev in enumerate(evidence_list, 1):
        speaker = ev.get("speaker", "Unknown")
        text = ev.get("text", "")
        html += f"<div style='margin: 8px 0; padding: 8px; background-color: white; border-left: 3px solid #4CAF50;'>"
        html += f"<strong>{idx}. [{speaker}]</strong> {text}"
        html += "</div>"
    html += "</div>"
    return html


def format_stats():
    """Format session statistics."""
    cache_summary = question_cache.summary() or {}
    stats = f"📊 **Session Stats:**\n"
    stats += f"- Fast facts stored: {len(fast_fact_store)}\n"
    if cache_summary:
        root = cache_summary.get('root_question', 'N/A')
        follow_ups = cache_summary.get('follow_ups', 0)
        stats += f"- Cache root: '{root}' (follow-ups: {follow_ups})\n"
    return stats


def chat_interface(message, history):
    """Process user message and return response."""
    if not message.strip():
        return history, ""
    
    # Run pipeline with verbose tool selection
    result = pipeline.run(message, verbose_tools=False)
    
    # Format answer
    answer = result["answer"]
    
    # Add evidence if available
    evidence = result.get("evidence", [])
    if evidence:
        evidence_html = format_evidence(evidence)
        answer += f"\n\n{evidence_html}"
    
    # Add session stats
    stats = format_stats()
    answer += f"\n\n---\n{stats}"
    
    # Update chat history
    history.append((message, answer))
    
    return history, ""


def reset_session():
    """Reset the session by clearing caches."""
    global question_cache, fast_fact_store
    question_cache = QuestionCache()
    fast_fact_store = FastFactStore()
    
    # Update tools with new stores
    tools["cache"] = CacheTool(question_cache)
    tools["fast_fact"] = FastFactTool(fast_fact_store)
    
    # Reinitialize pipeline
    global pipeline
    pipeline = AgenticPipeline(
        tools=tools,
        question_cache=question_cache,
        fast_fact_store=fast_fact_store,
    )
    
    return [], "Session reset! Start a new conversation."


# Create Gradio interface
with gr.Blocks(title="Agentic Pipeline Chat") as demo:
    gr.Markdown(
        """
        # 🤖 Interactive Agentic Pipeline
        
        Ask questions about call center transcripts. The pipeline uses multiple tools to retrieve facts and evidence.
        
        ⚠️ **Note:** This pipeline cannot perform calculations or numeric aggregations. 
        Numeric queries will retrieve relevant evidence instead.
        """
    )
    
    chatbot = gr.Chatbot(
        label="Conversation",
        height=500
    )
    
    with gr.Row():
        msg = gr.Textbox(
            label="Your Question",
            placeholder="Type your question here... (e.g., 'Why did the customer call?')",
            scale=4
        )
        submit = gr.Button("Send", variant="primary", scale=1)
    
    with gr.Row():
        clear = gr.Button("🔄 Reset Session", variant="secondary")
    
    gr.Markdown(
        """
        ### 💡 Tips:
        - Ask follow-up questions to utilize fast fact retrieval
        - The pipeline automatically selects appropriate tools (fact, evidence, cache)
        - Session stats show how many facts are cached
        """
    )
    
    # Event handlers
    submit.click(
        chat_interface,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg]
    )
    
    msg.submit(
        chat_interface,
        inputs=[msg, chatbot],
        outputs=[chatbot, msg]
    )
    
    clear.click(
        reset_session,
        outputs=[chatbot, msg]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )

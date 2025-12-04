#!/usr/bin/env python3
"""
Standalone Preprocessing Script for Agentic Pipeline Data

This script processes raw transcript JSON files to generate:
1. Causal Knowledge Graphs (using Groq API)
2. Vector Embeddings (using SentenceTransformer)

Usage:
    python preprocessing/preprocess.py --mode both --input data/transcripts/final_transcripts_domain_corrected.json
"""

import os
import sys
import json
import pickle
import argparse
import csv
import ast
import re
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import networkx as nx
from tqdm import tqdm
from groq import Groq
import json_repair
from sentence_transformers import SentenceTransformer


# ============================================================================
# Graph Generation Classes (from kg-builder-pro-4.ipynb)
# ============================================================================

class Node:
    """Graph node representation."""
    def __init__(self, id: str, type: str, properties: dict = None):
        self.id = id
        self.type = type
        self.properties = properties or {}


class Relationship:
    """Graph relationship representation."""
    def __init__(self, source: Node, target: Node, type: str, properties: dict = None):
        self.source = source
        self.target = target
        self.type = type
        self.properties = properties or {}


class GraphDocument:
    """Graph document container."""
    def __init__(self, nodes: List[Node], relationships: List[Relationship]):
        self.nodes = nodes
        self.relationships = relationships


class CausalGraphBuilder:
    """Builds causal knowledge graphs from conversation transcripts using Groq API."""
    
    def __init__(self, api_key: str, model_name: str = "openai/gpt-oss-120b"):
        self.client = Groq(api_key=api_key)
        self.model_name = model_name
        self.graph = nx.DiGraph()
        self.interaction_id = None
        self.scenario_context = ""
    
    def initialize_static_nodes(self, transcript: dict):
        """Initialize base graph structure."""
        tid = transcript.get("transcript_id", "unknown")
        self.interaction_id = f"Interaction_{tid}"
        
        # Core nodes
        self.graph.add_node(self.interaction_id, type="Interaction")
        self.graph.add_node("Customer", type="Customer_Name")
        self.graph.add_node("Agent", type="Agent_Name")
        
        # Connect to interaction
        self.graph.add_edge(self.interaction_id, "Customer", relation="HAS_PARTICIPANT")
        self.graph.add_edge(self.interaction_id, "Agent", relation="HAS_PARTICIPANT")
        
        print(f"✅ Initialized Static Graph Nodes for {self.interaction_id}")
    
    def set_scenario_context(self, context: str):
        """Set scenario context for the graph."""
        self.scenario_context = context
    
    def _get_schema_instructions(self) -> str:
        """Get the schema instructions for Groq API."""
        return """
# TASK
Extract a causal knowledge graph from a customer service conversation.

# NODE TYPES
- Utterance, Customer_Name, Agent_Name, Interaction
- Reason_For_Call, Issue, Causal_Factor, Sub_Factor
- Business_Event, Agent_Advice, Resolution_Strategy
- Evidence_Span, Context, Constraint

# EDGE TYPES
- CAUSES, LEADS_TO, TRIGGERS, SUBFACTOR_OF
- TRIES_TO_RESOLVE, COMPENSATES_FOR, PROVES, YIELDS
- ESCALATES_TO, MITIGATES, RESOLVES

# FORMATTING RULES
- Output ONLY valid JSON with "nodes" and "edges" arrays
- Each node: {"id": "...", "type": "..."}
- Each edge: {"source": "...", "target": "...", "relation": "..."}
- Extract all relevant issues, causal factors, and events
- Ensure the graph is fully connected and meaningful
"""
    
    def _extract_json(self, raw_text: str) -> Optional[Dict]:
        """Extract and repair JSON from API response."""
        text = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL)
        try:
            decoded_object = json_repair.repair_json(text, return_objects=True)
            return decoded_object
        except Exception as e:
            print(f"⚠️ JSON extraction failed: {e}")
            return None
    
    def process_full_transcript(self, conversation: List[Dict]):
        """Process full transcript and build graph."""
        print(f"\n--- Processing Full Transcript ({len(conversation)} turns) ---")
        
        # Build utterance nodes and transcript string
        transcript_lines = []
        for i, turn in enumerate(conversation):
            utt_id = f"Utt_{i}"
            speaker = turn.get("speaker", "Unknown")
            text = turn.get("text", "")
            
            # Create node
            self.graph.add_node(utt_id, type="Utterance", text=text)
            
            # Link to interaction
            if self.interaction_id:
                self.graph.add_edge(self.interaction_id, utt_id, relation="CONTAINS_TURN")
            
            # Link to speaker
            speaker_node = "Agent" if speaker.lower() == "agent" else "Customer"
            self.graph.add_edge(utt_id, speaker_node, relation="SPOKEN_BY")
            
            # Temporal flow
            if i > 0:
                prev_id = f"Utt_{i-1}"
                self.graph.add_edge(prev_id, utt_id, relation="NEXT_TURN")
            
            transcript_lines.append(f"[{utt_id}] {speaker}: {text}")
        
        transcript_text = "\n".join(transcript_lines)
        
        # Generate graph data via Groq API
        prompt = f"""{self._get_schema_instructions()}

### SCENARIO CONTEXT
{self.scenario_context}

### TRANSCRIPT
{transcript_text}

### RESPONSE (JSON ONLY)
"""
        
        print("⏳ Sending full transcript to Groq API...")
        try:
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a Data Extraction Engine for Conversational Knowledge Graphs."
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.1
            )
            
            response_text = completion.choices[0].message.content
            data = self._extract_json(response_text)
            
            if data:
                # Normalize data structure
                if isinstance(data, list):
                    if len(data) > 0 and isinstance(data[0], dict):
                        data = data[0]
                    else:
                        print("⚠️ Received list data but could not extract valid dict structure.")
                        return
                
                if not isinstance(data, dict):
                    print(f"⚠️ Unexpected data format: {type(data)}. Expected dict.")
                    return
                
                print("✅ Received valid JSON response. Parsing into graph...")
                
                # Process nodes
                extracted_nodes = data.get("nodes", [])
                extracted_edges = data.get("edges", [])
                
                # Legacy support
                if not extracted_nodes and "new_nodes" in data:
                    extracted_nodes = data["new_nodes"]
                if not extracted_edges and "new_edges" in data:
                    extracted_edges = data["new_edges"]
                
                for node in extracted_nodes:
                    if not isinstance(node, dict) or "id" not in node:
                        continue
                    
                    node_id = node["id"]
                    node_type = node.get("type", "default")
                    props = {k: v for k, v in node.items() if k not in ["id", "type"]}
                    
                    if not self.graph.has_node(node_id):
                        self.graph.add_node(node_id, type=node_type, **props)
                    else:
                        nx.set_node_attributes(self.graph, {node_id: props})
                
                # Process edges
                for edge in extracted_edges:
                    if not isinstance(edge, dict):
                        continue
                    
                    src = edge.get("source")
                    tgt = edge.get("target")
                    rel = edge.get("relation")
                    
                    if src and tgt and rel:
                        if not self.graph.has_node(src):
                            self.graph.add_node(src, type="Unknown")
                        if not self.graph.has_node(tgt):
                            self.graph.add_node(tgt, type="Unknown")
                        
                        attrs = {"relation": rel}
                        if "weight" in edge:
                            attrs["weight"] = edge["weight"]
                        
                        self.graph.add_edge(src, tgt, **attrs)
                
                print(f"✅ Extracted {len(extracted_nodes)} nodes and {len(extracted_edges)} edges from transcript.")
            else:
                print("⚠️ No structured data extracted from the transcript.")
        
        except Exception as e:
            print(f"❌ Groq API Error: {e}")
    
    def enrich_from_csv(self, csv_file_path: str, transcript_id: str):
        """Enrich graph with metadata from CSV file."""
        if not os.path.exists(csv_file_path):
            print(f"⚠️ CSV file not found: {csv_file_path}")
            return
        
        print(f"📊 Enriching graph from CSV for transcript: {transcript_id}")
        
        try:
            target_row = None
            with open(csv_file_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    clean_row = {k.strip(): v for k, v in row.items() if k}
                    if clean_row.get('transcript_id') == transcript_id:
                        target_row = clean_row
                        break
            
            if not target_row:
                print(f"⚠️ Transcript ID {transcript_id} not found in CSV.")
                return
            
            # Add outcome nodes
            reason_val = target_row.get('reason_for_call')
            if reason_val and reason_val.strip() and reason_val.lower() != 'none':
                node_id = f"reason_{transcript_id}"
                self.graph.add_node(node_id, type='Reason_For_Call', text=reason_val.strip())
            
            print(f"✅ Outcomes integrated for transcript {transcript_id}")
        
        except Exception as e:
            print(f"❌ Error processing CSV enrichment: {e}")
    
    def export_to_json(self, output_path: str):
        """Export graph to JSON format."""
        graph_data = nx.node_link_data(self.graph, edges="links")
        with open(output_path, 'w') as f:
            json.dump(graph_data, f, indent=2)
        print(f"📦 Saved JSON: {output_path}")
    
    def export_to_pickle(self, output_path: str):
        """Export graph to pickle format (GraphDocument)."""
        node_map = {}
        nodes_list = []
        for n_id, attrs in self.graph.nodes(data=True):
            n_type = attrs.get("type", "Node")
            node_obj = Node(id=n_id, type=n_type, properties=attrs)
            nodes_list.append(node_obj)
            node_map[n_id] = node_obj
        
        relationships_list = []
        for u, v, attrs in self.graph.edges(data=True):
            source_node = node_map.get(u)
            target_node = node_map.get(v)
            rel_type = attrs.get("relation", "RELATED_TO")
            
            if source_node and target_node:
                rel_obj = Relationship(source=source_node, target=target_node, type=rel_type, properties=attrs)
                relationships_list.append(rel_obj)
        
        doc = GraphDocument(nodes=nodes_list, relationships=relationships_list)
        with open(output_path, "wb") as f:
            pickle.dump([doc], f)
        print(f"📦 Saved Pickle: {output_path}")


# ============================================================================
# Embedding Generation Class
# ============================================================================

class EmbeddingGenerator:
    """Generates vector embeddings from conversation transcripts."""
    
    def __init__(self, model_name: str = "all-mpnet-base-v2", batch_size: int = 32):
        print(f"Loading Embedding Model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.metadata = []
        self.texts = []
    
    def load_transcripts(self, input_file: str):
        """Load and flatten transcripts from JSON file."""
        print(f"📂 Loading transcripts from: {input_file}")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle nested structure from final_transcripts_domain_corrected.json
        if isinstance(data, dict) and "transcripts" in data:
            transcripts = data["transcripts"]
        elif isinstance(data, list):
            transcripts = data
        else:
            transcripts = [data]
        
        print(f"🔍 Found {len(transcripts)} transcripts to process.")
        
        # Flatten all turns
        for transcript in tqdm(transcripts, desc="Flattening turns"):
            transcript_id = transcript.get("transcript_id", "unknown")
            domain = transcript.get("domain", "unknown")
            intent = transcript.get("intent", "unknown")
            conversation = transcript.get("conversation", [])
            
            for turn in conversation:
                speaker = turn.get("speaker", "Unknown")
                text = turn.get("text", "")
                
                # Store metadata
                self.metadata.append({
                    "transcript_id": transcript_id,
                    "speaker": speaker,
                    "text": text,
                    "domain": domain,
                    "intent": intent
                })
                
                # Store text for encoding
                self.texts.append(f"{speaker}: {text}")
        
        print(f"✅ Loaded {len(self.texts)} turns from {len(transcripts)} transcripts")
    
    def generate_embeddings(self) -> np.ndarray:
        """Generate embeddings for all texts."""
        print(f"🔄 Generating embeddings for {len(self.texts)} turns...")
        
        embeddings = self.model.encode(
            self.texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        print(f"✅ Generated embeddings with shape: {embeddings.shape}")
        return embeddings
    
    def save_vectors(self, output_path: str, embeddings: np.ndarray):
        """Save embeddings to .npy file."""
        np.save(output_path, embeddings)
        print(f"📦 Saved vectors: {output_path}")
    
    def save_metadata(self, output_path: str):
        """Save metadata to JSON file."""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2)
        print(f"📦 Saved metadata: {output_path}")


# ============================================================================
# Main Processing Functions
# ============================================================================

def process_graphs(args):
    """Process transcripts to generate knowledge graphs."""
    print("\n" + "="*60)
    print("GRAPH GENERATION")
    print("="*60)
    
    # Load API key
    api_key = os.getenv("GROQ_API_KEY", args.groq_api_key)
    if not api_key:
        print("❌ Error: GROQ_API_KEY not found in environment or arguments")
        return
    
    # Load transcripts
    with open(args.input, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Handle nested structure
    if isinstance(data, dict) and "transcripts" in data:
        transcripts = data["transcripts"]
    elif isinstance(data, list):
        transcripts = data
    else:
        transcripts = [data]
    
    print(f"🔍 Found {len(transcripts)} transcripts to process.")
    
    # Create output directory
    graphs_dir = Path(args.output_dir) / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each transcript
    for index, transcript in enumerate(tqdm(transcripts, desc="Building graphs")):
        tid = transcript.get("transcript_id", f"unknown_{index}")
        
        # Initialize builder
        builder = CausalGraphBuilder(api_key=api_key, model_name=args.groq_model)
        builder.initialize_static_nodes(transcript)
        
        # Set context
        context_parts = []
        if "reason_for_call" in transcript:
            context_parts.append(f"Reason for Call: {transcript['reason_for_call']}")
        builder.set_scenario_context("\n".join(context_parts))
        
        # Process conversation
        conversation = transcript.get("conversation", [])
        builder.process_full_transcript(conversation)
        
        # Enrich if CSV provided
        if args.csv_enrichment and os.path.exists(args.csv_enrichment):
            builder.enrich_from_csv(args.csv_enrichment, tid)
        
        # Export
        output_json = graphs_dir / f"graph_{tid}.json"
        output_pkl = graphs_dir / f"graph_{tid}.pkl"
        
        builder.export_to_json(str(output_json))
        builder.export_to_pickle(str(output_pkl))
    
    print(f"\n✅ All graphs saved to: {graphs_dir}")


def process_embeddings(args):
    """Process transcripts to generate embeddings."""
    print("\n" + "="*60)
    print("EMBEDDING GENERATION")
    print("="*60)
    
    # Create output directory
    embeddings_dir = Path(args.output_dir) / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize generator
    generator = EmbeddingGenerator(
        model_name=args.embedding_model,
        batch_size=args.batch_size
    )
    
    # Load and process
    generator.load_transcripts(args.input)
    embeddings = generator.generate_embeddings()
    
    # Save outputs
    vector_path = embeddings_dir / "vectors.npy"
    metadata_path = embeddings_dir / "metadata.json"
    
    generator.save_vectors(str(vector_path), embeddings)
    generator.save_metadata(str(metadata_path))
    
    print(f"\n✅ All embeddings saved to: {embeddings_dir}")


# ============================================================================
# CLI Interface
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Standalone preprocessing script for agentic pipeline data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate both graphs and embeddings
  python preprocessing/preprocess.py --mode both --input data/transcripts/final_transcripts_domain_corrected.json
  
  # Generate only embeddings
  python preprocessing/preprocess.py --mode embeddings --input data/transcripts/final_transcripts_domain_corrected.json
  
  # Generate only graphs with CSV enrichment
  python preprocessing/preprocess.py --mode graphs --input data/transcripts/final_transcripts_domain_corrected.json --csv-enrichment data/feature_extraction_cleaned.csv
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["graphs", "embeddings", "both"],
        default="both",
        help="What to generate (default: both)"
    )
    
    parser.add_argument(
        "--input",
        required=True,
        help="Input transcript JSON file path"
    )
    
    parser.add_argument(
        "--output-dir",
        default="preprocessing/output",
        help="Output directory for generated files (default: preprocessing/output)"
    )
    
    parser.add_argument(
        "--embedding-model",
        default="all-mpnet-base-v2",
        help="SentenceTransformer model name (default: all-mpnet-base-v2)"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation (default: 32)"
    )
    
    parser.add_argument(
        "--groq-model",
        default="openai/gpt-oss-120b",
        help="Groq model for graph generation (default: openai/gpt-oss-120b)"
    )
    
    parser.add_argument(
        "--groq-api-key",
        help="Groq API key (or set GROQ_API_KEY environment variable)"
    )
    
    parser.add_argument(
        "--csv-enrichment",
        help="Optional CSV file for graph enrichment"
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Process based on mode
    start_time = datetime.now()
    
    if args.mode in ["graphs", "both"]:
        process_graphs(args)
    
    if args.mode in ["embeddings", "both"]:
        process_embeddings(args)
    
    # Summary
    elapsed = datetime.now() - start_time
    print("\n" + "="*60)
    print(f"✅ PREPROCESSING COMPLETE")
    print(f"⏱️  Time elapsed: {elapsed}")
    print(f"📁 Output directory: {args.output_dir}")
    print("="*60)


if __name__ == "__main__":
    main()

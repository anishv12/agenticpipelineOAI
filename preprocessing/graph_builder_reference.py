"""
Graph Builder Reference Implementation

This module contains the core graph building logic extracted from kg-builder-pro-4.ipynb.
It's used as a reference for the preprocessing pipeline.

Note: The actual preprocessing logic is integrated into preprocess.py
This file is kept for reference and documentation purposes.
"""

import json
import networkx as nx
from groq import Groq
import json_repair
import re
from typing import Dict, List, Optional, Any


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
    """
    Builds causal knowledge graphs from conversation transcripts using Groq API.
    
    This is the reference implementation extracted from kg-builder-pro-4.ipynb.
    The preprocessing pipeline uses this logic in preprocess.py.
    """
    
    def __init__(self, api_key: str, model_name: str = "openai/gpt-oss-120b"):
        """
        Initialize the graph builder.
        
        Args:
            api_key: Groq API key
            model_name: Model to use for extraction (default: openai/gpt-oss-120b)
        """
        self.client = Groq(api_key=api_key)
        self.model_name = model_name
        self.graph = nx.DiGraph()
        self.interaction_id = None
        self.scenario_context = ""
    
    def initialize_static_nodes(self, transcript: dict):
        """
        Initialize base graph structure with core nodes.
        
        Creates:
        - Interaction node (root)
        - Customer node
        - Agent node
        """
        tid = transcript.get("transcript_id", "unknown")
        self.interaction_id = f"Interaction_{tid}"
        
        # Core nodes
        self.graph.add_node(self.interaction_id, type="Interaction")
        self.graph.add_node("Customer", type="Customer_Name")
        self.graph.add_node("Agent", type="Agent_Name")
        
        # Connect to interaction
        self.graph.add_edge(self.interaction_id, "Customer", relation="HAS_PARTICIPANT")
        self.graph.add_edge(self.interaction_id, "Agent", relation="HAS_PARTICIPANT")
    
    def set_scenario_context(self, context: str):
        """Set scenario context for the graph."""
        self.scenario_context = context
    
    def _get_schema_instructions(self) -> str:
        """
        Get the schema instructions for Groq API.
        
        Defines:
        - Node types (Utterance, Issue, Causal_Factor, etc.)
        - Edge types (CAUSES, LEADS_TO, TRIGGERS, etc.)
        - Formatting rules for JSON output
        """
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
        """
        Extract and repair JSON from API response.
        
        Uses json_repair to handle malformed JSON from LLM responses.
        """
        text = re.sub(r'<think>.*?</think>', '', raw_text, flags=re.DOTALL)
        try:
            decoded_object = json_repair.repair_json(text, return_objects=True)
            return decoded_object
        except Exception as e:
            print(f"⚠️ JSON extraction failed: {e}")
            return None
    
    def process_full_transcript(self, conversation: List[Dict]):
        """
        Process full transcript and build graph using Groq API.
        
        Steps:
        1. Build utterance nodes and temporal flow
        2. Send to Groq API for causal extraction
        3. Parse JSON response
        4. Add extracted nodes and edges to graph
        
        Args:
            conversation: List of turn dicts with 'speaker' and 'text' keys
        """
        # Build utterance nodes and transcript string
        transcript_lines = []
        for i, turn in enumerate(conversation):
            utt_id = f"Utt_{i}"
            speaker = turn.get("speaker", "Unknown")
            text = turn.get("text", "")
            
            # Create utterance node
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
        
        try:
            # Call Groq API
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
                        return
                
                if not isinstance(data, dict):
                    return
                
                # Process nodes
                extracted_nodes = data.get("nodes", [])
                extracted_edges = data.get("edges", [])
                
                # Legacy support
                if not extracted_nodes and "new_nodes" in data:
                    extracted_nodes = data["new_nodes"]
                if not extracted_edges and "new_edges" in data:
                    extracted_edges = data["new_edges"]
                
                # Add nodes to graph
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
                
                # Add edges to graph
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
        
        except Exception as e:
            print(f"❌ Groq API Error: {e}")
    
    def export_to_json(self, output_path: str):
        """Export graph to JSON format (NetworkX node-link format)."""
        graph_data = nx.node_link_data(self.graph, edges="links")
        with open(output_path, 'w') as f:
            json.dump(graph_data, f, indent=2)
    
    def export_to_pickle(self, output_path: str):
        """Export graph to pickle format (GraphDocument)."""
        import pickle
        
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


# Example usage (for reference)
if __name__ == "__main__":
    """
    This is a reference implementation.
    For actual preprocessing, use preprocess.py instead.
    """
    print("This is a reference implementation.")
    print("For actual preprocessing, use: python preprocessing/preprocess.py")
    print("See preprocessing/README.md for usage instructions.")

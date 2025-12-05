from triplet_pipeline.embeddings.mpnet_encoder.py import get_query_embedding
from triplet_pipeline.embeddings.transcript_ranker import return_top_k
from triplet_pipeline.data.triplet_loader import load_triplet_vectors, score_triplets
from triplet_pipeline.data.transcript_metadata import load_transcript_metadata, load_useless_ids
from triplet_pipeline.data.node_types import load_node_types
from triplet_pipeline.graph.mst_builder import build_graph, mst
from triplet_pipeline.graph.graph_formatter import format_mst
from triplet_pipeline.llm.gemini_summarizer import summarize_groups
from triplet_pipeline.llm.groq_answerer import call_groq

def run_pipeline(config):
    q_emb = get_query_embedding(config["query"])

    triplets = load_triplet_vectors(config["vectors"], config["metadata"])
    score_triplets(triplets, q_emb)

    top_ids = return_top_k(
        config["query"], 
        config["k"], 
        get_query_embedding,
        config["snippet_vectors"],
        config["snippet_metadata"]
    )

    node_types = load_node_types(config["node_types"])
    df = load_transcript_metadata(config["transcript_json"])
    useless = load_useless_ids(config["useless_csv"])

    selected_ids = [tid for tid in top_ids if tid not in useless]

    context_blocks = []
    for cid in selected_ids:
        call_tr = [r for r in triplets if r["call_id"] == cid]
        graph = build_graph(call_tr)
        mst_edges = mst(graph)
        formatted = format_mst(cid, mst_edges, node_types, call_tr)
        context_blocks.append(formatted)

    group_summaries = summarize_groups(context_blocks, config["query"])
    final_answer = call_groq("\n\n".join(group_summaries), config["query"])

    return group_summaries, final_answer

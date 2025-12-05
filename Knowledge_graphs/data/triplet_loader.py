import json
import numpy as np

def load_triplet_vectors(npy_path, metadata_path):
    vectors = np.load(npy_path)
    metadata = json.load(open(metadata_path))

    triplets = []
    for i, meta in enumerate(metadata):
        triplets.append({
            "s": meta["source_node"],
            "r": meta["relation"],
            "t": meta["target_node"],
            "call_id": meta["call_id"],
            "vec": vectors[i],
            "score": None
        })
    return triplets

def score_triplets(triplets, q_emb):
    for r in triplets:
        r["score"] = float(np.dot(q_emb, r["vec"]))

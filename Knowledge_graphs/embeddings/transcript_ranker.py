import numpy as np
import json
import pandas as pd

def return_top_k(query, k, encoder, emb_path, meta_path):
    snip_embeddings = np.load(emb_path)
    with open(meta_path, "r") as f:
        snip_meta_list = json.load(f)

    snip_df = pd.DataFrame(snip_meta_list)
    query_emb = encoder(query)

    snip_emb_norm = snip_embeddings / np.linalg.norm(snip_embeddings, axis=1, keepdims=True)
    snip_df["score"] = np.dot(snip_emb_norm, query_emb)

    transcript_scores = (
        snip_df.groupby("transcript_id")["score"]
        .mean()
        .sort_values(ascending=False)
    )

    return transcript_scores.index.tolist()[:k]

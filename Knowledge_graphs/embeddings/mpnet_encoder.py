import numpy as np
from sentence_transformers import SentenceTransformer
from triplet_pipeline.config import MPNET_MODEL

mpnet = SentenceTransformer(MPNET_MODEL)

def get_query_embedding(query: str) -> np.ndarray:
    return mpnet.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

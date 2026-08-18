"""
embeddings.py — thin wrapper around a local sentence-transformer model.

Loaded once and reused everywhere so grounding.py and dedup.py don't each
pay the model-load cost separately.
"""

import numpy as np
from functools import lru_cache

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _get_model():
    # Imported lazily so `main.py --topic ...` doesn't pay the torch import
    # cost if you're only running the weekend version's simpler path.
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def embed(texts):
    """Embed a list of strings. Returns an (n, dim) numpy array."""
    model = _get_model()
    return model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of a and every row of b."""
    a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return a_norm @ b_norm.T

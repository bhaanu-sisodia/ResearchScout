"""
dedup.py — collapses sources that describe the same underlying idea, even
when the URL-based dedup in tools.py doesn't catch it (e.g. a paper and a
repo implementing it, or two repos that are forks describing themselves
near-identically).
"""

from typing import List
from tools import Source
from embeddings import embed, cosine_sim_matrix

DUPLICATE_THRESHOLD = 0.88  # cosine similarity above this = treat as duplicate


def semantic_dedup(sources: List[Source]) -> List[Source]:
    if len(sources) <= 1:
        return sources

    texts = [f"{s.title}. {s.summary}" for s in sources]
    vectors = embed(texts)
    sim = cosine_sim_matrix(vectors, vectors)

    keep = []
    dropped_idx = set()
    for i, s in enumerate(sources):
        if i in dropped_idx:
            continue
        keep.append(s)
        for j in range(i + 1, len(sources)):
            if j in dropped_idx:
                continue
            if sim[i, j] >= DUPLICATE_THRESHOLD:
                dropped_idx.add(j)

    if len(dropped_idx) > 0:
        print(f"  [dedup] collapsed {len(dropped_idx)} near-duplicate source(s)")
    return keep

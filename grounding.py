"""
grounding.py — the Day 3-4 addition: a quantitative, non-LLM check on
whether the synthesizer's claims are actually supported by the sources.

The LLM critic in agents.py makes a subjective pass/fail judgment. This
module computes a number instead: for every claim (sentence) in the draft,
what's its max cosine similarity to any chunk of source material? A low
score means the claim likely isn't grounded, independent of what the LLM
critic said — this is what lets you report an agreement rate between the
two checks instead of just trusting the LLM's self-assessment.
"""

import re
from typing import List, Dict
from tools import Source
from embeddings import embed, cosine_sim_matrix

WEAK_GROUNDING_THRESHOLD = 0.45


def _split_claims(draft: str) -> List[str]:
    """Naive sentence splitter. Good enough for briefing-style prose;
    skips headers/bullet markers and very short fragments."""
    text = re.sub(r"^#.*$", "", draft, flags=re.MULTILINE)  # drop markdown headers
    raw_sentences = re.split(r"(?<=[.!?])\s+", text)
    claims = []
    for s in raw_sentences:
        s = s.strip("-*• \n")
        if len(s.split()) >= 5:  # skip fragments/list markers
            claims.append(s)
    return claims


def _source_chunks(sources: List[Source]) -> List[str]:
    """Chunk each source's summary into sentence-level pieces so a claim
    can match a specific part of a source, not just the whole abstract."""
    chunks = []
    for s in sources:
        for sentence in re.split(r"(?<=[.!?])\s+", s.summary):
            sentence = sentence.strip()
            if len(sentence.split()) >= 4:
                chunks.append(sentence)
        chunks.append(s.title)  # titles matter too, e.g. for repo name claims
    return chunks


def score_grounding(draft: str, sources: List[Source]) -> Dict:
    """Returns per-claim scores plus an aggregate grounding rate."""
    claims = _split_claims(draft)
    chunks = _source_chunks(sources)

    if not claims or not chunks:
        return {"claims": [], "aggregate_grounding_rate": None, "weak_claims": []}

    claim_vecs = embed(claims)
    chunk_vecs = embed(chunks)
    sim = cosine_sim_matrix(claim_vecs, chunk_vecs)

    results = []
    weak_claims = []
    for i, claim in enumerate(claims):
        best_idx = int(sim[i].argmax())
        best_score = float(sim[i, best_idx])
        entry = {
            "claim": claim,
            "best_score": round(best_score, 3),
            "best_match": chunks[best_idx],
            "weakly_grounded": best_score < WEAK_GROUNDING_THRESHOLD,
        }
        results.append(entry)
        if entry["weakly_grounded"]:
            weak_claims.append(claim)

    grounded_count = sum(1 for r in results if not r["weakly_grounded"])
    aggregate_rate = round(grounded_count / len(results), 3) if results else None

    return {
        "claims": results,
        "aggregate_grounding_rate": aggregate_rate,
        "weak_claims": weak_claims,
    }

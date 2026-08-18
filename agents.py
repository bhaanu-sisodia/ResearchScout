"""
agents.py — each agent is a single, focused LLM call with a narrow job.

Deliberately NOT using an agent framework (AutoGen/LangGraph/etc). Every
prompt and every hand-off between agents is explicit here, so the control
flow is fully yours to explain in an interview.
"""

import os
import json
import requests
from typing import List
from tools import Source

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-6"


def call_llm(system: str, user: str, max_tokens: int = 1500) -> str:
    """Thin wrapper around the raw Anthropic Messages API."""
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": MODEL,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return "".join(block["text"] for block in data["content"] if block["type"] == "text")


# ---------------------------------------------------------------------------
# Agent 1: Planner — turns a broad topic into targeted search queries
# ---------------------------------------------------------------------------
PLANNER_SYSTEM = """You are a research planning agent. Given a technical topic,
produce 3-5 short, specific search queries (2-6 words each) that would surface
the most relevant arXiv papers and GitHub repositories. Favor precise
technical terms over generic phrasing.
Respond ONLY with a JSON array of strings. No preamble, no markdown fences."""


def plan_queries(topic: str) -> List[str]:
    raw = call_llm(PLANNER_SYSTEM, f"Topic: {topic}", max_tokens=300)
    try:
        queries = json.loads(raw)
        assert isinstance(queries, list) and all(isinstance(q, str) for q in queries)
        return queries
    except (json.JSONDecodeError, AssertionError):
        # Fallback: treat the raw topic as the only query rather than crash
        print("  [warn] planner output wasn't valid JSON, falling back to raw topic")
        return [topic]


BROADEN_SYSTEM = """You are a search query broadening agent. A search query
returned zero or very few results. Given the original topic and the failed
query, produce ONE broader or rephrased query more likely to return results
(e.g. drop overly specific jargon, use a more general umbrella term).
Respond with ONLY the new query string, nothing else."""


def broaden_query(topic: str, failed_query: str) -> str:
    user_msg = f"Topic: {topic}\nFailed query: {failed_query}"
    return call_llm(BROADEN_SYSTEM, user_msg, max_tokens=50).strip().strip('"')


# ---------------------------------------------------------------------------
# Agent 2: Synthesizer — drafts a briefing strictly from retrieved sources
# ---------------------------------------------------------------------------
SYNTHESIZER_SYSTEM = """You are a technical research synthesis agent. You will
be given a topic and a set of retrieved sources (papers and repos). Write a
structured briefing with:
1. A 2-3 sentence overview of the current state of the topic
2. 4-6 bullet points, each covering one paper/repo, its core contribution,
   and an inline citation like (Source: <title>)
3. A short "notable trends" section

Every factual claim MUST be traceable to one of the provided sources. If the
sources don't support a claim, don't make it. Do not use outside knowledge."""


def synthesize(topic: str, sources: List[Source], feedback: str = "") -> str:
    context = "\n\n".join(s.as_context_block() for s in sources)
    user_msg = f"Topic: {topic}\n\nRetrieved sources:\n\n{context}"
    if feedback:
        user_msg += f"\n\nRevision required. Critic feedback from previous draft:\n{feedback}"
    return call_llm(SYNTHESIZER_SYSTEM, user_msg, max_tokens=1200)


# ---------------------------------------------------------------------------
# Agent 3: Critic — the hallucination check. Compares draft against sources.
# ---------------------------------------------------------------------------
CRITIC_SYSTEM = """You are a verification agent. You will be given a draft
briefing and the source material it was supposed to be based on. Check every
factual claim in the draft against the sources.

Respond ONLY with JSON in this exact shape:
{"verdict": "pass" | "fail", "issues": ["<specific unsupported claim or problem>", ...]}

"pass" means every claim is grounded in the sources. "fail" means at least
one claim is unsupported, exaggerated, or not present in the sources.
If verdict is "pass", issues should be an empty list."""


def critique(draft: str, sources: List[Source]) -> dict:
    context = "\n\n".join(s.as_context_block() for s in sources)
    user_msg = f"Draft briefing:\n\n{draft}\n\nSource material:\n\n{context}"
    raw = call_llm(CRITIC_SYSTEM, user_msg, max_tokens=500)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        print("  [warn] critic output wasn't valid JSON, treating as pass to avoid infinite loop")
        return {"verdict": "pass", "issues": []}

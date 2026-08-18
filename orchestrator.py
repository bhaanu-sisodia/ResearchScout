"""
orchestrator.py — 1-week version.

Adds, on top of the weekend version's plan -> retrieve -> synthesize ->
critique loop:
  1. Adaptive retrieval: queries that return too few results get one
     broadening retry via the Planner before being given up on.
  2. Semantic dedup: collapses near-duplicate sources before synthesis.
  3. An embedding-based grounding score computed independently of the LLM
     critic, so you can report an agreement rate between the two checks
     rather than just trusting the LLM's self-assessment.
"""

from datetime import datetime
from tools import search_arxiv, search_github, Source
from dedup import semantic_dedup
from grounding import score_grounding
from agents import plan_queries, synthesize, critique, broaden_query

MAX_REVISIONS = 3
MIN_RESULTS_PER_QUERY = 2  # below this, attempt one broadening retry


def _retrieve_with_adaptive_retry(topic: str, queries, per_query: int, verbose: bool):
    all_sources = []
    seen_urls = set()
    retry_log = []

    for q in queries:
        query_sources = []
        for fn in (search_arxiv, search_github):
            try:
                query_sources.extend(fn(q, max_results=per_query))
            except Exception as e:
                if verbose:
                    print(f"  [warn] {fn.__name__}('{q}') failed: {e}")

        if len(query_sources) < MIN_RESULTS_PER_QUERY:
            broader = broaden_query(topic, q)
            if verbose:
                print(f"  [Retriever] '{q}' yielded {len(query_sources)} results — "
                      f"retrying with broadened query: '{broader}'")
            retry_log.append({"original": q, "broadened": broader, "original_yield": len(query_sources)})
            for fn in (search_arxiv, search_github):
                try:
                    query_sources.extend(fn(broader, max_results=per_query))
                except Exception as e:
                    if verbose:
                        print(f"  [warn] {fn.__name__}('{broader}') failed: {e}")

        for s in query_sources:
            if s.url not in seen_urls:
                seen_urls.add(s.url)
                all_sources.append(s)

    return all_sources, retry_log


def run(topic: str, per_query: int = 3, verbose: bool = True) -> dict:
    log = {"topic": topic, "timestamp": datetime.utcnow().isoformat(), "iterations": []}

    if verbose:
        print(f"\n[Planner] Decomposing topic: '{topic}'")
    queries = plan_queries(topic)
    if verbose:
        print(f"[Planner] Generated queries: {queries}")

    if verbose:
        print(f"[Retriever] Searching arXiv + GitHub for {len(queries)} queries...")
    raw_sources, retry_log = _retrieve_with_adaptive_retry(topic, queries, per_query, verbose)
    log["adaptive_retries"] = retry_log

    if verbose:
        print(f"[Retriever] Retrieved {len(raw_sources)} unique sources before dedup")
    sources = semantic_dedup(raw_sources)
    if verbose:
        print(f"[Retriever] {len(sources)} sources remain after semantic dedup")

    if not sources:
        return {**log, "final_briefing": None, "error": "No sources retrieved."}

    feedback = ""
    draft = ""
    grounding_result = None
    for round_num in range(1, MAX_REVISIONS + 1):
        if verbose:
            print(f"\n[Synthesizer] Drafting briefing (round {round_num})...")
        draft = synthesize(topic, sources, feedback=feedback)

        if verbose:
            print(f"[Critic] Checking draft against {len(sources)} sources...")
        result = critique(draft, sources)

        if verbose:
            print(f"[Grounding] Computing embedding-based grounding score...")
        grounding_result = score_grounding(draft, sources)
        agreement = None
        if grounding_result["aggregate_grounding_rate"] is not None:
            embedding_says_grounded = grounding_result["aggregate_grounding_rate"] >= 0.8
            llm_says_grounded = result["verdict"] == "pass"
            agreement = embedding_says_grounded == llm_says_grounded

        log["iterations"].append({
            "round": round_num,
            "critic_verdict": result["verdict"],
            "critic_issues": result.get("issues", []),
            "grounding_rate": grounding_result["aggregate_grounding_rate"],
            "weak_claims": grounding_result["weak_claims"],
            "critic_embedding_agree": agreement,
        })

        if verbose:
            print(f"[Critic] {result['verdict'].upper()} — issues: {result.get('issues', [])}")
            print(f"[Grounding] aggregate rate: {grounding_result['aggregate_grounding_rate']} "
                  f"— weak claims: {len(grounding_result['weak_claims'])}")

        if result["verdict"] == "pass":
            break

        feedback = "; ".join(result["issues"])
        if grounding_result["weak_claims"]:
            feedback += "; Weakly-grounded claims per embedding check: " + \
                        "; ".join(grounding_result["weak_claims"][:3])
    else:
        if verbose:
            print(f"\n[Orchestrator] Hit max revisions ({MAX_REVISIONS}) — "
                  f"returning last draft with unresolved issues flagged.")

    log["final_briefing"] = draft
    log["final_grounding_rate"] = grounding_result["aggregate_grounding_rate"] if grounding_result else None
    log["sources"] = [{"title": s.title, "url": s.url, "kind": s.kind} for s in sources]
    return log

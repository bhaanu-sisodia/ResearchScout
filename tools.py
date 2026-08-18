"""
tools.py — real, non-simulated retrieval functions.

These are the "hands" of the agent system: the Retriever agent calls these
directly. No LLM is involved here — just HTTP calls to public APIs.
"""

import requests
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List
import cache as _cache


@dataclass
class Source:
    """A single retrieved piece of evidence. Every claim in the final
    briefing must be traceable back to one of these."""
    kind: str        # "paper" or "repo"
    title: str
    summary: str
    url: str
    extra: str = ""  # stars/authors/date etc.

    def as_context_block(self) -> str:
        return f"[{self.kind.upper()}] {self.title}\n{self.summary}\nSource: {self.url}\n"


def search_arxiv(query: str, max_results: int = 5, use_cache: bool = True) -> List[Source]:
    """Query arXiv's public API (no key required) and return paper sources."""
    if use_cache:
        hit = _cache.get("arxiv", f"{query}::{max_results}")
        if hit is not None:
            return [Source(**h) for h in hit]

    base_url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    resp = requests.get(base_url, params=params, timeout=15)
    resp.raise_for_status()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(resp.text)

    sources = []
    for entry in root.findall("atom:entry", ns):
        title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
        summary = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
        url = entry.find("atom:id", ns).text.strip()
        published = entry.find("atom:published", ns).text[:10]
        sources.append(Source(
            kind="paper",
            title=title,
            summary=summary[:600],  # keep context window manageable
            url=url,
            extra=f"published {published}",
        ))

    if use_cache:
        _cache.set_("arxiv", f"{query}::{max_results}", [s.__dict__ for s in sources])
    return sources


def search_github(query: str, max_results: int = 5, use_cache: bool = True) -> List[Source]:
    """Query GitHub's public search API for repositories matching the query."""
    if use_cache:
        hit = _cache.get("github", f"{query}::{max_results}")
        if hit is not None:
            return [Source(**h) for h in hit]

    resp = requests.get(
        "https://api.github.com/search/repositories",
        params={"q": query, "sort": "stars", "order": "desc", "per_page": max_results},
        headers={"Accept": "application/vnd.github+json"},
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()

    sources = []
    for item in data.get("items", [])[:max_results]:
        sources.append(Source(
            kind="repo",
            title=item["full_name"],
            summary=(item.get("description") or "No description provided."),
            url=item["html_url"],
            extra=f"{item['stargazers_count']} stars",
        ))

    if use_cache:
        _cache.set_("github", f"{query}::{max_results}", [s.__dict__ for s in sources])
    return sources


def retrieve_all(queries: List[str], per_query: int = 3) -> List[Source]:
    """Run both tools across a list of planner-generated queries and dedupe."""
    all_sources: List[Source] = []
    seen_urls = set()
    for q in queries:
        for fn in (search_arxiv, search_github):
            try:
                for src in fn(q, max_results=per_query):
                    if src.url not in seen_urls:
                        seen_urls.add(src.url)
                        all_sources.append(src)
            except requests.RequestException as e:
                print(f"  [warn] {fn.__name__}('{q}') failed: {e}")
    return all_sources

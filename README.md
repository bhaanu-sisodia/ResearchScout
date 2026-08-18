# ResearchScout

A multi-agent technical research assistant: give it a topic, it plans targeted
searches across arXiv and GitHub, drafts a structured briefing, and
**verifies its own claims against the retrieved sources before returning it**.

## Why this exists

Most "multi-agent demo" projects chain a Planner → Developer → Executor and
call it done. The interesting engineering problem in agentic systems isn't
routing messages between roles — it's that LLM synthesis steps hallucinate,
and naive pipelines have no mechanism to catch that. This project's actual
contribution is the **critique/revision loop**: a dedicated verifier agent
that checks the synthesizer's draft against the literal retrieved source
text, and kicks it back for revision (up to 3 rounds) if it finds unsupported
claims.

## Architecture

```
topic ──▶ [Planner] ──▶ search queries
                             │
                             ▼
                    [Retriever] (real arXiv + GitHub API calls)
                             │
                             ▼
              ┌──▶ [Synthesizer] ──▶ draft briefing
              │                          │
              │                          ▼
              │                    [Critic] ── pass ──▶ final briefing
              │                          │
              └────── fail + feedback ───┘
                (max 3 rounds, then returns best-effort with flagged issues)
```

- **Planner** (`agents.py::plan_queries`) — decomposes a broad topic into
  3-5 precise search queries. One LLM call, structured JSON output.
- **Retriever** (`tools.py`) — no LLM involved. Direct HTTP calls to the
  arXiv API and GitHub's repository search API. Deduplicated by URL.
- **Synthesizer** (`agents.py::synthesize`) — drafts the briefing, explicitly
  instructed to cite sources and not use outside knowledge.
- **Critic** (`agents.py::critique`) — the core design decision. Given the
  draft and the *original* source text, it returns a pass/fail verdict and a
  list of specific unsupported claims. This is a grounding check, not a
  style check.

Deliberately **not** built on AutoGen/LangGraph/CrewAI — the orchestration
loop is ~30 lines of plain Python in `orchestrator.py`, so there's no
framework abstraction hiding what's actually happening between agents.

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python main.py --topic "efficient LLM inference"
```

Optionally set `GITHUB_TOKEN` as an env var and add it to the GitHub request
headers in `tools.py` if you hit unauthenticated rate limits (60 req/hr vs
5000 req/hr authenticated).

## Output

Produces `briefing_<topic>.md` (the final briefing + source list) and
`briefing_<topic>_log.json` (every critique round, what failed, and why) —
the log is useful evidence that the verification loop actually does
something, not just decoration.

## 1-week version — added grounding, adaptive retrieval, eval

On top of the weekend version above, this adds:

- **Adaptive retrieval** (`orchestrator.py::_retrieve_with_adaptive_retry`) —
  any query yielding fewer than `MIN_RESULTS_PER_QUERY` results triggers one
  broadening retry via `agents.py::broaden_query` instead of silently giving up.
- **Semantic dedup** (`dedup.py`) — collapses near-duplicate sources (e.g. a
  paper and its own GitHub implementation describing the same idea) using
  sentence-transformer embeddings + cosine similarity, on top of the
  URL-based dedup already in `tools.py`.
- **Embedding-based grounding scorer** (`grounding.py`) — the core addition.
  Splits the draft into individual claims, embeds each claim and each source
  sentence, and computes a per-claim max cosine similarity. This produces an
  aggregate grounding rate that's independent of the LLM critic's own
  self-assessment — which means you can report an **agreement rate between
  the two checks**, a real evaluation number instead of "the critic said pass."
- **SQLite cache** (`cache.py`) — caches arXiv/GitHub results by query so
  dev iteration and eval sweeps don't burn API rate limits.
- **Eval harness** (`eval.py`) — runs the full pipeline across ~12 fixed
  topics and produces `eval_results/eval_report.md` with aggregate stats:
  average critique rounds, % passing on first draft, average grounding rate,
  critic/embedding agreement rate, and adaptive-retry trigger count.
- **Streamlit UI** (`app.py`) — a live demo surface: topic input, generated
  briefing, sources, and the full agent trace including grounding scores.

### Running the 1-week version

```bash
pip install -r requirements_week.txt
export ANTHROPIC_API_KEY=your_key_here

# single topic, CLI (same as weekend version)
python main.py --topic "efficient LLM inference"

# full evaluation sweep across 12 topics
python eval.py

# interactive demo
streamlit run app.py
```

Note: the first run will download the `all-MiniLM-L6-v2` sentence-transformer
model (~80MB) from Hugging Face — needs internet access once, then it's cached
locally.

### What to actually report on your resume

Run `python eval.py` first, then pull real numbers from
`eval_results/eval_report.md` — average grounding rate, critic/embedding
agreement rate, and % of drafts that needed at least one revision. Those
three numbers are what make this defensible as an evaluated system rather
than a demo.

## Known limitations / what I'd improve next

- Critic and Synthesizer are separate LLM calls with no shared context beyond
  the passed-in feedback string — a longer conversation history might catch
  subtler issues across rounds.
- No semantic dedup between arXiv/GitHub results that cover the same idea.
- Query planning is a single LLM call with no retrieval feedback loop (e.g.
  re-planning if a query returns zero results).

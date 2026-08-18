"""
eval.py — Day 5. Runs the full pipeline across a fixed set of topics and
produces an aggregate report: this is what turns "I built a multi-agent
system" into "I built and evaluated one."

Usage:
    export ANTHROPIC_API_KEY=your_key
    python eval.py
"""

import json
import os
from datetime import datetime
from statistics import mean
from orchestrator import run

EVAL_TOPICS = [
    "efficient LLM inference",
    "retrieval augmented generation",
    "multi-agent LLM orchestration frameworks",
    "vision transformers for image segmentation",
    "graph neural networks for molecule generation",
    "speculative decoding for language models",
    "reinforcement learning from human feedback",
    "quantization techniques for large language models",
    "diffusion models for video generation",
    "sparse mixture of experts architectures",
    "on-device LLM inference mobile",
    "long context transformers memory",
]


def run_eval(topics=None, per_query: int = 3, out_dir: str = "eval_results"):
    topics = topics or EVAL_TOPICS
    os.makedirs(out_dir, exist_ok=True)

    all_results = []
    for i, topic in enumerate(topics, 1):
        print(f"\n{'='*60}\n[{i}/{len(topics)}] Evaluating: {topic}\n{'='*60}")
        try:
            result = run(topic, per_query=per_query, verbose=True)
        except Exception as e:
            print(f"  [ERROR] pipeline failed for '{topic}': {e}")
            result = {"topic": topic, "error": str(e), "iterations": []}
        all_results.append(result)

        safe_name = topic.replace(" ", "_")[:40]
        with open(f"{out_dir}/{safe_name}.json", "w") as f:
            json.dump(result, f, indent=2)

    report = _build_report(all_results)
    report_path = f"{out_dir}/eval_report.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"\nEval report written to {report_path}")
    return all_results


def _build_report(all_results) -> str:
    successful = [r for r in all_results if r.get("final_briefing")]
    failed = [r for r in all_results if not r.get("final_briefing")]

    rounds_per_topic = [len(r["iterations"]) for r in successful if r["iterations"]]
    passed_first_try = sum(
        1 for r in successful if r["iterations"] and r["iterations"][0]["critic_verdict"] == "pass"
    )
    final_grounding_rates = [
        r["final_grounding_rate"] for r in successful if r.get("final_grounding_rate") is not None
    ]
    agreements = [
        it["critic_embedding_agree"]
        for r in successful for it in r["iterations"]
        if it.get("critic_embedding_agree") is not None
    ]
    total_retries = sum(len(r.get("adaptive_retries", [])) for r in all_results)

    lines = [
        f"# Evaluation Report",
        f"Generated: {datetime.utcnow().isoformat()}",
        f"",
        f"## Summary",
        f"- Topics evaluated: {len(all_results)}",
        f"- Successful runs: {len(successful)} | Failed: {len(failed)}",
        f"- Avg critique rounds to pass/max-out: {mean(rounds_per_topic):.2f}" if rounds_per_topic else "- No rounds recorded",
        f"- Passed on first draft (no revision needed): {passed_first_try}/{len(successful)}",
        f"- Avg final grounding rate (embedding-based): {mean(final_grounding_rates):.3f}" if final_grounding_rates else "- No grounding rates recorded",
        f"- Critic/embedding agreement rate: {sum(agreements)/len(agreements):.3f} ({len(agreements)} checks)" if agreements else "- No agreement data",
        f"- Adaptive re-query triggers across all topics: {total_retries}",
        f"",
        f"## Per-topic results",
        f"",
        f"| Topic | Rounds | Final Verdict | Grounding Rate |",
        f"|---|---|---|---|",
    ]
    for r in successful:
        rounds = len(r["iterations"])
        final_verdict = r["iterations"][-1]["critic_verdict"] if r["iterations"] else "n/a"
        grounding = r.get("final_grounding_rate")
        grounding_str = f"{grounding:.3f}" if grounding is not None else "n/a"
        lines.append(f"| {r['topic']} | {rounds} | {final_verdict} | {grounding_str} |")

    if failed:
        lines.append("\n## Failed topics")
        for r in failed:
            lines.append(f"- {r['topic']}: {r.get('error', 'unknown error')}")

    return "\n".join(lines)


if __name__ == "__main__":
    run_eval()

import argparse
import json
import os
from orchestrator import run


def main():
    parser = argparse.ArgumentParser(description="ResearchScout: multi-agent technical research briefing")
    parser.add_argument("--topic", required=True, help="e.g. 'efficient LLM inference'")
    parser.add_argument("--per-query", type=int, default=3, help="results per query per source")
    parser.add_argument("--out", default=None, help="output markdown file path")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY in your environment before running.")

    result = run(args.topic, per_query=args.per_query)

    if result.get("error"):
        raise SystemExit(f"Failed: {result['error']}")

    out_path = args.out or f"briefing_{args.topic.replace(' ', '_')[:40]}.md"
    with open(out_path, "w") as f:
        f.write(f"# Research Briefing: {args.topic}\n\n")
        f.write(result["final_briefing"])
        f.write("\n\n---\n## Sources\n")
        for s in result["sources"]:
            f.write(f"- [{s['title']}]({s['url']}) ({s['kind']})\n")

    log_path = out_path.replace(".md", "_log.json")
    with open(log_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nBriefing saved to {out_path}")
    print(f"Critique log saved to {log_path}")


if __name__ == "__main__":
    main()

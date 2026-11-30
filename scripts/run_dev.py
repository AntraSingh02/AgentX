"""Run Anticipator on dev.jsonl, write traces and results/dev_metrics.json."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT_DIR = ROOT / "ps1-anticipatory-commerce"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KIT_DIR))

import evaluate  # noqa: E402
from anticipator.agent import Agent  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(KIT_DIR / "dev.jsonl"))
    ap.add_argument("--max-searches", type=int, default=6)
    ap.add_argument("--tau", type=float, default=0.83)
    ap.add_argument("--traces", default=str(ROOT / "results" / "traces"))
    ap.add_argument("--out", default=str(ROOT / "results" / "dev_metrics.json"))
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as fh:
        requests = [json.loads(line) for line in fh if line.strip()]

    class ConfiguredAgent(Agent):
        def __init__(self, tools):
            super().__init__(
                tools,
                max_searches=args.max_searches,
                tau=args.tau,
                trace_dir=Path(args.traces),
            )

    results, per_word = evaluate.run(ConfiguredAgent, requests)
    summary = evaluate.summarise(results)
    base_results, _ = evaluate.run(evaluate.BaselineAgent, requests)
    base_summary = evaluate.summarise(base_results)

    by_tag = {}
    tags = sorted({t for r in results for t in r["tags"]}) + ["plain"]
    for tag in tags:
        rows = [r for r in results if (tag in r["tags"]) or (tag == "plain" and not r["tags"])]
        if rows:
            by_tag[tag] = evaluate.summarise(rows)

    ms = sorted(per_word)
    payload = {
        "agent": summary,
        "baseline": base_summary,
        "by_tag": by_tag,
        "corrections_subset": by_tag.get("correction"),
        "late_constraint_subset": by_tag.get("late_constraint"),
        "code_mixed_subset": by_tag.get("code_mixed"),
        "latency_ms": {
            "mean": 1000 * sum(ms) / len(ms),
            "p95": 1000 * ms[int(0.95 * (len(ms) - 1))],
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Accuracy:      {summary['accuracy']:.3f} (baseline {base_summary['accuracy']:.3f})")
    print(f"Wrong commits: {summary['wrong_commits']} in {summary['requests_with_wrong_commit']} requests")
    print(f"Earliness:     {summary['early_words']:.2f} words ({summary['early_share']:.1%}, oracle {summary['oracle_share']:.1%})")
    print(f"Searches/req:  {summary['searches']:.2f} (wasted {summary['wasted']:.2f})")
    print(f"SCORE:         {summary['score']:.1f} (baseline {base_summary['score']:.1f})")
    print(f"Latency:       mean {payload['latency_ms']['mean']:.2f} ms/word, p95 {payload['latency_ms']['p95']:.2f} ms/word")


if __name__ == "__main__":
    main()

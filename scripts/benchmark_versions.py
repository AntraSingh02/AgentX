"""Controlled benchmark of Optimization Versions A, B, C, D on dev.jsonl."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT_DIR = ROOT / "ps1-anticipatory-commerce"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KIT_DIR))

import evaluate  # noqa: E402
from anticipator.agent import Agent  # noqa: E402


def run_version(name, requests, **kwargs):
    class VAgent(Agent):
        def __init__(self, tools):
            super().__init__(tools, **kwargs)

    results, per_word = evaluate.run(VAgent, requests)
    s = evaluate.summarise(results)
    ms = sorted(per_word)
    mean_ms = 1000 * statistics.mean(ms)
    p95_ms = 1000 * ms[int(0.95 * (len(ms) - 1))]
    print(
        f"{name:28s} | acc={s['accuracy']:.3f} | wrong={s['wrong_commits']:2d} | "
        f"early={s['early_words']:.2f} ({s['early_share']:.1%}) | "
        f"searches={s['searches']:.2f} (wasted={s['wasted']:.2f}) | "
        f"lat={mean_ms:.2f}/{p95_ms:.2f}ms | SCORE={s['score']:.1f}"
    )
    return s, mean_ms, p95_ms


def main():
    with open(KIT_DIR / "dev.jsonl", encoding="utf-8") as fh:
        all_reqs = [json.loads(line) for line in fh if line.strip()]

    for label, reqs in [("DEV-50 (--limit 50)", all_reqs[:50]), ("DEV-300 (full dev.jsonl)", all_reqs)]:
        print(f"\n=== {label} ===")
        run_version(
            "Version A (Baseline)",
            reqs,
            min_slots_to_search=2,
            sized_min_slots_to_search=2,
            enable_local_refinement=False,
            gate_scorer_inference=False,
        )
        run_version(
            "Version B (Slot threshold)",
            reqs,
            min_slots_to_search=3,
            sized_min_slots_to_search=4,
            enable_local_refinement=False,
            gate_scorer_inference=False,
        )
        run_version(
            "Version C (+Local refine)",
            reqs,
            min_slots_to_search=3,
            sized_min_slots_to_search=4,
            enable_local_refinement=True,
            gate_scorer_inference=False,
        )
        run_version(
            "Version D (+Scorer gate)",
            reqs,
            min_slots_to_search=3,
            sized_min_slots_to_search=4,
            enable_local_refinement=True,
            gate_scorer_inference=True,
        )


if __name__ == "__main__":
    main()

# Anticipator — AgentX Challenge 1 (Anticipatory Commerce)

Streaming shopping-intent agent for Techfest IIT Bombay 2026–27 (Rezolve).

## Setup & Run

Requires Python 3.9+ (standard library only for the agent; `pytest` for tests).

```bash
# Run official evaluation against baseline
python ps1-anticipatory-commerce/evaluate.py --agent anticipator/agent.py --log results/dev_results.jsonl

# Generate results/dev_metrics.json and per-request traces in results/traces/
python scripts/run_dev.py

# Inspect word-by-word state on any request
python -m anticipator.state "black running shoes size nine under two thousand"

# Run unit tests
python -m pytest -v
```

## Results on `dev.jsonl` (300 requests)

| Metric | Baseline | Anticipator |
|---|---:|---:|
| Accuracy | 0.527 | **0.997** |
| Wrong commits | 0 | **0** |
| Earliness (words saved) | 0.00 (0.0%) | **0.96 (7.0%)** |
| Searches / request | 1.53 | 3.12 |
| Latency (mean / p95) | 0.00 ms/word | **1.48 / 3.77 ms/word** |
| **Score** | **20.0** | **39.8** |

### Breakdown by Tag

| Subset | N | Accuracy | Wrong Commits | Earliness | Score |
|---|---:|---:|---:|---:|---:|
| `plain` | 177 | 1.000 | 0 | 8.9% | 41.3 |
| `late_constraint` | 50 | 1.000 | 0 | 5.5% | 38.6 |
| `correction` | 55 | 0.982 | 0 | 2.9% | 36.3 |
| `code_mixed` | 25 | 1.000 | 0 | 5.8% | 39.5 |
| `baseline` (overall) | 300 | 0.527 | 0 | 0.0% | 20.0 |

## Repository Structure

```
anticipator/
  normalise.py   # Token cleaning, number-word/k/Hindi-fraction parsing
  slots.py       # Catalogue-built gazetteers + incremental slot extractor
  state.py       # Incremental state, revision log, pending-cue & correction flags
  gate.py        # State-change-gated search with frozenset cache & search cap
  agent.py       # evaluate.py Agent implementation + final verifier
scripts/
  run_dev.py     # Generates results/dev_metrics.json and results/traces/
tests/
  test_phase1.py # Normaliser, slot extraction, code-mixed & pending-cue tests
  test_phase3.py # Correction, late-constraint, and zero-wrong-commit tests
docs/
  architecture.md
  abstract.md
  demo_script.md
```

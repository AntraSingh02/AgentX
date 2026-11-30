# Anticipator Search Efficiency Optimization Report

## 1. Diagnostic Audit: Why Searches Were Wasted

In `ps1-anticipatory-commerce/evaluate.py`, every `tools.search()` call increments `Tools.searches`, and wasted searches are defined as:

```python
wasted = max(0, searches - 1)
```

Auditing the pre-optimization baseline on the first 50 requests of `dev.jsonl` (`2.96` searches/request, `1.96` wasted/request; `144` in `observe()` + `4` in `finish()`) revealed five root causes:

1. **Premature 2-slot searches (25 calls, 0% commit rate):** `min_slots_to_search=2` triggered 25 searches when only 2 slots were filled; **0 of 25** narrowed the catalogue to 1 candidate.
2. **Premature 3-slot searches on sized categories (46 calls, 4.3% commit rate):** Sized categories (`running shoes`, `sandals`, `shirts`, etc.) require 4 attributes (`category`, `colour`, `brand`, `size`) to disambiguate, so 44 of 46 3-slot searches were immediately superseded by the 4th slot.
3. **Redundant searches after a unique candidate was found (6 calls):** When `len(cands) == 1` was already reached (e.g. `dev-0002`, `dev-0004`), a subsequent `max_price` constraint still triggered a fresh `tools.search()`.
4. **No local refinement of non-truncated pages:** When a prior `k=10` search returned `< 10` items (the complete matching subset for the looser filter state), adding/tightening constraints still called `tools.search()` instead of filtering the already-fetched page locally.
5. **Unnecessary per-word scorer inference (`1.18–1.25 ms/word`):** `CommitScorer.predict_proba()` was called on every token after `last_cands` was populated, even when `pending_cue`, `corrected_recently`, or `steps_since_change == 0` already vetoed committing.

---

## 2. Files Modified / Added

- **Modified:**
  - `anticipator/gate.py` — Added `is_monotone_refinement()`, `filter_candidates_locally()`, and non-truncated (`len(cands) < k`) local refinement with `invalidate_cache()` support.
  - `anticipator/agent.py` — Added category-aware slot thresholds (`min_slots_to_search=3` for non-sized categories, `sized_min_slots_to_search=4` for sized categories), early stop of `observe()` searches once `committed_id` is set, and scorer inference gating (`can_check_commit`).
- **Added:**
  - `scripts/benchmark_versions.py` — Controlled A/B/C/D evaluation harness.
  - `tests/test_optimization.py` — 15 regression tests covering caching, word order, corrections, incomplete/late constraints, and adversarial inputs.
  - `results/baseline_limit50.txt`, `results/baseline_full300.txt` — Preserved pre-optimization baselines.
  - `results/optimized_limit50.txt`, `results/optimized_full300.txt` — Post-optimization official `evaluate.py` outputs.

---

## 3. Technical Explanation of Each Optimization

1. **Category-Aware Search Thresholds (Version B):** Non-sized categories (`backpacks`, `caps`, `headphones`, `wallets`, `watches`) search at `>= 3` slots; sized categories wait until `>= 4` slots. Eliminates 2-slot and most 3-slot searches that cannot reach commit confidence.
2. **Correction-Aware Local Candidate Refinement (Version C):** When `tools.search(..., k=10)` returns `< 10` candidates, `SearchGate` stores `(last_complete_filters, last_complete_cands)`. Subsequent monotone filter additions/tightenings (`is_monotone_refinement`) filter `last_complete_cands` in memory without an extra `tools.search()` call. Any correction (`invalidate_cache()`) clears this state so stale results are never reused.
3. **Scorer Inference Gating (Version D):** `CommitScorer.predict_proba()` is invoked only when `committed_id is None`, `cands` is non-empty, and all safety vetoes (`not pending_cue`, `corrected_recently == 0`, `steps_since_change >= 1`, `filled_count >= 2`) pass.

---

## 4. Controlled Benchmark Comparison (Versions A–D)

### A. 50-Request Benchmark (`--limit 50`)

| Version | Accuracy | Wrong Commits | Earliness | Searches/Req | Wasted/Req | Mean / p95 Latency | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Baseline** | `1.000` | `0` | `1.00 (7.1%)` | `2.96` | `1.96` | `1.18 / 2.79 ms` | `40.4` |
| **B: Slot threshold** | `1.000` | `0` | `1.00 (7.1%)` | `1.66` | `0.66` | `0.68 / 2.55 ms` | `43.0` |
| **C: + Local refine** | `1.000` | `0` | `1.00 (7.1%)` | `1.08` | `0.08` | `0.66 / 2.38 ms` | `44.1` |
| **D: + Scorer gate (Final)** | **`1.000`** | **`0`** | **`1.00 (7.1%)`** | **`1.08`** | **`0.08`** | **`0.18 / 1.67 ms`** | **`44.1`** |

*(Official `evaluate.py --limit 50` output for Version D: `accuracy 1.000`, `wrong commits 0`, `earliness 1.00 (7.1%)`, `searches/request 1.08 (wasted 0.08)`, `latency 0.18 ms/word, p95 1.67 ms`, `SCORE 44.1`.)*

### B. Full 300-Request Dev Set (`dev.jsonl`)

| Version | Accuracy | Wrong Commits | Earliness | Searches/Req | Wasted/Req | Mean / p95 Latency | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Baseline** | `0.997` | `0` | `0.96 (7.0%)` | `3.12` | `2.12` | `1.22 / 2.99 ms` | `39.8` |
| **B: Slot threshold** | `0.997` | `0` | `0.93 (6.8%)` | `1.77` | `0.77` | `0.70 / 2.49 ms` | `42.4` |
| **C: + Local refine** | `0.997` | `0` | `0.93 (6.8%)` | `1.16` | `0.16` | `0.69 / 2.48 ms` | `43.6` |
| **D: + Scorer gate (Final)** | **`0.997`** | **`0`** | **`0.93 (6.8%)`** | **`1.16`** | **`0.16`** | **`0.16 / 1.63 ms`** | **`43.6`** |

---

## 5. Acceptance Criteria Verification

1. **Accuracy on 50-request benchmark:** `1.000` (100% — preserved).
2. **Wrong commits:** `0` on both 50-request and 300-request sets (preserved).
3. **Earliness:** `1.00` words (`7.1%`) on 50-request benchmark (preserved).
4. **Average latency:** `0.18 ms/word` on 50-request (`<= 1.09 ms/word` — 83% faster).
5. **p95 latency:** `1.67 ms` on 50-request (`<= 2.27 ms` — 26% faster).
6. **Wasted searches:** Reduced from `1.96` to **`0.08` per request** on 50-request (**95.9% reduction**, well below the `0.5` target) and from `2.12` to **`0.16` per request** on full 300-request (**92.5% reduction**).
7. **Competition Score:** Improved from `40.4` to **`44.1`** (+3.7 pts) on 50-request and from `39.8` to **`43.6`** (+3.8 pts) on 300-request.
8. **Regression tests:** All **31/31** `pytest` tests (`test_phase1.py`, `test_phase3.py`, `test_optimization.py`) pass.

## 6. Remaining Limitations

- If a `k=10` search returns all 10 items (truncated), local refinement cannot be used and a follow-up `tools.search()` is still issued when more filters arrive.
- On the full 300-request set, skipping 3-slot searches on sized categories trades `0.03` words of mean earliness (`0.96 -> 0.93`) for a `1.96` reduction in wasted searches, yielding a `+3.8` net score gain.

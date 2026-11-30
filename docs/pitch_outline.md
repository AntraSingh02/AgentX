# Anticipator — Finals Pitch Outline (10 min + 5 min Q&A)

## 1. Problem & Motivation (1.5 min)
- Shopping assistants wait for the full query before searching, adding latency on every interaction.
- Human sales assistants anticipate intent mid-sentence while staying safe against mid-sentence changes of mind.
- Objective: **as early as possible, never wrong** (wrong commits carry `-1.0` penalty vs `+0.6` max earliness reward).

## 2. System Architecture (2.5 min)
- Pure-Python streaming pipeline: `normalise.py` → `slots.py` → `state.py` → `gate.py` → `scorer.py` → `agent.py`.
- **Catalogue-grounded vocabularies:** Categories, colours, brands, and sizes are loaded from `catalogue.csv` at startup—zero overfitting to dev strings.
- **Safety-first commit policy:** Isotonic-calibrated LogisticRegression (`τ = 0.83` via 5-fold GroupKFold CV) + hard vetoes (`pending_cue`, `corrected_recently`, `steps_since_change >= 1`).

## 3. Corrections, Late Constraints & Code-Mixing (2.0 min)
- **Corrections:** `oops`, `sorry`, `no, change that to`, `actually, make it`, `I mean` overwrite the slot, log history, invalidate the search cache, and hold commits.
- **Late constraints:** `also`, `and`, `from <brand>` tighten filters; incomplete cues (`under two`, `size`) set `pending_cue=True`.
- **Hindi–English & Indian numbers:** Handles `kaala`, `tak`, `saadhe teen hazaar`, `0.8k`, `forty five hundred`, `30 waist`, `das number`.

## 4. Benchmark Results & Live Demo (2.5 min)
- **Overall (300 dev requests):** Score **39.8** vs baseline **20.0**; accuracy **0.997** (baseline 0.527); **0 wrong commits**; **0.96** words saved (**7.0%**); **1.48 ms/word**.
- **Subsets:** `plain` 41.3, `late_constraint` 38.6 (`1.000` acc), `code_mixed` 39.5 (`1.000` acc), `correction` 36.3 (`0.982` acc, `0` wrong).
- Live run of `python demo/voice.py` and `evaluate.py`.

## 5. Feasibility, Cost & Scale (1.5 min)
- **₹0 per request** (no LLM at inference), **<4 ms p95** per word on CPU.
- Scales to millions of SKUs via inverted-index / attribute-filtered search with `frozenset` state caching.

---

## Expected Jury Q&A (5 min)
1. **Why zero wrong commits?** One wrong commit (`-1.0`) erases ~15 early commits. Our `GroupKFold` CV selected `τ = 0.80 + 0.03` safety margin, paired with `pending_cue` and a 1-token settle window.
2. **How do corrections work without losing state?** `State.history` tracks each slot's revisions; correction cues arm replacement of the matching slot type, invalidate the search cache, and enforce a 2-token cooldown.
3. **Why no LLM at inference?** Determinism, `1.48 ms/word` latency, `₹0` cost, and `0.997` accuracy on structured catalogue slots; an optional LLM fallback can sit behind `finish()` for out-of-lexicon queries.
4. **How does it scale to 1M+ SKUs?** `SearchGate` only fires on state changes (avg 3.12 searches/request) and queries structured exact filters + token overlap, which maps directly to Elasticsearch/OpenSearch/Algolia.
5. **What are the failure modes?** Heavy sarcasm or unseen multi-word slang outside the catalogue/synonym map; `finish()` mitigates this with progressive filter backoff and full-text keyword ranking.

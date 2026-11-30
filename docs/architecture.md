# Anticipator — 1-Page Architecture Note

## Pipeline Overview

```
token stream ─► Normaliser ─► Slot Extractor ─► Dialogue State
(word by word)  (lowercase,   (vocab built      (slots, revision log,
                 numerals,     from catalogue;   pending-cue flag,
                 Hindi→EN)     size/price cues)  settle counter)
                                                      │
                                                      ▼
                     Final Verifier ◄── Commit Gate ◄── Search Gate + Cache
                     (full request)     (1 candidate,   (state changed,
                                         settled,        budget ≤ max_searches)
                                         no pending cue)
```

## Components

| Component | Purpose | Key Design Choice |
|---|---|---|
| `normalise.py` | Clean tokens, parse numbers & Hindi | Handles `2k`, `0.8k`, `forty five hundred`, `one thousand five hundred`, `saadhe teen hazaar`, and Hindi colour/category lexicons. |
| `slots.py` | Extract 5 filter slots incrementally | Gazetteers built from `catalogue.csv` at load time (no dev memorisation), plus compact synonym & post-position size/price rules (`30 waist`, `das number`, `2000 tak`). |
| `state.py` | Track slots, revisions & safety flags | Maintains `history`, `pending_cue`, `correction_armed`, `corrected_recently`, and `steps_since_change`. |
| `gate.py` | Control `tools.search()` calls | Fires only on changed filter states with `category` + ≥2 slots; caches by `frozenset(filters)` and caps searches (`max_searches=6`). |
| `scorer.py` | Calibrated commit probability | Isotonic-calibrated LogisticRegression trained with 5-fold GroupKFold CV (`tau=0.83`, lowest 0-wrong OOF threshold + 0.03 margin). |
| `agent.py` | Commit policy & final verification | Commits when `P >= 0.83`, `pending_cue == False`, `corrected_recently == 0`, and `steps_since_change >= 1`. `finish()` re-verifies on full request with progressive backoff. |

## Corrections, Late Constraints, and Zero Wrong Commits

- **Mid-request corrections** (`oops`, `sorry`, `no, change that to`, `actually, make it`, `I mean`, `—`): Arm `correction_armed`, replace the target slot in `State`, log the revision, invalidate the search cache, and hold commits for 2 tokens (`corrected_recently`).
- **Late constraints** (`also`, `and`, `with`, `in <colour>`, `from <brand>`): Narrow active filters; `pending_cue` blocks commits while a cue or number prefix (`under two`) is incomplete.
- **Zero wrong commits:** Requiring `len(cands) == 1` (unique catalogue match) plus a 1-token settle window (`steps_since_change >= 1`) prevents committing right before an immediate `"no, ..."` or `"actually, ..."` pivot.

## Performance, Cost, and Limitations

- **Dev results (300 requests):** Score **39.8** vs baseline **20.0**; accuracy **0.997** (baseline 0.527); **0 wrong commits**; **0.96** words saved (**7.0%**); **3.12** searches/request; **1.48 ms/word** mean (**3.77 ms** p95); **₹0** inference cost (zero LLM calls).
- **Limitations:** Relies on a compact Hindi–English lexicon for code-mixed inputs and a 1-token settle window that trades ~1 word of theoretical oracle earliness for guaranteed zero wrong commits.

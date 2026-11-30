# 3-Minute Demo Video Script & Shot List

**Setup:** Terminal with large font (18–20pt) in `C:\Users\Antra Singh\Desktop\AgentX`. Clear screen before recording. Keep total runtime ≤ 3:00.

---

### 0:00–0:20 — Problem & Concept (20s)
- **On screen:** Show `README.md` or title slide/terminal banner.
- **Narration:** "Current shopping assistants wait for the full query before searching. In Anticipatory Commerce, requests arrive one word at a time—like a good salesperson already walking to the shelf. Our agent, Anticipator, predicts filters incrementally, searches early, and commits as soon as it is safe, with zero wrong commits."

### 0:20–1:20 — Live Word-by-Word Run (60s)
- **Command:**
  ```powershell
  python -m anticipator.state "hi, I want Loomsy navy blue casual sneakers within forty five hundred, size 7 if you have it"
  ```
- **On screen:** Point out each word updating `filters` (`Loomsy` → `navy` → `sneakers` → `4500` → `size 7`), and `pending=True` after `within` / `forty` / `size`, flipping to `pending=False` once the value completes.
- **Narration:** "Watch the token stream word by word. As soon as `Loomsy`, `navy`, and `sneakers` arrive, slots fill in real time. Notice `pending=True` on incomplete cues like `within` and `size`, blocking risky premature commits until the full constraint arrives."

### 1:20–2:00 — Correction & Late Constraint (40s)
- **Commands:**
  ```powershell
  python -m anticipator.state "hey, do you have any black oops, grey size M hooded sweatshirt by Urbanyx, for under 1.1k"
  python -m anticipator.state "mujhe like kaala Urbanyx jacket budget saadhe teen hazaar, M size milega?"
  ```
- **On screen:** Highlight `black` being overwritten by `grey` after `oops,`, and Hindi code-mixed `kaala` → `black`, `saadhe teen hazaar` → `3500`.
- **Narration:** "Shoppers also change their minds mid-sentence. Here `black` is replaced by `grey` after `oops,`, resetting the search cache and holding the commit. It also handles Hindi–English code-mixing like `kaala` and `saadhe teen hazaar` natively."

### 2:00–2:40 — Benchmark Results vs Baseline (40s)
- **Command:**
  ```powershell
  python ps1-anticipatory-commerce/evaluate.py --agent anticipator/agent.py
  ```
- **On screen:** Show the full `evaluate.py` table: `accuracy 0.997 (baseline 0.527)`, `wrong commits 0`, `earliness 0.97 words (7.2%)`, `SCORE 39.9 (baseline 20.0)`, and `0.11 ms/word`.
- **Narration:** "On the 300-request dev set, Anticipator jumps from the baseline's 52.7% accuracy to 99.7%, cuts wrong commits to zero, saves nearly a full word on average, and nearly doubles the overall score from 20.0 to 39.8—including 100% accuracy on late constraints and code-mixed queries."

### 2:40–3:00 — Architecture, Cost & Next Steps (20s)
- **On screen:** Show `docs/architecture.md` diagram briefly.
- **Narration:** "The entire pipeline runs in Python with an isotonic-calibrated commit scorer and no LLM at inference—1.48 milliseconds per word and ₹0 per request. Next, we plan to add a live speech-to-text demo. Thank you."

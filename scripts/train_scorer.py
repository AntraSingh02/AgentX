"""Train and 5-fold GroupKFold CV-evaluate the calibrated commit scorer (Phase 2B)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
KIT_DIR = ROOT / "ps1-anticipatory-commerce"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(KIT_DIR))

import search as cat_search  # noqa: E402
from anticipator.scorer import MODEL_PATH, extract_features  # noqa: E402
from anticipator.slots import SlotExtractor  # noqa: E402
from anticipator.state import State  # noqa: E402


def build_dataset(requests):
    extractor = SlotExtractor()
    X, y, groups, meta = [], [], [], []
    for req in requests:
        st = State(extractor)
        cache = {}
        for idx, word in enumerate(req["words"], 1):
            st.update(word)
            filters = st.filters()
            if "category" not in filters or st.filled_count() < 2:
                continue
            key = frozenset(filters.items())
            if key not in cache:
                cache[key] = cat_search.search(query="", filters=filters, k=10)
            cands = cache[key]
            if not cands:
                continue
            feats = extract_features(st, cands)
            label = 1 if cands[0]["product_id"] == req["target"] else 0
            X.append(feats)
            y.append(label)
            groups.append(req["id"])
            meta.append({
                "id": req["id"],
                "step": idx,
                "n_words": len(req["words"]),
                "pending": st.pending_cue,
                "corrected_recently": st.corrected_recently,
                "steps_since_change": st.steps_since_change,
                "n_cands": len(cands),
                "label": label,
            })
    return np.array(X), np.array(y), np.array(groups), meta


def make_model():
    base = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def main():
    with open(KIT_DIR / "dev.jsonl", encoding="utf-8") as fh:
        requests = [json.loads(line) for line in fh if line.strip()]

    X, y, groups, meta = build_dataset(requests)
    print(f"Dataset: {len(X)} prefix rows across {len(requests)} requests (pos rate {y.mean():.3f})")

    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(X))
    for train_idx, val_idx in gkf.split(X, y, groups):
        clf = make_model()
        clf.fit(X[train_idx], y[train_idx])
        oof_probs[val_idx] = clf.predict_proba(X[val_idx])[:, 1]

    # Sweep TAU on out-of-fold predictions (with safety vetoes)
    taus = [0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.98, 0.99]
    print("\n5-fold GroupKFold OOF trade-off (with pending/settle vetoes):")
    print("  TAU   | wrong_commits | early_commits | mean_words_saved")
    best_tau = 0.99
    found_zero = False
    for tau in taus:
        committed_reqs = {}
        for i, m in enumerate(meta):
            rid = m["id"]
            if rid in committed_reqs:
                continue
            if (
                oof_probs[i] >= tau
                and not m["pending"]
                and m["corrected_recently"] == 0
                and m["steps_since_change"] >= 1
            ):
                committed_reqs[rid] = (m["label"], m["n_words"] - m["step"])
        wrong = sum(1 for lbl, _ in committed_reqs.values() if lbl == 0)
        early = sum(w for lbl, w in committed_reqs.values() if lbl == 1) / len(requests)
        print(f"  {tau:.2f}  | {wrong:13d} | {len(committed_reqs):13d} | {early:16.2f}")
        if wrong == 0 and not found_zero:
            best_tau = min(0.99, round(tau + 0.03, 2))
            found_zero = True

    print(f"\nSelected TAU (lowest 0-wrong OOF + 0.03 margin): {best_tau:.2f}")

    # Fit final model on all dev prefixes and save
    final_clf = make_model()
    final_clf.fit(X, y)
    with open(MODEL_PATH, "wb") as fh:
        pickle.dump(final_clf, fh)
    print(f"Saved calibrated scorer to {MODEL_PATH}")


if __name__ == "__main__":
    main()

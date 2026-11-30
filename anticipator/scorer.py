"""Calibrated commit scorer (Phase 2B) with feature extraction."""
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

from anticipator.state import State

MODEL_PATH = Path(__file__).with_name("scorer_model.pkl")
SLOT_NAMES = ("category", "colour", "size", "brand", "max_price")


def _candidate_score(cand: Dict[str, Any], filters: Dict[str, Any]) -> float:
    """Simple deterministic score: matched slots + closeness of price to max_price."""
    matched = sum(1 for k in ("category", "colour", "size", "brand") if k in filters and str(cand.get(k, "")).lower() == str(filters[k]).lower())
    price = float(cand.get("price", 0))
    if "max_price" in filters and filters["max_price"] > 0:
        max_p = float(filters["max_price"])
        if price <= max_p:
            matched += 1.0 + 0.1 * (1.0 - (max_p - price) / max(max_p, 1.0))
    else:
        matched += 0.1 / (1.0 + price / 1000.0)
    return matched


def extract_features(state: State, cands: List[Dict[str, Any]]) -> List[float]:
    """Extract fixed-length feature vector for the current prefix state and candidates."""
    filters = state.filters()
    n_cands = len(cands)
    if n_cands == 0:
        s1, s2 = 0.0, 0.0
    elif n_cands == 1:
        s1 = _candidate_score(cands[0], filters)
        s2 = 0.0
    else:
        scores = sorted((_candidate_score(c, filters) for c in cands), reverse=True)
        s1, s2 = scores[0], scores[1]
    margin = s1 - s2

    slots_filled = float(state.filled_count())
    one_hot = [1.0 if k in filters else 0.0 for k in SLOT_NAMES]
    pending = 1.0 if state.pending_cue else 0.0
    corrected = 1.0 if state.corrected else 0.0
    rel_pos = min(1.0, len(state.tokens) / 20.0)

    return [
        float(n_cands),
        1.0 if n_cands == 1 else 0.0,
        margin,
        slots_filled,
        *one_hot,
        pending,
        corrected,
        float(state.steps_since_change),
        rel_pos,
    ]


class CommitScorer:
    """Wrapper around a calibrated sklearn classifier."""

    def __init__(self, model_path: Optional[Path] = None):
        path = Path(model_path) if model_path else MODEL_PATH
        self.model = None
        if path.exists():
            with open(path, "rb") as fh:
                self.model = pickle.load(fh)

    def available(self) -> bool:
        return self.model is not None

    def predict_proba(self, features: List[float]) -> float:
        if self.model is None:
            return 1.0 if features[1] == 1.0 else 0.0
        return float(self.model.predict_proba([features])[0][1])

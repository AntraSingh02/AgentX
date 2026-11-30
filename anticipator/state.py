"""Incremental dialogue state with revision log, pending-cue guard, and CLI."""
import argparse
from typing import Any, Dict, List, Optional, Tuple

from .normalise import EN_ONES, EN_TENS, HINDI_FRACTIONS, HINDI_NUMBERS, clean_token, parse_number_phrase
from .slots import CatalogueVocab, MAX_PRICE_CUES, MIN_PRICE_CUES, SIZE_CUES, SlotExtractor

SLOT_KEYS = ("category", "colour", "size", "brand", "max_price", "min_price")

PENDING_SINGLE_TOKENS = (
    MAX_PRICE_CUES
    | MIN_PRICE_CUES
    | SIZE_CUES
    | {
        "less", "more", "not", "up", "to", "than", "at", "least", "between",
        "no", "wait", "oops", "sorry", "actually", "instead", "mean", "meant", "rather",
        "make", "change", "that", "it", "i", "only",
        "nahi", "matlab", "also", "and", "aur", "with", "by", "from", "in",
        "extra", "double", "running", "track", "casual", "hooded", "navy",
        "kesar", "rs", "inr",
    }
    | set(EN_TENS.keys())
    | set(HINDI_FRACTIONS.keys())
    | set(HINDI_NUMBERS.keys())
)

CORRECTION_CUES = {
    "no", "oops", "sorry", "actually", "instead", "rather", "nahi", "matlab",
}

CORRECTION_BIGRAMS = {
    ("no", "wait"),
    ("make", "that"),
    ("change", "to"),
    ("i", "mean"),
    ("i", "meant"),
    ("not", "that"),
}


class State:
    """Maintains incremental slot state, revision history, and commit-safety flags."""

    def __init__(self, extractor: Optional[SlotExtractor] = None):
        self.extractor = extractor or SlotExtractor()
        self.reset()

    def reset(self) -> None:
        self.slots: Dict[str, Any] = {}
        self.history: List[Tuple[int, str, Any, Any, str]] = []
        self.tokens: List[str] = []
        self.raw_tokens: List[str] = []
        self.pending_cue: bool = False
        self.corrected: bool = False
        self.corrected_recently: int = 0
        self.correction_armed: bool = False
        self.steps_since_change: int = 0
        self.last_updated_slot: Optional[str] = None

    def update(self, raw_token: str) -> bool:
        """Consume one token; return True if filters() changed."""
        self.raw_tokens.append(raw_token)
        tok = clean_token(raw_token)
        self.tokens.append(tok)
        idx = len(self.tokens) - 1

        if self.corrected_recently > 0:
            self.corrected_recently -= 1

        # Arm correction if a correction cue was just seen
        if tok in CORRECTION_CUES or "—" in raw_token:
            self.correction_armed = True
        elif len(self.tokens) >= 2 and (self.tokens[-2], tok) in CORRECTION_BIGRAMS:
            self.correction_armed = True

        before_filters = dict(self.slots)
        updates = self.extractor.extract_at_tail(self.tokens, self.raw_tokens)

        # If correction is armed right after a size slot, allow bare size number (e.g. "size eight actually six")
        if self.correction_armed and self.last_updated_slot == "size" and not any(s == "size" for s, _ in updates):
            from .normalise import SIZE_WORD_MAP
            if tok in SIZE_WORD_MAP and SIZE_WORD_MAP[tok] in self.extractor.vocab.sizes:
                updates.append(("size", SIZE_WORD_MAP[tok]))

        # Handle post-position Hindi price cue: "<number> tak"
        if tok == "tak" and len(self.tokens) >= 2:
            parsed = parse_number_phrase(self.tokens[:-1])
            if parsed is not None:
                updates.append(("max_price", parsed[0]))

        for slot, val in updates:
            old_val = self.slots.get(slot)
            self.last_updated_slot = slot
            if old_val != val:
                reason = "correction" if (old_val is not None or self.correction_armed) else "extract"
                if old_val is not None:
                    self.corrected = True
                    self.corrected_recently = 2
                elif self.correction_armed:
                    self.corrected = True
                    self.corrected_recently = 2
                    self.correction_armed = False
                self.slots[slot] = val
                self.history.append((idx, slot, old_val, val, reason))
            elif self.correction_armed:
                self.correction_armed = False

        # Update pending_cue
        self.pending_cue = self._is_pending(raw_token, tok)

        changed = self.slots != before_filters
        if changed or updates:
            self.steps_since_change = 0
        else:
            self.steps_since_change += 1
        return changed

    def _is_pending(self, raw_token: str, tok: str) -> bool:
        if not tok:
            return True
        if raw_token.rstrip().endswith(("—", ",")) and tok in CORRECTION_CUES:
            return True
        if tok in PENDING_SINGLE_TOKENS:
            return True
        if tok in EN_ONES and not (len(self.tokens) >= 2 and self.tokens[-2] in SIZE_CUES):
            return True
        if self.correction_armed:
            return True
        return False

    def filters(self) -> Dict[str, Any]:
        """Return active non-None filters compatible with search.search()."""
        return {k: v for k, v in self.slots.items() if v is not None}

    def filled_count(self) -> int:
        return len(self.slots)


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect word-by-word State updates.")
    ap.add_argument("text", help="Shopping request text")
    args = ap.parse_args()

    state = State()
    for i, word in enumerate(args.text.split(), 1):
        changed = state.update(word)
        print(
            f"[{i:2d}] {word:15s} | changed={str(changed):5s} | "
            f"pending={str(state.pending_cue):5s} | filters={state.filters()}"
        )


if __name__ == "__main__":
    main()

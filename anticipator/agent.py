"""Anticipator streaming shopping agent compatible with evaluate.py."""
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from anticipator.gate import SearchGate  # noqa: E402
from anticipator.scorer import CommitScorer, extract_features  # noqa: E402
from anticipator.slots import SlotExtractor  # noqa: E402
from anticipator.state import State  # noqa: E402


class Agent:
    """Streaming anticipatory commerce agent (calibrated scorer + safety gate)."""

    def __init__(
        self,
        tools: Any,
        max_searches: int = 6,
        min_slots_to_search: int = 2,
        min_slots_to_commit: int = 2,
        tau: float = 0.83,
        trace_dir: Optional[Path] = None,
    ):
        self.tools = tools
        self.max_searches = max_searches
        self.min_slots_to_search = min_slots_to_search
        self.min_slots_to_commit = min_slots_to_commit
        self.tau = tau
        self.trace_dir = Path(trace_dir) if trace_dir else None

        self.extractor = SlotExtractor()
        self.state = State(self.extractor)
        self.gate = SearchGate(max_searches=max_searches)
        self.scorer = CommitScorer()

        self.request_id: str = ""
        self.committed_id: Optional[str] = None
        self.commit_index: Optional[int] = None
        self.last_cands: Optional[List[Dict[str, Any]]] = None
        self.trace_events: List[Dict[str, Any]] = []

    def start(self, request_id: str) -> None:
        self.request_id = request_id
        self.state.reset()
        self.gate.reset()
        self.committed_id = None
        self.commit_index = None
        self.last_cands = None
        self.trace_events = []

    def observe(self, word: str) -> Optional[Dict[str, Any]]:
        changed = self.state.update(word)
        if changed and self.state.correction_armed:
            self.gate.invalidate_cache()
        if changed:
            self.last_cands = None

        filters = self.state.filters()

        # Only trigger early search once enough slots are filled and no cue is half-typed
        if (
            changed
            and "category" in filters
            and self.state.filled_count() >= self.min_slots_to_search
            and not self.state.pending_cue
            and self.state.corrected_recently == 0
        ):
            self.last_cands = self.gate.search_if_needed(self.tools, filters, query="", k=10)
        elif (
            self.last_cands is None
            and "category" in filters
            and self.state.filled_count() >= self.min_slots_to_search
            and not self.state.pending_cue
            and self.state.corrected_recently == 0
        ):
            self.last_cands = self.gate.search_if_needed(self.tools, filters, query="", k=10)

        cands = self.last_cands
        out: Dict[str, Any] = {"filters": filters}
        conf = 0.0
        if cands:
            conf = self.scorer.predict_proba(extract_features(self.state, cands))
            out["confidence"] = round(conf, 4)

        should_commit = (
            self.committed_id is None
            and cands is not None
            and len(cands) >= 1
            and conf >= self.tau
            and not self.state.pending_cue
            and self.state.corrected_recently == 0
            and self.state.steps_since_change >= 1
            and self.state.filled_count() >= self.min_slots_to_commit
        )

        if should_commit:
            self.committed_id = cands[0]["product_id"]
            self.commit_index = len(self.state.tokens)
            out["commit"] = self.committed_id

        if self.trace_dir is not None:
            self.trace_events.append(
                {
                    "step": len(self.state.tokens),
                    "word": word,
                    "filters": filters,
                    "pending_cue": self.state.pending_cue,
                    "n_candidates": len(cands) if cands is not None else None,
                    "commit": out.get("commit"),
                }
            )

        return out

    def finish(self) -> Optional[str]:
        filters = self.state.filters()
        query = " ".join(self.state.tokens)

        # Final verification against full request
        cands = self.gate.search_if_needed(self.tools, filters, query=query, k=1, force=True)
        if not cands:
            # Progressive backoff if exact filters over-constrained
            for drop in ("max_price", "min_price", "size", "brand", "colour", "category"):
                if drop in filters:
                    relaxed = dict(filters)
                    relaxed.pop(drop, None)
                    cands = self.gate.search_if_needed(self.tools, relaxed, query=query, k=1, force=True)
                    if cands:
                        break
        if not cands:
            cands = self.tools.search(query=query, filters={}, k=1)

        final_id = cands[0]["product_id"] if cands else self.committed_id

        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            trace = {
                "request_id": self.request_id,
                "words": self.state.raw_tokens,
                "final_filters": filters,
                "searches": self.gate.searches_used,
                "commit_index": self.commit_index,
                "committed_id": self.committed_id,
                "final_id": final_id,
                "events": self.trace_events,
            }
            (self.trace_dir / f"{self.request_id}.json").write_text(
                json.dumps(trace, indent=2), encoding="utf-8"
            )

        return final_id

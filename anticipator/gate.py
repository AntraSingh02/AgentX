"""Search gate with state-change detection, caching, local refinement, and search budget cap."""
from typing import Any, Dict, FrozenSet, List, Optional, Tuple


def freeze_filters(filters: Dict[str, Any]) -> FrozenSet[Tuple[str, Any]]:
    return frozenset(filters.items())


def is_monotone_refinement(
    prev_filters: Dict[str, Any], new_filters: Dict[str, Any]
) -> bool:
    """Return True if new_filters only adds or tightens constraints relative to prev_filters."""
    for k, old_v in prev_filters.items():
        if k not in new_filters:
            return False
        new_v = new_filters[k]
        if k == "max_price":
            if new_v > old_v:
                return False
        elif k == "min_price":
            if new_v < old_v:
                return False
        elif new_v != old_v:
            return False
    return True


def filter_candidates_locally(
    cands: List[Dict[str, Any]], filters: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Filter an already-fetched, non-truncated candidate list against updated filters."""
    out = []
    for p in cands:
        ok = True
        for k in ("category", "colour", "size", "brand"):
            if k in filters and str(p.get(k, "")).lower() != str(filters[k]).lower():
                ok = False
                break
        if not ok:
            continue
        if "max_price" in filters and int(p["price"]) > filters["max_price"]:
            continue
        if "min_price" in filters and int(p["price"]) < filters["min_price"]:
            continue
        out.append(p)
    return out


class SearchGate:
    """Controls when to call tools.search(), caches by frozen filter state, and enforces max_searches."""

    def __init__(self, max_searches: int = 6, enable_local_refinement: bool = True):
        self.max_searches = max_searches
        self.enable_local_refinement = enable_local_refinement
        self.reset()

    def reset(self) -> None:
        self.cache: Dict[FrozenSet[Tuple[str, Any]], List[Dict[str, Any]]] = {}
        self.searches_used: int = 0
        self.last_searched_key: Optional[FrozenSet[Tuple[str, Any]]] = None
        self.last_complete_filters: Optional[Dict[str, Any]] = None
        self.last_complete_cands: Optional[List[Dict[str, Any]]] = None

    def invalidate_cache(self) -> None:
        self.last_searched_key = None
        self.last_complete_filters = None
        self.last_complete_cands = None

    def search_if_needed(
        self,
        tools: Any,
        filters: Dict[str, Any],
        query: str = "",
        k: int = 10,
        force: bool = False,
    ) -> Optional[List[Dict[str, Any]]]:
        """Run or return cached/locally-refined search results if filters changed and budget allows."""
        if not filters:
            return None
        key = freeze_filters(filters)
        if key in self.cache:
            self.last_searched_key = key
            return self.cache[key]

        # If we have a complete (non-truncated, < k) result from a looser filter set,
        # refine locally without burning an extra search call.
        if (
            self.enable_local_refinement
            and self.last_complete_cands is not None
            and self.last_complete_filters is not None
            and is_monotone_refinement(self.last_complete_filters, filters)
        ):
            refined = filter_candidates_locally(self.last_complete_cands, filters)
            self.cache[key] = refined
            self.last_searched_key = key
            self.last_complete_filters = dict(filters)
            self.last_complete_cands = refined
            return refined

        if not force and key == self.last_searched_key:
            return None
        if not force and self.searches_used >= self.max_searches:
            return None

        cands = tools.search(query=query, filters=filters, k=k)
        self.searches_used += 1
        self.cache[key] = cands
        self.last_searched_key = key
        if len(cands) < k:
            self.last_complete_filters = dict(filters)
            self.last_complete_cands = cands
        else:
            self.last_complete_filters = None
            self.last_complete_cands = None
        return cands

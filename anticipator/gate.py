"""Search gate with state-change detection, caching, and search budget cap."""
from typing import Any, Dict, FrozenSet, List, Optional, Tuple


def freeze_filters(filters: Dict[str, Any]) -> FrozenSet[Tuple[str, Any]]:
    return frozenset(filters.items())


class SearchGate:
    """Controls when to call tools.search(), caches by frozen filter state, and enforces max_searches."""

    def __init__(self, max_searches: int = 6):
        self.max_searches = max_searches
        self.reset()

    def reset(self) -> None:
        self.cache: Dict[FrozenSet[Tuple[str, Any]], List[Dict[str, Any]]] = {}
        self.searches_used: int = 0
        self.last_searched_key: Optional[FrozenSet[Tuple[str, Any]]] = None

    def invalidate_cache(self) -> None:
        self.last_searched_key = None

    def search_if_needed(
        self,
        tools: Any,
        filters: Dict[str, Any],
        query: str = "",
        k: int = 10,
        force: bool = False,
    ) -> Optional[List[Dict[str, Any]]]:
        """Run or return cached search results if filters changed and budget allows."""
        if not filters:
            return None
        key = freeze_filters(filters)
        if key in self.cache:
            self.last_searched_key = key
            return self.cache[key]
        if not force and key == self.last_searched_key:
            return None
        if not force and self.searches_used >= self.max_searches:
            return None

        cands = tools.search(query=query, filters=filters, k=k)
        self.searches_used += 1
        self.cache[key] = cands
        self.last_searched_key = key
        return cands

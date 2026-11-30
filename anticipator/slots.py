"""Catalogue-driven vocabulary and incremental slot extraction."""
import csv
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .normalise import (
    HINDI_CATEGORIES,
    HINDI_COLOURS,
    MULTIWORD_SIZES,
    SIZE_WORD_MAP,
    clean_token,
    parse_number_phrase,
)

DEFAULT_CATALOGUE = Path(__file__).resolve().parent.parent / "ps1-anticipatory-commerce" / "catalogue.csv"

CATEGORY_SYNONYMS: Dict[str, str] = {
    "slide": "sandals",
    "slides": "sandals",
    "floater": "sandals",
    "floaters": "sandals",
    "sandal": "sandals",
    "chappal": "sandals",
    "runner": "running shoes",
    "runners": "running shoes",
    "running shoe": "running shoes",
    "running sneaker": "running shoes",
    "running sneakers": "running shoes",
    "jogging shoe": "running shoes",
    "jogging shoes": "running shoes",
    "sneaker": "sneakers",
    "casual shoe": "sneakers",
    "casual shoes": "sneakers",
    "hoodie": "hoodies",
    "sweatshirt": "hoodies",
    "sweatshirts": "hoodies",
    "hooded sweatshirt": "hoodies",
    "hooded sweatshirts": "hoodies",
    "tshirt": "t-shirts",
    "tshirts": "t-shirts",
    "t-shirt": "t-shirts",
    "t shirt": "t-shirts",
    "t shirts": "t-shirts",
    "tee": "t-shirts",
    "tees": "t-shirts",
    "trackpant": "track pants",
    "trackpants": "track pants",
    "track pant": "track pants",
    "jogger": "track pants",
    "joggers": "track pants",
    "backpack": "backpacks",
    "bag pack": "backpacks",
    "bagpack": "backpacks",
    "rucksack": "backpacks",
    "watch": "watches",
    "wristwatch": "watches",
    "wallet": "wallets",
    "headphone": "headphones",
    "earphone": "headphones",
    "earphones": "headphones",
    "headset": "headphones",
    "cap": "caps",
    "dress": "dresses",
    "jacket": "jackets",
    "jean": "jeans",
    "denim": "jeans",
    "denims": "jeans",
    "kurta": "kurtas",
    "kurti": "kurtas",
    "shirt": "shirts",
}

COLOUR_SYNONYMS: Dict[str, str] = {
    "navy blue": "navy",
    "dark blue": "navy",
    "olive green": "olive",
    "gray": "grey",
    "golden": "gold",
}

MAX_PRICE_CUES: Set[str] = {
    "under", "below", "upto", "within", "max", "budget", "tak",
}

MAX_PRICE_PHRASES: Set[Tuple[str, ...]] = {
    ("less", "than"),
    ("not", "more", "than"),
    ("up", "to"),
    ("se", "kam"),
    ("ke", "andar"),
    ("ke", "niche"),
}

MIN_PRICE_CUES: Set[str] = {
    "above", "over", "min",
}

MIN_PRICE_PHRASES: Set[Tuple[str, ...]] = {
    ("at", "least"),
    ("more", "than"),
    ("se", "zyada"),
}

SIZE_CUES: Set[str] = {"size", "uk", "waist"}


class CatalogueVocab:
    """Vocabularies built directly from catalogue.csv plus small synonym maps."""

    def __init__(self, categories: Set[str], colours: Set[str], brands: Set[str], sizes: Set[str]):
        self.categories = categories
        self.colours = colours
        self.brands = brands
        self.sizes = sizes

        # Map lowercase phrase tuple -> canonical value
        self.category_phrases: Dict[Tuple[str, ...], str] = {}
        for c in categories:
            self.category_phrases[tuple(c.lower().split())] = c
        for syn, canon in CATEGORY_SYNONYMS.items():
            if canon in categories:
                self.category_phrases[tuple(syn.lower().split())] = canon
        for hin, canon in HINDI_CATEGORIES.items():
            if canon in categories:
                self.category_phrases[(hin,)] = canon

        self.colour_phrases: Dict[Tuple[str, ...], str] = {}
        for col in colours:
            self.colour_phrases[tuple(col.lower().split())] = col
        for syn, canon in COLOUR_SYNONYMS.items():
            if canon in colours:
                self.colour_phrases[tuple(syn.lower().split())] = canon
        for hin, canon in HINDI_COLOURS.items():
            if canon in colours:
                self.colour_phrases[(hin,)] = canon

        self.brand_phrases: Dict[Tuple[str, ...], str] = {}
        for b in brands:
            self.brand_phrases[tuple(b.lower().split())] = b

        self.max_phrase_len = max(
            [len(k) for k in self.category_phrases]
            + [len(k) for k in self.colour_phrases]
            + [len(k) for k in self.brand_phrases]
            + [1]
        )

    @classmethod
    def from_csv(cls, path: Optional[Path] = None) -> "CatalogueVocab":
        csv_path = Path(path) if path else DEFAULT_CATALOGUE
        categories, colours, brands, sizes = set(), set(), set(), set()
        with open(csv_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("category"):
                    categories.add(row["category"])
                if row.get("colour"):
                    colours.add(row["colour"])
                if row.get("brand"):
                    brands.add(row["brand"])
                if row.get("size"):
                    sizes.add(row["size"])
        return cls(categories, colours, brands, sizes)


class SlotExtractor:
    """Extracts slot updates from an incremental token stream."""

    def __init__(self, vocab: Optional[CatalogueVocab] = None):
        self.vocab = vocab or CatalogueVocab.from_csv()

    def extract_at_tail(self, tokens: List[str], raw_tokens: List[str]) -> List[Tuple[str, object]]:
        """Inspect the suffix of `tokens` ending at tokens[-1] and return [(slot, value), ...]."""
        if not tokens:
            return []

        updates: List[Tuple[str, object]] = []
        last = tokens[-1]

        # 1. Multi-word & single-word brand, colour, category (longest match first)
        matched_cat = self._match_phrase(tokens, self.vocab.category_phrases)
        if matched_cat is not None:
            updates.append(("category", matched_cat))

        matched_col = self._match_phrase(tokens, self.vocab.colour_phrases)
        if matched_col is not None:
            updates.append(("colour", matched_col))

        matched_brand = self._match_phrase(tokens, self.vocab.brand_phrases)
        if matched_brand is not None:
            updates.append(("brand", matched_brand))

        # 2. Size extraction
        size_val = self._extract_size(tokens)
        if size_val is not None and size_val in self.vocab.sizes:
            updates.append(("size", size_val))

        # 3. Budget / price extraction
        price_update = self._extract_price(tokens)
        if price_update is not None:
            updates.append(price_update)

        return updates

    def _match_phrase(self, tokens: List[str], table: Dict[Tuple[str, ...], str]) -> Optional[str]:
        max_k = min(len(tokens), self.vocab.max_phrase_len)
        for k in range(max_k, 0, -1):
            key = tuple(tokens[-k:])
            if key in table:
                return table[key]
        return None

    def _extract_size(self, tokens: List[str]) -> Optional[str]:
        # Multi-word sizes: "extra large", "double xl", etc.
        for k in (3, 2):
            if len(tokens) >= k:
                key = tuple(tokens[-k:])
                if key in MULTIWORD_SIZES:
                    return MULTIWORD_SIZES[key]

        last = tokens[-1]
        if last in ("xs", "s", "m", "l", "xl", "xxl", "2xl", "xxs"):
            # Avoid matching standalone 's' or 'l' unless preceded by size cue or followed/preceded appropriately
            if last in ("s", "l") and len(tokens) >= 2 and tokens[-2] not in SIZE_CUES and tokens[-2] not in ("in", "size", "oops", "no", "wait", "actually", "sorry", "mean"):
                # Still allow 's' or 'l' if it's uppercase in raw? Handled by normalise; check if size cue nearby
                pass
            return SIZE_WORD_MAP[last]

        if last in ("small", "medium", "large"):
            return SIZE_WORD_MAP[last]

        # Post-position size cue: "30 waist", "M size", or Hindi "das number"
        if last in ("waist", "size", "number") and len(tokens) >= 2:
            prev = tokens[-2]
            if prev in SIZE_WORD_MAP and SIZE_WORD_MAP[prev] in self.vocab.sizes:
                return SIZE_WORD_MAP[prev]
            from .normalise import HINDI_NUMBERS
            if prev in HINDI_NUMBERS and str(HINDI_NUMBERS[prev]) in self.vocab.sizes:
                return str(HINDI_NUMBERS[prev])

        # Numeric size: only treat as size if preceded by size/uk/waist cue (within last 2 tokens)
        if last in SIZE_WORD_MAP and last not in ("xs", "s", "m", "l", "xl", "xxl", "2xl", "xxs", "small", "medium", "large"):
            prev_window = tokens[max(0, len(tokens) - 3):-1]
            if any(p in SIZE_CUES for p in prev_window):
                return SIZE_WORD_MAP[last]
            # Also handle "no wait 10" or "sorry 7" if size was already mentioned? Handled in State if needed
        return None

    def _extract_price(self, tokens: List[str]) -> Optional[Tuple[str, int]]:
        parsed = parse_number_phrase(tokens)
        if parsed is None:
            return None
        val, span = parsed

        # Post-position Hindi cues: e.g. "2000 tak" -> handled when "tak" arrives!
        # Here, look at tokens before the number phrase
        before = tokens[: len(tokens) - span]
        if not before:
            return None

        # Check 1-3 word price cues immediately before the number (or within 2 tokens before)
        window = before[max(0, len(before) - 4):]
        for k in (3, 2):
            if len(window) >= k and tuple(window[-k:]) in MAX_PRICE_PHRASES:
                return ("max_price", val) if val >= 50 else None
            if len(window) >= k and tuple(window[-k:]) in MIN_PRICE_PHRASES:
                return ("min_price", val) if val >= 50 else None

        if window[-1] in MAX_PRICE_CUES:
            return ("max_price", val) if val >= 50 else None
        if window[-1] in MIN_PRICE_CUES:
            return ("min_price", val) if val >= 50 else None

        # Also handle "saadhe teen hazaar" after "budget" (e.g. ["budget", "saadhe", "teen", "hazaar"])
        if len(window) >= 1 and window[-1] in ("rs", "inr"):
            if len(window) >= 2 and window[-2] in MAX_PRICE_CUES:
                return ("max_price", val) if val >= 50 else None

        # Heuristic: numbers >= 200 without a size cue are almost always max_price in this domain
        if val >= 200 and not any(p in SIZE_CUES for p in window[-2:]):
            return ("max_price", val)

        return None

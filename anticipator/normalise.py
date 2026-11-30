"""Token normalisation, number-phrase parsing, and Hindi-English transliteration."""
import re
from typing import List, Optional, Tuple

PUNCT_RE = re.compile(r"^[\s,;:.!?\"'()\[\]{}\-—]+|[\s,;:.!?\"'()\[\]{}\-—]+$")

HINDI_NUMBERS = {
    "ek": 1, "do": 2, "teen": 3, "chaar": 4, "char": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "che": 6, "saat": 7, "aath": 8, "ath": 8, "nau": 9, "das": 10,
    "gyarah": 11, "barah": 12, "pandrah": 15, "bees": 20, "pachis": 25,
    "tees": 30, "chalis": 40, "pachas": 50,
}

HINDI_FRACTIONS = {
    "saadhe": 0.5, "sadhe": 0.5,
    "sava": 0.25, "sawa": 0.25,
    "paune": -0.25,
    "dedh": 1.5,
    "dhai": 2.5,
}

EN_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

MULTIPLIERS = {
    "hundred": 100, "sau": 100,
    "thousand": 1000, "hazaar": 1000, "hazar": 1000, "k": 1000,
}

HINDI_COLOURS = {
    "kaala": "black", "kala": "black", "kaali": "black", "kali": "black",
    "safed": "white",
    "neela": "blue", "nila": "blue", "neeli": "blue",
    "laal": "red", "lal": "red",
    "hara": "green", "hari": "green",
    "peela": "yellow", "pila": "yellow", "peeli": "yellow",
    "gulabi": "pink",
    "bhura": "brown", "bhoora": "brown",
    "gray": "grey",
}

HINDI_CATEGORIES = {
    "joota": "running shoes", "jootey": "running shoes", "joote": "running shoes",
    "jootein": "running shoes", "jooti": "sandals",
    "chappal": "sandals",
    "ghadi": "watches",
    "batua": "wallets",
    "topi": "caps",
    "kurti": "kurtas",
}

SIZE_WORD_MAP = {
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "small": "S", "medium": "M", "large": "L",
    "xs": "XS", "s": "S", "m": "M", "l": "L", "xl": "XL", "xxl": "XXL",
    "2xl": "XXL", "xxs": "XS",
    "28": "28", "30": "30", "32": "32", "34": "34", "36": "36",
    "6": "6", "7": "7", "8": "8", "9": "9", "10": "10", "11": "11",
}

MULTIWORD_SIZES = {
    ("extra", "small"): "XS",
    ("extra", "large"): "XL",
    ("double", "xl"): "XXL",
    ("double", "large"): "XXL",
    ("double", "extra", "large"): "XXL",
}

CURRENCY_PREFIX_RE = re.compile(r"^(?:rs\.?|inr|₹)+", re.IGNORECASE)
K_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)?)k$", re.IGNORECASE)
PLAIN_NUMBER_RE = re.compile(r"^(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)$")


def clean_token(raw: str) -> str:
    """Lowercase and strip surrounding punctuation while preserving internal chars like hyphens/dots."""
    tok = raw.strip().lower()
    tok = CURRENCY_PREFIX_RE.sub("", tok)
    tok = PUNCT_RE.sub("", tok)
    return tok


def parse_single_number_token(tok: str) -> Optional[float]:
    """Parse a single normalised token like '2k', '0.8k', '1,500', '4500', 'two', 'teen'."""
    if not tok:
        return None
    m = K_NUMBER_RE.match(tok)
    if m:
        return float(m.group(1)) * 1000.0
    m = PLAIN_NUMBER_RE.match(tok)
    if m:
        return float(m.group(1).replace(",", ""))
    if tok in EN_ONES:
        return float(EN_ONES[tok])
    if tok in EN_TENS:
        return float(EN_TENS[tok])
    if tok in HINDI_NUMBERS:
        return float(HINDI_NUMBERS[tok])
    if tok in ("dedh", "dhai"):
        return HINDI_FRACTIONS[tok]
    return None


def parse_number_phrase(tokens: List[str]) -> Optional[Tuple[int, int]]:
    """Parse a number phrase ending at tokens[-1] (e.g. ['forty', 'five', 'hundred'] -> (4500, 3)).

    Returns (int_value, span_len) or None.
    """
    if not tokens:
        return None

    # Check 1-token numeric forms first if not followed by multiplier (here tokens[-1] is the end)
    last = tokens[-1]

    # Case A: ends with multiplier ("hundred", "thousand", "hazaar", "sau", "k")
    if last in MULTIPLIERS and len(tokens) >= 2:
        mult = MULTIPLIERS[last]
        # Look back up to 3 tokens before the multiplier
        window = tokens[max(0, len(tokens) - 4):-1]
        # Try longest suffix of window that forms a valid base
        for k in range(len(window), 0, -1):
            sub = window[-k:]
            base = _parse_base_number(sub)
            if base is not None:
                val = int(round(base * mult))
                span = k + 1
                # Check if preceded by "<X> thousand/hazaar" (e.g. "one thousand five hundred")
                if mult == 100 and len(tokens) > span + 1:
                    prefix = tokens[: len(tokens) - span]
                    if prefix[-1] in ("thousand", "hazaar", "hazar"):
                        prev_parsed = parse_number_phrase(prefix)
                        if prev_parsed is not None:
                            return prev_parsed[0] + val, span + prev_parsed[1]
                return val, span

    # Case B: tens + ones without multiplier (e.g. "twenty five" -> 25, or "two thousand five hundred"?)
    # Check "X thousand/hazaar Y hundred" or "X thousand Y"
    if len(tokens) >= 3:
        for split in range(1, min(4, len(tokens))):
            pass

    # Case C: single token number ("1500", "0.8k", "2,000")
    val = parse_single_number_token(last)
    if val is not None:
        # Check if previous token is tens (e.g., "twenty", "five")
        if len(tokens) >= 2 and tokens[-2] in EN_TENS and last in EN_ONES and 1 <= EN_ONES[last] <= 9:
            return int(EN_TENS[tokens[-2]] + EN_ONES[last]), 2
        return int(round(val)), 1

    return None


def _parse_base_number(sub: List[str]) -> Optional[float]:
    """Parse a base number (1-3 tokens) before a multiplier like hundred/thousand/hazaar."""
    if len(sub) == 1:
        return parse_single_number_token(sub[0])
    if len(sub) == 2:
        a, b = sub
        if a in EN_TENS and b in EN_ONES and 1 <= EN_ONES[b] <= 9:
            return float(EN_TENS[a] + EN_ONES[b])
        if a in HINDI_FRACTIONS and b in HINDI_NUMBERS:
            frac = HINDI_FRACTIONS[a]
            if a == "paune":
                return float(HINDI_NUMBERS[b]) - 0.25
            return float(HINDI_NUMBERS[b]) + frac
        if a in HINDI_FRACTIONS and b in EN_ONES:
            if a == "paune":
                return float(EN_ONES[b]) - 0.25
            return float(EN_ONES[b]) + HINDI_FRACTIONS[a]
    return None

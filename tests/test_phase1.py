"""Phase 1 tests for normaliser, slot extractor, and incremental State."""
import pytest

from anticipator.normalise import clean_token, parse_number_phrase
from anticipator.state import State


def run_stream(text: str) -> State:
    st = State()
    for w in text.split():
        st.update(w)
    return st


def test_clean_token():
    assert clean_token("₹2,000,") == "2,000"
    assert clean_token("Rs.1500") == "1500"
    assert clean_token("nine,") == "nine"


def test_number_phrases():
    assert parse_number_phrase(["two", "thousand"]) == (2000, 2)
    assert parse_number_phrase(["forty", "five", "hundred"]) == (4500, 3)
    assert parse_number_phrase(["0.8k"]) == (800, 1)
    assert parse_number_phrase(["saadhe", "teen", "hazaar"]) == (3500, 3)


def test_dev_0001_plain_sneakers():
    st = run_stream("hi, I want Loomsy navy blue casual sneakers within forty five hundred, size 7 if you have it")
    assert st.filters() == {
        "brand": "Loomsy",
        "colour": "navy",
        "category": "sneakers",
        "max_price": 4500,
        "size": "7",
    }


def test_dev_0002_slides_and_size_uk():
    st = run_stream("show me olive Urbanyx size 6 UK slides not more than seven hundred nothing too flashy")
    assert st.filters() == {
        "colour": "olive",
        "brand": "Urbanyx",
        "size": "6",
        "category": "sandals",
        "max_price": 700,
    }


def test_dev_0004_floaters_and_decimal_k():
    st = run_stream("I need black size 9 UK floaters by Strydo less than 0.8k for the gym")
    assert st.filters() == {
        "colour": "black",
        "size": "9",
        "category": "sandals",
        "brand": "Strydo",
        "max_price": 800,
    }


def test_dev_0010_extra_large_and_late_colour():
    st = run_stream("can you find me shirt budget 2,000, extra large, oh, and in blue")
    assert st.filters() == {
        "category": "shirts",
        "max_price": 2000,
        "size": "XL",
        "colour": "blue",
    }


def test_dev_0034_double_xl_correction():
    st = run_stream("I'm looking for jacket double XL, I mean size XL, from Urbanyx, in brown, less than 2,000 if you have it")
    assert st.filters() == {
        "category": "jackets",
        "size": "XL",
        "brand": "Urbanyx",
        "colour": "brown",
        "max_price": 2000,
    }
    assert st.corrected is True


def test_dev_0017_colour_correction():
    st = run_stream("hey, do you have any black oops, grey size M hooded sweatshirt by Urbanyx, for under 1.1k for the gym")
    assert st.filters()["colour"] == "grey"
    assert st.filters()["size"] == "M"
    assert st.filters()["category"] == "hoodies"
    assert st.filters()["brand"] == "Urbanyx"
    assert st.filters()["max_price"] == 1100


def test_dev_0048_code_mixed_tak():
    st = run_stream("kya aapke paas Loomsy shirt 2000 tak, in navy, size XS milega?")
    assert st.filters() == {
        "brand": "Loomsy",
        "category": "shirts",
        "max_price": 2000,
        "colour": "navy",
        "size": "XS",
    }


def test_dev_0068_code_mixed_kaala_and_saadhe_teen_hazaar():
    st = run_stream("mujhe like kaala Urbanyx jacket budget saadhe teen hazaar, M size milega?")
    assert st.filters() == {
        "colour": "black",
        "brand": "Urbanyx",
        "category": "jackets",
        "max_price": 3500,
        "size": "M",
    }


def test_pending_cue_flag():
    st = State()
    for w in ["black", "running", "shoes", "under"]:
        st.update(w)
    assert st.pending_cue is True
    st.update("two")
    assert st.pending_cue is True
    assert "max_price" not in st.filters()
    st.update("thousand")
    assert st.pending_cue is False
    assert st.filters()["max_price"] == 2000

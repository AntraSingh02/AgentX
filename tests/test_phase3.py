"""Phase 3 tests for corrections, late constraints, and zero premature commits."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ps1-anticipatory-commerce"))

import evaluate  # noqa: E402
from anticipator.agent import Agent  # noqa: E402


def run_agent_on_words(words, req_id="test"):
    tools = evaluate.Tools()
    agent = Agent(tools)
    agent.start(req_id)
    commits = []
    for i, w in enumerate(words, 1):
        out = agent.observe(w)
        if out and out.get("commit"):
            commits.append((i, out["commit"]))
    final = agent.finish()
    return commits, final, agent.state


def test_correction_colour_no_premature_commit():
    words = "hey, do you have any black oops, grey size M hooded sweatshirt by Urbanyx, for under 1.1k for the gym".split()
    commits, final, state = run_agent_on_words(words, "corr-1")
    assert state.filters()["colour"] == "grey"
    assert state.corrected is True
    for _, cid in commits:
        assert cid == final


def test_correction_size_change_that_to():
    words = "Mehrin white dress max 1k, small. no, change that to extra small".split()
    commits, final, state = run_agent_on_words(words, "corr-2")
    assert state.filters()["size"] == "XS"
    for _, cid in commits:
        assert cid == final


def test_correction_brand_actually_make_it():
    words = "hi, I want UK 9 Strydo sandals in navy blue, up to 1,500, actually, make it Urbanyx".split()
    commits, final, state = run_agent_on_words(words, "corr-3")
    assert state.filters()["brand"] == "Urbanyx"
    for _, cid in commits:
        assert cid == final


def test_late_constraint_colour():
    words = "show me Sonquil headphones under 7,500, also, in blue for my brother".split()
    commits, final, state = run_agent_on_words(words, "late-1")
    assert state.filters() == {
        "brand": "Sonquil",
        "category": "headphones",
        "max_price": 7500,
        "colour": "blue",
    }
    for _, cid in commits:
        assert cid == final


def test_late_constraint_brand():
    words = "I need floaters in olive, budget one thousand, size 9 UK. and from Strydo please".split()
    commits, final, state = run_agent_on_words(words, "late-2")
    assert state.filters() == {
        "category": "sandals",
        "colour": "olive",
        "max_price": 1000,
        "size": "9",
        "brand": "Strydo",
    }
    for _, cid in commits:
        assert cid == final

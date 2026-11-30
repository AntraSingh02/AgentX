"""Regression tests for search optimization, caching, corrections, and edge cases."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ps1-anticipatory-commerce"))

import evaluate  # noqa: E402
from anticipator.agent import Agent  # noqa: E402


def run_request(words, req_id="opt-test"):
    tools = evaluate.Tools()
    agent = Agent(tools)
    agent.start(req_id)
    commits = []
    for i, w in enumerate(words, 1):
        out = agent.observe(w)
        if out and out.get("commit"):
            commits.append((i, out["commit"]))
    final = agent.finish()
    return final, commits, tools.searches, agent


def test_01_identical_repeated_requests():
    words = "show me olive Urbanyx size 6 UK slides not more than seven hundred".split()
    f1, c1, s1, _ = run_request(words, "rep-1")
    f2, c2, s2, _ = run_request(words, "rep-2")
    assert f1 == f2 == "P0171"
    assert c1 == c2
    assert s1 == s2 <= 2


def test_02_equivalent_word_order():
    w1 = "black Pacevo running shoes size 9 under 6000".split()
    w2 = "Pacevo running shoes black under 6000 size 9".split()
    f1, _, s1, a1 = run_request(w1, "ord-1")
    f2, _, s2, a2 = run_request(w2, "ord-2")
    assert a1.state.filters() == a2.state.filters()
    assert f1 == f2
    assert s1 <= 2 and s2 <= 2


def test_03_hindi_english_mixed():
    words = "mujhe like kaala Urbanyx jacket budget saadhe teen hazaar, M size milega?".split()
    final, commits, searches, agent = run_request(words, "hin-1")
    assert agent.state.filters() == {
        "colour": "black",
        "brand": "Urbanyx",
        "category": "jackets",
        "max_price": 3500,
        "size": "M",
    }
    assert final is not None
    assert searches <= 2
    for _, cid in commits:
        assert cid == final


def test_04_incomplete_price_constraints_no_search():
    tools = evaluate.Tools()
    agent = Agent(tools)
    agent.start("inc-price")
    for w in ["black", "Strydo", "running", "shoes", "under", "two"]:
        agent.observe(w)
    # 'under' and 'two' are pending cues; should not trigger search on incomplete price
    assert agent.state.pending_cue is True
    assert "max_price" not in agent.state.filters()


def test_05_late_arriving_size_constraint():
    words = "I need olive Strydo sandals budget 1000, also size 9 UK".split()
    final, commits, searches, agent = run_request(words, "late-size")
    assert agent.state.filters()["size"] == "9"
    assert final is not None
    assert searches <= 2
    for _, cid in commits:
        assert cid == final


def test_06_late_arriving_brand_constraint():
    words = "I need floaters in olive, budget one thousand, size 9 UK. and from Strydo please".split()
    final, commits, searches, agent = run_request(words, "late-brand")
    assert agent.state.filters()["brand"] == "Strydo"
    assert final is not None
    assert searches <= 2
    for _, cid in commits:
        assert cid == final


def test_07_colour_correction_invalidates_stale():
    words = "black Urbanyx hooded sweatshirt size M under 1.1k oops, grey".split()
    final, commits, _, agent = run_request(words, "corr-col")
    assert agent.state.filters()["colour"] == "grey"
    assert final is not None
    for _, cid in commits:
        assert cid == final


def test_08_price_correction():
    words = "Urbanyx olive slides size 6 under 500, actually under 1000".split()
    final, commits, _, agent = run_request(words, "corr-price")
    assert agent.state.filters()["max_price"] == 1000
    assert final is not None
    for _, cid in commits:
        assert cid == final


def test_09_multiple_corrections():
    words = "show me black size M, oops, L, wait, XS Tanaro kurta maroon, sorry, blue max 2000".split()
    final, commits, _, agent = run_request(words, "multi-corr")
    assert agent.state.filters()["size"] == "XS"
    assert agent.state.filters()["colour"] == "blue"
    assert final is not None
    for _, cid in commits:
        assert cid == final


def test_10_contradictory_requirements_graceful_fallback():
    words = "Loomsy running shoes size 9 under 10".split()
    final, commits, _, _ = run_request(words, "contra")
    assert final is not None
    assert commits == []


def test_11_cache_hit_on_identical_filters():
    tools = evaluate.Tools()
    agent = Agent(tools)
    agent.start("cache-hit")
    f = {"category": "sandals", "colour": "olive", "brand": "Urbanyx", "size": "6"}
    r1 = agent.gate.search_if_needed(tools, f, k=10)
    r2 = agent.gate.search_if_needed(tools, dict(f), k=10)
    assert r1 == r2
    assert tools.searches == 1


def test_12_cache_invalidation_on_correction():
    tools = evaluate.Tools()
    agent = Agent(tools)
    agent.start("cache-inv")
    f1 = {"category": "sandals", "colour": "black", "brand": "Urbanyx", "size": "6"}
    agent.gate.search_if_needed(tools, f1, k=10)
    assert agent.gate.last_complete_cands is not None
    agent.gate.invalidate_cache()
    assert agent.gate.last_complete_cands is None
    f2 = {"category": "sandals", "colour": "olive", "brand": "Urbanyx", "size": "6"}
    r2 = agent.gate.search_if_needed(tools, f2, k=10)
    assert r2
    assert r2[0]["colour"].lower() == "olive"
    assert tools.searches == 2


def test_13_empty_search_results_handled():
    tools = evaluate.Tools()
    agent = Agent(tools)
    agent.start("empty-res")
    r = agent.gate.search_if_needed(
        tools, {"category": "sandals", "brand": "Strydo", "max_price": 1}, k=10
    )
    assert r == []
    final = agent.finish()
    assert final is not None


def test_14_repeated_words_no_extra_searches():
    clean = "black running shoes size 9 Strydo under 6000".split()
    repeated = "black black running shoes shoes size 9 9 Strydo Strydo under 6000".split()
    f_clean, _, s_clean, _ = run_request(clean, "clean-words")
    f_rep, _, s_rep, _ = run_request(repeated, "rep-words")
    assert f_rep is not None
    assert f_rep == f_clean
    assert s_rep == s_clean


def test_15_final_request_verification():
    words = "show me Sonquil headphones under 7,500, also, in blue".split()
    final, commits, _, agent = run_request(words, "fin-verify")
    assert final is not None
    assert agent.state.filters()["colour"] == "blue"
    if commits:
        assert commits[-1][1] == final

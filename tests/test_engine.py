import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engine import pack  # noqa: E402


def item(name, tokens, relevance, kind="document", pinned=False, group=""):
    return {"name": name, "kind": kind, "tokens": tokens,
            "relevance": relevance, "pinned": pinned, "group": group}


def payload(items, window=10000, system=1000, reserve=1000, **kw):
    return {"window_tokens": window, "system_tokens": system,
            "output_reserve": reserve, "items": items, **kw}


def test_budget_subtracts_system_and_reserve():
    r = pack(payload([item("a", 100, 50)]))
    assert r["budget_tokens"] == 8000
    assert r["strategies"]["optimal"]["picked"] == ["a"]


def test_optimal_beats_naive_on_classic_knapsack():
    # Naive grabs the single 90 and then nothing fits; optimal packs 60+60.
    items = [item("big", 7000, 90), item("s1", 4000, 60), item("s2", 4000, 60)]
    r = pack(payload(items))
    assert r["strategies"]["naive"]["total_relevance"] == 90
    assert r["strategies"]["optimal"]["total_relevance"] == 120
    assert set(r["strategies"]["optimal"]["picked"]) == {"s1", "s2"}


def test_optimal_matches_brute_force_on_random_inputs():
    rng = random.Random(42)
    for _ in range(30):
        items = [item(f"i{i}", rng.randint(200, 3000), rng.randint(5, 100),
                      group=rng.choice(["", "", "g1", "g2"])) for i in range(12)]
        r = pack(payload(items))
        budget = r["budget_tokens"]
        best = 0
        for n in range(len(items) + 1):
            for combo in itertools.combinations(items, n):
                groups = [c["group"] for c in combo if c["group"]]
                if len(groups) != len(set(groups)):
                    continue
                if sum(c["tokens"] for c in combo) <= budget:
                    best = max(best, sum(c["relevance"] for c in combo))
        assert r["strategies"]["optimal"]["total_relevance"] == best


def test_pinned_always_included_and_mate_counts_incrementally():
    items = [item("pin", 1000, 10, pinned=True, group="g"),
             item("dupe", 500, 99, group="g"),
             item("other", 500, 50)]
    r = pack(payload(items))
    for name in ("density", "optimal", "mmr"):
        assert "pin" in r["strategies"][name]["picked"]
    # Optimal may add the pinned item's stronger mate; effective relevance
    # counts the group once at its best (99), not 10 + 99.
    assert r["strategies"]["optimal"]["effective_relevance"] == 149


def test_optimal_effective_relevance_never_below_naive():
    rng = random.Random(2026)
    for _ in range(40):
        items = [item(f"i{i}", rng.randint(200, 6000), rng.randint(5, 100),
                      pinned=(i == 0),
                      group=rng.choice(["", "g1", "g2"])) for i in range(14)]
        r = pack(payload(items, window=32000, system=1200, reserve=2000))
        assert (r["strategies"]["optimal"]["effective_relevance"]
                >= r["strategies"]["naive"]["effective_relevance"])


def test_naive_duplicate_waste_is_reported():
    items = [item("a", 3000, 95, group="g"), item("b", 3000, 94, group="g"),
             item("c", 3000, 60)]
    r = pack(payload(items))
    assert r["strategies"]["naive"]["duplicate_waste_tokens"] == 3000
    assert r["strategies"]["optimal"]["duplicate_waste_tokens"] == 0
    assert r["strategies"]["optimal"]["total_relevance"] == 155


def test_no_strategy_exceeds_budget():
    rng = random.Random(7)
    items = [item(f"i{i}", rng.randint(100, 5000), rng.randint(0, 100),
                  kind=rng.choice(["document", "history", "tool", "memory", "code"]))
             for i in range(40)]
    r = pack(payload(items, window=32000, system=2000, reserve=4000))
    for s in r["strategies"].values():
        assert s["tokens_used"] <= r["budget_tokens"]


def test_pinned_overflow_flagged():
    items = [item("pin", 9000, 10, pinned=True), item("x", 100, 90)]
    r = pack(payload(items))
    assert r["pinned_overflow"] is True
    assert r["strategies"]["optimal"]["picked"] == ["pin"]


def test_mmr_diversifies_kinds():
    items = [item(f"doc{i}", 1000, 90 - i) for i in range(4)]
    items += [item("hist", 1000, 80, kind="history"),
              item("tool", 1000, 79, kind="tool")]
    r = pack(payload(items, window=5000, system=500, reserve=500, mmr_lambda=1.0))
    picked = r["strategies"]["mmr"]["picked"]
    assert "hist" in picked and "tool" in picked


def test_suggested_order_puts_strongest_first():
    items = [item("weak", 100, 10), item("strong", 100, 99), item("mid", 100, 50)]
    r = pack(payload(items))
    assert r["suggested_order"][0] == "strong"
    assert set(r["suggested_order"]) == {"weak", "strong", "mid"}


def test_cost_math():
    items = [item("a", 1_000_000, 50)]
    r = pack(payload(items, window=2_000_000, system=0, reserve=0,
                     price_per_million=3.0))
    s = r["strategies"]["optimal"]
    assert s["cost_per_request_usd"] == 3.0
    assert s["cost_per_10k_requests_usd"] == 30000.0


@pytest.mark.parametrize("bad", [
    payload([item("a", 100, 50)], window=1000, system=600, reserve=600),
    payload([]),
    payload([item("a", 0, 50)]),
    payload([item("a", 100, 101)]),
    payload([item("a", 100, 50), item("a", 100, 60)]),
    payload([item("a", 100, 50, kind="video")]),
    payload([item("a", 100, 50)], mmr_lambda=2),
])
def test_invalid_inputs_raise(bad):
    with pytest.raises(ValueError):
        pack(bad)


def test_effective_relevance_counts_duplicate_group_once():
    items = [item("a", 3000, 95, group="g"), item("b", 3000, 94, group="g"),
             item("c", 3000, 60)]
    r = pack(payload(items))
    assert r["strategies"]["naive"]["total_relevance"] == 189
    assert r["strategies"]["naive"]["effective_relevance"] == 95
    assert r["strategies"]["optimal"]["effective_relevance"] == 155
    assert r["naive_vs_recommended"]["relevance_gain"] == 60

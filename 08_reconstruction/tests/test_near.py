"""near_test: האם מה שכתוב יחד גם נמצא יחד. טקסט ותוכנית שהומצאו לבדיקה."""

import json, sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import near_test as nt

put = lambda n, row, col: dict(kind=n[0] if n[0] in "LW" else "", num=n.lstrip("LW"), x=0.1, y=0.1, row=row, col=col)
# שני חדרים שרחוקים זה מזה 100 תאים (25 מטר). כל משפט מדבר על חדר אחד
L = [put(n, 0, c) for n, c in (("L10", 0), ("L15", 4), ("W3", 8), ("L52", 100), ("L58", 104), ("W7", 108))]
NEAR = "Room L10 is bounded by W3. L15 cuts W3. A floor was found in L52, near W7. L58 is later than W7."
FAR = "Room L10 is later than W7. L15 is like L58. A floor was found in L52, and in W3. L10 is like L52."


def test_a_number_counts_only_when_both_have_it_and_the_plan_has_it_once():
    q = L + [put("L15", 50, 50), put("L99", 9, 9), put("7", 1, 1)]
    assert set(nt.sited(q, NEAR)) == {("L", "10"), ("W", "3"), ("L", "52"), ("L", "58")}


def test_a_number_without_a_letter_is_what_the_report_calls_it():
    assert nt.sited([put("52", 3, 4)], NEAR) == {("L", "52"): (3, 4)}


def test_distance_is_in_metres_and_sentences_are_counted_between_the_closest_mentions():
    D, S, N = nt.pairs(L, NEAR)
    K = sorted(nt.sited(L, NEAR))
    i = {k: K.index(k) for k in K}
    a, b, c, d = (i[k] for k in (("L", "10"), ("W", "3"), ("L", "52"), ("L", "15")))
    assert D[a, b] == 2.0 and D[a, c] == 25.0
    assert S[a, b] == 0 and S[a, d] == 1 and S[a, c] == 2 and S[b, c] == 1
    assert not N.any()
    assert (D == D.T).all() and (S == S.T).all()


def test_consecutive_numbers_need_the_same_letter():
    q = [put("L10", 0, 0), put("L11", 0, 4), put("W12", 0, 8)]
    _, _, N = nt.pairs(q, "L10 and L11 were found. W12 is a wall.")
    assert N.sum() == 2 and N[0, 1]


def test_a_text_that_follows_the_plan_gives_a_low_ratio_and_one_that_does_not_a_high_one():
    a = nt.measure([nt.pairs(L, NEAR)] * 3, n=400)
    b = nt.measure([nt.pairs(L, FAR)] * 3, n=400)
    assert a["ratio"] < 0.2 and a["ratio_chance"] <= 0.05 and a["order"] > 0.5
    assert all(a["criteria"].values()) and json.loads(json.dumps(a)) == a
    assert b["ratio"] > 1 and b["ratio_chance"] > 0.5 and not b["criteria"]["Y-1"] and not b["criteria"]["Y-2"]


def test_with_random_places_the_ratio_is_about_one_and_chance_is_even():
    r = np.random.default_rng(3)
    q = [
        nt.measure(
            [nt.pairs([dict(l, row=int(r.integers(80)), col=int(r.integers(80))) for l in L], NEAR) for _ in range(4)],
            n=200,
            seed=i,
        )
        for i in range(30)
    ]
    assert 0.85 < np.exp(np.mean([np.log(v["ratio"]) for v in q])) < 1.15
    assert 0.3 < np.mean([v["ratio_chance"] for v in q]) < 0.7
    assert np.mean([v["criteria"]["Y-1"] for v in q]) < 0.2


def test_a_plan_needs_three_pairs_of_each_kind():
    assert nt.enough(nt.pairs(L, NEAR))
    assert not nt.enough(nt.pairs(L[:3], NEAR))
    assert not nt.enough(nt.pairs(L[:1], NEAR))


def test_order_is_a_rank_correlation():
    assert nt.order(np.array([1.0, 2, 3, 9]), np.array([0, 1, 5, 6])) == pytest.approx(1)
    assert nt.order(np.array([1.0, 2, 3, 9]), np.array([6, 5, 1, 0])) == pytest.approx(-1)
    assert nt.order(np.array([1.0, 2, 3]), np.array([4, 4, 4])) == 0

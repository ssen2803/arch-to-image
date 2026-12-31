"""איפה כדאי לחפור עוד (src/next_dig.py): אילו ריבועים מותרים, איך נבחר ריבוע, ומה יודעים אחרי שחפרו אותו."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import next_dig as X
import squares

N = 64  # 16 מטר


def house():
    """בית של 12 על 12 מטר עם מחיצה, וחפירה שגילתה את הפינה השמאלית העליונה שלו."""
    t = np.zeros((3, N, N), bool)
    t[1, 8:56, 8:56] = True
    t[0, 8:56, 8:56] = True
    t[0, 11:53, 11:53] = False
    t[0, 30:33, 8:56] = True
    dug = np.zeros((N, N), bool)
    dug[4:28, 4:28] = True
    return t, np.stack([t[0] & dug, dug])


def test_a_square_covers_five_metres_and_the_sum_is_right():
    a = np.random.default_rng(0).random((16, 16))
    b = X.box(a)
    assert b.shape == (12, 12) and np.isclose(b[3, 7], a[3:8, 7:12].sum())
    m = X.square((3, 7), N)
    assert m.sum() == (X.SIDE * X.CELLS) ** 2 and m[12:32, 28:48].all()


def test_only_new_ground_inside_the_building_may_be_proposed():
    t, c = house()
    ok = X.allowed(X.inside(np.stack([t] * 4)), c[1])
    assert ok.any()
    for y, x in np.argwhere(ok):
        s = X.square((y, x), N)
        assert (s & ~c[1]).sum() >= squares.NEW * s.sum() and (s & ~c[1] & t[1]).sum() >= 0.5 * (s & ~c[1]).sum()
    assert not ok[1, 1]  # כולו כבר נחפר
    # הכול נחפר, אין מה להציע
    assert squares.advise(t[0] * 0.5, X.inside(np.stack([t] * 4)), np.ones((N, N), bool)) is None


def test_the_chosen_square_is_where_the_network_is_least_sure():
    t, c = house()
    u = np.where(t[0], 0.95, 0.02)
    u[36:52, 36:52] = 0.5  # כאן הרשת לא יודעת
    g = X.maps(np.stack([t] * 4), u, c, 2)
    P = np.stack([t] * 4)
    y, x = X.best(g[X.CHOSEN], X.allowed(X.inside(P), c[1]))
    assert (y, x) == squares.advise(u, X.inside(P), c[1])  # אותה תשובה כמו ביישום
    s = X.square((y, x), N)
    assert set(g) == set(X.ARMS) and s[36:52, 36:52].mean() > 0.9


def test_after_digging_the_real_walls_of_the_square_are_known():
    t, c = house()
    s = X.square((7, 7), N)
    w, k = X.dug(c, t, s)
    assert (w == (c[0] | (t[0] & s))).all() and (k == (c[1] | s)).all() and w.sum() > c[0].sum()


def test_a_square_that_teaches_about_the_rest_gets_a_higher_score():
    """שני סוגי מבנים: המחיצה הימנית והשמאלית תמיד יחד. ריבוע שרואה אחת מהן מלמד על השנייה, וריבוע ריק לא מלמד דבר."""
    B = np.zeros((8, 16, 16))
    B[::2, 2:14, 3] = B[::2, 2:14, 12] = 1
    q = X.lesson(B, np.ones((16, 16)), 0.5)
    assert q[5, 1] > 10 * max(q[5, 5], 1e-9) and q[5, 1] > 5


def test_every_group_of_buildings_weighs_the_same():
    b = np.repeat(np.arange(6), 2)
    g = np.repeat([1, 1, 1, 1, 1, 2], 2)
    d = np.where(g == 2, 1.0, 0.0)
    q = X.spread(d, b, g)
    assert q["diff"] == 0.5 and q["n"] == 6
    d[0] = np.nan  # חפירה בלי ציון לא מפילה את המבנה
    assert X.spread(d, b, g)["diff"] == 0.5


def test_the_test_runs_once_with_the_development_threshold(monkeypatch, tmp_path):
    t, c = house()
    n = 8
    b = np.arange(n) // 2
    monkeypatch.setattr(X, "OUT", tmp_path)
    monkeypatch.setattr(X, "RUNS", tmp_path)
    monkeypatch.setattr(
        X, "cases", lambda w, s, e: (b, np.stack([c] * n), np.stack([t] * n), np.zeros((n, 22, 8)), 1 + b // 2)
    )
    monkeypatch.setattr(X.H, "load", lambda *a: None)

    def prob(m, C, F):  # יודעת רק את מה שנחפר, ובמקומות של קירות היא פחות בטוחה
        return np.stack([[np.where(k, w * 0.98, 0.1 * t[0] + 0.05)] for w, k in C])

    monkeypatch.setattr(X.H, "prob", prob)
    monkeypatch.setattr(X, "threshold", lambda *a: pytest.fail("הסף חייב לבוא ממבני הפיתוח"))
    np.savez(tmp_path / f"test_{N}.npz", P=np.packbits(np.stack([[t] * 4] * n), axis=-1), every=1, name="a+b@700")
    (tmp_path / f"dev_{N}.json").write_text(json.dumps(dict(tau=2, threshold=0.2)))
    X.score("test", str(N))
    r = json.loads((tmp_path / f"test_{N}.json").read_text())
    assert (
        set(r["pass"]) == {"G-1", "G-2", "G-3"}
        and r["threshold"] == 0.2
        and r["whole"]["against none"][X.CHOSEN]["diff"] > 0
    )
    with pytest.raises(AssertionError, match="tested already"):
        X.score("test", str(N))

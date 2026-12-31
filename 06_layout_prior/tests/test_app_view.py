import sys
from pathlib import Path
import numpy as np

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import app_view as A, dig_masks as M, facts2_data as D
from groups_data import make


def test_the_dig_is_in_the_middle_and_nothing_found_is_lost():
    X = make(2, 6, 11)
    r = np.random.default_rng(0)
    for t in X:
        for k in M.KINDS:
            v, kn = M.dig(t, k, r)
            d = A.middle(v)
            q = A.move(v, d, A.N)
            y, x = np.where(q)
            assert (
                q.sum() == v.sum() and abs(y.min() + y.max() + 1 - A.N) <= 1 and abs(x.min() + x.max() + 1 - A.N) <= 1
            )


def test_only_certain_floor_is_declared():
    v = np.zeros((128, 128), bool)
    v[30:60, 30:60] = True
    v[33:57, 33:57] = False
    k = np.zeros_like(v)
    k[20:80, 20:80] = True
    for s in range(20):
        o = A.labels(v, k, np.random.default_rng(s))
        assert not (o & v).any() and not (o & ~k).any() and o.sum() < 0.5 * k.sum()
    # חדר סגור עם תווית: כולו רצפה
    assert any(A.labels(v, k, np.random.default_rng(s))[33:57, 33:57].all() for s in range(20))


def test_facts_move_with_the_plan():
    """מפת המקום של כל עובדה נשארת על אותו חדר, והקירות שנמצאו הם קירות של התוכנית (בלי רעש)."""
    X = make(1, 8, 5)
    n = 0
    for s in range(24):
        t = X[s % 8]
        F, Z = D.facts(t)
        r = np.random.default_rng(s)
        x, c, f, z = A.example(t, F, Z, r)
        assert x.shape == (3, A.N, A.N) and c.shape == (2, A.N, A.N) and z.shape == (22, A.N // 8, A.N // 8)
        assert (c[1] & x[0] & ~c[0]).sum() <= 0.1 * x[0].sum()  # מה שהוכרז בטוח לא מסתיר קיר, חוץ מאבנים שהקריאה פספסה
        for i in np.where(F[:, 0] == D.ROOM)[0][:4]:
            big = np.kron(z[i], np.ones((8, 8), bool))
            inside = (big & (x[1] & ~x[0])).sum() / max(1, big.sum())
            if big.any():
                n += 1
                assert inside > 0.35, (s, i, inside)
    assert n > 40


def test_batches_are_fast_enough():
    import time

    X = make(3, 8, 3)
    Q = [(t, *D.facts(t)) for t in X]
    r = np.random.default_rng(0)
    t0 = time.time()
    [A.example(*Q[i % 8], r) for i in range(32)]
    assert time.time() - t0 < 1.5


def test_closed_rooms_are_declared_as_the_app_does():
    """חדר שכל הקירות שלו נמצאו, עם פתח של מטר, מסומן כידוע. אותו חדר עם מחיצה שלא נמצאה לא מסומן."""
    v = np.zeros((128, 128), bool)
    v[30:60, 30:50] = True
    v[32:58, 32:48] = False
    v[58:60, 36:40] = False
    x = np.stack([v, v, v])
    o = A.shut(v, x)
    assert o[35:55, 35:45].all() and not (o & v).any() and not o[:, 60:].any()
    x = x.copy()
    x[0, 45, 32:48] = True
    assert not A.shut(v, x).any()


def test_the_model_sees_four_kinds_of_knowledge():
    X = make(3, 12, 5)
    n = dict(walls=0, more=0)
    r = np.random.default_rng(1)
    for i in range(120):
        c = A.see(X[i % 12], r)
        n["walls" if not (c[1] & ~c[0]).any() else "more"] += 1
    assert n["walls"] > 15 and n["more"] > 60

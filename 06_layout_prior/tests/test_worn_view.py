"""הקלט שנראה כמו חפירה אמיתית: הקירות שנמצאו תמיד ידועים, המטרה נקייה, ואין הזזה קבועה לצד אחד."""

import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import app_view as A, worn_view as W


def house():
    x = np.zeros((3, 128, 128), bool)
    x[1, 40:81, 30:91] = True
    w = x[0]
    w[40:43, 30:91] = w[78:81, 30:91] = w[40:81, 30:33] = w[40:81, 88:91] = w[40:81, 58:61] = True
    return x


def cases(n=60):
    W.SHARE, old = 1.0, W.SHARE
    try:
        return [
            W.example(
                house(), np.zeros((22, 8), np.float32), np.zeros((22, 16, 16), bool), np.random.default_rng([3, i])
            )
            for i in range(n)
        ]
    finally:
        W.SHARE = old


def test_every_found_wall_is_known_and_the_target_stays_whole():
    for x, c, f, z in cases():
        assert x.shape == (3, A.N, A.N) and c.shape == (2, A.N, A.N) and z.shape == (22, A.N // A.S, A.N // A.S)
        assert not (c[0] & ~c[1]).any()
        assert x[0].sum() >= 0.8 * house()[0].sum()
        gone = c[1] & ~c[0] & x[0]
        assert gone.sum() <= 0.1 * x[0].sum()  # מקום של קיר שנעלם לא מוכרז "אין כאן קיר"


def test_found_walls_are_broken_and_thicker():
    q = [
        (ni.label(c[0], np.ones((3, 3)))[1], c[0].sum() / max(1, (c[0] & x[0]).sum()))
        for x, c, f, z in cases()
        if c[0].sum() > 60
    ]
    assert np.median([a for a, _ in q]) >= 6 and np.median([b for _, b in q]) > 1.15


def test_thickening_has_no_fixed_side():
    v = np.zeros((40, 40), bool)
    v[10:30, 20] = True
    d = [ni.center_of_mass(W.wide(v, 2, np.random.default_rng(i)))[1] - 20 for i in range(400)]
    assert abs(np.mean(d)) < 0.12


def test_the_rest_of_the_examples_stay_as_before():
    r = lambda: np.random.default_rng(8)
    W.SHARE, old = 0.0, W.SHARE
    try:
        a = W.example(house(), np.zeros((22, 8), np.float32), np.zeros((22, 16, 16), bool), r())
    finally:
        W.SHARE = old
    q = r()
    q.random()
    b = A.example(house(), np.zeros((22, 8), np.float32), np.zeros((22, 16, 16), bool), q)
    assert all(np.array_equal(i, j) for i, j in zip(a, b))

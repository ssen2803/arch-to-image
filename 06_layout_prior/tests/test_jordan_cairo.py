"""ירדן וקהיר: מידות חוץ מודפסות מול המסכות, הפרדת מבחן, ואיזון התוויות של v3."""

import sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_multi3 as V

if not (V.Q.G / "jordan_cairo.npz").exists():
    pytest.skip("הגאומטריה מקומית בלבד", allow_module_level=True)
Z = np.load(V.Q.G / "jordan_cairo.npz")


def outer(w):
    r = [np.ptp(np.where(q)[0]) + 1 for q in w if q.any()]
    return float(np.median(r)) * 0.25


@pytest.mark.parametrize(
    "k,h,w",
    [
        ("rishan", 8, 6),
        ("t352", 8, 7.5),
        ("al", 20, 16),
        ("mighaz", 11.7, 12.7),
        ("musherife", 16, 16),
        ("ramadan", 20.1, 24.1),
        ("manahir_mosque", 8.55, 8.6),
        ("rukbe", 10.5, 10.85),
    ],
)
def test_outer(k, h, w):
    a = Z[k][0]
    assert abs(outer(a) - w) <= max(0.5, 0.05 * w) and abs(outer(a.T) - h) <= max(0.5, 0.05 * h), (outer(a.T), outer(a))


def test_split():
    a, b = ({n for n, *_ in V.new(t)} for t in (0, 1))
    assert not a & b and len(a) == 21 and len(b) == 10


def test_holdout():
    X, ids, L = V.holdout()
    assert len(set(ids)) == 10 and X.shape[1:] == (3, 128, 128) and all(l < 20 for l in L.values())


def test_pool():
    X, Y, C = V.pool3(120)
    assert (
        len(X) == 480
        and Y.max() < 20
        and (X[:, 0].reshape(480, -1).sum(1) > 40).all()
        and not (X[:, 0] & ~X[:, 1]).any()
    )
    p = Y % 5
    assert (
        set(p[:120]) <= {0, 1}
        and set(p[120:240]) <= {0, 2}
        and set(p[240:360]) <= {0, 3, 4}
        and set(p[360:]) == {0}
        and (p == 4).any()
    )

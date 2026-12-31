import sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / p) for p in ("src", "../06_layout_prior/src")]
import big_test as B


def house(n=150):
    """ארבעה קירות ועוד קיר פנימי, ובשכבה השנייה כל השטח הבנוי."""
    w = np.zeros((n + 20, n + 20), bool)
    w[10:-10, 10:-10] = True
    f = w.copy()
    w[13:-13, 13:-13] = False
    w[10:-10, 80:83] = True
    return w, f


def test_only_the_walls_are_read_and_not_the_built_area(tmp_path, monkeypatch):
    w, f = house()
    np.savez(tmp_path / "a.npz", big=np.stack([w, f]), small=np.stack([w, f])[:, :60, :60])
    (tmp_path / "b").mkdir()
    np.savez(tmp_path / "b/c.npz", standing=w, restored=np.roll(w, 20, 1) & f, res=0.25)
    monkeypatch.setattr(B, "X", tmp_path)
    monkeypatch.setattr(B, "SETS", dict(dev=[("a.npz", None)], test=[("b", None)]))
    ((n, a),) = B.plans("dev")
    assert n == "big" and a.shape == (150, 150) and a.sum() == w.sum()
    ((m, b),) = B.plans("test")
    assert m == "c" and b.sum() == (w | np.roll(w, 20, 1) & f).sum()
    for name, kind, t, v in B.cases("dev"):
        assert (v & ~t).sum() == 0 and 0.2 < v.sum() / t.sum() < 0.75 and t.sum() == w.sum(), kind

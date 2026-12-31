"""בדיקות למודל הרב-תקופתי: הפרדת מבחן, איזון מאגר ה-UNK, והתאמת התווית לרשת."""

import sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import multi_data as M, train_multi as T, train_period as P


def test_pompeii_split_disjoint():
    a, b = M.split_pompeii()
    assert len(b) == 12 and not {x[2] for x in a} & {x[2] for x in b}


def test_pool_balanced_and_valid():
    X, Y, C = M.pool(8)
    assert np.bincount(Y).tolist() == [8, 8, 8, 8] and X.shape == (32, 3, 128, 128)
    assert X[:, 0].reshape(32, -1).sum(1).min() > 40 and not C[Y == M.ROM].any() and not (X[:, 0] & ~X[:, 1]).any()


def test_levant_islamic_is_test_only():
    import inspect

    assert "levant" not in inspect.getsource(M.pool)


def test_label_changes_output_and_eval_runs():
    m = T.net().eval()
    torch.nn.init.normal_(m.out[-1].weight, std=0.1)
    x = torch.randn(1, 3, 128, 128, device=T.dev)
    c = torch.zeros(1, 2, 128, 128, device=T.dev)
    t = torch.zeros(1, device=T.dev)
    with torch.no_grad():
        assert not torch.allclose(T.Fixed(m, 0)(x, t, c), T.Fixed(m, 2)(x, t, c))
    f = P.sample
    P.sample = lambda m, C, k, seed: f(m, C, k, seed, steps=2)
    try:
        L = M.levant_islamic()
        r = P.evaluate(T.Fixed(m, 0), np.stack(list(L.values())), list(L), 1, 1, court=False)
        assert len(r) == 8
    finally:
        P.sample = f

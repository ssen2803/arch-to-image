"""דוגמאות המבחן שבמאגר נטענות בלי data/external, והן עקביות."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import samples


def test_the_shared_plans_and_their_digs():
    A = list(samples.load())
    assert [len(x[1]) for x in A] == [6, 13, 11] and [len(x[2]) for x in A] == [18, 39, 33]
    for _, X, C, of, F in A:
        assert (np.bincount(of) == 3).all() and F.shape == (len(C), 22, 8)
        for c, i, j in zip(C, of, range(len(C))):
            w = X[i][0]
            assert (c[0] <= c[1]).all() and c[1].sum() < c[1].size and (w & ~c[1]).sum() > 0  # יש מה להשלים
            assert (c[0] & w).sum() > 0.7 * c[0].sum() and 0.15 < (c[0] & w).sum() / w.sum() < 0.8

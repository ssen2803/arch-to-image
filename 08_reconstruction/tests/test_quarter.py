"""בית שידוע רק קו המתאר שלו (quarter.fill), והמדידה שבוחרת לו רשת (ring_test.py)."""

import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import quarter as qu, ring_test as rt, sketch


def house(h=60, w=80):
    return np.pad(np.ones((h, w), bool), 4)


def test_rooms_stay_inside_the_outline_and_a_court_is_preferred(monkeypatch):
    def fill(m, C, F, seeds, gw, bs=16):
        """רשת מזויפת: מחיצה באמצע הבית, ורק בהצעה השלישית יש חצר."""
        P = np.zeros((len(C), 3, *C.shape[-2:]), bool)
        for j, (p, c) in enumerate(zip(P, C)):
            w = c[0] > 0
            f = ni.binary_fill_holes(w)
            x = np.where(f)[1]
            k = (x.min() + x.max()) // 2
            p[0] = w
            p[0][:, k - 1 : k + 2] |= f[:, k - 1 : k + 2]
            p[1] = f
            left = np.arange(f.shape[1]) < k
            p[2] = f & ~p[0] & left & (j == 2)
        return P

    monkeypatch.setattr(sketch, "fill", fill)
    full = house()
    w = qu.ring(full)
    q, (have, n) = qu.fill(None, full, w, np.zeros_like(full), 4)
    assert (have, n) == (1, 4) and q[2].sum() > 1000 and not (np.any(q, 0) & ~full).any() and (q[0] | ~w).all()


def test_a_court_outside_the_outline_does_not_count(monkeypatch):
    """נמצא ב-29.12: לבית 15 נבחרה הצעה שהחצר שלה מחוץ לקו המתאר, והוא נשאר בלי חצר אף שהיו עשר הצעות עם חצר."""
    import from_plan as fp

    full = house()
    w = qu.ring(full)
    at = (30, 20)
    out, good = (np.zeros((3, 128, 128), bool) for _ in range(2))
    out[2, :25] = True
    good[2, 45:75, 40:70] = True
    monkeypatch.setattr(fp, "complete", lambda *a, **k: [(0.0, out, w, at), (0.0, good, w, at)])
    q, have = qu.fill(None, full, w, np.zeros_like(full), 2)
    assert have == (1, 2) and q[2].sum() == 900


def test_a_house_that_sticks_out_of_the_window_keeps_its_shape(monkeypatch):
    """נמצא ב-29.12: הציור חרג מקו המתאר, החלון של 32 מ' נחתך סביבו, ולבית של 24 מ' חסרה שורה. ההשוואה בין
    הרשתות נפלה בגלל זה."""
    import from_plan as fp

    full = house()
    w = qu.ring(full)
    t = [np.zeros((128, 128), bool) for _ in range(3)]
    for s in ((128 - full.shape[0] + 1, 5), (-1, 5), (20, -3)):
        monkeypatch.setattr(fp, "complete", lambda *a, **k: [(0.0, t, w, s)])
        q, _ = qu.fill(None, full, w, np.zeros_like(full), 1)
        assert all(a.shape == full.shape for a in q)


def test_the_measure_is_perfect_only_for_the_truth():
    full = house()
    w = qu.ring(full)
    w[:, 40:43] |= full[:, 40:43]
    x = np.stack([w, full, np.zeros_like(w)])
    good = rt.look(w, full, x)
    none = rt.look(qu.ring(full), full, x)
    assert (
        good[0] == 1 and good[1] == good[2] == 1 and good[3] == 2 and none[3] == 1 and none[1] == 0.5 and none[2] == 0
    )

import json, sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mau_pompeii as M

pytestmark = pytest.mark.skipif(not (M.OUT / "pompeii_mau.npz").exists(), reason="no local geometry")


@pytest.fixture(scope="module")
def Z():
    z = np.load(M.OUT / "pompeii_mau.npz")
    return {n: z[n] for n in z.files}


def test_all_houses(Z):
    assert set(Z) == set(M.P) and all(a[0].sum() > 150 and not (a[0] & ~a[1]).any() for a in Z.values())


def test_scale_against_text(Z):
    """הטקסט: בית הפאון כ-315x115 רגל."""
    h, w = (s * M.RES for s in Z["faun"].shape[1:])
    assert abs(w / (315 * 0.3048) - 1) < 0.06 and abs(h / (115 * 0.3048) - 1) < 0.06


def test_peristyle_columns_survive(Z):
    from scipy import ndimage as ni

    for n, k in (("epidius_rufus", 12), ("silver_wedding", 12), ("pansa", 10)):
        L, m = ni.label(Z[n][0], np.ones((3, 3)))
        assert (np.bincount(L.ravel())[1:] == 4).sum() >= k, n


def test_text_per_house():
    t = json.loads((M.B / "text_by_building.json").read_text(encoding="utf-8"))
    assert set(t) == set(M.P) and all(len(v.split()) > 250 for v in t.values())


def test_crops_fit_and_cover(Z):
    from eval_mau import crops

    for n, a in Z.items():
        c = crops(a)
        assert 1 <= len(c) <= 4 and all(x.shape == (3, 128, 128) and x[0].any() for x in c)

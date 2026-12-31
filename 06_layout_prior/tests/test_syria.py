"""גאומטריית סוריה: מידות מודפסות בספר מול המסכות, הפרדת אתר המבחן, ואיזון התקופות באימון."""

import json, sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_multi2 as Q

if not (Q.G / "syria.npz").exists():
    pytest.skip("הגאומטריה מקומית בלבד", allow_module_level=True)
S = {
    k: v
    for k, v in zip(
        np.load(Q.G / "syria.npz").files, [np.load(Q.G / "syria.npz")[k] for k in np.load(Q.G / "syria.npz").files]
    )
}


def inner(w, axis):  # הרוחב הפנימי הגדול ביותר, חציון שורות האמצע
    w = w if axis == 0 else w.T
    r = []
    for q in w[int(len(w) * 0.45) : int(len(w) * 0.8)]:
        z = np.where(q)[0]
        if len(z) > 1 and np.diff(z).max() > 20:
            r.append(np.diff(z).max() - 1)
    return float(np.median(r)) * 0.25


@pytest.mark.parametrize(
    "key,axis,printed",
    [
        ("b1903_p164_18", 0, 14.985),
        ("b1903_p246_47", 0, 11.85),
        ("b1903_p178_25", 0, 6.60),
        ("b1903_p238_44", 0, 13.30),
        ("b1920_dalloza_church", 0, 11.10),
    ],
)
def test_printed_dimensions(key, axis, printed):
    assert abs(inner(S[key][0], axis) - printed) / printed < 0.07, inner(S[key][0], axis)


def test_dalloza_III_width():
    assert abs(S["b1920_dalloza_III"].shape[2] * 0.25 - 20.6) < 1.2  # 3 חדרים 5.90+5.86+5.95 ועוד 4 קירות


def test_site_split():
    m = json.loads((Q.G / "syria.json").read_text(encoding="utf-8"))
    assert all(v["region"] == "Northern Syria" for v in m.values()) and not any("jimal" in k for k in m)


def test_pool2():
    X, Y, C = Q.pool2(60)
    assert ((X[:, 0].reshape(240, -1).sum(1)) > 40).all() and not (X[:, 0] & ~X[:, 1]).any()
    p = Y % 4
    assert (
        (p[60:120] != 1).all() and (p[60:120] != 3).all() and (Y[180:] == 0).all() and (Y // 4 == 2).sum() > 0
    )  # ביזנטי רק ברבע אחד


def test_uej():
    U = Q.uej_churches()
    assert len(U) == 13 and all(t.shape == (3, 128, 128) and t[0].sum() > 150 for t in U.values())

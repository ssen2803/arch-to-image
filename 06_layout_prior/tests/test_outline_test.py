"""הניסוי של הכלי שמקיף את השטח שנחפר: אותה חפירה עם הקו ובלעדיו."""

import sys
from pathlib import Path
import numpy as np, pytest

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import app_test as A, dig_masks as M, outline_test as T


def house():
    """בית של 12 על 10 מ' עם קיר פנימי: (קיר, פנים, חצר)."""
    i = np.zeros((128, 128), bool)
    i[40:80, 40:88] = True
    w = i.copy()
    w[42:78, 42:63] = w[42:78, 65:86] = False
    return np.stack([w, i, np.zeros_like(i)])


@pytest.mark.parametrize("kind", M.KINDS)
def test_the_trench_is_the_same_dig(kind):
    """מה שנמצא בחפירה המדומה הוא בדיוק הקירות שבתוך השטח שהוקף, ומחוץ לו אין מה שנמצא."""
    for n in range(12):
        t, seed = house(), [61, n, 0]
        r = np.random.default_rng(seed)
        v, k = M.dig(t, kind, r, f=float(r.uniform(0.3, 0.65)))
        z = T.trench(t, kind, seed)
        assert np.array_equal(v, t[0] & z) and (k & t[0] & ~v).sum() < 12  # עד תריסר תאים: עיגול של גבול המצולע


def test_a_hand_drawn_line_moves_a_little():
    z = np.zeros((128, 128), bool)
    z[30:90, 30:90] = True
    o = [T.by_hand(z, [1, i]) for i in range(20)]
    core, far = np.zeros_like(z), np.ones_like(z)
    core[36:84, 36:84] = True
    far[24:96, 24:96] = False
    assert (
        all((q | ~core).all() and not (q & far).any() for q in o)
        and 20 < np.mean([(q ^ z).sum() for q in o]) < 400
        and abs(np.mean([q.sum() for q in o]) / z.sum() - 1) < 0.03
    )


def test_every_way_keeps_the_found_walls_known():
    t = house()
    z = T.trench(t, "window", [61, 3, 0])
    w = t[0] & z
    for way in T.WAYS:
        c, d = T.given(w, z, way, 160)
        assert (
            c.shape == (2, 160, 160)
            and c[0].sum() == w.sum()
            and (c[1] | ~c[0]).all()
            and c[1].sum() <= (z | w).sum() + 2
        )
    a = {k: T.given(w, z, k, 160)[0][1].sum() for k in T.WAYS}
    assert a["inside"] <= a["near"] <= a["full"]


def test_the_comparison_is_paired(monkeypatch, tmp_path):
    """רשת מדומה: עם הקו היא מחזירה את המבנה הנכון, בלעדיו רק את מה שנמצא. ההפרש צריך להיות 1, והתנאי עובר.
    כשהסדר הפוך הוא נכשל."""
    X = np.stack([np.roll(house(), 3 * i, 2) for i in range(4)])
    S = A.G.SITES[:4]

    def sites():
        for s in S:
            C = []
            for i, t in enumerate(X):
                for j, k in enumerate(M.KINDS):
                    r = np.random.default_rng([71, S.index(s), i, j])
                    C.append((i, np.stack(M.dig(t, k, r, f=float(r.uniform(0.3, 0.65))))))
            yield s, S.index(s) + 1, X, None, C, np.zeros((len(C), 22, 8), np.float32)

    monkeypatch.setattr(A, "O", tmp_path)
    monkeypatch.setattr(A, "W", tmp_path)
    monkeypatch.setattr(T.E, "sites", sites)
    monkeypatch.setattr(T.H, "load", lambda *a: None)
    A.write("choice_2.json", dict(app="plain_x+facts_y@800:walls:160"))
    A.write("choice_3.json", dict(net="plain_x"))
    A.write("outline_dev.json", dict(choice="full"))
    right = lambda I: np.stack([np.stack([np.pad(X[n // 3], ((0, 0), (0, 32), (0, 32)))] * 8) for n in range(len(I))])

    def draw(m, I, F, k, N, seed=78):
        P = right(I)
        return np.stack([np.stack([[np.roll(a, d, (0, 1)) for a in p] for p in q]) for q, (_, d) in zip(P, I)])

    found = lambda I: np.stack([np.stack([np.stack([c[0]] * 3)] * 8) for c, _ in I])
    for good in (True, False):
        for f in tmp_path.glob("*.npz"):
            f.unlink()
        monkeypatch.setattr(A, "draw", draw if good else lambda m, I, F, k, N, seed=78: found(I))
        for s, g, X_, ids, C, F in sites():
            I = [A.given(c[0], "walls", 160) for _, c in C]
            P = found(I) if good else draw(None, I, F, 8, 160)
            np.savez_compressed(
                tmp_path / f"app_{s}.npz",
                P=np.packbits(P, axis=-1),
                shift=np.array([d for _, d in I]),
                side=160,
                pick=np.zeros(len(I), int),
            )
        T.test()
        q = A.read("outline.json")["test"]
        assert q["O-1"]["ok"] == good and abs(q["O-1"]["diff"]) > 0.9 and q["f1"]["outline" if good else "app"] > 0.97

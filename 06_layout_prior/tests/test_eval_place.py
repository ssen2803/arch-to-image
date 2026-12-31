"""המבחן המשלים: החפירה מונחת ברשת כמו ביישום, והתוצאה חוזרת בדיוק למקום שלה."""

import json, sys
from pathlib import Path
import numpy as np, pytest

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import eval_place as P


def house():
    t = np.zeros((3, 128, 128), bool)
    t[0, 30:90, 40:100] = True
    t[0, 32:88, 42:98] = False
    t[0, 30:90, 69:71] = True
    t[1, 30:90, 40:100] = True
    c = np.zeros((2, 128, 128), bool)
    c[1, 30:60, 40:75] = True
    c[0] = t[0] & c[1]
    return t, c


@pytest.mark.parametrize("N,many", [(128, False), (128, True), (160, False)])
def test_every_proposal_returns_to_the_place_of_the_dig(N, many):
    t, c = house()
    C, D = P.places(c, np.zeros((22, 8), np.float32), N, many, np.random.default_rng(0))
    assert C.shape == (P.K, 2, N, N) and D.shape == (P.K, 2) and (len({tuple(d) for d in D.tolist()}) > 3) == many
    o = (P.B - 128) // 2
    for q, d in zip(C, D):
        assert (P.back(q[0], d) == P.put(c[0], o, o, P.B)).all() and q[1].sum() == c[1].sum()


def test_the_shown_proposal_is_chosen_after_all_return_to_the_same_place():
    """כל ההצעות זהות אבל כל אחת במקום אחר ברשת, ואחת שונה מכולן: היא לא נבחרת."""
    t, c = house()
    F = np.zeros((22, 8), np.float32)
    C, D = P.places(c, F, 128, True, np.random.default_rng(1))
    at = lambda a, d: np.stack([P.put(q, *map(int, d), 128) for q in a])
    X = np.stack([at(t, d) for d in D])
    odd = t.copy()
    odd[0] = c[0]
    odd[0, 95:97, 10:120] = True
    X[0] = at(odd, D[0])
    assert P.pick(X, C, F, D) != 0


def test_one_dig_goes_through_both_arms_and_the_score(tmp_path, monkeypatch):
    """בלי כרטיס מסך: מודל שמחזיר את האמת מקבל ציון מלא, גם כשההצעות במקומות מקריים."""
    import facts2_model, train_period as tp

    t, c = house()
    F = np.zeros((1, 22, 8), np.float32)
    S = P.G.SITES
    monkeypatch.setattr(P, "O", tmp_path)
    monkeypatch.setattr(P, "W", tmp_path / "w")
    monkeypatch.setattr(P.E, "W", tmp_path / "w")
    (tmp_path / "place_choice.json").write_text(json.dumps(dict(side=128, spots=True)))
    monkeypatch.setattr(
        P.E, "sites", lambda: iter([(s, 1 + i % 4, t[None], ["x"], [(0, c)], F) for i, s in enumerate(S)])
    )
    monkeypatch.setattr(P.E, "best", lambda: "x.pt")
    monkeypatch.setattr(P.torch, "load", lambda *a, **k: {})
    fake = type(
        "M",
        (),
        dict(load_state_dict=lambda s, d: None, eval=lambda s: s, parameters=lambda s: iter([P.torch.zeros(1)])),
    )
    monkeypatch.setattr(facts2_model, "net", lambda b: fake())
    monkeypatch.setattr("wide.widen", lambda m, N: m)

    def sample(m, C, k, seed, steps, bs):
        D = [(np.argwhere(q[1]).min(0) - np.argwhere(c[1]).min(0)) for q in C]
        return np.stack([np.stack([P.put(a, *map(int, d), 128) for a in t])[None] for d in D])

    monkeypatch.setattr(tp, "sample", sample)
    monkeypatch.setattr(P.E, "cut", lambda m: 0.5)
    monkeypatch.setattr(P.E, "prob", lambda m, C, F, b: sample(m, C, 1, 0, 50, 9)[:, 0].astype(np.float32))
    [P.arm(a) for a in ("diffusion", "regress")]
    P.E.W.mkdir(exist_ok=True)
    [P.E.save("extend", s, np.stack([c[0]] * 3)[None, None]) for s in S]
    (tmp_path / "results.json").write_text(json.dumps(dict(rows={s: dict(diffusion=dict(pick=[1.0])) for s in S})))
    P.score()
    q = json.loads((tmp_path / "results_place.json").read_text())
    assert (
        q["means"]["diffusion"] == 1 == q["means"]["regress"] > q["means"]["extend"]
        and q["spots"]
        and q["verdict"]["U-1"]["ok"]
        and q["verdict"]["U-3"]["diff"] == 0
    )


def test_the_best_placement_on_the_development_buildings_is_chosen(tmp_path, monkeypatch):
    d = tmp_path / "06/src"
    d.mkdir(parents=True)
    r = tmp_path / "08_reconstruction/results/place"
    r.mkdir(parents=True)
    monkeypatch.setattr(P, "HERE", d)
    monkeypatch.setattr(P, "O", tmp_path)
    monkeypatch.setattr(P.E, "best", lambda: "m.pt")
    for s, want in ((dict(spots=0.4, a=0.39), (128, True)), (dict(spots=0.38, a=0.39), (128, False))):
        (r / "canvas_m.json").write_text(
            json.dumps(
                {
                    "spots": dict(all=s["spots"]),
                    "128": dict(all=s["a"]),
                    "160": dict(all=0.3),
                    "192": dict(all=0.2),
                    "tiles192": dict(all=0.9),
                }
            )
        )
        P.choose()
        assert P.chosen() == want


def test_without_facts_the_most_similar_proposal_is_shown():
    """בלי עובדות אין מה לדרג לפיהן. ההצעה הדומה ביותר לאחרות מוצגת גם כשהיא האחרונה."""
    t, c = house()
    X = np.stack([t] * 8)
    for j in range(7):
        X[j, 0, 34 + 6 * j, 44:66] = True  # לכל הצעה אחרת יש קיר נוסף במקום משלה
    F = np.zeros((22, 8), np.float32)
    assert P.pick(X, c, F) == 7 and P.pick(X[::-1], c, F) == 0

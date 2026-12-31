import json, sys
from pathlib import Path
import numpy as np, pytest, torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app"), str(R.parent / "06_layout_prior/src")]
import from_report as fr, sure

C = [-2.8, 3.9, 0.6, -1.5]


def world(coef, n=30, seed=0):
    """תאי קיר של n מבנים בגדלים שונים, שנכונים בהסתברות של coef."""
    r = np.random.default_rng(seed)
    b = np.repeat(np.arange(n), r.integers(100, 900, n))
    X = sure.signs(r.integers(1, 17, len(b)) * 100 / 16, r.uniform(0.75, 14, len(b)))
    return X, (r.random(len(b)) < sure.guess(X, coef)).astype(float), b


def test_rate_rises_with_agreement_and_falls_with_distance():
    f = lambda s, d: float(sure.rate(s, d, C))
    assert (
        f(100, 1) > 0.85 > f(100, 6) > f(100, 14) > 0.3
        and f(25, 1) < 0.2
        and all(f(a, 2) < f(b, 2) for a, b in ((25, 50), (50, 75), (75, 100)))
    )
    seen = np.zeros((60, 60), bool)
    seen[:, 10] = True
    p = sure.percent(np.full((60, 60), 100), seen, C)
    assert (
        p.dtype == np.uint8
        and (p % 5 == 0).all()
        and p[5, 12] == p[5, 11] > p[5, 30] > p[5, 58]
        and (np.diff(p[5, 10:].astype(int)) <= 0).all()
    )
    assert (sure.away(np.zeros((4, 4), bool)) == sure.FAR).all() and sure.away(seen)[0, 20] == 2.5


def test_every_building_counts_the_same():
    b = np.array([7, 7, 7, 2])
    w = sure.even(b)
    assert w[:3].sum() == pytest.approx(w[3]) and w.sum() == pytest.approx(4)


def test_the_fit_finds_the_coefficients_and_keeps_its_promise_on_buildings_it_did_not_see():
    X, y, b = world(C)
    assert np.allclose(sure.fit(X, y, b), C, atol=0.45)
    p = sure.left_out(X, y, b)
    g, T = sure.gap(p, y, b)
    assert g < 0.04 and [a for a, _ in T] == sorted(a for a, _ in T) and len(T) == 5
    assert sure.gap(np.clip(p + 0.2, 0, 1), y, b)[0] > 0.12  # הבטחה גבוהה מדי נתפסת


def test_distance_helps_only_when_it_matters():
    for c, better in (([-2.8, 3.9, 0, -2], True), ([-2.8, 3.9, 0, 0], False)):
        X, y, b = world(c, seed=1)
        one = np.c_[X[:, 0], X[:, 0] ** 2]
        q = sure.compare(sure.left_out(X, y, b), sure.left_out(one, y, b), y, b, 200)
        assert (q["lo"] > 0 and q["diff"] >= 0.02) == better and q["lo"] <= q["diff"] <= q["hi"]


def test_the_measured_rate_belongs_to_one_model_and_not_to_tiles(monkeypatch):
    monkeypatch.setattr(sure, "load", lambda name="trust": {})
    assert sure.trusted('["m.pt"]') is None
    monkeypatch.setattr(sure, "load", lambda name="trust": dict(weights="m.pt", coef=C, buildings=42))
    assert (
        sure.trusted(json.dumps([1, ["m.pt", "straight 2"]])) == dict(coef=C, n=42)
        and sure.trusted('["other_m.pt"]') is None
        and sure.trusted('["m.pt", "mosaic 48"]') is None
    )
    q = dict(share=np.full((4, 4), 90), seen=np.zeros((4, 4), bool))
    a, r = sure.shown(q, '["other_m.pt"]')  # מודל שלא נמדד: כמה הצעות מסכימות
    assert (a == 90).all() and r is None
    assert sure.shown(q, '["m.pt", "mosaic 48"]') == sure.shown(q, '["other_m.pt", "mosaic 48"]') == (None, None)


def test_the_name_may_be_written_with_or_without_the_ending_of_the_file(monkeypatch):
    monkeypatch.setattr(sure, "load", lambda name="trust": dict(weights="a+b@700~2", coef=C, buildings=42))
    assert (
        sure.trusted('["a+b@700~2.pt", "straight 4"]') == sure.trusted('["a+b@700~2"]') == dict(coef=C, n=42)
        and sure.trusted('["a+b@700.pt"]') is None
        and sure.trusted('["xa+b@700~2.pt"]') is None
    )


def test_the_percentages_were_measured_on_the_network_that_the_app_uses():
    """מי שמחליף רשת ולא מודד שוב (place_test.py trust, sure) היה מקבל יישום בלי אחוזים, בלי שום הודעה."""
    import from_report as fr

    assert sure.trusted(json.dumps([fr.WEIGHTS])), "run place_test.py trust and sure for the new network"


def test_the_app_says_how_the_percentages_did_on_new_buildings(monkeypatch):
    import labels

    J = dict(
        trust=dict(weights="m", coef=C, buildings=42),
        sure_test={"weights": "m", "buildings": 46, "gap": 0.036, "each": 0.137, "pass": {"S-1": True}},
    )
    monkeypatch.setattr(sure, "load", lambda name="trust": J.get(name, {}))
    assert sure.checked() == dict(test=[46, 4, 14])
    t = labels.built("sure.png", True, dict(trust=dict(n=42, expect=60, **sure.checked())))
    assert (
        "46 מבנים אחרים" in t
        and "ב-4 נקודות על כולם יחד" in t
        and "ב-14 נקודות בתוך בניין אחד" in t
        and "מבנים אחרים" not in labels.built("sure.png", True, dict(trust=dict(n=42, expect=60)))
    )
    J["sure_bare"] = dict(weights="m", promised=0.602, there=0.5)  # בלי אף עובדה, מדידה נפרדת
    assert sure.checked() == dict(test=[46, 4, 14], bare=[60, 50])
    u = labels.built("sure.png", True, dict(trust=dict(n=42, expect=60, **sure.checked())))
    assert "עובדות מהמבנה השלם" in t and "בלי אף עובדה הובטחו 60%, והקיר היה שם ב-50%" in u and "בלי אף עובדה" not in t
    J["sure_bare"]["weights"] = "other"
    assert sure.checked() == dict(test=[46, 4, 14])
    J["sure_test"]["pass"] = {"S-1": False}
    assert sure.checked() == {}
    J["sure_test"].update({"pass": {"S-1": True}, "weights": "other"})
    assert sure.checked() == {}
    del J["sure_test"]
    assert sure.checked() == {}


def test_each_building_can_be_off_while_all_of_them_together_are_right():
    b = np.repeat([0, 1], 1000)
    p = np.full(2000, 0.5)
    y = np.r_[np.arange(1000) < 700, np.arange(1000) < 300].astype(float)
    assert abs(sure.each(p, y, b) - 0.2) < 1e-9 and abs(np.average(p) - np.average(y)) < 1e-9


def test_the_app_says_what_happened_on_real_excavations(monkeypatch):
    """רק כשזה נמדד על אותו מודל, ורק כשההפרש אינו זניח."""
    import labels

    J = dict(
        trust=dict(weights="m.pt", coef=C, buildings=42),
        sure_real=dict(weights="m.pt", plans=12, promised=0.67, there=0.53),
    )
    monkeypatch.setattr(sure, "load", lambda name="trust": J.get(name, {}))
    q = dict(share=np.zeros((4, 4)), seen=np.zeros((4, 4), bool))
    assert sure.shown(q, '["m.pt"]')[1] == dict(n=42, real=[67, 53, 12])
    t = labels.built("sure.png", True, dict(trust=dict(n=42, expect=60, real=[67, 53, 12])))
    assert "67%" in t and "53%" in t and "גבוה מדי" in t and "12 תוכניות" in t
    J["sure_real"].update(there=0.65)
    assert sure.shown(q, '["m.pt"]')[1] == dict(n=42)
    J["sure_real"].update(there=0.5, weights="other.pt")
    assert sure.field() == {}
    del J["sure_real"]
    assert sure.field() == {} and "גבוה מדי" not in labels.built("sure.png", True, dict(trust=dict(n=42, expect=60)))


def test_without_any_fact_the_app_uses_the_calibration_that_was_made_without_facts(monkeypatch):
    """רק כשהכיול הנפרד עבר את המבחן שלו, הוא של אותו מודל, והתוכנית נשמרה עם הסימון שהרשתות לא קיבלו אף עובדה."""
    import labels

    J = dict(
        trust=dict(weights="m.pt", coef=[0.3, 0.6], buildings=42),
        sure_test={"weights": "m.pt", "buildings": 46, "gap": 0.036, "each": 0.137, "pass": {"S-1": True}},
        sure_real=dict(weights="m.pt", plans=12, promised=0.5, there=0.26),
        sure_bare=dict(weights="m.pt", promised=0.6, there=0.5),
        trust_bare={
            "weights": "m.pt",
            "coef": [-0.2, 0.6],
            "buildings": 42,
            "pass": {"T-1": True, "T-2": True},
            "test": dict(after=dict(plans=46, gap=0.041, each=0.152)),
        },
        real_bare=dict(
            weights="m.pt",
            real=dict(after=dict(plans=12, promised=0.42, there=0.26)),
            line=dict(after=dict(plans=12, promised=0.45, there=0.33)),
        ),
    )
    monkeypatch.setattr(sure, "load", lambda name="trust": J.get(name, {}))
    q = dict(share=np.zeros((4, 4)), chance=np.full((4, 4), 50), seen=np.zeros((4, 4), bool))
    see = lambda **k: (lambda a, r: (int(a[0, 0]), r["real"][:2]))(*sure.shown(dict(q, **k), '["m.pt"]'))
    old, no = (55, [50, 26]), np.bool_(False)
    assert see() == see(told=np.bool_(True)) == old
    assert see(told=no) == (45, [42, 26]) and see(told=no, ring=np.bool_(True)) == (45, [45, 33])
    t = labels.built("sure.png", True, dict(trust=dict(n=42, expect=45, **sure.checked(False))))
    assert "ב-4 נקודות על כולם יחד, וב-15" in t and "גם שם לא הייתה אף עובדה" in t and "מהמבנה השלם" not in t
    assert sure.checked() == dict(test=[46, 4, 14])  # המשפט "בלי אף עובדה הובטחו 60%" כבר לא נכון
    was = dict(test=[46, 4, 14], bare=[60, 50])
    J["trust_bare"]["pass"]["T-2"] = False
    assert see(told=no) == old and sure.checked(False) == sure.checked() == was
    J["trust_bare"].update({"pass": {"T-1": True, "T-2": True}, "weights": "other.pt"})
    assert see(told=no) == old and sure.checked(False) == sure.checked() == was


def test_with_an_outline_the_app_quotes_the_measurement_that_was_made_with_one(monkeypatch):
    J = dict(
        trust=dict(weights="m.pt", coef=C, buildings=42),
        sure_real=dict(weights="m.pt", plans=12, promised=0.67, there=0.53),
        sure_line=dict(weights="m.pt", test={}, real=dict(plans=12, promised=0.7, there=0.6)),
    )
    monkeypatch.setattr(sure, "load", lambda name="trust": J.get(name, {}))
    q = dict(share=np.zeros((4, 4)), seen=np.zeros((4, 4), bool))
    real = lambda **k: sure.shown(dict(q, **k), '["m.pt"]')[1].get("real")
    assert real() == real(ring=np.bool_(False)) == [67, 53, 12] and real(ring=np.bool_(True)) == [70, 60, 12]
    J["sure_line"]["real"].update(there=0.68)
    assert real(ring=True) is None
    J["sure_line"].update(weights="other.pt")
    assert real(ring=True) is None and real() == [67, 53, 12]
    del J["sure_line"]
    assert real(ring=True) == [67, 53, 12]


def test_the_rate_is_measured_on_the_shown_walls(monkeypatch):
    """place_test.trust: רק קירות של ההצעה הראשונה, רחוק ממה שנמצא. קיר שכל ההצעות מסכימות עליו ונמצא באמת
    נספר נכון, וקיר שרק אחת הציעה ואינו קיים נספר שגוי."""
    import place_test as pt

    w = np.zeros((128, 128), bool)
    w[40:42, 40:80] = True
    real = w.copy()
    real[40:80, 40:42] = True
    far = w.copy()
    far[40:80, 78:80] = True
    t = lambda *m: (np.any(m, 0), np.ones_like(w), np.zeros_like(w))
    good, both = t(w, real), t(w, real, far)
    y, x = np.where(w)
    s = (y.min(), x.min())
    Z = [(0.0, both, w, s)] + [(0.0, good, w, s)] * 3
    monkeypatch.setattr(fr, "completer", None)
    monkeypatch.setattr(fr, "around", lambda r, F, seed: (Z, np.stack([z[1][0] for z in Z]), None))
    q = ("a", "window", np.stack([w, w]), t(real), np.zeros((22, 8), np.float32))
    E = pt.trust(None, [q] * 5, "walls")
    a = E[E[:, 0] == 1]
    all_, one = a[a[:, 1] == 100], a[a[:, 1] == 25]
    assert (
        len(all_) > 50
        and all_[:, 3].all()
        and len(one) > 50
        and one[:, 3].mean() < 0.1
        and len(all_) + len(one) == len(a)
        and (a[:, 2] > 0.75).all()
        and a[:, 2].max() == pytest.approx(38 / 4, abs=0.3)
    )
    G = pt.grid(E, E[:, 0].astype(int))
    assert (
        G["right"][4][1] == 1
        and G["right"][1][3] == 0
        and G["cells"][2] == [0] * 4
        and sum(map(sum, G["cells"])) == len(E)
    )
    wide = np.zeros((128, 128), bool)
    wide[4:6, 2:126] = True
    q = ("a", "window", np.stack([wide, wide]), t(wide), np.zeros((22, 8), np.float32))
    assert not len(pt.trust(None, [q], "walls"))  # חפירה רחבה מרשת אחת מושלמת בריבועים, והיישום לא מראה לה אחוזים


class Guess(torch.nn.Module):
    """שתי רשתות (mean_start.Pair), כשהרשת הרגילה יודעת רק להציע קיר ארבעה מטרים ממזרח לכל קיר שנמצא."""

    t0 = 800

    def __init__(self):
        super().__init__()
        self.w, self.n = torch.nn.Parameter(torch.zeros(1)), []

    def mean(self, c, f):
        self.n.append(len(c))
        return torch.roll(c[:, :1].float(), 16, 3).repeat(1, 3, 1, 1) * 0.6


def test_a_measurement_that_was_cut_continues_from_the_same_dig(monkeypatch, tmp_path):
    """place_test.trust עם keep: חפירה שכבר נשמרה לא מחושבת שוב, והתוצאה זהה לריצה אחת רצופה."""
    import place_test as pt

    w = np.zeros((128, 128), bool)
    w[40:42, 40:80] = True
    real = w.copy()
    real[40:80, 40:42] = True
    y, x = np.where(w)
    done = []

    def around(r, F, seed):
        if len(done) == 3 and seed == 3:
            raise KeyboardInterrupt
        done.append(seed)
        m = real if seed != 1 else w  # בחפירה 1 אין שום קיר מוצע, ולכן נשמרת לה טבלה ריקה
        return [(0.0, (m, np.ones_like(w), np.zeros_like(w)), w, (y.min(), x.min()))], np.stack([m] * 2), None

    monkeypatch.setattr(fr, "completer", None)
    monkeypatch.setattr(fr, "around", around)
    Q = [("a", "window", np.stack([w, w]), np.stack([real, w, w]), np.zeros((22, 8), np.float32))] * 5
    with pytest.raises(KeyboardInterrupt):
        pt.trust(None, Q, "walls", tmp_path)
    assert done == [0, 1, 2] and len(list(tmp_path.glob("*.npy"))) == 3
    done.append(9)
    E = pt.trust(None, Q, "walls", tmp_path)
    assert done == [0, 1, 2, 9, 3, 4]
    assert np.array_equal(E, pt.trust(None, Q, "walls")) and 1 not in E[:, 0] and set(E[:, 0]) == {0, 2, 3, 4}


def test_the_chance_of_a_wall_sits_where_the_network_put_it():
    """from_plan.chance: אותו מקום ביחס למה שנמצא, גם ברשת גדולה וגם כשמנסים כמה מקומות, ועד חצי מטר מהקיר המוצע."""
    import from_plan as fp

    w = np.zeros((40, 20), bool)
    w[:, 3] = True
    F = np.zeros((22, 8), np.float32)
    P = fp.PAD
    for side, many in ((160, 1), (128, 6)):
        m = Guess()
        q = fp.chance(m, w, np.zeros_like(w), F, 6, side=side)
        assert (
            m.n == [many]
            and q.dtype == np.uint8
            and q.shape == (2 * P + 40,) * 2
            and (q[P + 5 : P + 35, P + 17 : P + 22] == 60).all()
            and not q[P + 5 : P + 35, P + 23 :].any()
            and not q[P + 5 : P + 35, : P + 16].any()
        )
    assert fp.chance(torch.nn.Identity(), w, np.zeros_like(w), F) is None


def test_with_two_networks_the_rate_is_the_calibrated_guess(monkeypatch):
    """שני מקדמים: האחוז בא מהסיכוי של הרשת הרגילה, בלי קשר להסכמה. בלי המפה שלה, או למודל אחר, נשאר אחוז ההצעות."""
    q = dict(
        share=np.full((4, 4), 100, np.uint8),
        chance=np.repeat(np.uint8([[5, 30, 60, 95]]), 4, 0),
        seen=np.eye(4, dtype=bool),
    )
    monkeypatch.setattr(sure, "load", lambda name="trust": dict(weights="a_s0+b_s0@800", coef=[0.0, 1.0], buildings=42))
    key = json.dumps(["a_s0+b_s0@800"])
    A, r = sure.shown(q, key)
    assert r == dict(n=42) and A[0].tolist() == [5, 30, 60, 95]
    monkeypatch.setattr(
        sure, "load", lambda name="trust": dict(weights="a_s0+b_s0@800", coef=[-1.0, 0.5], buildings=42)
    )
    B = sure.shown(q, key)[0][0]
    assert (np.diff(B.astype(int)) > 0).all() and B[3] < 65  # הכיול מוריד הבטחה גבוהה מדי
    for k, z in ((key, {a: b for a, b in q.items() if a != "chance"}), ('["b_s0"]', q)):
        A, r = sure.shown(z, k)
        assert r is None and (A == 100).all()
    import place_test as pt

    E = np.array([[0, 100, 2.0, 1, 80], [0, 50, 2.0, 0, 20.0]])
    X, one, y = pt.signs(E, "a_s0+b_s0@800")
    assert (
        X.shape == (2, 1)
        and X[0, 0] == pytest.approx(np.log(4))
        and one.shape == (2, 2)
        and pt.signs(E, "b_s0")[0].shape == (2, 3)
    )

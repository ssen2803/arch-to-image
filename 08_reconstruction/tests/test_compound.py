import sys
from pathlib import Path
import numpy as np

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import compound as cp, from_plan as fp, from_report as fr, scene as sc


def house(H=40, W=48, t=3, door=5):
    """שני חדרים ופתח ביניהם."""
    w = np.zeros((H, W), bool)
    w[:t] = w[-t:] = w[:, :t] = w[:, -t:] = True
    w[:, W // 2 : W // 2 + t] = True
    w[H // 2 : H // 2 + door, W // 2 : W // 2 + t] = False
    return w


def site():
    """שלושה בתים, שבר ליד אחד מהם ושבר רחוק מכולם."""
    g = np.zeros((150, 220), bool)
    g[5:45, 5:53] |= house()
    g[70:110, 20:68] |= house()
    g[20:80, 120:200] |= house(60, 80)
    g[100:103, 72:76] = True
    g[130:133, 150:160] = True
    return g


def grow(m, C, F, seeds, gw):
    """במקום המודל: מלבן גדול יותר מהקירות שנחפרו, בלי להתחשב בשכנים, ועם חצר."""
    r = np.random.default_rng(0)
    P = np.zeros((len(C), 3, *C.shape[2:]), bool)
    for p, c in zip(P, C):
        y, x = np.where(c[0])
        a, b, q, d = (
            max(2, y.min() - r.integers(0, 30)),
            min(125, y.max() + r.integers(0, 30)),
            max(2, x.min() - r.integers(0, 30)),
            min(125, x.max() + r.integers(0, 30)),
        )
        p[1, a:b, q:d] = True
        p[0] = p[1]
        p[0, a + 3 : b - 3, q + 3 : d - 3] = False
        p[2, a + 8 : a + 24, q + 8 : q + 24] = True
    return P


def test_walls_are_grouped_into_buildings():
    L = cp.split(site(), 2.0)
    assert (
        L.max() == 3
        and L.min() == -1
        and (L[20:80, 120:200] <= 1).all()
        and set(np.unique(L[70:110, 20:76])) == {0, 2}
        and L[131, 155] == -1
    )  # 1 הוא הגדול, השבר הקרוב הצטרף והרחוק לא
    two = np.zeros((40, 110), bool)
    two[:, :48] = house()
    two[:, 60:108] = house()
    assert cp.split(two, 2.0).max() == 2 and cp.split(two, 4.0).max() == 1  # 3 מ' ביניהם: המשתמש קובע


def test_only_a_large_plan_is_split_unless_the_user_says_so():
    g = site()
    assert cp.wanted(g, {}).max() == 3 and cp.wanted(g, dict(buildings="one")) is None
    small = g[:110, :100]
    assert (
        cp.wanted(small, {}) is None
        and cp.wanted(small, dict(buildings="many")).max() == 2
        and cp.wanted(house(), dict(buildings="many")) is None
    )


def test_buildings_never_overlap_and_what_was_found_stays():
    g = site()
    L = cp.split(g)
    Z = cp.complete(None, g, np.zeros_like(g), L, fill=grow)
    (w, full, _), P = Z["plan"], Z["part"]
    assert (w | ~Z["seen"]).all() and Z["seen"].sum() == g.sum() and ((w | full) <= (P != 0)).all() and Z["left"] == []
    assert (
        (P < 0).sum() == 30
        and all((s[0] | ~Z["seen"]).all() for s in Z["shows"])
        and len(Z["shows"]) == 8
        and Z["agree"].max() <= 1
    )
    from scipy import ndimage as ni

    assert all(
        not (ni.binary_dilation(P == a) & (P == b)).any() for a in (1, 2, 3) for b in (1, 2, 3) if a != b
    )  # יש מעבר בין כל שני מבנים
    assert (w & ~Z["seen"]).any() and (fp.put(L == 1, *cp.canvas(g)[1], len(w)) <= (P == 1)).all()


def test_every_proposal_keeps_its_own_map_of_buildings():
    """המבנים גדלים אחרת בכל הצעה. עם המפה של ההצעה הראשונה, קירות של הצעה אחרת היו נעלמים מהסצנה."""
    g = site()
    Z = cp.complete(None, g, np.zeros_like(g), cp.split(g), fill=grow)
    W = np.stack([s[0] for s in Z["shows"]])
    assert (
        (W <= (Z["parts"] != 0)).all()
        and (Z["parts"][0] == Z["part"]).all()
        and any((W[q] & (Z["part"] == 0)).any() for q in range(1, 8))
    )
    N = Z["near"]
    assert (
        N.max() == 100
        and (N[:, Z["seen"] & (Z["part"] > 0)] == 100).all()
        and not N[Z["parts"] <= 0].any()
        and all(N[q][W[q] & (Z["parts"][q] > 0)].min() > 0 for q in range(8))
    )  # קיר שנחפר נמצא בכל ההצעות
    from scipy import ndimage as ni

    assert all(
        not (ni.binary_dilation(P == a) & (P == b)).any()
        for P in Z["parts"]
        for a in (1, 2, 3)
        for b in (1, 2, 3)
        if a != b
    )  # גם בהצעות האחרות יש מעבר בין המבנים


def test_building_that_is_too_large_is_left_as_found(monkeypatch):
    monkeypatch.setattr(fp, "LIMIT", 118)
    g = np.zeros((130, 260), bool)
    g[:, :130] = house(130, 130)
    g[10:50, 200:248] = house()
    L = cp.split(g)
    Z = cp.complete(None, g, np.zeros_like(g), L, fill=grow)
    assert (
        Z["left"] == [1]
        and (Z["plan"][0][Z["part"] == 1] == Z["seen"][Z["part"] == 1]).all()
        and (Z["plan"][0] & ~Z["seen"])[Z["part"] == 2].any()
    )


def test_a_single_straight_wall_is_a_building_too():
    g = np.zeros((60, 200), bool)
    g[5, 10:60] = True
    g[20:60, 120:168] = house()
    L = cp.split(g)
    Z = cp.complete(None, g, np.zeros_like(g), L, fill=grow)
    assert L.max() == 2 and (Z["plan"][0] | ~Z["seen"]).all()


def test_every_building_stands_in_the_scene_with_its_sources():
    g = site()
    Z = cp.complete(None, g, np.zeros_like(g), cp.split(g), fill=grow)
    U = [
        dict(kind="feature", name="upper_story", v=[], quote="two storeys", src=1),
        dict(kind="feature", name="cistern", v=[], quote="A cistern in the court", src=1),
        dict(kind="feature", name="winepress", v=[], quote="A winepress 2 m west of the building", src=1),
    ]
    S, info = fr.build(Z["plan"], U, np.stack([Z["seen"]] * 2), upper=2, part=Z["part"])
    o, k = fr.origin(Z["plan"]), 2
    assert info["buildings"] == 3 and info["upper"] == 2 and info["court"]
    j = int(o / S.res)
    n = len(Z["seen"])
    e = (S.src[0, j : j + k * n, j : j + k * n] == sc.EXC).reshape(n, k, n, k).mean((1, 3))
    assert (e[Z["seen"]] >= 0.5).all() and (
        e[~Z["seen"]] <= 0.5
    ).all()  # כל תא של קיר שנחפר עומד במקומו ומסומן ככזה. הצבע חורג לתא השכן לכל היותר בחצי תא (12 ס"מ), כמו במבנה יחיד
    P = {f["name"]: f for f in info["features"]}
    assert (
        P["upper_story"]["placed"]
        and "באיזה מבנה" in P["upper_story"]["assumed"]
        and "באיזה מבנה" in P["cistern"]["assumed"]
        and all(f["placed"] or "assumed" not in f for f in P.values())
    )
    lone = np.kron(Z["part"] < 0, np.ones((k, k), bool))
    top = S.hi.max(0)[j : j + len(lone), j : j + len(lone)]
    assert top[lone].max() <= 0.6 and top[np.kron(Z["part"] == 3, np.ones((k, k), bool))].max() > 3  # שבר נשאר נמוך
    B, _ = fr.build(Z["plan"], U, np.stack([Z["seen"]] * 2), part=Z["part"], bare=True)
    assert (B.src == sc.EXC).any() and not (B.src == sc.MODEL).any()


def test_close_view_shows_one_building():
    g = site()
    Z = cp.complete(None, g, np.zeros_like(g), cp.split(g), fill=grow)
    a = cp.focus(Z["plan"], Z["part"])
    assert (a[0] <= (Z["part"] == 1)).all() and a[0].any() and cp.focus(Z["plan"], Z["part"], True)[2].any()


def test_check_picture_has_a_frame_for_each_building():
    im = np.asarray(cp.picture(cp.split(site())))
    assert (im == (40, 90, 170)).all(-1).any() and (im == (70, 62, 52)).all(-1).any() and max(im.shape) <= 1100


def test_an_open_building_that_was_not_completed_does_not_vanish(monkeypatch):
    """שלושה קירות פתוחים, 35 מ' אורך: אין חלל סגור ואין השלמה. בסצנה הם נשארים קיר נמוך שנמצא בחפירה."""
    monkeypatch.setattr(fp, "LIMIT", 118)
    big = np.zeros((60, 140), bool)
    big[:3] = big[:, :3] = big[-3:] = True
    g = np.zeros((130, 260), bool)
    g[:60, :140] = big
    g[85:125, 180:228] = house()
    L = cp.split(g)
    Z = cp.complete(None, g, np.zeros_like(g), L, fill=grow)
    assert Z["left"] == [1]
    S, info = fr.build(Z["plan"], [], C=np.stack([Z["seen"]] * 2), part=Z["part"])
    o = fr.origin(Z["plan"])
    y, x = np.where(Z["seen"] & (Z["part"] == 1))
    j = ((o + (y + 0.5) * 0.25) / S.res).astype(int), ((o + (x + 0.5) * 0.25) / S.res).astype(int)
    m, s = S.mat[(slice(None), *j)], S.src[(slice(None), *j)]
    assert (
        ((m > 0) & (s == sc.EXC)).any(0).mean() > 0.97
        and S.hi[(slice(None), *j)].max() <= 0.6
        and cp.chief(Z["plan"], Z["part"]) == 2
        and info["peak"] > 2
    )


def test_what_was_found_and_the_reconstruction_share_the_same_surroundings():
    g = site()
    L = cp.split(g)
    Z = cp.complete(None, g, np.zeros_like(g), L, fill=grow)
    k = dict(C=np.stack([Z["seen"]] * 2), part=Z["part"])
    S, _ = fr.build(Z["plan"], [], **k)
    B, _ = fr.build(Z["plan"], [], **k, bare=True, foot=S.foot)
    assert S.marks == B.marks and len(S.marks) > 3 and np.array_equal(S.g, B.g)
    from scipy import ndimage as ni

    far = ~ni.binary_dilation(S.foot["foot"], iterations=2)
    assert np.array_equal(
        (S.mat > 0).any(0) & far, (B.mat > 0).any(0) & far
    )  # קו הקיר עצמו שונה בתא אחד (12 ס"מ): קירות נמוכים לא עוברים החלקה


def test_paths_lead_from_the_doors_and_are_marked_as_mood():
    from scipy import ndimage as ni
    import render3d as r3

    g = site()
    L = cp.split(g)
    Z = cp.complete(None, g, np.zeros_like(g), L, fill=grow)
    S, info = fr.build(Z["plan"], [], C=np.stack([Z["seen"]] * 2), part=Z["part"])
    w = S.gm == sc.PATH
    assert w.any() and not (w & (S.mat[0] == sc.WALL)).any() and w[-8:].any() and "gates" not in info
    d = ni.distance_transform_edt(~w) * S.res
    assert (
        len(S.foot["gates"]) >= 3
        and min(d[int(y / S.res), int(x / S.res)] for x, y in S.foot["gates"]) < 3
        and not (S.mat[:, S.foot["yard"]] == sc.RUBBLE).any()
    )
    y, x = np.where(w & (S.mat == 0).all(0))
    i = len(y) // 2
    p = ((x[i] + 0.5) * S.res, (y[i] + 0.5) * S.res)
    o = r3.Render(S).shoot((p[0] + 0.5, p[1] + 1.0, S.g[y[i], x[i]] + 9.0), (*p, float(S.g[y[i], x[i]])), 3, (8, 8), 1)
    assert (o["mat"] == sc.PATH).mean() > 0.5 and (o["src"][o["mat"] == sc.PATH] == sc.MOOD).all()


def test_complete_buildings_stay_as_drawn():
    """רואים בתוכנית את המבנים בשלמותם: אף קיר לא נוסף, ושני מבנים לא נכנסים זה בזה."""
    g = site()
    L = cp.split(g)
    Z = cp.complete(None, g, np.zeros_like(g), L, fill=grow, whole=True)
    (w, full, _), P = Z["plan"], Z["part"]
    assert (
        w.sum() == g.sum()
        and (w == Z["seen"]).all()
        and Z["left"] == []
        and all((full & (P == i) & ~w).sum() > 500 for i in (1, 2, 3))
    )


def test_a_large_building_is_completed_once_the_limit_is_raised(monkeypatch):
    """אותו אתר: כשהגבול 30 מ' המבנה הגדול נשאר כפי שנמצא, וכשהוא 60 מ' הוא מושלם, ולא נכנס לשכן."""
    import torch
    from scipy import ndimage as ni

    monkeypatch.setattr(fp, "LIMIT", 240)
    g = np.zeros((130, 260), bool)
    g[:, :130] = house(130, 130)
    g[:, 60:] = False
    g[10:50, 200:248] = house()
    sizes = []

    def wide(m, C, F, seeds, gw, bs=16):
        sizes.append(C.shape[-1])
        r = np.random.default_rng(0)
        P = np.zeros((len(C), 3, *C.shape[-2:]), bool)
        for p, c in zip(P, C):
            y, x = np.where(c[0])
            a, b, q, d = y.min(), y.max() + 1, x.min(), min(c.shape[-1] - 2, x.max() + 40 + r.integers(0, 60))
            p[1, a:b, q:d] = True
            p[0] = p[1]
            p[0, a + 3 : b - 3, q + 3 : d - 3] = False
        return P

    L = cp.split(g)
    Z = cp.complete(torch.nn.Identity(), g, np.zeros_like(g), L, fill=wide)
    (w, _, _), P = Z["plan"], Z["part"]
    assert (
        Z["left"] == []
        and sorted(sizes) == [fp.SIDE, 208]
        and (w & ~Z["seen"] & (P == 1)).sum() > 100
        and (w | ~Z["seen"]).all()
        and not (ni.binary_dilation(P == 1) & (P == 2)).any()
    )


def test_with_two_networks_every_building_gets_its_own_chances():
    """odds: הסיכוי לפי הרשת הרגילה, רק בשטח של המבנה שהוא נמדד עליו."""
    import torch

    class Guess(torch.nn.Module):
        t0 = 800

        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def mean(self, c, f):
            return torch.full((len(c), 3, *c.shape[-2:]), 0.7)

    g = site()
    Z = cp.complete(Guess(), g, np.zeros_like(g), cp.split(g), fill=grow)
    O, P = Z["odds"], Z["parts"]
    assert (
        O.shape == P.shape
        and (O[P > 0] == 70).all()
        and not O[P <= 0].any()
        and cp.complete(None, g, np.zeros_like(g), cp.split(g), fill=grow)["odds"] is None
    )

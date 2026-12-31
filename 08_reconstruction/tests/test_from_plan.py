import sys
from pathlib import Path
import numpy as np, pytest

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import draw_plan as dp, from_plan as fp, straight as st

MODEL = (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists()


def house():
    """שני חדרים, וקיר שלישי שנחפר רק בחלקו."""
    w = np.zeros((128, 128), bool)
    w[30:70, 30:33] = w[30:33, 30:80] = w[67:70, 30:62] = w[30:70, 54:57] = True
    w[30:50, 77:80] = True
    a = np.zeros_like(w)
    a[33:67, 33:54] = True
    b = np.zeros_like(w)
    b[33:67, 57:77] = True
    return w, a, b


def test_turning_the_plan_north_up():
    m = np.zeros((40, 60), bool)
    m[5, 50] = True
    L = [dict(kind="L", box=[49.5, 4.5, 51.5, 6.5])]  # הסימן מימין למעלה
    for n, (y, x) in dict(up=(5, 50), right=(9, 5), down=(34, 9), left=(50, 34)).items():
        o, q = fp.upright(m, L, n)
        a, b = np.argwhere(o)[0]
        assert (a, b) == (y, x), n
        assert abs(q[0]["box"][0] - (b + 0.5)) <= 1 and abs(q[0]["box"][1] - (a + 0.5)) <= 1, n
    assert (fp.upright(m, L, "none")[0] == m).all()


def test_floor_is_known_only_where_a_label_says_so():
    w, a, b = house()
    tag = lambda y, x: dict(kind="L", box=[x, y, x + 1, y + 1])
    f = fp.floors(w, [tag(50, 43)], 1 / fp.RES)
    assert f[a].all() and not f[b].any() and not (f & w).any()  # חדר סגור עם תווית: כולו רצפה
    f = fp.floors(w, [tag(50, 66)], 1 / fp.RES)
    assert f[50, 66] and f.sum() < 40  # חדר פתוח: רק סביב התווית
    assert not fp.floors(w, [dict(tag(50, 43), kind="W")], 1 / fp.RES).any()


def test_excavated_walls_always_stay():
    w, a, b = house()
    y, x = np.where(w)
    v = w[y.min() : y.max() + 1, x.min() : x.max() + 1]
    F = np.zeros((22, 8), np.float32)
    F[0, :3] = 1, 24, 16
    F[0, 5] = 1

    def fill(m, C, F, seeds, gw):
        r = np.random.default_rng(0)
        P = np.zeros((len(C), 3, *C.shape[2:]), bool)
        P[:, 0] = C[:, 0] & (r.random((len(C), *C.shape[2:])) > 0.5)
        P[:, 1, 20:110, 20:110] = True
        return P  # מודל שמוחק חצי מהקירות

    Z = fp.complete(None, v, np.zeros_like(v), F, 4, 2, fill=fill)
    assert len(Z) == 8 and all((t[0] | ~s).all() and s.sum() == v.sum() for _, t, s, _ in Z)
    assert (len({q[3] for q in Z}) > 1) == (fp.SIDE == 128) and all(
        (fp.local(s, at, v.shape) == fp.local(Z[0][2], Z[0][3], v.shape)).all() for _, _, s, at in Z
    )  # ברשת של 32 מ' מקומות שונים, בגדולה ממנה תמיד באמצע. אחרי יישור: אותו דבר


def test_a_larger_grid_gives_the_building_room_to_grow():
    """החפירה בפינה של מבנה של 25 מ': ברשת גדולה הוא נכנס כולו, והתוצאה חוזרת לרשת של 32 מ' כשמה שנחפר במקומו."""
    v = np.zeros((20, 30), bool)
    v[0] = v[:, 0] = True
    F = np.zeros((22, 8), np.float32)
    seen = []

    def fill(m, C, F, seeds, gw):
        seen.append(C.shape)
        P = np.zeros((len(C), 3, *C.shape[-2:]), bool)
        for j, p in enumerate(P):
            y, x = (int(a.min()) for a in np.where(C[j, 0]))
            p[1, y : y + 100, x : x + 90] = True
            p[0] = p[1]
            p[0, y + 3 : y + 97, x + 3 : x + 87] = False
        return P

    Z = fp.complete(None, v, np.zeros_like(v), F, 2, 2, fill=fill, side=192)
    assert seen == [(4, 2, 192, 192)] and len(Z) == 4
    for _, t, w, at in Z:
        assert (
            t[0].shape == (128, 128)
            and (np.ptp(np.where(t[1])[0]), np.ptp(np.where(t[1])[1])) == (99, 89)
            and (fp.put(v, *at) == w).all()
            and (t[0] | ~w).all()
        )
    big = np.zeros((200, 200), bool)
    big[10:190, 20:180] = True
    f = np.zeros_like(big)
    f[150:180, 30:60] = True
    t, w, at = fp.window((big, big, ~big), f, (150, 30))
    assert (
        w.sum() == f.sum() and (fp.put(f[150:180, 30:60], *at) == w).all() and t[0].shape == (128, 128)
    )  # גדול מדי: מה שנחפר נשאר בפנים


def test_shown_proposal_agrees_with_the_others():
    """חמש הצעות דומות ואחת שונה שמתאימה לעובדות בדיוק: ראשונה מוצגת אחת מהדומות. השונה מיד אחריה, כי היא דרך
    אחרת להשלים."""
    v = np.zeros((4, 40), bool)
    v[:] = True
    F = np.zeros((22, 8), np.float32)
    F[0, :3] = 1, 20, 10
    F[0, 5] = 1

    def fill(m, C, F, seeds, gw):
        P = np.zeros((len(C), 3, *C.shape[2:]), bool)
        for j, p in enumerate(P):
            y, x = (int(a.min()) for a in np.where(C[j, 0]))
            a, b = (40, 80) if j == 0 else (52, 60 + j % 2)
            y0 = max(0, y - a + 4) if j == 0 else y
            p[1, y0 : y0 + a, x : x + b] = True
            p[0] = p[1]
            p[0, y0 + 3 : y0 + a - 3, x + 3 : x + b - 3] = False
        return P

    for G in (F, np.zeros_like(F)):
        Z = fp.complete(None, v, np.zeros_like(v), G, 6, 1, fill=fill)
        one = [i for i, (_, t, _, _) in enumerate(Z) if abs(int(t[1].any(1).sum()) - 40) < 3]
        assert len(one) == 1 and one[0] > 0, (one, [q[0] for q in Z])
        last = one[0]
    assert last == 1


def test_the_shown_proposals_hold_one_of_every_kind():
    """עשר הצעות משלושה סוגים: שבע, שתיים ואחת. הראשונה נשארת, אחריה נציגה של כל סוג אחר, הסוג הגדול קודם. אין חזרות."""
    kind = np.array([0] * 7 + [1] * 2 + [2])
    M = np.where(kind[:, None] == kind, 0.95, 0.2)
    order = [3, *(i for i in range(10) if i != 3)]
    o = fp.varied(M, order, 3)
    assert o[0] == 3 and [int(kind[i]) for i in o] == [0, 1, 2]
    o = fp.varied(M, order, 8)
    assert len(set(o)) == 8 and o[:1] == [3] and set(kind[o]) == {0, 1, 2} and len(fp.varied(M[:2, :2], [1, 0])) == 2


def test_brush_marks_become_a_map():
    """משיכה מאוחרת גוברת, "ביטול סימון" מוחק, והקואורדינטות הן חלק מרוחב התמונה."""
    k = lambda tool, *P, r=0.02: dict(tool=tool, r=r, pts=[list(q) for q in P])
    m = fp.marked(
        [
            k("wall", (0.1, 0.1), (0.9, 0.1)),
            k("open", (0.5, 0.1)),
            k("blank", (0.2, 0.3), r=0.05),
            k("none", (0.8, 0.1)),
        ],
        (100, 200),
    )
    assert m.shape == (100, 200)
    assert (
        m[20, 40] == 1
        and m[20, 100] == 2
        and m[60, 40] == 3
        and m[20, 160] == 0
        and m[90, 190] == 0
        and not fp.marked([], (5, 5)).any()
        and not fp.marked(None, (5, 5)).any()
    )


@pytest.mark.skipif(not MODEL, reason="המודל של שלב 07 לא הותקן")
def test_the_user_can_correct_the_reading(tmp_path):
    """מוסיפים קיר, מוחקים קיר ומבטלים תווית של רצפה. שטח ריק בלי תווית לא מוכרז כנחפר. גם כשהצפון לא למעלה."""
    w, a, b = house()
    im, q = dp.draw(w, [a, b], [(6, 6), (21, 6), (21, 19), (6, 19)], s=40, seed=1)
    im.save(tmp_path / "p.png")
    g, free, info = fp.excavated(tmp_path / "p.png", q)
    s = info["px_per_m"]
    W = im.size[0]
    y, x = np.where(info["mask"])
    oy, ox = y.min(), x.min()
    at = lambda i, j: [(ox + (j - 30) * 0.25 * s) / W, (oy + (i - 30) * 0.25 * s) / W]
    cell = lambda t, i, j: t[i - 30, j - 30]  # תא בציור -> מקום בתמונה
    M = [
        dict(tool="wall", r=0.4 * s / W, pts=[at(68, 64), at(68, 76)]),
        dict(tool="open", r=0.7 * s / W, pts=[at(40, 55.5), at(60, 55.5)]),
        dict(tool="blank", r=1.2 * s / W, pts=[at(50, 42)]),
    ]
    assert not cell(g, 68, 70) and cell(g, 50, 55) and cell(free, 50, 42)
    h, f, _ = fp.excavated(tmp_path / "p.png", dict(q, marks=M))
    assert (
        h.shape == g.shape
        and cell(h, 68, 70)
        and not cell(h, 50, 55)
        and cell(f, 50, 55)
        and not cell(f, 50, 42)
        and not cell(h, 50, 42)
        and not cell(f, 36, 36)
        and not cell(h, 36, 36)
    )
    for n, k in (("right", 1), ("down", 2), ("left", 3)):
        h2, f2, _ = fp.excavated(tmp_path / "p.png", dict(q, marks=M, north=n))
        assert abs(h2.sum() - h.sum()) < 0.08 * h.sum() and np.abs(np.array(h2.shape) - np.rot90(h, k).shape).max() <= 1
        c = np.s_[: min(h2.shape[0], np.rot90(h, k).shape[0]), : min(h2.shape[1], np.rot90(h, k).shape[1])]
        assert (np.rot90(f, k)[c] ^ f2[c]).mean() < 0.08, n


def test_a_number_beside_the_scale_bar_is_not_a_floor():
    """הסרגל נמצא בתחתית התוכנית, והמספרים שלו קרובים אליו. תווית של לוקוס באותו גובה בעמוד, אבל רחוק ממנו, נשארת."""
    L = lambda x, y: dict(kind=None, num="10", box=[x, y, x + 12, y + 10])
    bar = [73, 533, 733, 739]
    assert (
        fp.on_scale(L(528, 714), bar)
        and fp.on_scale(L(66, 745), bar)
        and not fp.on_scale(L(528, 660), bar)
        and not fp.on_scale(L(640, 714), bar)
        and not fp.on_scale(L(528, 714), None)
    )


def test_an_outline_is_filled_and_can_be_erased():
    """קו שמקיף שטח ממלא אותו. מחיקת סימון מוחקת גם ממנו, והמברשת לא רואה אותו."""
    ring = dict(tool="dug", r=0.01, pts=[[0.1, 0.1], [0.5, 0.1], [0.5, 0.4], [0.1, 0.4]])
    wipe = dict(tool="none", r=0.03, pts=[[0.3, 0.2]])
    z = fp.outlined([ring, wipe], (100, 200))
    assert z[30, 40] and not z[40, 60] and not z[10, 40] and not z[60, 150] and 3500 < z.sum() < 5000
    assert (
        not fp.marked([ring], (100, 200)).any()
        and not fp.outlined([dict(ring, pts=ring["pts"][:2])], (100, 200)).any()
        and not fp.outlined(None, (9, 9)).any()
    )


def test_a_wide_trench_does_not_make_a_small_house_too_big():
    """השטח שהוקף עובר למודל כולו, אבל אף פעם לא מעבר למה שנכנס לרשת אחת. אפשר גם להגביל אותו."""
    for n, want, most in ((40, 118, None), (40, 64, 12), (110, 118, None), (110, 118, 12), (117, 117, None)):
        w = np.zeros((300, 300), bool)
        w[100 : 100 + n, 90:92] = w[100:102, 90 : 90 + n] = True
        z = fp.beside(np.ones_like(w), w, most)
        y, x = np.where(z | w)
        assert np.ptp(y) + 1 == np.ptp(x) + 1 == want


@pytest.mark.skipif(not MODEL, reason="המודל של שלב 07 לא הותקן")
def test_outlined_ground_is_known_to_be_empty(tmp_path):
    """כל מה שבתוך הקו ואינו קיר נעשה ידוע, גם מחוץ למבנה. מחוץ לקו דבר לא משתנה, וגם הקירות והמידות לא. כך גם
    כשהצפון לא למעלה."""
    w, a, b = house()
    im, q = dp.draw(w, [a, b], [(6, 6), (21, 6), (21, 19), (6, 19)], s=40, seed=1)
    im.save(tmp_path / "p.png")
    g, free, info = fp.excavated(tmp_path / "p.png", q)
    s = info["px_per_m"]
    W = im.size[0]
    y, x = np.where(info["mask"])
    oy, ox = y.min(), x.min()
    at = lambda i, j: [(ox + (j - 30) * 0.25 * s) / W, (oy + (i - 30) * 0.25 * s) / W]
    ring = dict(tool="dug", r=0.01, pts=[at(25, 25), at(25, 44), at(48, 44), at(48, 25)])
    G, K, I = fp.excavated(tmp_path / "p.png", dict(q, marks=[ring]))
    dy, dx = (int(p.min()) - int(o.min()) for p, o in zip(np.where(G), np.where(g)))
    old = fp.put(free, dy, dx, 200)[: G.shape[0], : G.shape[1]]
    new = K & ~old
    assert (
        (dy, dx) == (5, 5)
        and (K | G)[:22, :18].all()
        and not (old & ~K).any()
        and new[:3].any()
        and not new[25:].any()
        and not new[:, 21:].any()
        and not (K & G).any()
        and np.array_equal(G[dy : dy + g.shape[0], dx : dx + g.shape[1]], g)
        and I["size_m"] == info["size_m"]
        and 25 < I["dug_m2"] < 29
        and info["dug_m2"] == 0
    )
    z = fp.outlined([dict(tool="dug", r=0.01, pts=info["fence"])], info["mask"].shape)
    assert (
        z[info["mask"]].mean() > 0.98
        and z.sum() < 1.03 * fp.hull_of(info["mask"]).sum()
        and fp.fence(np.eye(1, 9, dtype=bool)) == []
    )  # הקו שהיישום מציע מקיף את כל הקירות ולא יותר
    for n, k in (("right", 1), ("down", 2), ("left", 3)):
        _, K2, _ = fp.excavated(tmp_path / "p.png", dict(q, marks=[ring], north=n))
        assert (
            abs(int(K2.sum()) - int(K.sum())) < 0.08 * K.sum()
            and max(abs(p - o) for p, o in zip(K2.shape, np.rot90(K, k).shape)) <= 1
        )


@pytest.mark.skipif(not MODEL, reason="המודל של שלב 07 לא הותקן")
def test_drawing_is_read_back(tmp_path):
    w, a, b = house()
    im, q = dp.draw(w, [a, b], [(6, 6), (21, 6), (21, 19), (6, 19)], s=40, seed=1)
    im.save(tmp_path / "p.png")
    g, free, info = fp.excavated(tmp_path / "p.png", q)
    y, x = np.where(w)
    v = w[y.min() : y.max() + 1, x.min() : x.max() + 1]
    assert abs(info["px_per_m"] - 40) < 1 and all(abs(p - t) <= 1 for p, t in zip(g.shape, v.shape))
    g = fp.put(g, 0, 0, 60)
    v = fp.put(v, 0, 0, 60)
    from plan_input import f1

    assert f1(g, v) > 0.97 and not (free & g.any()).all()
    assert fp.excavated(tmp_path / "p.png", dict(q, bar_m=None)) is None  # בלי אורך סרגל אין מטרים
    h, _, i2 = fp.excavated(tmp_path / "p.png", dict(q, bar_m=2 * q["bar_m"]))
    assert abs(i2["px_per_m"] - info["px_per_m"] / 2) < 0.1  # תיקון של המשתמש משנה את קנה המידה


def test_a_complete_plan_gets_no_new_walls():
    """המשתמש אמר שרואים את המבנה כולו: הקירות לא משתנים, חלל סגור שההצעות רואות בו חצר נשאר בלי גג, וחלל
    שאינו סגור לא מצטרף לבניין גם כשהמודל אומר שהוא בפנים."""
    w, a, b = house()
    w[67:70, 62:80] = w[50:70, 77:80] = True
    y, x = np.where(w)
    v = w[y.min() : y.max() + 1, x.min() : x.max() + 1]
    F = np.zeros((22, 8), np.float32)
    seen = []

    def fill(m, C, F, seeds, gw):
        seen.append(C.copy())
        P = np.zeros((len(C), 3, *C.shape[-2:]), bool)
        i, j = (int(q.min()) for q in np.where(C[0, 0]))
        P[:, 0] = True
        P[:, 1, i : i + 60, j : j + 50] = True
        P[: len(C) // 2 + 2, 2, i + 3 : i + 37, j + 27 : j + 47] = True
        P[:2, 2, i + 3 : i + 37, j + 3 : j + 24] = True
        return P

    t, s, at = fp.whole(None, v, F, 8, fill=fill)
    assert (t[0] == s).all() and s.sum() == v.sum() and seen[0][:, 1].all() and (fp.put(v, *at) == s).all()
    room = lambda i, j: t[2][at[0] + i, at[1] + j]
    assert room(20, 35) and not room(20, 12) and t[1][at[0] + 20, at[1] + 12] and not t[1][at[0] + 50, at[1] + 20]
    big = np.zeros((200, 150), bool)
    big[:3] = big[-3:] = big[:, :3] = big[:, -3:] = True
    seen.clear()
    t, s, at = fp.whole(None, big, F, 4, fill=fill)
    assert t[0].sum() == big.sum() and t[0].shape[0] >= 200 and t[1].sum() == 200 * 150  # גודל לא מגביל כאן


@pytest.mark.parametrize("t", (1, 2, 3, 4))
def test_a_closed_room_does_not_depend_on_the_wall_thickness(t):
    """פתח של עד מטר וחצי לא מונע זיהוי של חדר סגור, בכל עובי של קיר. פתח רחב יותר, או קיר שנמצא רק בחלקו, כן."""

    def room(gap):
        w = np.zeros((80, 80), bool)
        w[20:56, 25:45] = True
        w[20 + t : 56 - t, 25 + t : 45 - t] = False
        w[56 - t : 56, 30 : 30 + gap] = False
        return w

    for g in (0, 4, 6):
        c = fp.closed(room(g))
        assert c[24 + t : 50 - t, 31:39].all() and not c[:, :25].any() and not (c & room(g)).any()
    assert not fp.closed(room(8)).any()
    w = room(0)
    w[30:, 45 - t :] = False
    assert not fp.closed(w).any()


def test_a_building_larger_than_the_grid_runs_on_tiles(monkeypatch):
    """עד 30 מ' הכול כרגיל. מעל זה המודל עטוף בריבועים, הרשת גדולה, המבנה באמצעה והתוצאה לא נחתכת."""
    from mosaic import Mosaic

    m = lambda *a: None
    assert fp.fitted(m, (118, 60)) == (m, dict(n=fp.DRAWN))
    monkeypatch.setattr(fp, "STRIDE", 32)
    import torch

    M, more = fp.fitted(torch.nn.Identity(), (180, 90))
    assert isinstance(M, Mosaic) and M.stride == 32 and M.tile == fp.SIDE and more == dict(side=256, n=16)
    seen = []

    def fill(m, C, F, seeds, gw, bs=16):
        seen.append((C.shape, bs))
        P = np.zeros((len(C), 3, *C.shape[-2:]), bool)
        for p, c in zip(P, C):
            y, x = np.where(c[0])
            p[1, y.min() : y.max() + 1, x.min() : x.min() + 90] = True
            p[0] = p[1]
            p[0, y.min() + 3 : y.max() - 2, x.min() + 3 : x.min() + 87] = False
        return P

    v = np.zeros((180, 40), bool)
    v[:3] = v[-3:] = v[:, :3] = True
    Z = fp.complete(None, v, np.zeros_like(v), np.zeros((22, 8), np.float32), fill=fill, **dict(more, n=4))
    assert seen == [((4, 2, 256, 256), 8)] and len(Z) == 4
    for _, t, w, at in Z:
        assert (
            t[0].shape == (256, 256)
            and w.sum() == v.sum()
            and (t[0] | ~w).all()
            and (np.ptp(np.where(t[1])[0]), np.ptp(np.where(t[1])[1])) == (179, 89)
            and (fp.put(v, *at, 256) == w).all()
        )


def test_fragments_of_another_drawing_on_the_page_are_not_walls():
    """חתך או כיתוב ליד התוכנית: קווים דקים מחוץ למבנה נזרקים. קיר בודד באותו עובי, מבנה שני ועמודים בתוך
    המבנה נשארים."""
    m = np.zeros((900, 1400), bool)
    s = 40
    box = lambda y0, x0, y1, x1, t: [
        m.__setitem__(q, True)
        for q in (
            np.s_[y0:y1, x0 : x0 + t],
            np.s_[y0:y1, x1 - t : x1],
            np.s_[y0 : y0 + t, x0:x1],
            np.s_[y1 - t : y1, x0:x1],
        )
    ]
    box(60, 60, 660, 700, 28)
    m[340:368, 360:388] = True
    m[760:788, 200:300] = True
    box(60, 840, 400, 1100, 26)
    real = m.copy()
    m[500:640:14, 900:1040] = True
    m[501:641:14, 900:1040] = True
    m[720:850, 1200:1206] = True
    o = fp.alone(m, s)
    assert (o == real).all() and (fp.alone(real, s) == real).all() and not fp.alone(np.zeros((50, 50), bool), s).any()


def test_the_first_is_a_usual_proposal_and_a_block_is_not_shown():
    """מודל עם סגנון: חצי מהציורים רגילים וחצי מגוונים. הראשונה מהרגילים, בין שבע הבאות יש מגוונות, וגוש קיר
    לא מופיע בהן."""
    v = np.zeros((4, 40), bool)
    v[:] = True
    F = np.zeros((22, 8), np.float32)
    seen = []

    class Mixed:
        style = (0, 0, 0, 16, 900)

    def fill(m, C, F, seeds, gw, which):
        seen.append(which)
        P = np.zeros((len(C), 3, *C.shape[2:]), bool)
        for j, p in enumerate(P):
            y, x = (int(a.min()) for a in np.where(C[j, 0]))
            b = 60 if which[j] == 0 else 90
            p[1, y : y + 50, x : x + b] = True
            p[0] = p[1]
            p[0, y + 3 : y + 47, x + 3 : x + b - 3] = False
            if j % 8 in (2, 3):
                p[0, y + 20 : y + 32, x + 20 : x + 32] = True
        return P

    n = 12
    Z = fp.complete(Mixed(), v, np.zeros_like(v), F, n, fill=fill, side=160)
    wide = [int(t[1].any(0).sum()) > 75 for _, t, _, _ in Z]
    block = [bool(st.lumps(t[0], w).any()) for _, t, w, _ in Z]
    assert (
        seen == [[0] * 6 + [16] * 6]
        and len(Z) == n
        and not wide[0]
        and any(wide[1:8])
        and not any(block[:8])
        and all(block[-sum(block) :])
        and sum(block) >= 2
    )


def test_the_simple_rule_only_extends_what_was_found():
    """ההצעה שבלי הרשתות: קיר שנקטע ממשיך ישר עד 4.5 מ', ושניים שפונים זה לזה נפגשים. מה שנמצא נשאר, ומקום
    שידוע שהוא ריק נשאר ריק."""
    v = np.zeros((160, 160), bool)
    v[40:43, 40:100] = v[40:70, 40:43] = v[40:70, 97:100] = True
    v[90:93, 40:60] = v[90:93, 76:100] = True
    free = np.zeros_like(v)
    free[70:80, 90:110] = True
    w, full, court = fp.ruled(v, free)
    # שני הקטעים התחתונים חוברו
    assert (w & v).sum() == v.sum() and not (w & free).any() and not court.any() and w[91, 60:76].all()
    assert w[70:86, 41].all() and not w[71:80, 98].any() and (full | ~w).all()
    far = w & ~v
    assert far.any() and not far[:, :20].any() and not far[:, 122:].any() and not far[:20].any() and not far[112:].any()
    yard = np.zeros_like(v)
    yard[43:90, 43:97] = True
    r = np.zeros_like(v)
    r[40:90, 40:43] = r[40:90, 97:100] = r[40:43, 40:100] = r[87:90, 40:100] = True
    assert (
        fp.ruled(r, free & False, yard)[2][60, 70] and not fp.ruled(r, free & False)[2].any()
    )  # חלל סגור שלפי הרשתות היה חצר נשאר פתוח
    sys.path.append(str(R / "app"))
    import labels

    assert f"{fp.GOES * fp.RES:g} מטר" in labels.RULED


def test_a_whole_church_keeps_its_hall_and_opens_the_court_of_the_text():
    """כשהמשתמש אמר שרואים את המבנה כולו: הרשת אף פעם לא הופכת את האולם לחצר, וחצר שהטקסט נותן את המידות שלה
    נפתחת גם כשהרשת לא רואה אותה."""
    import church

    w = np.zeros((60, 134), bool)
    w[6:54, 3:131] = True
    w[9:51, 6:60] = False
    w[9:51, 63:128] = False
    w[24:36, 60:63] = False
    for a in range(16, 56, 12):
        w[19:22, a : a + 3] = w[39:42, a : a + 3] = True
    for a in range(74, 122, 12):
        w[19:22, a : a + 3] = w[39:42, a : a + 3] = True
    F = np.zeros((22, 8), np.float32)
    fill = lambda p: lambda m, C, F, seeds, s, **k: np.repeat(np.stack([C[0, 0], C[0, 0], p])[None], len(C), 0)
    N = fp.SIDE
    y, x = (N - 60) // 2, (N - 134) // 2
    p = np.zeros((N, N), np.float32)
    p[y + 9 : y + 51, x + 63 : x + 128] = 0.9  # הרשת בטוחה שהאולם הוא חצר
    t, v, _ = fp.whole(None, w, F, 4, fill=fill(p), hall=True)
    assert church.hall(t[0], t[1], t[2]) and not t[2].any()
    F[2] = [3, 13.5, 10.5, -1, 0, 1, 1, 0]
    t, v, _ = fp.whole(None, w, F, 4, fill=fill(p), hall=True)
    inside = lambda a, b: t[2][y + a, x + b]
    assert inside(30, 30) and not inside(30, 100) and abs(t[2].sum() / 16 - (54 * 42 - 72) / 16) < 3
    t, *_ = fp.whole(None, w, F, 4, fill=fill(p))
    assert t[2].any() and t[2][y + 30, x + 100]  # בבית שום דבר לא השתנה


def test_a_plan_of_a_whole_site_gives_one_area():
    """שני שטחים שרחוקים 180 מ' זה מזה: נשאר הגדול, או מה שהמשתמש הקיף. תוכנית שנכנסת כולה לא משתנה, וגם מבנה
    אחד ארוך לא נחתך."""
    s = 5.0
    m = np.zeros((300, 1100), bool)
    box = lambda a, y, x, h, w: a.__setitem__(np.s_[y : y + h, x : x + w], True)
    box(m, 40, 30, 4, 100)
    box(m, 40, 30, 90, 4)
    box(m, 200, 1000, 60, 4)
    box(m, 170, 60, 4, 60)
    none = np.zeros_like(m)
    k, q = fp.area(m, s, none)
    assert (
        k[:, :200].sum() == m[:, :200].sum()
        and not k[:, 900:].any()
        and q["areas"] == 2
        and not q["ringed"]
        and 0.75 < q["share"] < 0.85
        and max(q["of_m"]) > 180
    )
    ring = none.copy()
    ring[190:270, 990:1020] = True
    k, q = fp.area(m, s, ring)
    assert k.sum() == m[:, 900:].sum() and q["ringed"]
    assert fp.area(m, s, np.roll(ring, 60, 0) & False)[1]["areas"] == 2
    assert fp.area(m[:, :500], s, none[:, :500])[1] is None and fp.area(m, 10.0, none)[1] is None
    w = none.copy()
    w[100:104, 20:1080] = True
    assert fp.area(w, s, none)[1] is None  # ב-10 פיקסלים למטר הכול נכנס. קיר אחד באורך 212 מ' הוא לא כמה שטחים


def test_the_reason_when_nothing_was_measured(tmp_path):
    from PIL import Image

    p = tmp_path / "p.png"
    Image.new("L", (400, 300), 255).save(p)
    assert (
        fp.why(p, {}) == fp.why(p, dict(bar_m=10)) == "NO_SCALE"
        and fp.why(p, dict(width_m=300)) == "COARSE"
        and fp.why(p, dict(width_m=20)) == "NO_WALLS"
        and fp.excavated(p, dict(width_m=20)) is None
        and fp.excavated(p, dict(width_m=300)) is None
    )


def test_a_plan_in_black_and_white_only_is_measured(tmp_path):
    """קובץ בלי אפורים (סריקה של ביט אחד, או ייצוא מתוכנת שרטוט)."""
    from PIL import Image, ImageDraw

    p = tmp_path / "p.png"
    im = Image.new("1", (400, 400), 1)
    ImageDraw.Draw(im).rectangle((100, 100, 300, 260), outline=0, width=14)
    im.save(p)
    _, _, r = fp.excavated(p, dict(width_m=20, north="up"))
    assert abs(r["size_m"][0] - 10) < 0.8 and abs(r["size_m"][1] - 8) < 0.8


def test_grey_paper_on_a_white_page_and_a_shadow_do_not_hide_the_walls(tmp_path):
    """סריקה אפורה בתוך עמוד לבן: פעם נמצאה המסגרת של הנייר, והקירות לא. צילום שחצי ממנו בצל: הצל נקרא כקיר.
    תמונה רגילה נשארת בדיוק כמו שהיא."""
    from PIL import Image, ImageDraw

    p = tmp_path / "p.png"
    im = Image.new("L", (400, 400), 255)
    d = ImageDraw.Draw(im)
    d.rectangle((100, 100, 300, 260), outline=0, width=14)
    d.line((200, 100, 200, 260), fill=0, width=14)
    g = np.asarray(im, float)
    im.save(p)
    assert (fp.gray(p) == np.asarray(im)).all()
    base = fp.walls(p, dict(width_m=20))["mask"]
    assert base.sum() > 8000
    page = np.full((500, 500), 255.0)
    page[50:450, 50:450] = 40 + g * 0.6
    shade = g * np.clip(np.linspace(-0.6, 1.8, 400), 0.45, 1)
    for a, w, cut in ((page, 25, slice(50, 450)), (shade, 20, slice(None))):
        Image.fromarray(a.astype(np.uint8)).save(p)
        m = fp.walls(p, dict(width_m=w))["mask"]
        k = m[cut, cut]
        assert (k & base).sum() > 0.95 * (m.sum() + base.sum() - (k & base).sum())


@pytest.mark.skipif(not MODEL, reason="המודל של שלב 07 לא הותקן")
def test_walls_on_grey_paper_are_found(tmp_path):
    """סריקה שכולה על נייר אפור אחיד. קירות שחורים ומלאים נקראו בה גם קודם, אבל מקירות שמצוירים אבן אחר אבן לא
    נמצא בה כלום."""
    from PIL import Image

    w, a, b = house()
    im, _ = dp.draw(w, [a, b], s=24, seed=1)
    g = np.asarray(im.convert("L"))
    p = tmp_path / "p.png"
    M = []
    for v in (g, (30 + g * (195 / 255)).astype(np.uint8)):
        Image.fromarray(v).save(p)
        M.append(fp.walls(p, dict(width_m=g.shape[1] / 24))["mask"])
    assert (M[0] & M[1]).sum() > 0.95 * (M[0] | M[1]).sum() > 15000


def test_walls_drawn_by_hand_are_enough(tmp_path):
    """לא נמצא שום קיר, והמשתמש מצייר ארבעה: נבנה חדר אחד, והעובי נמדד ממה שצויר."""
    from PIL import Image

    p = tmp_path / "p.png"
    Image.new("L", (400, 300), 255).save(p)
    line = lambda *P: dict(tool="wall", r=0.0175, pts=[list(q) for q in P])
    g, _, r = fp.excavated(
        p, dict(width_m=20, north="up", marks=[line((0.2, 0.2), (0.6, 0.2), (0.6, 0.5), (0.2, 0.5), (0.2, 0.2))])
    )
    assert (
        abs(r["size_m"][0] - 8.7) < 0.6
        and abs(r["size_m"][1] - 6.7) < 0.6
        and 0.55 < r["thickness"] < 0.85
        and g.sum() > 60
    )


@pytest.mark.skipif(not MODEL, reason="המודל של שלב 07 לא הותקן")
def test_the_area_the_user_ringed_is_the_one_that_is_built(tmp_path):
    """שני בתים באותו עמוד, 140 מ' זה מזה. בלי סימון נבנה הגדול, ואחרי שמקיפים את הקטן נבנה הוא."""
    from PIL import Image

    w, a, b = house()
    im, q = dp.draw(w, [a, b], s=12, seed=1, solid=True)
    small, q2 = dp.draw(w[:52], [a[:52], b[:52]], s=12, seed=2, solid=True)
    W = 1800
    page = Image.new("L", (W, im.size[1]), 255)
    page.paste(im.convert("L"), (0, 0))
    page.paste(small.convert("L").crop((0, 0, small.size[0], small.size[1] - 45)), (W - small.size[0], 0))
    page.save(tmp_path / "p.png")
    q = dict(labels=[], width_m=W / 12, north="up")
    g, _, r = fp.excavated(tmp_path / "p.png", q)
    x0 = (W - small.size[0] + 4) / W
    ring = dict(tool="dug", r=0.01, pts=[[x0, 0.002], [0.999, 0.002], [0.999, 0.2], [x0, 0.2]])
    h, _, r2 = fp.excavated(tmp_path / "p.png", dict(q, marks=[ring]))
    assert (
        r["area"]["of_m"][0] > 120
        and not r["area"]["ringed"]
        and r2["area"]["ringed"]
        and h.sum() < 0.85 * g.sum()
        and max(r["size_m"]) < 14
        and max(r2["size_m"]) < 14
        and r["mask"][:, : W // 2].any()
        and not r["mask"][:, W // 2 :].any()
        and r2["mask"][:, W // 2 :].any()
        and not r2["mask"][:, : W // 2].any()
    )

import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import lines, straight as st


def bar(a, b, t, n=128):
    """קיר ישר מ-a אל b בעובי t תאים."""
    a, b = np.array(a, float), np.array(b, float)
    u = (b - a) / np.hypot(*(b - a))
    m = np.array([-u[1], u[0]]) * t / 2
    return st.draw((n, n), [np.array([a + m, b + m, b - m, a - m])])


def frame(t=3, turn=0.0, n=128):
    """בית של 20 על 15 מ' עם מחיצה, מסובב."""
    a = np.radians(turn)
    R_ = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    at = lambda y, x: np.array([64, 64]) + R_ @ np.array([y, x])
    P = [at(*p) for p in ((-30, -40), (-30, 40), (30, 40), (30, -40))]
    w = np.zeros((n, n), bool)
    for p, q in zip(P, P[1:] + P[:1]):
        w |= bar(p, q, t)
    return w | bar(at(-30, 5), at(30, 5), t), ni.binary_fill_holes(w)


def rough(w, seed=0):
    """מה שמודל מחזיר: קצוות משוננים ופירורים."""
    r = np.random.default_rng(seed)
    e = w & ~ni.binary_erosion(w)
    o = ni.binary_dilation(w) & ~w
    return (w & ~(e & (r.random(w.shape) < 0.2))) | (o & (r.random(w.shape) < 0.15))


def test_rough_walls_become_straight_lines():
    for turn in (0, 27, 45, 80):
        w, full = frame(3, turn)
        q = st.straight((rough(w), full, np.zeros_like(w)), np.zeros_like(w))
        assert (
            lines.f1(q[0], w, np.ones_like(w), 1)[0] > 0.98
            and (q[0] ^ w).mean() < 0.012
            and (q[0] ^ w).sum() < 0.6 * (rough(w) ^ w).sum()
        ), turn
        assert (q[0] <= q[1]).all() and st.rooms(q) == 2


def test_found_walls_never_move():
    w, full = frame(3, 20)
    v = rough(w, 1) & (np.arange(128) < 60)
    t = (rough(w, 2) | v, full, np.zeros_like(w))
    q = st.straight(t, v)
    assert (q[0] | ~v).all()
    new = q[0] & ~v
    side = ni.binary_dilation(v, iterations=1) & (np.arange(128) < 55) & ~w
    assert (new & side).sum() <= 3  # פירורים לצד קיר שנמצא נעלמים


def test_a_wall_goes_on_in_the_line_and_width_of_the_found_one():
    v = bar((40, 20), (40, 60), 4)
    p = v | bar((41.4, 60), (41.4, 100), 2.6)
    q = st.straight((p, p, np.zeros_like(p)), v)[0]
    c = q[:, 70:95]
    assert (c.sum(0) == 4).all() and abs(np.where(c)[0].mean() + 0.5 - 40) < 0.3


def test_every_branch_of_the_skeleton_is_kept():
    """צומת שנראה כמו ריבוע של ארבעה תאים, טבעת סגורה, ותא בודד."""
    a = np.zeros((30, 30), bool)
    a[5, 2:12] = a[6, 11:22] = a[6:16, 11] = a[1:6, 12] = True
    P, E = st.graph(a)
    D = np.bincount([j for e in E for j in e[:2]])
    assert (D == 1).sum() == 4 and sum(len(e[2]) for e in E) > 0.7 * a.sum()
    b = np.zeros((30, 30), bool)
    y, x = np.mgrid[:30, :30]
    b = lines.thin(np.abs(np.hypot(y - 15, x - 15) - 9) < 1.2)
    P, E = st.graph(b)
    assert len(E) == 1 and E[0][0] == E[0][1] and len(E[0][2]) > 40
    c = np.zeros((9, 9), bool)
    c[4, 4] = True
    assert len(st.graph(c)[1]) == 1


def test_spurs_go_and_short_walls_stay():
    w = bar((64, 20), (64, 100), 3)
    s = w | bar((64, 50), (60.5, 50), 2)
    q = st.straight((s, s, np.zeros_like(s)), np.zeros_like(s))[0]
    assert not q[:62].any()
    s = w | bar((64, 50), (54, 50), 3)
    q = st.straight((s, s, np.zeros_like(s)), np.zeros_like(s))[0]
    assert q[55:61, 50].all()


def test_pillars_and_heavy_blocks_are_not_walls():
    w = np.zeros((128, 128), bool)
    w[20:23, 20:100] = True
    w[60:63, 60:63] = True
    w[80:92, 30:44] = True
    q = st.straight((w, w, np.zeros_like(w)), np.zeros_like(w))[0]
    assert q[60:63, 60:63].all() and q[81:91, 31:43].all() and not (q & ~ni.binary_dilation(w)).any()


def test_nothing_to_straighten():
    z = np.zeros((64, 64), bool)
    assert not any(a.any() for a in st.straight((z, z, z), z))
    v = z.copy()
    v[10, 10:40] = True
    q = st.straight((v, v, z), v)
    assert (q[0] == v).all()


def test_openings_keep_the_outline_straight():
    """פתח בקיר ישר, פתח בין קצה של קיר לקיר שמולו, ופינה חסרה: הקיר נמשך מעליהם. הפינה הפנימית של בניין בצורת
    L לא מתמלאת."""
    w = np.zeros((90, 90), bool)
    w[20:23, 20:70] = w[20:70, 20:23] = w[67:70, 20:45] = w[42:70, 42:45] = w[42:45, 42:70] = w[20:45, 67:70] = True
    full = st.area(w)
    assert full[30, 30] and full[60, 30] and full[30, 60] and not full[50:, 50:].any()  # שלם
    a = w.copy()
    a[20:23, 40:46] = a[50:56, 20:23] = False
    g = st.spans(a)
    assert (g[20:23, 40:46]).all() and g[50:56, 20:23].all() and (st.area(a) == full).all()  # פתחים באמצע הקיר
    b = w.copy()
    b[20:23, 60:67] = False
    assert (st.area(b) == full).all()  # קצה של קיר מול הקיר שמולו
    c = w.copy()
    c[20:26, 63:70] = False
    f = st.area(c)
    assert (f ^ full).sum() <= 4 and f[21, 68]  # פינה חסרה


def test_a_wide_gap_is_not_an_opening():
    w = np.zeros((80, 80), bool)
    w[20:23, 20:60] = w[20:60, 20:23] = w[20:60, 57:60] = True
    assert not st.area(w)[40, 40]
    w[57:60, 20:30] = w[57:60, 50:60] = True
    assert not st.area(w)[40, 40]
    w[57:60, 30:40] = True
    assert st.area(w)[40, 40]


def test_openings_in_proposed_walls_are_closed():
    """קיר מוצע מקווקו נסגר. לא נסגרים: דלת בין שני קירות שנמצאו, רצפה ידועה, מרווחים בין עמודים, ופתח רחב."""
    w, full = frame(3, 0)
    o = np.zeros_like(w)
    cut = lambda *B: (lambda a: ([a.__setitem__(np.s_[y - 3 : y + 4, x - 3 : x + 4], False) for y, x in B], a)[1])(
        w.copy()
    )
    go = lambda a, v, free=o: st.straight((a | v, full, o), v, free=free)
    a = cut((34, 50), (64, 69))
    q = go(a, o)
    assert (
        q[0][33:36, 47:54].all()
        and q[0][61:68, 69].all()
        and st.rooms(q) == 2
        and st.straight((a, full, o), o)[0][34, 50] == False
    )  # באמצע קיר חיצוני, ובמחיצה
    v = a & (np.arange(128)[:, None] < 40)
    assert not go(a, v)[0][34, 48:53].any()  # שני צדי הפתח נמצאו בחפירה
    v = a & (np.arange(128) < 48)
    q = go(a, v)
    assert q[0][34, 47:54].all() and (q[0] | ~v).all()  # רק צד אחד נמצא
    free = o.copy()
    free[30:39, 40:60] = True
    assert not go(a, o, free)[0][34, 48:53].any() and go(a, o, free)[0][64, 69]
    p = np.zeros_like(w)
    p[20:23, 20:100] = p[80:83, 20:100] = True
    for x in range(26, 100, 10):
        p[50:53, x : x + 3] = True
    assert not (st.straight((p, ni.binary_fill_holes(p), o), o, free=o)[0] & ~ni.binary_dilation(p)).any()
    wide = w.copy()
    wide[30:40, 40:56] = False
    assert not go(wide, o)[0][34, 44:52].any()
    dash = w.copy()
    dash[36:92, 64:74] = False
    dash[36:92, 68:71] = (np.arange(56) % 7 < 5)[:, None]
    q = go(dash, o)
    assert q[0][36:92, 69].all() and st.rooms(q) == 2  # מחיצה שמצוירת כשורה של קטעים קצרים


def test_a_narrow_room_with_a_door_is_inside():
    w = np.zeros((60, 60), bool)
    w[10:50, 10:13] = w[10:50, 19:22] = w[10:13, 10:22] = w[47:50, 10:22] = True
    w[30:34, 19:22] = False
    f = st.area(w)
    assert f[12:48, 13:19].all() and not f[:, 24:].any() and not f[:, :9].any()


def test_a_solid_blot_of_the_plain_network_becomes_a_wall():
    v, w = np.zeros((2, 60, 60), bool)
    v[10:13, 5:50] = True
    w[13:50, 47:50] = True
    w[38:52, 20:47] = True
    t = st.lean((v | w, v | w, np.zeros_like(v)), v)
    assert not ni.binary_opening(t[0] & ~v, np.ones((5, 5), bool)).any()
    assert (t[0] & w).sum() > 60 and (t[1] | ~w).all()
    assert not (t[0] & ~(v | w)).any()


def test_lean_keeps_ordinary_walls_and_everything_that_was_found():
    v, w = np.zeros((2, 60, 60), bool)
    v[5:17, 5:17] = True
    v[14:17, 17:50] = True
    w[17:50, 47:50] = True
    w[47:50, 10:47] = True
    t = st.lean((v | w, v | w, np.zeros_like(v)), v)
    assert (t[0] == (v | w)).all()


def test_a_block_is_thicker_than_the_walls_that_were_found():
    """קיר מוצע של שני מטרים הוא גוש ליד קירות דקים, וקיר רגיל ליד קירות של שני מטרים. שלושה מטרים וחצי הם תמיד גוש."""

    def case(found, new):
        v = np.zeros((90, 90), bool)
        v[10 : 10 + found, 5:60] = True
        w = v.copy()
        w[30 : 30 + new, 5:60] = True
        return st.lumps(w, v)

    assert (
        case(3, 8).any()
        and not case(8, 8).any()
        and not case(3, 4).any()
        and case(8, 14).any()
        and case(16, 14).any()
        and not (case(3, 8) & ~case(3, 14)).any()
    )

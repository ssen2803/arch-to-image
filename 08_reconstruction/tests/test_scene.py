import json, sys
from pathlib import Path
import numpy as np, pytest
from scipy import ndimage as ni

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import scene as sc


def plan():
    """בית 12×10 מ': חצר ושני חדרים, פתח אחד לרחוב ופתח אחד בין חדר לחצר."""
    w = np.zeros((40, 48), bool)
    w[:3] = w[-3:] = True
    w[:, :3] = w[:, -3:] = True
    w[:, 22:25] = True
    w[19:22, 25:] = True
    w[8:12, 22:25] = False
    w[-3:, 9:13] = False
    return w, np.ones_like(w)


def make(**k):
    w, r = plan()
    S = sc.Scene(22, 20)
    return S, sc.house(S, w, r, 5, 5, (2.5, 5.0), **k)


def test_rooms_and_doors():
    _, i = make()
    assert i["rooms"] == 2 and i["court"] and i["doors_plan"] >= 2 and i["doors_rule"] == 1


def test_court_is_open_and_rooms_are_roofed():
    S, _ = make()
    y, x = int(10 / S.res), int(7.5 / S.res)
    assert not ((S.mat[:, y, x] == sc.ROOF).any())
    y, x = int(7.5 / S.res), int(13.5 / S.res)
    assert (S.mat[:, y, x] == sc.ROOF).any()


def test_excavated_only_near_the_plan():
    """רק הקיר הנמוך מסומן כנחפר. גג וגובה הם תמיד כלל."""
    S, _ = make()
    e = S.src == sc.EXC
    assert e.any() and S.hi[e].max() <= 0.61 and (S.mat[e] == sc.WALL).all()


def test_model_walls_marked():
    w, _ = plan()
    k = w.copy()
    k[:, 30:] = False
    S, _ = make(known=k)
    assert (S.src == sc.MODEL).any() and (S.src == sc.EXC).any()


def test_walls_stay_where_the_plan_puts_them():
    S, _ = make(stairs=False)
    w, r = plan()
    m = ((S.mat == sc.WALL) & (S.lo < 0.1)).any(0)
    a = m[int(5 / S.res) : int(15 / S.res), int(5 / S.res) : int(17 / S.res)][2::4, 2::4]
    assert (a & w).sum() / (a | w).sum() > 0.75


def test_period_sheet_grades():
    d = json.loads((R / "periods/byzantine_negev.json").read_text(encoding="utf-8"))
    for k in ("buildings", "plants", "animals", "people"):
        for q in d[k]:
            assert q["grade"] in ("documented", "regional", "assumed")
            assert q["grade"] == "assumed" or q["source"]


def test_fidelity_score():
    """תמונה עם אותם קווים מקבלת ציון גבוה, ורעש מקבל ציון קרוב לאפס."""
    import fidelity as f
    from PIL import Image

    a = np.full((512, 768, 3), 200, np.uint8)
    a[100:300, 200:500] = 60
    a[350:420, 80:700] = 120
    e = np.zeros((512, 768), bool)
    e[100:300, [200, 499]] = e[[100, 299], 200:500] = e[350:420, [80, 699]] = e[[350, 419], 80:700] = True
    n = np.random.default_rng(0).integers(0, 255, a.shape, np.uint8)
    g = np.clip(a + np.random.default_rng(1).normal(0, 6, a.shape), 0, 255).astype(np.uint8)
    assert f.score(e, Image.fromarray(g))["score"] > 0.3 > 0.1 > abs(f.score(e, Image.fromarray(n))["score"])


def test_a_painting_says_how_much_of_the_building_it_kept():
    """אותם קווים עם מרקם: כמעט הכול נשמר. מבנה שזז במטר: כמעט כלום. בלי מבנה במבט: אין מה למדוד."""
    import fidelity as f
    from PIL import Image

    r = np.random.default_rng(0)
    z = np.full((1024, 1536), 60.0)
    z[200:600, 400:1000] = 50
    a = np.full((1024, 1536, 3), 190, np.uint8)
    a[200:600, 400:1000] = 90
    n = np.zeros((1024, 1536, 3))
    n[..., 2] = 1
    o = dict(depth=z, normal=n, mat=np.full(z.shape, sc.WALL))
    paint = lambda b, s=8: Image.fromarray(np.clip(b + r.normal(0, s, b.shape), 0, 255).astype(np.uint8))
    im = paint(a, 3)  # גם ברינדור יש מרקם
    assert (
        f.kept(o, im, paint(a)) > 0.9
        and f.kept(o, im, paint(np.roll(a, 40, (0, 1)))) < 0.3
        and f.kept(o, im, im) == 1.0
    )
    assert f.kept(dict(o, depth=np.full_like(z, 60.0)), im, im) is None


def test_low_plants_and_field_stones_are_not_lines_of_the_building():
    """בחווה בגליל כל קווי הבית נשמרו והציון היה 0.71, כי נספרו גם צמחים נמוכים שהצייר מחק."""
    import fidelity as f
    from PIL import Image

    r = np.random.default_rng(0)
    z = np.full((1024, 1536), 60.0)
    z[200:600, 400:1000] = 50
    a = np.full((1024, 1536, 3), 190, np.uint8)
    a[200:600, 400:1000] = 90
    bare = a.copy()
    m = np.full(z.shape, sc.GROUND, np.uint8)
    m[200:600, 400:1000] = sc.WALL
    n = np.zeros((1024, 1536, 3))
    n[..., 2] = 1
    for y, x in zip(r.integers(650, 1000, 500), r.integers(20, 1500, 500)):
        z[y : y + 9, x : x + 9] = 50
        a[y : y + 9, x : x + 9] = 90
        m[y : y + 9, x : x + 9] = sc.GRASS if x % 2 else sc.RUBBLE
    o = dict(depth=z, normal=n, mat=m)
    im, q = (Image.fromarray(np.clip(b + r.normal(0, 3, b.shape), 0, 255).astype(np.uint8)) for b in (a, bare))
    e = f.structure(o)[0]
    assert (
        e.sum() > 3 * (e & f.built(m)).sum()
        and f.score(e, q)["score"] < 0.6 * f.score(e, im)["score"]
        and f.kept(o, im, q) > 0.8
    )
    assert (
        not f.built(np.where(m == sc.WALL, sc.GROUND, m)).any()
        and f.kept(dict(o, mat=np.where(m == sc.WALL, sc.GROUND, m)), im, im) is None
    )


def test_roof_types_change_the_building_and_doors_do_not_show_on_the_roof():
    w = np.zeros((60, 60), bool)
    w[5:45, 5:45] = True
    w[8:42, 8:24] = False
    w[8:42, 27:42] = False
    full = np.zeros_like(w)
    full[5:45, 5:45] = True
    top = {}
    for k in ("plaster", "earth", "vault"):
        S = sc.Scene(20, 20, 0.125)
        sc.house(S, w, full, 1, 1, roof=k, stairs=False)
        h = (S.hi * (S.mat > 0)).max(0)
        m = np.take_along_axis(S.mat, S.hi.argmax(0)[None], 0)[0]
        inside = np.zeros_like(h, bool)
        inside[24:86, 24:86] = True
        assert not (m[inside] == sc.LINTEL).any()
        top[k] = (h[inside].max(), (m[inside] == sc.EARTH).mean())
    assert top["vault"][0] > top["plaster"][0] + 0.4 and top["earth"][1] > 0.5 and top["plaster"][1] == 0


def test_arched_storey_is_twice_as_high_and_the_camera_sees_all_of_it():
    import from_report as fr

    w = np.zeros((128, 128), bool)
    w[40:80, 40:90] = True
    full = w.copy()
    w[42:78, 42:88] = False
    t = (w, full, np.zeros_like(w))
    U = []
    a, i = fr.build(t, U)
    b, j = fr.build(t, U, high=2)
    c, k = fr.build(t, U, high=2, upper=1)
    one = sc.P["room_h"] + sc.P["slab"]
    assert (
        i["top"] == round(one, 2)
        and j["top"] == round(2 * one, 2)
        and k["peak"] == round(4 * one + sc.P["parapet"], 2)
        and max(p[2] for p in fr.points(t, k)) == k["peak"]
        and c.hi[(c.mat == sc.WALL)].max() == pytest.approx(k["peak"], abs=0.01)
        and not (c.mat > 0).all(0).any()
    )  # אין עמודה שנגמר בה המקום


def cells(S, m, o=5):
    f = int(round(sc.CELL / S.res))
    a = int(o / S.res)
    return m[a : a + 40 * f, a : a + 48 * f].reshape(40, f, 48, f).mean((1, 3)) >= 0.5


def test_what_was_excavated_stays_and_nothing_else_is_marked_so():
    w, r = plan()
    k = w.copy()
    k[:, 30:] = False
    k[20:, :] = False
    k[14, 23:25] = False
    k[5, 3] = w[5, 3] = True  # גם בליטה של תא אחד, שהחלקת הקווים מוחקת
    S = sc.Scene(22, 20)
    sc.house(S, w, r, 5, 5, (2.5, 5.0), known=k)
    m = cells(S, ((S.src == sc.EXC) & (S.mat == sc.WALL) & (S.lo < 0.01)).any(0))
    assert m[k].all() and not m[~k].any()


def test_rule_doors_go_through_guessed_walls_first():
    w = np.zeros((40, 48), bool)
    w[:3] = w[-3:] = True
    w[:, :3] = w[:, -3:] = True
    w[:, 22:25] = True
    L = sc.rooms(w, np.ones_like(w))
    k = w.copy()
    k[20:, 22:25] = False
    k[37:, 30:] = False
    c = L[20, 10]
    a, b = sc.doors(w, np.ones_like(w), L, c, k)
    assert all(d[4] == sc.RULE for d in a + b) and all(not k[int(round(d[0])), int(round(d[1]))] for d in a + b)
    S = sc.Scene(22, 20)
    sc.house(S, w, np.ones_like(w), 5, 5, (2.5, 5.0), known=w)
    e = (S.src == sc.EXC) & (S.mat == sc.WALL) & (S.lo < 0.01)
    assert cells(S, e.any(0))[w].all() and np.isclose(S.hi[e], 0.25).any()  # הכול נחפר: הפתח נפתח מעל סף


def test_columns_on_the_outline_make_an_open_porch_with_a_beam():
    w = np.zeros((40, 48), bool)
    w[:3] = w[-3:] = True
    w[:, :3] = w[:, -3:] = True
    w[:, 15:18] = True
    w[17:21, 15:18] = False
    w[8:32, :3] = False
    r = np.ones_like(w)
    at = (12, 19, 26)
    for y in at:
        w[y : y + 2, 1:3] = True
    S = sc.Scene(22, 20, k=8)
    i = sc.house(S, w, r, 5, 5, known=w, crisp=True, stairs=False)
    f = int(round(sc.CELL / S.res))
    o = int(5 / S.res)
    full = lambda z: ((S.mat > 0) & (S.lo <= z) & (S.hi > z)).any(0)[o : o + 40 * f, o : o + 48 * f]
    low, high = full(1.0), full(sc.P["room_h"] + sc.P["slab"] - 0.3)
    x = 2 * f
    line = low[8 * f : 32 * f, x]
    assert (
        i["columns"] == 3
        and len(np.where(np.diff(np.r_[0, line.astype(int), 0]) > 0)[0]) == 3
        and line.mean() < 0.35
        and high[8 * f : 32 * f, x].all()
    )  # שלושה עמודים, ביניהם פתוח, וקורה לכל האורך
    q = low[8 * f : 32 * f, : 3 * f]
    d = [
        int(a.mean() / f) + 8
        for a in np.split(np.where(q.any(1))[0], np.where(np.diff(np.where(q.any(1))[0]) > 1)[0] + 1)
    ]
    assert (
        all(abs(a - b) <= 1 for a, b in zip(d, at))
        and min(abs(g[0] - 5 - 0.5) + abs(g[1] - 5 - 5) for g in i["gates"]) < 0.8
    )  # במקום שבו נמצאו, והשביל מגיע אל החזית
    k = S.mat == sc.LINTEL
    assert (
        (S.src[k & (S.hi > 0.61)] == sc.RULE).all()
        and (S.src[k & (S.lo < 0.1)] == sc.EXC).any()
        and sc.house(sc.Scene(22, 20, k=8), w, r, 5, 5, known=w & (np.arange(48) > 5), crisp=True, stairs=False)[
            "columns"
        ]
        == 0
    )  # הקורה והחלק הגבוה של העמודים הם כלל, וחתיכה שהמודל הציע היא לא עמוד
    T = sc.Scene(22, 20, k=8)
    sc.house(T, w, r, 5, 5, known=w, crisp=True, stairs=False, stucco=True)
    k = T.mat == sc.LINTEL
    assert (
        not (k & (T.lo < 0.1)).any() and (k & (T.lo > 2)).any() and ((T.hi > 0) == (S.hi > 0)).all()
    )  # קירות מטויחים: גם העמודים, והקורה נשארת אבן חשופה
    v = np.zeros((40, 48), bool)
    v[:3] = v[-3:] = True
    v[:, :3] = v[:, -3:] = True
    k = np.zeros_like(v)
    k[10:13, :3] = k[20:23, :3] = True
    assert (
        sc.house(sc.Scene(22, 20, k=8), v, r, 5, 5, known=k, crisp=True, stairs=False)["columns"] == 0
    )  # שבר קיר שנמצא, וההשלמה ממשיכה אותו


@pytest.mark.parametrize("thick", [5, 60])
def test_a_wall_keeps_its_direction_up_to_the_corner(thick):
    """מבנה מלא וחומה דקה, בכל זווית: כיוון התאורה של כל צד הוא הניצב שלו, גם ליד הפינה. בפינה מסובבת יש
    מדרגות בודדות ששייכות לשני הקירות."""
    import render3d as rd

    y, x = np.mgrid[:200, :200] - 99.5
    high = lambda m: rd.torch.from_numpy(np.where(m, 5.0, 0).astype(np.float32))
    for a in np.radians([0, 7, 20, 33, 45, 80]):
        u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        m = (np.abs(u) < 60) & (np.abs(v) < 40)
        m &= (np.abs(u) > 60 - thick) | (np.abs(v) > 40 - thick)
        E, far = [], []
        for way, (dx, dy) in enumerate(rd.WAYS):
            i, j = np.where(m & ~np.roll(m, (-dy, -dx), (0, 1)) & (np.abs(v) > 38) & (np.abs(u) < 57))
            n = rd.ways(high(m) * 0, high(m), 2.0, *map(rd.torch.from_numpy, (i, j)), way).numpy()
            k = np.array([-np.sin(a), np.cos(a)]) * np.sign(v[i, j])[:, None]
            own = k @ [dx, dy] > 0.05
            E.append(np.degrees(np.arccos(((n * k).sum(1) / np.linalg.norm(n, axis=1)).clip(-1, 1))).round(3)[own])
            far.append(60 - np.abs(u[i, j])[own] > 15)
        E, far = map(np.concatenate, (E, far))
        assert E[far].max() < 3 and (E > 6).mean() < 0.08 and (a or E.max() < 5), np.degrees(a)


@pytest.mark.parametrize("wide", [4, 6, 9, 12, 16])
@pytest.mark.parametrize("shift", [0, 2])
def test_the_end_of_a_wall_has_one_direction(wide, shift):
    """קצה של קיר ברוחב חצי מטר עד שני מטרים, גם כשהקיר מסובב מעט וקיר אחר עומד לידו: כל התאים של הקצה פונים לאותו
    כיוון. קודם כל תא קיבל כיוון אחר, והקצה יצא מפוספס."""
    import render3d as rd

    m = np.zeros((90, 90), bool)
    m[30 : 30 + wide, 10:60] = True
    m[30 : 30 + wide // 2, 60 : 60 + shift // 2] = True  # הסיבוב: מדרגה אחת בקצה
    m[36 + wide : 80, 40:70] = True  # הבניין הסמוך, במרחק 0.75 מ'
    i, j = np.where(m & ~np.roll(m, (0, -1), (0, 1)))
    k = i < 30 + wide
    w = rd.torch.from_numpy(np.where(m, 5.0, 0).astype(np.float32))
    n = rd.ways(w * 0, w, 2.0, *map(rd.torch.from_numpy, (i[k], j[k])), 1).numpy()
    n = np.degrees(np.arctan2(n[:, 1], n[:, 0]))
    assert k.sum() == wide and np.ptp(n) < 0.01 and abs(n[0]) < (22 if shift else 0.01)


def test_a_wall_above_a_low_roof_knows_which_way_it_faces():
    """הקיר הגבוה פונה מערבה לכל רוחבו, גם מעל הגג הנמוך שלפניו, ועמוד עם בסיס וכותרת הוא לא חלון."""
    import render3d as rd

    S = sc.Scene(20, 20, 0.125)
    box = lambda y0, y1, x0, x1: np.s_[int(y0 / 0.125) : int(y1 / 0.125), int(x0 / 0.125) : int(x1 / 0.125)]

    def put(b, lo, hi, m=sc.WALL):
        q = np.zeros(S.n, bool)
        q[b] = True
        S.add(q, lo, hi, m, sc.RULE)

    put(box(6, 14, 9, 15), 0.0, 6.0)
    put(box(6, 14, 6, 9), 2.6, 3.0, sc.ROOF)
    put(box(9.7, 10.3, 6.2, 6.8), 0.15, 2.4)
    T = rd.Render(S)
    o = T.shoot([-30, 10, 5], [9, 10, 4], 14, (96, 64), 1)
    y, x = np.mgrid[:64, :96]
    w = (o["mat"] == sc.WALL) & np.isclose(o["depth"], 39, atol=0.6) & (o["normal"][..., 2] < 0.5)
    n = o["normal"][w][:, 0]
    assert w.sum() > 3000 and np.ptp(x[w]) > 60 and n.max() < -0.98
    p = rd.torch.tensor([[6.1, 10.0, z] for z in (0.7, 1.3, 2.0)], device=rd.DEV)
    S.add(np.pad(np.ones((8, 1), bool), ((76, 76), (48, 111))), 0.0, 0.15, sc.WALL, sc.RULE)
    S.add(np.pad(np.ones((8, 1), bool), ((76, 76), (48, 111))), 2.4, 2.6, sc.WALL, sc.RULE)
    assert not rd.Render(S).slit(p).any()


@pytest.mark.parametrize("turned", (False, True))
def test_the_beam_above_the_columns_is_straight(turned):
    """הרצפה מגיעה רק עד אמצע העמודים, והעמוד האמצעי בולט החוצה ברבע מטר. בלי fronted לקורה יש בליטה ליד כל
    עמוד, והצייר הפך אותה לקשתות."""
    w = np.zeros((40, 48), bool)
    w[:3] = w[-3:] = True
    w[:, :3] = w[:, -3:] = True
    w[:, 15:18] = True
    w[17:21, 15:18] = False
    w[8:32, :3] = False
    r = np.ones_like(w)
    r[8:32, :2] = False
    for y, x in ((12, 1), (19, 0), (26, 1)):
        w[y : y + 2, x : x + 2] = True
    if turned:
        w, r = w.T, r.T
    S = sc.Scene(22, 22, k=8)
    i = sc.house(S, w, r, 5, 5, known=w, crisp=True, stairs=False)
    f = int(round(sc.CELL / S.res))
    o = int(5 / S.res)
    z = sc.P["room_h"] + sc.P["slab"] + 0.2
    high = ((S.mat > 0) & (S.lo <= z) & (S.hi > z)).any(0)
    high = high.T if turned else high
    edge = high[o + 9 * f : o + 31 * f].argmax(1)
    assert (
        i["columns"] == 3 and high[o + 9 * f : o + 31 * f].any(1).all() and np.ptp(edge) == 0 and edge[0] == o + f
    )  # המעקה שמעל הקורה: קו אחד, בשפה של רוב העמודים


def test_the_edge_of_a_court_with_columns_on_all_sides_is_straight():
    """הכניסה לכנסיית הקבר: העמודים בלטו בתא אחד לתוך החצר, וקצה הגג יצא משונן."""
    full = np.ones((70, 90), bool)
    full[20:50, 20:70] = False
    post = np.zeros_like(full)
    at = [(y, x) for y in (18, 49) for x in range(20, 70, 8)] + [(y, x) for x in (18, 69) for y in range(26, 46, 8)]
    for y, x in at:
        post[y : y + 3, x : x + 3] = True
    rim = lambda f: ni.binary_dilation(~f & (ni.label(~f)[0] == ni.label(~f)[0][35, 45])) & f
    f0 = full | post
    a, o = sc.fronted(f0, post, rim(f0) | post)
    flat = lambda f: (lambda h: h[ni.find_objects(ni.label(h)[0])[0]].all())(~f[15:55, 15:75])
    assert (
        not flat(f0)
        and flat(a)
        and (a | ~post).all()
        and len(sc.lines(post, 20)) == 2
        and len(sc.lines(post.T, 20)) == 2
    )  # החצר היא מלבן, בלי בליטות
    assert len(sc.lines(post[:, :40], 20)) == 2 and sc.lines(post[:35, :30], 20) == [] and sc.lines(post, 3) == []


def test_no_window_is_cut_by_the_end_of_a_porch(monkeypatch):
    """בקצה הקיר שליד אכסדרה נשאר חצי חלון. שאר החלונות נשארים במקומם."""
    w = np.zeros((40, 48), bool)
    w[:3] = w[-3:] = True
    w[:, :3] = w[:, -3:] = True
    w[:, 15:18] = True
    w[17:21, 15:18] = False
    w[8:32, :3] = False
    cut = sc.slits
    seen = []
    for y in (12, 19, 26):
        w[y : y + 2, 1:3] = True

    def spy(S, W, U, C, at, top, r, off=None):
        seen.append((W.copy(), None if off is None else off.copy()))
        return cut(S, W, U, C, at, top, r, off)

    monkeypatch.setattr(sc, "slits", spy)
    S = sc.Scene(22, 20, k=8)
    sc.house(S, w, np.ones_like(w), 5, 5, known=w, crisp=True, stairs=False)
    W, off = seen[-1]
    assert (off & W).any() and off.sum() < 0.2 * off.size

    def holes(use, seed):  # איפה נפתח קיר, בלי אכסדרה ועם אכסדרה
        S = sc.Scene(22, 20, k=8)
        U = ni.binary_fill_holes(W | off)
        S.add(W, 0.0, 3.1, sc.WALL, sc.RULE)
        full = lambda: ((S.mat == sc.WALL) & (S.lo <= 2.4) & (S.hi > 2.4)).any(0)
        a = full()
        cut(S, W, U, np.zeros_like(U), (0, 0), 3.1, np.random.default_rng(seed), use)
        return (a & ~full())[: W.shape[0], : W.shape[1]]

    A, B = ([holes(k, i) for i in range(8)] for k in (None, off))
    assert (
        any((q & off).any() for q in A)
        and not any((q & off).sum() > 6 for q in B)
        and all((q & ~p).sum() == 0 and p.any() and q.any() for p, q in zip(A, B))
    )


def test_a_pillar_inside_a_room_is_not_a_porch():
    w, r = plan()
    w[28:30, 10:12] = True
    S = sc.Scene(22, 20)
    assert sc.house(S, w, r, 5, 5, (2.5, 5.0), stairs=False)["columns"] == 0


def test_stairs_hug_a_house_wall_and_slabs_leave_air_below():
    w = np.zeros((60, 60), bool)
    w[:3] = w[-3:] = w[:, :3] = w[:, -3:] = True
    w[:, 28:31] = True
    low = np.zeros_like(w)
    low[:, :3] = low[:3, :28] = low[-3:, :28] = True
    full = np.ones_like(w)
    H = {}
    for kind in (False, True):
        S = sc.Scene(30, 30)
        i = sc.house(S, w, full, 5, 5, (3.5, 7.5), known=np.zeros_like(w), low=low, stairs=sc.TEXT, corbel=kind)
        m = S.src == sc.TEXT
        y, x = np.where(m.any(0))
        assert (
            i["stairs"] and len(y) and x.min() * S.res > 5 + 28 * 0.25 - 1.3 and x.max() * S.res < 5 + 28 * 0.25 + 0.4
        )  # ליד קיר הבית, ולא ליד הגדר
        assert np.allclose(S.steps, ((x.mean() + 0.5) * S.res, (y.mean() + 0.5) * S.res), atol=0.3)
        H[kind] = (S.lo[m].max(), S.hi[m].max())
        assert S.hi[m].max() == pytest.approx(sc.P["room_h"] + sc.P["slab"], abs=0.02)
    assert H[False][0] == 0 and H[True][0] > 2


def test_stairs_below_the_roof_end_at_a_door():
    w = np.zeros((20, 60), bool)
    w[:3] = w[-3:] = w[:, :3] = w[:, -3:] = True
    w[:, 28:31] = True
    low = np.zeros_like(w)
    low[:, :3] = low[:3, :28] = low[-3:, :28] = True
    S = sc.Scene(30, 30)
    sc.house(S, w, np.ones_like(w), 5, 5, (3.5, 2.5), known=np.zeros_like(w), low=low, stairs=sc.TEXT, high=2)
    m = S.src == sc.TEXT
    z = S.hi[m].max()
    one = sc.P["room_h"] + sc.P["slab"]
    assert z == pytest.approx(one, abs=0.02)
    h = z + sc.P["door_h"]
    at = lambda q, v: np.isclose(q, v, atol=0.02)
    door = (S.mat == sc.WOOD) & at(S.lo, z) & at(S.hi, h)
    assert (
        door.any()
        and (S.src[door] == sc.RULE).all()
        and ((S.mat == sc.LINTEL) & at(S.lo, h)).any()
        and ((S.mat == sc.WALL) & at(S.lo, h + 0.3)).any()
        and ((S.mat == sc.WALL) & at(S.hi, z) & (S.src != sc.TEXT)).any()
    )


def test_a_hole_opens_in_a_wall_built_of_two_parts():
    """במעבר בין קומות הקיר בנוי משני מקטעים, ודלת עוברת בשניהם. קיר שנגמר באמצע הדלת לא נפתח."""
    S = sc.Scene(4, 4)
    m = np.zeros(S.n, bool)
    m[8:12, 4:20] = True
    e = m.copy()
    e[:, 12:] = False
    S.add(m, 0.0, 3.4, sc.WALL, sc.EXC)
    S.add(e, 3.4, 7.0, sc.WALL, sc.RULE)
    before = S.hi.copy()
    h = np.zeros(S.n, bool)
    h[8:12, 8:16] = True
    c = sc.carve(S, h, (0, 0), 3.1, 1.9)
    full = lambda z: ((S.mat == sc.WALL) & (S.lo <= z) & (S.hi > z)).any(0)
    assert c[8:12, 8:12].all() and c.sum() == 16 and np.array_equal(before[:, 8:12, 12:20], S.hi[:, 8:12, 12:20])
    for z, there in ((3.0, True), (3.2, False), (3.6, False), (4.9, False), (5.1, True)):
        assert (full(z)[8:12, 8:12] == there).all() and full(z)[8:12, 4:8].all(), z


def test_upper_storey_is_flush_with_a_thick_wall_and_has_no_spurs():
    """קיר תחתון בעובי 1.25 מ', קיר עליון בעובי 0.6: בלי מדף בחוץ, פינה מלאה, ובלי המשך של הקיר מעבר לחדר."""
    res = 0.125
    U = np.zeros((120, 200), bool)
    U[10:110, 10:190] = True
    W = U.copy()
    W[20:100, 20:95] = W[20:100, 105:180] = False
    V = np.zeros_like(U)
    V[20:100, 20:95] = True
    e = sc.flush(V, W, ~U, 0.6, res)
    assert e[10:110, 10:95].all() and not (e & ~U).any() and not e[:, 105:].any() and e[10, 10] and e[109, 10]


def test_the_bottom_of_a_slit_window_is_dark():
    import render3d as r3

    S = sc.Scene(8, 8)
    m = np.zeros(S.n, bool)
    f = int(1 / S.res)
    m[3 * f : 4 * f, 2 * f : 6 * f] = True
    S.add(m, 0.0, 3.0, sc.WALL, sc.RULE)
    h = np.zeros(S.n, bool)
    h[3 * f : 4 * f, 4 * f : 4 * f + f // 2] = True
    assert sc.carve(S, h, (0, 0), 1.5, 0.8).any()
    o = r3.Render(S).shoot((4.25, 9.5, 4.6), (4.25, 3.6, 1.5), 12, (96, 96), 1)
    P = o["rgb"].astype(float).mean(-1)
    w = o["mat"] == sc.WALL
    up = w & (o["normal"][..., 2] > 0.9)
    assert up.any() and P[up].max() < 0.6 * np.median(P[w & ~up])


def test_the_sides_of_a_slit_window_are_dark_and_a_door_is_not_a_window():
    """מבט מהצד, כשהשמש על דופן החלון: בלי זה החלון נראה כמשולש בהיר."""
    import render3d as r3

    def shot(z, high):
        S = sc.Scene(8, 8)
        m = np.zeros(S.n, bool)
        f = int(1 / S.res)
        m[3 * f : 4 * f, 2 * f : 6 * f] = True
        S.add(m, 0.0, 3.0, sc.WALL, sc.RULE)
        h = np.zeros(S.n, bool)
        h[3 * f : 4 * f, 4 * f : 4 * f + f // 2] = True
        assert sc.carve(S, h, (0, 0), z, high).any()
        T = r3.Render(S)
        eye, look = (7.4, 8.6, 3.6), (4.25, 3.6, z + high / 2)
        o = T.shoot(eye, look, 11, (120, 120), 1, sun=(0.62, 0.45, 0.4))
        d = o["normal"]
        side = (o["mat"] == sc.WALL) & (abs(d[..., 2]) < 0.3)
        q = np.isfinite(o["depth"]) & side
        x, y, _ = r3.project([(4.02, 4.0, z + 0.1), (4.48, 4.0, z + high - 0.1)], eye, look, 11, (120, 120)).T
        x, y = np.sort(x).round().astype(int), np.sort(y).round().astype(int)
        hole = np.zeros_like(q)
        hole[y[0] : y[1] + 1, x[0] : x[1] + 1] = True
        P = o["rgb"].astype(float).mean(-1)
        face = q & ~ni.binary_dilation(hole, iterations=12)
        return P[hole & q], np.median(P[face])

    p, wall = shot(1.5, 0.8)
    assert len(p) > 30 and np.percentile(p, 90) < 0.6 * wall
    p, wall = shot(0.0, 2.0)
    assert np.percentile(p, 90) > 0.6 * wall  # דופן של דלת מוארת כרגיל


def test_shade_near_a_wall_changes_smoothly():
    """הצל הרך שליד קיר גבוה דועך בלי מדרגות: בלי זה היו פסים על רצפת החצר."""
    import render3d as r3, torch

    S = sc.Scene(16, 16)
    f = int(1 / S.res)
    m = np.zeros(S.n, bool)
    m[:, 4 * f : 5 * f] = True
    S.add(m, 0.0, 6.0, sc.WALL, sc.RULE)
    T = r3.Render(S)
    x = torch.arange(5.2, 12.0, 0.02, device=r3.DEV)
    h = T.around(torch.stack([x, torch.full_like(x, 8.0), torch.zeros_like(x)], 1)).cpu().numpy()
    # דגימה של התא הקרוב הייתה קופצת ב-0.1 כל חצי מטר
    assert h[0] > 0.5 and h[-1] < 0.05 and abs(np.diff(h)).max() < 0.02


def test_haze_starts_only_beyond_the_clear_distance():
    """במבט מגובה על שכונה שלמה כל התמונה רחוקה מהמצלמה, ואובך שנמדד מהמצלמה החוויר את כולה (30.12)."""
    import render3d as r3

    T = r3.Render(sc.Scene(20, 20))
    blue = lambda: (
        T.shoot((10.0, 310.0, 200.0), (10.0, 10.0, 0.0), 2.5, (48, 48), 1)["rgb"][..., 2].astype(float).mean()
    )
    old = blue()
    T.clear = 300.0
    some = blue()
    T.clear = 900.0
    none = blue()
    assert none + 2 < some < old - 8


def test_a_low_plant_never_has_the_colour_of_its_ground():
    """צמח בצבע הדשא, על דשא, נראה רק כקשת כהה של צל. נמצא ב-30.12 בתמונות של הגליל."""
    import town

    S = sc.Scene(40, 40)
    S.gm[:, :160] = sc.GRASS
    no = np.zeros(S.n, bool)
    town.wear(S, np.random.default_rng(1), no, no, [], stones=0, tufts=300)
    dry, green = ((S.mat == m).any(0) for m in (sc.GRASS, sc.LEAF))
    assert dry[:, 170:].any() and not dry[:, :150].any() and green[:, :150].any() and green[:, 170:].any()


def test_a_large_building_can_have_two_open_courts():
    """שתי חצרות נשארות בלי גג, והחדר שביניהן מקורה. בלי yard רק חצר אחת פתוחה."""
    w = np.zeros((40, 72), bool)
    w[:3] = w[-3:] = True
    w[:, :3] = w[:, -3:] = True
    w[:, 22:25] = w[:, 46:49] = True
    y = np.zeros_like(w)
    y[3:-3, 3:22] = y[3:-3, 49:-3] = True
    at = lambda S, c: (S.mat[:, int(10 / S.res), int((5 + c * 0.25) / S.res)] == sc.ROOF).any()
    A, B = sc.Scene(28, 20), sc.Scene(28, 20)
    i = sc.house(A, w, np.ones_like(w), 5, 5, (3.0, 5.0), yard=y, stairs=False)
    sc.house(B, w, np.ones_like(w), 5, 5, (3.0, 5.0), stairs=False)
    assert (
        [at(A, c) for c in (12, 35, 60)] == [False, True, False]
        and [at(B, c) for c in (12, 35, 60)] == [False, True, True]
        and i["court"]
        and i["rooms"] == 1
    )


def test_a_small_scene_can_be_stamped_turned_into_a_large_one():
    o = sc.Scene(4.0, 2.0, 0.125, 3)
    o.add(np.ones(o.n, bool), 0.0, 3.0, sc.WALL, sc.EXC)
    q = np.zeros(o.n, bool)
    q[:4, :4] = True
    o.add(q, 3.0, 5.0, sc.ROOF, sc.RULE)
    o.gm[-1] = sc.COURT
    o.marks = [("man", 0.25, 0.25, 0.0)]  # q: הפינה הצפון-מערבית
    S = sc.Scene(10.0, 10.0, 0.125, 3)
    S.stamp(o, (5.0, 5.0), 90.0)
    y, x = np.where((S.mat > 0).any(0))
    assert (np.ptp(y) + 1, np.ptp(x) + 1) == (32, 16)  # הצלע הארוכה פונה עכשיו צפונה
    y, x = np.where((S.mat == sc.ROOF).any(0))
    assert y.mean() > 40 + 8 and x.mean() < 40  # סיבוב נגד השעון: צפון-מערב הופך לדרום-מערב
    n, a, b, z = S.marks[0]
    assert (
        abs(a - (x.mean() + 0.5) * 0.125) < 0.1 and abs(b - (y.mean() + 0.5) * 0.125) < 0.1 and (S.gm == sc.COURT).any()
    )
    T = sc.Scene(10.0, 10.0, 0.125, 3)
    f = np.zeros(T.n, bool)
    f[:, :40] = True
    T.stamp(o, (5.0, 5.0), 0.0, f)
    assert not (T.mat > 0).any(0)[:, 40:].any()


def test_a_narrow_passage_is_a_space_and_not_solid_stone():
    w = np.zeros((48, 60), bool)
    w[[0, 1, 46, 47]] = True
    w[:, [0, 1, 58, 59]] = True
    w[2:46, 26:28] = True
    w[2:46, 32:34] = True  # שני חדרים, וביניהם מעבר של מטר אחד
    S = sc.Scene(20.0, 18.0, 0.125)
    info = sc.house(S, w, np.ones_like(w), 2.0, 2.0)
    assert info["rooms"] == 2
    at = lambda x, y: S.mat[:, int((2 + y) / S.res), int((2 + x) / S.res)]
    lo = lambda x, y: S.lo[:, int((2 + y) / S.res), int((2 + x) / S.res)][at(x, y) > 0].min()
    assert lo(7.5, 6.0) > 2.0 and lo(6.75, 6.0) < 0.1  # באמצע המעבר יש רק גג, ובקיר שלידו יש אבן


def test_a_small_room_keeps_its_size():
    """פעם החלל של חדר קטן התחיל 30 ס"מ מהקיר, והקירות סביבו יצאו עבים מדי."""
    w = np.zeros((44, 60), bool)
    w[:3] = w[-3:] = w[:, :3] = w[:, -3:] = True
    w[:, 30:33] = True
    w[30:33, 33:57] = True
    w[33:41, 38:41] = True
    full = np.ones_like(w)
    S = sc.Scene(40, 40, 0.125, 6)
    sc.house(S, w, full, 5.0, 5.0, known=np.zeros_like(w), stairs=False, crisp=True)
    j = int(5 / S.res)
    solid = ((S.mat > 0) & (S.lo < 1.0) & (S.hi > 1.0)).any(0)[j : j + 88, j : j + 120]
    assert (
        not w[33:41, 33:38].any() and solid[66:82, 66:76].mean() < 0.02 and solid[66:82, 60:66].mean() > 0.8
    )  # 1.25 על 2 מ' בתוכנית, וגם בסצנה


def test_stairs_outside_when_the_court_is_beside_the_house():
    """הדו"ח אומר שהחצר ממערב לבית: אין חצר פנימית, והמדרגות עומדות מבחוץ על הקיר המערבי, ולא מול הפתח שבו."""
    w = np.zeros((40, 48), bool)
    w[:3] = w[-3:] = w[:, :3] = w[:, -3:] = True
    w[:, 22:25] = True
    w[4:9, :3] = False
    full = np.ones_like(w)
    S = sc.Scene(30, 26)
    i = sc.house(S, w, full, 8, 8, known=w, yard=np.zeros_like(w), stairs=sc.TEXT, corbel=True, crisp=True, beside="W")
    y, x = np.where((S.src == sc.TEXT).any(0))
    assert (
        i["stairs"]
        and not i["court"]
        and x.max() * S.res < 8.2
        and x.min() * S.res > 8 - 1.5
        and y.min() * S.res > 8 + 9 * 0.25
        and y.max() * S.res < 18.2
    )
    S = sc.Scene(30, 26)
    assert "stairs" not in sc.house(S, w, full, 8, 8, known=w, yard=np.zeros_like(w), stairs=sc.TEXT, crisp=True)


def test_side_strips():
    f = np.zeros((40, 40), bool)
    f[10:30, 10:20] = f[10:20, 10:30] = True
    for d, (y, x) in dict(N=(8, 15), S=(32, 15), W=(15, 8), E=(15, 32)).items():
        s = sc.side(f, d, 4)
        assert s[y, x] and not (s & f).any() and s.sum() == 80
    assert (sc.side(f, "NE", 4) == (sc.side(f, "N", 4) | sc.side(f, "E", 4))).all()


def test_only_a_walled_room_carries_an_upper_storey():
    w = np.zeros((40, 60), bool)
    w[:3] = w[-3:] = w[:, :3] = w[:, -3:] = w[:, 28:31] = True
    a, b = np.zeros_like(w), np.zeros_like(w)
    a[3:37, 3:28] = b[3:37, 31:45] = True
    assert sc.carries(a, w) and not sc.carries(b, w)
    c = np.zeros_like(w)
    c[3:37, 3:8] = c[3:8, 3:28] = True
    assert not sc.carries(c, np.ones_like(w))


def test_a_wall_drawn_in_pieces_is_not_a_porch_and_half_a_metre_is_not_a_door():
    """קיר חפירה שנקרא בקטעים. קטע באורך שני מטרים הוא לא עמוד, ופרצה של חצי מטר היא לא דלת. פרצה של 75 ס"מ היא דלת."""

    def go(gap):
        w = np.zeros((40, 48), bool)
        w[-3:] = w[:, :3] = w[:, -3:] = w[:2] = True
        w[:2, 20 - gap : 20] = w[:2, 28 : 28 + gap] = False
        return sc.house(sc.Scene(22, 20, k=8), w, np.ones_like(w), 5, 5, known=w, crisp=True, stairs=False)

    a, b = go(2), go(3)
    assert (
        a["columns"] == b["columns"] == 0
        and a["doors_plan"] == 0
        and a["doors_rule"] == 1
        and b["doors_plan"] == 2
        and b["doors_rule"] == 0
    )


@pytest.mark.parametrize("turn", [0, 7, 20])
def test_a_wall_at_an_angle_has_no_dark_stripes(turn, monkeypatch):
    """קיר בזווית לרשת בנוי ממדרגות. השמש כמעט לאורך הקיר, והוא חייב להיות מואר באופן אחיד."""
    import render3d as rd

    monkeypatch.setattr(rd, "ROUGH", [0.0])
    S = sc.Scene(24, 24, 0.125)
    y, x = (np.mgrid[:96, :96] + 0.5) * 0.25 - 12
    a = np.radians(turn)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    S.add(np.kron((np.abs(u) < 6) & (np.abs(v) < 2), np.ones((2, 2), bool)), 0.0, 3.0, sc.WALL, sc.RULE)
    n, t = np.array([-np.sin(a), np.cos(a)]), np.array([np.cos(a), np.sin(a)])
    c = np.array([12.0, 12.0])
    eye, s = c + n * 16, n * 0.5 + t * 0.87
    o = rd.Render(S).shoot(
        [*eye.tolist(), 1.6], [*(c + n * 2).tolist(), 1.5], 34, (320, 100), 2, sun=(*s.tolist(), 0.5)
    )
    w = (o["mat"] == sc.WALL) & (o["normal"][..., :2] @ n > 0.95)
    P = o["rgb"].astype(float).mean(-1)[w]
    assert w.sum() > 4000 and (P < 0.85 * np.median(P)).mean() < 0.01


@pytest.mark.parametrize("turn", [0, 7, 20])
def test_stone_courses_stay_whole_on_a_wall_at_an_angle(turn):
    """אבן באורך 0.55 מ' לאורך הציר הקרוב. בכל נדבך מספר המישקים קבוע, גם כשהקיר בזווית לרשת ורחוק מראשית הצירים."""
    import render3d as rd

    S = sc.Scene(150, 150, 0.125)
    y, x = (np.mgrid[:600, :600] + 0.5) * 0.25 - 75
    a = np.radians(turn)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    S.add(np.kron((np.abs(u) < 6) & (np.abs(v) < 2), np.ones((2, 2), bool)), 0.0, 3.0, sc.WALL, sc.RULE)
    i, j = np.where((np.abs(u) < 5) & (v > 1.6) & (v < 2))
    T = rd.Render(S)
    n = 700
    t = np.linspace(-5, 5, n)
    c = np.array([75.0, 75.0])
    m = np.array([-np.sin(a), np.cos(a)])
    p = c + t[:, None] * [np.cos(a), np.sin(a)] + 9 * m
    f = lambda q: rd.torch.tensor(np.asarray(q), dtype=rd.torch.float32, device=rd.DEV)
    d = f(np.tile([*-m, 0.0], (n, 1)))
    z = np.full(n, 0.32 * 4.5)
    o = f(np.c_[p, z])
    k = T.march(o, d, 30.0, 0.1)
    q = o + d * k[:, None]
    N = T.facing(q, d, *T.idx(q), rd.torch.ones(n, dtype=bool, device=rd.DEV))
    N = rd.F.pad(N, (0, 1))
    g = (
        T.tex(q, N, rd.torch.full((n,), sc.WALL, device=rd.DEV), rd.torch.zeros(n, dtype=bool, device=rd.DEV))
        .cpu()
        .numpy()
    )
    joint = g < np.minimum(np.roll(g, 8), np.roll(g, -8)) - 0.1
    count = (np.diff(joint.astype(int)) > 0).sum()
    assert abs(count - 10 * np.cos(a) / 0.55) < 4  # מישק בין אבן כהה לאבן בהירה לא תמיד נספר


def test_a_joint_does_not_paint_the_side_of_a_step():
    """קיר שעולה תא אחד לכל 11 תאים, וכל המדרגות שלו נופלות בדיוק על מישק. במבט אלכסוני רואים גם את הדופן של
    כל מדרגה, ורוחב כל מישק חייב להישאר כמה סנטימטרים."""
    import render3d as rd

    S = sc.Scene(60, 60, 0.125)
    y, x = np.mgrid[:480, :480]
    S.add(
        (x >= 141) & (x < 383) & (y >= 240 + (x - 141) // 11) & (y < 250 + (x - 141) // 11), 0.0, 3.0, sc.WALL, sc.RULE
    )
    T = rd.Render(S)
    f = lambda q: rd.torch.tensor(np.asarray(q), dtype=rd.torch.float32, device=rd.DEV)
    n = 3000
    t = np.linspace(0, 20, n)
    d = f(np.tile([-0.94, 0.34, 0.0], (n, 1)))
    d = d / d.norm(dim=-1, keepdim=True)
    for row in range(1, 8):
        o = f(np.c_[24 + t, 26 + t / 11, np.full(n, 0.32 * (row + 0.5))])
        k = T.march(o, d, 60.0, 0.1)
        q = o + d * k[:, None]
        hit = rd.torch.isfinite(k).cpu().numpy()
        N = rd.F.pad(T.facing(q, d, *T.idx(q), rd.torch.isfinite(k)), (0, 1))
        g = (
            T.tex(q, N, rd.torch.full((n,), sc.WALL, device=rd.DEV), rd.torch.zeros(n, dtype=bool, device=rd.DEV))
            .cpu()
            .numpy()[hit]
        )
        dark = g < 0.899
        e = np.flatnonzero(np.diff(np.r_[0, dark.astype(int), 0]))
        assert hit.sum() > 2000 and (len(e) == 0 or (e[1::2] - e[::2]).max() * 20 / n < 0.09), (
            row,
            (e[1::2] - e[::2]).max() * 20 / n,
        )


@pytest.mark.parametrize(
    "turn, gap, at",
    [
        (0, 2, 0),
        (0, 4, -8),
        (0, 6, 0),
        (7, 1, 12),
        (7, 4, 0),
        (20, 2, -8),
        (20, 6, 12),
        (38, 2, -8),
        (38, 4, 0),
        (38, 6, 12),
    ],
)
def test_the_outer_wall_is_closed_above_every_door(turn, gap, at):
    """קיר חיצוני דק עם פרצה, בכמה זוויות. מעל גובה הדלת, ובגובה המעקה, אין דרך מבחוץ לתוך הבית. חלונות נמצאים
    בגבהים אחרים."""
    y, x = (np.mgrid[:72, :72] + 0.5) - 36
    a = np.radians(turn)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    box = (np.abs(u) < 24) & (np.abs(v) < 18)
    w = box & ~((np.abs(u) < 22) & (np.abs(v) < 16)) | box & (np.abs(u - 4) < 1)
    w &= ~((np.abs(u - at) < gap / 2) & (v < -10))
    S = sc.Scene(22, 22, 0.125, 8)
    i = sc.house(S, w, box, 2, 2, known=w, crisp=True, stairs=False)
    core = np.kron(np.pad(ni.binary_erosion(box, iterations=5), 8), np.ones((2, 2), bool))
    for z in (sc.P["door_h"] + 0.1, i["top"] + 0.1):
        L, _ = ni.label(~((S.mat > 0) & (S.lo <= z) & (S.hi > z)).any(0))
        assert not ((L == L[0, 0]) & core).any()
    U = np.kron(box, np.ones((2, 2), bool))
    assert i["exposed"] == 0
    g = i["gates"][0]
    q = np.s_[:, int(g[1] / 0.125) - 8 : int(g[1] / 0.125) + 8, int(g[0] / 0.125) - 8 : int(g[0] / 0.125) + 8]
    S.hi[q] = np.minimum(S.hi[q], sc.P["door_h"])
    assert sc.exposed(S, U, (16, 16), i["top"]) > 20  # פותחים חור מעל הדלת, והבדיקה העצמית רואה אותו
    assert (i["doors_plan"] > 0) == (gap > 2)


@pytest.mark.parametrize("turn", [0, 7, 20, 38])
def test_nothing_stands_inside_a_door(turn):
    """פתח שהצד הפנימי שלו רחב יותר. המילוי שמעל הפתח מגיע עד הקיר הרחוק, ומתחת למשקוף לא נשאר ממנו עמוד."""
    y, x = (np.mgrid[:72, :72] + 0.5) - 36
    a = np.radians(turn)
    u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
    box = (np.abs(u) < 24) & (np.abs(v) < 18)
    ring = box & ~((np.abs(u) < 21) & (np.abs(v) < 15))
    w = ring & ~((np.abs(u) < 2) & (v < -10)) & ~((u > -2) & (u < 4.5) & (v < -10) & (v > -16.8))
    S = sc.Scene(22, 22, 0.125, 8)
    i = sc.house(S, w, box, 2, 2, known=w, crisp=True, stairs=False)
    assert i["doors_plan"] == 1 and i["exposed"] == 0
    lin = ((S.mat == sc.LINTEL) & (S.lo <= 2.0) & (S.hi > 2.0)).any(0)
    one = ((S.mat > 0) & (S.lo <= 1.0) & (S.hi > 1.0)).any(0)
    assert (lin & one).sum() >= 8 and (lin & ~one).sum() >= 20  # המשקוף נשען על הקיר משני הצדדים
    gap = np.kron(np.pad(ring & ~w, 8), np.ones((2, 2), bool))
    assert gap.sum() > 40 and not (one & ni.binary_erosion(gap)).any()

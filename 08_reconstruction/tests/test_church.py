"""כנסייה: מציאת האולם בתוכנית, הכלל שבוחר גג, והגג עצמו בתלת-ממד."""

import json, sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import church, from_report as fr, period, report as rp, scene as sc


def plan(L=64, W=36, arches=(), posts=0, turn=0, room=False):
    """אולם במידות L×W תאים (0.25 מ'), אפסיס במזרח ודלת במערב. arches: מקום של קשתות רוחב, posts: עמודים בכל שורה."""
    m = np.zeros((128, 128), bool)
    y, x = 34, 24
    m[y : y + W, x : x + L] = True
    m[y + 3 : y + W - 3, x + 3 : x + L - 3] = False
    Y, X = np.mgrid[:128, :128]
    c = y + W / 2 - 0.5
    d = np.hypot(X - (x + L - 3), Y - c)
    r = W * 0.3
    m |= (d < r + 3) & (d >= r) & (X >= x + L - 3)
    m[(d < r) & (X >= x + L - 4)] = False
    m[int(c) - 1 : int(c) + 3, x : x + 3] = False
    for a in arches:
        m[y : y + 10, x + a : x + a + 3] = m[y + W - 10 : y + W, x + a : x + a + 3] = True
    for i in range(posts):
        a = x + int((i + 1) * (L - 6) / (posts + 1)) + 2
        for q in (0.28, 0.72):
            b = y + int(W * q)
            m[b - 1 : b + 2, a - 1 : a + 2] = True
    if room:
        m[y + W - 3 : y + W + 18, x + 8 : x + 34] |= True
        m[y + W : y + W + 15, x + 11 : x + 31] = False
    from scipy import ndimage as ni

    if turn:
        m = ni.rotate(m.astype(np.uint8), turn, reshape=False, order=0) > 0
    k = np.ones((3, 3))
    return m, ni.binary_erosion(ni.binary_fill_holes(ni.binary_dilation(m, k, iterations=4)), k, iterations=4) | m


@pytest.mark.parametrize("turn", [0, 90, 24, 37, 130])
def test_the_hall_its_apse_and_its_direction_are_found(turn):
    w, full = plan(turn=turn)
    h = church.hall(w, full)
    assert (
        abs(h["width"] - 7.5) <= 0.5
        and 12 < h["ends"][1] - h["ends"][0] < 16.5
        and 4 < h["apse"].sum() / 16 < 22
        and h["nave"] is None
        and all(0.45 < t < 1.25 for t in h["thick"])
    )
    a = np.degrees(h["axis"][0]) % 180
    assert min(abs(a - (-turn) % 180), 180 - abs(a - (-turn) % 180)) < 3


def test_the_camera_sees_the_facade_and_the_south_side():
    f = {t: church.facade(church.hall(*plan(turn=t))) for t in (0, 90, 180)}
    assert {t: round(v) % 360 for t, v in f.items()} == {0: 270, 90: 180, 180: 90} and [
        round(fr.aim(dict(front=v))["az"]) for v in (270.0, 180.0, 90.0, None)
    ] == [235, 215, 125, 200]


def test_two_rows_of_columns_make_a_nave_and_a_small_room_is_not_a_hall():
    w, full = plan(L=70, W=48, posts=4)
    h = church.hall(w, full)
    assert h["posts"] == 8 and abs(h["nave"][1] - h["nave"][0] - 0.44 * 12) < 0.8
    w = np.zeros((60, 60), bool)
    w[10:30, 10:30] = True
    full = w.copy()
    w[13:27, 13:27] = False
    assert church.hall(w, full) is None


def yard(w, full, portal=12, L=57, W=48):
    """חצר עם שתי שורות עמודים ממערב לאולם של plan(L=70, W=48), ופתח ברוחב portal תאים ביניהם."""
    w, full = (np.pad(a, ((0, 0), (36, 0))) for a in (w, full))
    y, x, c = 34, 24 + 36, 34 + 24
    w[y : y + W, x - L : x] = full[y : y + W, x - L : x] = True
    w[y + 3 : y + W - 3, x - L + 3 : x] = False
    w[y : y + W, x : x + 3] = True
    w[c - portal // 2 : c + portal // 2, x : x + 3] = False
    w[c - 2 : c + 3, x - L : x - L + 3] = False
    for a in range(x - L + 14, x - 6, 12):
        for q in (y + 13, y + 33):
            w[q : q + 3, a : a + 3] = True
    return w, full


def test_a_court_and_a_church_with_a_wide_portal_are_two_spaces():
    """הכנסייה מעל בריכות הצאן: שער של 3 מ' בין החצר לכנסייה. scene.rooms ראה בהן חלל אחד, והחצר קיבלה גג."""
    w, full = yard(*plan(L=70, W=48, posts=4))
    L = church.parts(w, full)
    a = np.sort(np.bincount(L.ravel())[1:]) / 16
    assert len(np.unique(sc.rooms(w, full))) == 2 and len(a) == 2 and a[0] > 100
    h = church.hall(w, full)
    y, x = np.where(h["mask"])
    assert (
        h["posts"] == 8
        and h["nave"]
        and x.min() >= 60
        and h["apse"].sum() > 100
        and h["east"] == 1
        and set(np.unique(h["cells"])) == {-1, 1, 2}
    )
    assert (church.parts(w, full & ~w) == L).all()  # השטח נשמר לפעמים בלי הקירות, ואז העמודים הם חורים בו


def test_columns_and_arches_do_not_divide_a_hall():
    for k in (
        dict(L=70, W=48, posts=4),
        dict(L=70, W=60, posts=5),
        dict(L=70, arches=(12, 24, 36, 48)),
        dict(L=70, arches=(33,)),
        dict(L=70, W=48, posts=4, turn=24),
    ):
        w, full = plan(**k)
        assert church.parts(w, full).max() == 1, k


def test_the_apse_is_the_end_that_a_wall_closes():
    """סנט פטרוס אין גליקנטו: החדר שממערב, מאחורי דלת, נחשב לאפסיס, והאפסיס האמיתי נשאר בלי גג. גם דלת בקיר
    עבה היא לא אפסיס."""
    w, full = plan(L=70, W=48)
    y, c = 34, 58
    w[y : y + 48, 4:7] = w[y : y + 3, 4:24] = w[y + 45 : y + 48, 4:24] = True
    full[y : y + 48, 4:24] = True
    h = church.hall(w, full)
    assert (
        h["east"] == 1
        and 100 < h["apse"].sum() < 400
        and np.where(h["mask"])[1].min() > 20
        and church.parts(w, full).max() == 2
    )
    w, full = plan(L=70, W=48)
    w[y : y + 48, 16:24] = full[y : y + 48, 16:24] = True
    w[c - 3 : c + 3, 16:27] = False
    h = church.hall(w, full)
    assert h["east"] == 1 and np.where(h["apse"])[1].min() > 80


def test_a_great_church_has_gates_wider_than_three_metres():
    """כנסיית ניאה: שער של 6 מ'. בפרצה של 3 מ' האולם לא היה סגור, ולא קיבל גג."""
    import straight as st

    w, _ = plan(L=70, W=48, posts=4)
    c = 58
    w[c - 9 : c + 9, 24:27] = False
    area = lambda f: (f & ~w).sum() / 16
    assert area(st.area(w)) < 40 and area(church.closed(w)) > 150
    v, _ = plan(L=70, W=48, posts=4)
    assert (church.closed(v) == st.area(v)).all()  # כשהפרצה הרגילה מספיקה, לא מרחיבים אותה


def test_the_nave_is_between_the_inner_rows():
    w, full = plan(L=70, W=60)
    y, x = 34, 24
    for a in range(x + 12, x + 58, 12):
        for q in (0.18, 0.36, 0.64, 0.82):
            b = y + int(60 * q)
            w[b - 1 : b + 2, a - 1 : a + 2] = True
    h = church.hall(w, full)
    assert h["posts"] == 16 and abs(h["nave"][1] - h["nave"][0] - 0.28 * 15) < 0.6


def test_the_court_of_the_text_is_found_by_its_size_and_its_side():
    w, full = yard(*plan(L=70, W=48, posts=4))
    L = church.parts(w, full)
    f = lambda a, b, x=0, y=0: np.array([rp.COURT, a, b, x, y, 1, x != 0 or y != 0, 0], np.float32)
    mine = int(L[58, 20])  # החצר: 14.25 × 10.5 מ' מבפנים
    assert (
        church.court(L, w, f(14.5, 10.5))
        == church.court(L, w, f(15.5, 12.0))
        == church.court(L, w, f(14.5, 10.5, -1))
        == mine
        and church.court(L, w, f(14.5, 10.5, 1)) is None
        and church.court(L, w, f(9.0, 6.0)) is None
        and church.court(L, w, np.zeros(8)) is None
    )


def test_heavy_piers_carry_a_nave_too():
    """סנטה אנה: עמודים של 3.5 עד 5 מ"ר. הם לא נספרו, ולכן הכנסייה כולה קיבלה גג נמוך ושטוח."""
    w, full = plan(L=80, W=60)
    y, x = 34, 24
    for a in (14, 36, 58):
        for q in (0.3, 0.7):
            b = y + int(60 * q)
            w[b - 4 : b + 4, x + a : x + a + 8] = True
    h = church.hall(w, full)
    assert h["posts"] == 6 and 5 < h["nave"][1] - h["nave"][0] < 7


def test_the_nave_follows_the_axis_of_the_apse_when_the_piers_are_not_clean():
    """כנסיית הקבר הצלבנית: ליד העמודים הכבדים מצוירים פרטים קטנים, ולכן לא כולם זוהו כתמיכות. האולם האמצעי
    יצא רחב פי שניים, ולא מול האפסיס."""
    w, full = plan(L=70, W=88)
    y, x = 34, 24
    c = y + 44
    for a in (10, 24, 38, 52):
        for q in (-20, 16):
            w[c + q : c + q + 4, x + a : x + a + 4] = True
        w[c + 34 : c + 36, x + a : x + a + 2] = True  # עוד שורה של עמודים, רק מצד אחד
    for a in (10, 24, 38):
        w[c + 14 : c + 15, x + a : x + a + 6] = True  # הפרטים שמחוברים לשורה הפנימית
    h = church.hall(w, full)
    n0, n1 = h["nave"]
    assert abs((n0 + n1) / 2) < 1.2 and 7.5 < n1 - n0 < 11


def test_a_dome_over_the_crossing_stands_where_the_piers_are_far_apart():
    w, full = plan(L=70, W=60)
    y, x = 34, 24
    for a in (8, 18, 46, 56):
        for q in (0.3, 0.7):
            b = y + int(60 * q)
            w[b - 2 : b + 2, x + a : x + a + 4] = True
    top = {}
    for dome in (True, "crossing"):
        S, i = built(w, full, dict(name="church", roof="vault", dome=dome))
        k = int(0.25 / S.res)
        o = int((75 - 16) / S.res)
        t = np.where(S.mat > 0, S.hi, 0).max(0)[o : o + 128 * k : k, o : o + 128 * k : k]
        top[dome] = int(np.median(np.where(t[64] >= t[64].max() - 0.05)[0]))
        assert i["dome"]
    assert abs(top["crossing"] - (x + 34)) < 5 and top[True] > top["crossing"] + 12


def test_the_columns_of_the_court_carry_a_roof_also_when_the_church_has_columns_on_the_same_line():
    """בריכות הצאן: שורות העמודים בחצר ובכנסייה באותו קו, ולכן הן נחשבו לשורה אחת שרובה לא בחצר."""
    import gate

    w, full = yard(*plan(L=70, W=48, posts=4))
    L = church.parts(w, full)
    court = L == L[58, 20]
    m, row = gate.porticoes(w, court)
    x = 40
    assert m[34 + 7, x] and m[34 + 41, x] and not m[58, x] and row.any() and not m[:, 64:].any()


def test_the_columns_of_a_church_court_are_round():
    """כנסיית הקבר: עמודי החצר נבנו כמו קטעי קיר מרובעים, ובציור הם נהפכו לקיר עם חורים."""
    w, full = yard(*plan(L=70, W=48, posts=4))
    h = church.hall(w, full)
    L = church.parts(w, full)
    court = L == L[58, 20]
    S = sc.Scene(60, 50, 0.125, 8)
    S.foot = {}
    sc.house(S, w, full, 5.0, 5.0, known=w, crisp=True, yard=court, hall=(h, "gable", sc.RULE), cells=h["cells"])
    at = [(q + 1, a + 1) for a in range(3 + 14, 60 - 6, 12) for q in (47, 67)]
    f = 2
    here = lambda y, x: tuple(int(round((v + 0.5) * f + 5 / 0.125)) for v in (y, x))
    assert len(S.cores) >= len(at) == 8 and all(
        min(np.hypot(5 + (x + 0.5) * 0.25 - c[0], 5 + (y + 0.5) * 0.25 - c[1]) for c in S.cores) < 0.13 for y, x in at
    )
    top = min(c[4] for c in S.cores)
    for y, x in at:
        i, j = here(y, x)
        k = S.mat[:, i, j] > 0
        lo, hi, m, src = (v[k][:, i, j] if v.ndim == 4 else v[:, i, j][k] for v in (S.lo, S.hi, S.mat, S.src))
        o = np.argsort(lo)
        lo, hi, m, src = lo[o], hi[o], m[o], src[o]
        assert (
            lo[0] == 0
            and (np.abs(hi[:-1] - lo[1:]) < 0.02).all()
            and hi[-1] > top + 0.5
            and set(m[lo < 2]) == {sc.LINTEL}
            and src[0] == sc.EXC
        )  # עמוד רצוף מהקרקע עד הקורה שמעליו
        c = S.mat[:, i - 3, j - 3]
        assert not (
            (c > 0) & (S.lo[:, i - 3, j - 3] < 1.5) & (S.hi[:, i - 3, j - 3] > 1.0)
        ).any()  # בפינה של הריבוע אין אבן


@pytest.mark.parametrize("front", [0.0, 90.0, 180.0, 270.0])
def test_a_long_church_is_seen_from_near_its_front(front):
    """הכניסה של אלכסנדר נייבסקי: המתחם באורך 72 מ', וכשכולו היה צריך להיכנס לתמונה, יותר משליש ממנה היה חול ריק."""
    d = np.array([np.sin(np.radians(front)), -np.cos(np.radians(front))])
    box = lambda long: np.array(
        [
            (75 + a * long / 2 * d[0] - b * 18 * d[1], 75 + a * long / 2 * d[1] + b * 18 * d[0], h)
            for a in (-1, 1)
            for b in (-1, 1)
            for h in (0, 14.0)
        ]
    )
    S = sc.Scene(150, 150, 0.25, 4)
    S.foot = {}
    far = []
    for long in (30, 72):
        P = box(long)
        i = dict(front=front)
        e, look, _ = fr.stand(S, P, i)
        far.append(((np.array(e[:2]) - 75) @ d) - long / 2)  # כמה מטרים לפני החזית עומדת המצלמה
    assert (
        20 < far[1] < 1.15 * far[0]
        and np.array_equal(fr.face(box(30), front), box(30))
        and np.ptp(fr.face(box(72), front)[:, :2] @ d) == pytest.approx(fr.FACE)
    )


def test_a_row_of_columns_along_the_outer_wall_is_a_portico():
    """סנט פטרוס אין גליקנטו: שורת העמודים שמצפון לכנסייה עמדה לבדה."""
    import from_plan as fp

    w, full = plan(L=70, W=48, posts=4)
    no = lambda m, S, F, seeds, *a, **k: np.zeros((len(S), 3, *S.shape[2:]), np.float32)
    F = np.zeros((22, 8), np.float32)
    area = lambda: (lambda t, v, s: (t[1].astype(bool) & ~v)[s[0] + 26 : s[0] + 34, s[1] + 34 : s[1] + 80].mean())(
        *fp.whole(None, w, F, fill=no, hall=True)
    )
    assert area() == 0
    for a in range(32, 90, 10):
        w[22:25, a : a + 3] = True
    assert area() > 0.9


def test_windows_do_not_open_an_apse():
    w, full = plan(L=70, W=48)
    y, x = np.where(church.hall(w, full)["apse"])
    c = 58
    assert w[c, x.max() - 2 : x.max() + 6].any()
    w[c - 2 : c + 2, x.max() - 3 : x.max() + 6] = False
    w[c - 12 : c - 9, x.max() - 6 : x.max() + 6] = False
    h = church.hall(w, full)
    assert h["east"] == 1 and h["apse"].sum() > 100


def round_church(n=12, r=20, out=34):
    """עיגול: n עמודים על מעגל ברדיוס r תאים, בתוך קיר עגול עם דלת במזרח."""
    Y, X = np.mgrid[:128, :128]
    d = np.hypot(X - 60, Y - 64)
    w = (d >= out) & (d < out + 4)
    w[60:69, 90:102] = False
    for t in np.arange(n) * 2 * np.pi / n:
        w |= np.maximum(np.abs(X - 60 - r * np.cos(t)), np.abs(Y - 64 - r * np.sin(t))) <= 1.5
    return w, d < out + 4


def test_a_ring_of_columns_is_a_round_church_and_straight_rows_are_not():
    w, full = round_church()
    q = church.ring(w)
    assert abs(q["r"] - 5) < 0.2 and abs(q["out"] - 8.5) < 0.3 and np.hypot(q["at"][0] - 60, q["at"][1] - 64) < 1
    assert (
        church.ring(round_church(n=6)[0]) is None
        and church.ring(plan(L=70, W=48, posts=4)[0]) is None
        and church.ring(plan(L=100, W=84, posts=8)[0]) is None
    )


def test_the_round_part_gets_a_drum_and_a_cone_beside_the_hall():
    w, full = (np.pad(a, ((0, 72), (72, 0))) for a in plan(L=70, W=48, posts=4))
    v, f = (np.pad(a, ((0, 72), (0, 72))) for a in round_church())
    v[60:69, 90:102] = False
    w, full = np.pad(w | v, 0), full | f
    h = church.hall(w, full)
    assert h["disc"] and h["posts"] == 8 and h["east"] == 1
    S, i = built(w, full, dict(name="church"))
    k = int(0.25 / S.res)
    o = int((75 - 25) / S.res)
    top = np.where(S.mat > 0, S.hi, 0).max(0)[o : o + 200 * k : k, o : o + 200 * k : k]
    assert (
        i["round"]
        and top[64, 60] > top[64, 48] > top[64, 34] > 5
        and (top[(full & ~w) & (np.hypot(*np.mgrid[-64:136, -60:140]) < 33)] > 5).all()
    )


def test_a_wide_round_roof_gets_no_seams():
    """הטבעת סביב הרוטונדה של כנסיית הקבר: ארבעה תאים הצדה המורד כמעט לא משנה כיוון, ובכל זאת הגג עגול."""
    from types import SimpleNamespace

    import render3d as r, torch

    y, x = torch.meshgrid(*[(torch.arange(320, device=r.DEV) - 160) * 0.125] * 2, indexing="ij")
    far = torch.hypot(x, y)
    ring = (far > 10) & (far < 17)

    def straight(crown):
        return r.Render.slope(SimpleNamespace(g=crown, crown=crown), *ring.nonzero(as_tuple=True))[1]

    assert not straight(9 - 0.3 * far).any()
    for deg in (0, 20, 45):
        a = np.radians(deg)
        assert straight(9 - 0.4 * (x * np.cos(a) + y * np.sin(a))).all()


def test_a_round_opening_at_the_top_of_the_roof_comes_from_the_text():
    f = {
        q["kind"]: q
        for q in rp.missed(
            "The church is round. It had a leaden roof on beams of cypress wood, with a large round opening in the middle.",
            [],
            1,
        )
    }
    assert (
        {"cover", "eye"} <= set(f)
        and rp.merge([f["eye"], dict(f["eye"], src=2)])[0] == [f["eye"]]
        and rp.eye("The dome has an oculus.", 1)
    )
    for t in (
        "A round opening in the floor led to a cistern.",
        "The roof has no round opening.",
        "The dome is round. An opening led to the court.",
    ):
        assert not rp.eye(t, 1), t
    w, full = (np.pad(a, ((0, 72), (72, 0))) for a in plan(L=70, W=48, posts=4))
    v, g = (np.pad(a, ((0, 72), (0, 72))) for a in round_church())
    v[60:69, 90:102] = False
    w, full = w | v, full | g
    k, top = int(0.25 / 0.125), []
    for e in (False, True):
        S, i = built(w, full, dict(name="church", eye=e))
        o = int((75 - 25) / S.res)
        z = np.where(S.mat > 0, S.hi, 0).max(0)[o : o + 200 * k : k, o : o + 200 * k : k]
        top.append((z[64, 60], z[64, 60 - 8], z[64, 60 - 14]))
        assert i["round"]
    assert (
        top[0][0] > 7
        and top[1][0] < 1
        and top[1][1] == pytest.approx(top[0][1], abs=0.4)
        and top[1][2] == pytest.approx(top[0][2], abs=0.01)
    )  # רק ראש הגג פתוח


def test_stone_vaults_and_a_dome_come_from_the_text():
    t = "The church is a basilica with two aisles. The piers carry cross vaults. A dome rises in front of the apse of the church."
    f = {f["kind"]: f["name"] if "name" in f else True for f in rp.missed(t, [], 1)}
    assert f["roof"] == "vault" and f["dome"] is True
    assert (
        not rp.dome("The church has a semi-dome over the apse. The half dome of the church is of stone.", 1)
        and not rp.dome("It lies 2 km from the Dome of the Rock.", 1)
        and not [
            f
            for f in rp.missed("The house has cross vaults and a dome. The house is large.", [], 1)
            if f["kind"] in ("roof", "dome")
        ]
    )
    w, full = plan(L=70, W=48, posts=4)
    S, i = built(w, full, dict(name="church", roof="vault", dome=True))
    k = int(0.25 / S.res)
    o = int((75 - 16) / S.res)
    top = np.where(S.mat > 0, S.hi, 0).max(0)[o : o + 128 * k : k, o : o + 128 * k : k]
    assert (
        i["hall"] == "vault"
        and i["dome"]
        and not (S.mat == sc.TILE).any()
        and abs(top[58, 45] - church.STONE[1]) < 0.1
        and abs(top[42, 45] - church.STONE[0]) < 0.1
        and top[58, 28:92].max() > church.STONE[1] + 2
        and i["peak"] > church.STONE[1] + 2
    )


def test_a_chapel_is_not_a_court_and_a_space_no_beam_can_span_is():
    """כנסיית הקבר: המודל פתח קפלה לשמיים, ואת הרחבה הגדולה כיסה בגג. בטקסט לא היו מידות של חצר."""
    import from_plan as fp

    w, full = plan(L=70, W=48, posts=4)
    yes = lambda m, S, F, seeds, *a, **k: np.stack([S[:, 0], S[:, 0], np.ones_like(S[:, 0]) * 0.9], 1)
    F = np.zeros((22, 8), np.float32)
    w[31:34, 24:60] = True
    w[10:13, 24:60] = w[10:34, 24:27] = w[10:34, 57:60] = True
    w[20:24, 24:27] = False
    t, v, s = fp.whole(None, w, F, fill=yes, hall=True)
    assert not t[2].any()
    G = F.copy()
    G[2, 0] = rp.COURT
    assert fp.whole(None, w, G, fill=yes, hall=True)[0][2].sum() > 300
    w = np.zeros((120, 230), bool)
    a, _ = plan(L=70, W=48, posts=4)
    w[:, 100:228] = a[:120]
    w[20:100, 10:13] = w[20:23, 10:128] = w[97:100, 10:128] = True
    w[20:100, 124:127] = True
    w[52:64, 124:127] = False
    t, v, s = fp.whole(
        None, w, F, fill=lambda m, S, F, seeds, *a, **k: np.zeros((len(S), 3, *S.shape[2:]), np.float32), hall=True
    )
    y, x = s
    assert t[2][y + 60, x + 60] and not t[2][y + 58, x + 145]


def test_what_is_open_to_the_hall_gets_a_low_roof_and_no_hole_remains():
    """כנסיית ציון הקדושה: סטיו בין שני חדרים, פתוח אל האולם בשלוש דלתות. הוא לא נכנס לקווים של האולם, ונשאר בלי גג."""
    w, full = plan(L=70, W=48, posts=4)
    w[42:45, 6:24] = w[71:74, 6:24] = True
    full[42:74, 6:24] = True
    w[45:53, 24:27] = w[63:71, 24:27] = False
    w[50:53, 6:9] = w[57:60, 6:9] = w[64:67, 6:9] = True
    S, i = built(w, full, dict(name="church"))
    assert i["hall"] == "gable"
    k, o = int(0.25 / S.res), int((75 - 16) / S.res)
    top = np.where(S.mat > 0, S.hi, 0).max(0)[o : o + 128 * k : k, o : o + 128 * k : k]
    inside = full & ~w
    assert (top[inside] > 2.5).mean() > 0.99 and abs(np.median(top[47:69, 10:22]) - 3.1) < 0.1 and top[58, 60] > 6


def test_an_open_court_and_a_very_wide_space_are_not_halls():
    w, full = plan()
    assert church.hall(w, full, full & ~w) is None
    w = np.zeros((110, 110), bool)
    w[5:105, 5:105] = True
    full = w.copy()
    w[8:102, 8:102] = False
    assert church.hall(w, full) is None


def test_roof_rule_follows_butler_only_where_stone_slabs_were_used():
    near, wide = (church.hall(*plan(L=70, arches=a)) for a in ((12, 24, 36, 48), (33,)))
    aisles, narrow = (church.hall(*plan(L=70, W=k, posts=4)) for k in (60, 36))
    assert [church.roof(h, True) for h in (near, wide, aisles, narrow)] == ["flat", "gable", "gable", "flat"] and all(
        church.roof(h) == "gable" for h in (near, wide, aisles, narrow)
    )


def built(w, full, use, **k):
    t = (w, full, np.zeros_like(w))
    return fr.build(t, [], C=np.stack([w, w]), crisp=True, use=use, **k)


def test_the_roof_tiles_of_the_report_are_built_only_over_a_hall():
    w, full = plan(room=True)
    U = [dict(kind="feature", name="roof_tiles", v=[], quote="Fragments of roof tiles lay on the floor.", src=1)]
    for use, there in ((dict(name="church"), True), (None, False)):
        S, i = fr.build((w, full, np.zeros_like(w)), U, C=np.stack([w, w]), crisp=True, use=use)
        (f,) = i["features"]
        assert f["placed"] == there == bool((S.mat == sc.TILE).any()) and ("why" in f) != there


def test_the_hall_is_higher_than_the_rooms_beside_it_and_has_a_ridge():
    w, full = plan(room=True)
    S, i = built(w, full, dict(name="church"))
    T, j = built(w, full, None)
    assert i["hall"] == "gable" and j.get("hall") is None and i["peak"] > 7 > j["peak"] and i["hall_from"] == "rule"
    tile = S.mat == sc.TILE
    z = np.where(tile, S.hi, 0).max(0)
    y, x = np.where(z > 0)
    k = 1 / S.res
    o = 75 - 16
    rows = z[:, int((o + 40 * 0.25) * k)]
    r = np.where(rows > 0)[0]
    assert (
        rows.max() == pytest.approx(church.EAVES + np.ptp(r) * S.res / 2 * church.PITCH, abs=0.15)
        and abs(rows.argmax() - r.mean()) <= 3
    )
    assert (S.src[tile] == sc.RULE).all() and not (T.mat == sc.TILE).any()  # הגג הוא כלל ולא ממצא
    low = z[int((o + (34 + 36 + 8) * 0.25) * k), int((o + 45 * 0.25) * k)]
    assert low == 0  # החדר שליד האולם נשאר נמוך, בלי רעפים


def test_the_storey_of_houses_with_arched_rooms_does_not_raise_a_church():
    w, full = plan(room=True)
    (S, i), (T, j), (_, k) = (
        built(w, full, u, high=h) for u, h in ((dict(name="church"), 1), (dict(name="church"), 2), (None, 2))
    )
    assert (
        i["peak"] == j["peak"] and np.array_equal(S.hi, T.hi) and np.array_equal(S.src, T.src) and k["peak"] > 6
    )  # הכלל על קשתות בחורן הוא של בתים


def test_every_column_of_the_roof_stands_on_something_or_spans_the_hall():
    w, full = plan(L=70, W=48, posts=4)
    for use in (
        dict(name="church"),
        dict(name="church", slabs=True),
        dict(name="church", roof="flat"),
        dict(name="synagogue"),
    ):
        S, i = built(w, full, use)
        assert (
            (S.hi[S.mat > 0] > S.lo[S.mat > 0]).all()
            and i["hall"] == use.get("roof", "gable")
            and i["hall_from"] == ("text" if "roof" in use else "rule")
        )


def test_the_aisles_are_flat_where_slabs_were_used_and_tiled_elsewhere():
    w, full = plan(L=70, W=56, posts=4)
    A, B = (built(w, full, dict(name="church", slabs=s))[0] for s in (True, False))
    share = lambda S: (S.mat == sc.TILE).any(0).sum() * S.res**2
    assert (
        share(B) > 1.6 * share(A)
        and np.where(B.mat == sc.TILE, B.hi, 0).max() > np.where(A.mat == sc.TILE, A.hi, 0).max() + 1
    )


def test_no_hall_for_a_house_or_for_what_was_dug_only():
    w, full = plan()
    assert (
        built(w, full, dict(name="house"))[1].get("hall") is None
        and built(w, full, dict(name="church"), bare=True)[1].get("hall") is None
    )


def test_the_report_says_what_the_building_was():
    T = "Remains of a church were exposed. The church had a nave and two aisles. A farm lies 2 km to the north. A farm was seen nearby. Roof tiles were found in the nave."
    q = {f["kind"]: f for f in rp.missed(T, [], 1)}
    assert (
        q["use"]["name"] == "church"
        and q["use"]["quote"] == "Remains of a church were exposed."
        and q["roof"]["name"] == "gable"
    )
    use = lambda t: [f["name"] for f in rp.purpose(t, 1)]
    assert (
        use("A small farmhouse was exposed. It had four rooms.") == ["farm"]
        and use("Walls were found. Travellers mention a church.") == []
        and use("No church was found. The walls are thick.") == []
        and use(
            "A fort was exposed. The rooms of the fort are small. One house was built in the fort. A house stood above it. The house is late."
        )
        == ["fort"]
    )
    assert (
        rp.cover("The aisles had a flat roof and the nave a gabled roof.", 1) == []
        and [f["name"] for f in rp.cover("The room was roofed with long basalt slabs.", 1)] == ["flat"]
        and rp.cover("No roof tiles were found.", 1) == []
    )


def test_two_reports_agree_on_one_use():
    F = [
        *rp.purpose("A farm was exposed. The farm is small.", 1),
        *rp.purpose("The church was exposed. The church is large. The church has an apse.", 2),
    ]
    U, _ = rp.merge(F)
    assert [f["name"] for f in U if f["kind"] == "use"] == ["church"]


def test_the_choice_of_the_user_beats_the_report(tmp_path):
    U = [dict(kind="use", name="farm"), dict(kind="roof", name="gable")]
    assert (
        fr.use_of(tmp_path, U) == dict(name="farm", roof="gable", dome=False, eye=False)
        and fr.use_of(tmp_path, []) is None
    )
    for v, n in (("church", "church"), ("", "farm"), (None, None)):
        (tmp_path / "use.json").write_text(json.dumps(v), encoding="utf-8")
        q = fr.use_of(tmp_path, U)
        assert (q and q["name"]) == n


def test_a_crusader_church_is_vaulted_unless_the_report_says_otherwise():
    w, full = plan(L=70, W=56, posts=4)
    S = period.sheets()
    top = lambda k, **u: built(w, full, fr.styled(dict(name="church", **u), S[k]))[1]
    a, b, c = top("crusader_jerusalem"), top("byzantine_judea"), top("crusader_jerusalem", roof="gable")
    assert (
        (a["hall"], a["hall_from"]) == ("vault", "rule")
        and (b["hall"], b["hall_from"]) == ("gable", "rule")
        and (c["hall"], c["hall_from"]) == ("gable", "text")
        and fr.styled(None, S["crusader_jerusalem"]) is None
        and not fr.styled(dict(name="church"), period.NEUTRAL)["vault"]
    )


def test_a_dome_is_of_the_stone_of_the_walls_and_not_white_plaster():
    import render3d as rd

    w, full = plan(L=70, W=48, posts=4)
    S, i = built(w, full, dict(name="church", roof="vault", dome=True))
    keep = rd.COL.clone()
    try:
        rd.look_of(period.sheets()["crusader_jerusalem"])
        o = rd.Render(S).shoot(
            *fr.frame(fr.points((w, full, full * 0), dict(peak=i["peak"])), **fr.aim(i)), 40, (480, 320), 1
        )
    finally:
        rd.COL[:] = keep
        rd.LEAD[0], rd.ROUGH[0] = False, 1.0
    z = o["normal"][..., 2]
    roof = (o["mat"] == sc.ROOF) & o["lit"]
    dome, flat = roof & (z > 0.8) & (z < 0.99) & (o["src"] == sc.TEXT), roof & (z > 0.999)
    assert (
        dome.sum() > 200 and flat.sum() > 2000 and o["rgb"][dome].mean() < 0.92 * o["rgb"][flat].mean()
    )  # הכיפה פונה אל השמש כמו הגג השטוח, ובכל זאת כהה ממנו
    try:
        rd.look_of(period.sheets()["byzantine_hauran"])
        assert (rd.dome() == rd.COL[sc.ROOF]).all()  # גג אפור מלוחות אבן כבר כהה, והכיפה כמוהו
    finally:
        rd.COL[:] = keep
        rd.LEAD[0], rd.ROUGH[0] = False, 1.0


def test_the_colours_of_one_site_do_not_stay_for_the_next():
    import render3d as rd

    keep = rd.COL.clone()
    s = period.NEUTRAL
    f = next(
        q
        for q in rp.missed("The church has a nave and two aisles. The roof of the church was covered with lead.", [], 1)
        if q["kind"] == "cover"
    )
    try:
        rd.look_of(s)
        a = rd.COL.clone()
        rd.look_of(period.told(s, [f]))
        b = rd.COL.clone()
        lead = rd.LEAD[0]
        rd.look_of(s)
        assert lead and not rd.LEAD[0] and (b[sc.TILE] != a[sc.TILE]).any() and (rd.COL == a).all()
    finally:
        rd.COL[:] = keep
        rd.LEAD[0], rd.ROUGH[0] = False, 1.0


def test_a_lead_roof_that_the_report_states_is_grey_and_not_tiled(tmp_path):
    f = {
        q["kind"]: q
        for q in rp.missed("The church has a nave and two aisles. The roof of the church was covered with lead.", [], 1)
    }["cover"]
    assert (
        f["name"] == "lead"
        and rp.merge([f, dict(f, src=2)])[0] == [f]
        and rp.lead("The church was roofed with sheets of lead.", 1)
        and rp.lead("It had a leaden roof.", 1)
    )
    for t in (
        "Its doors lead to the roof.",
        "The stairs lead up to the covered roof of the church.",
        "No lead sheets were found on the roof.",
        "A lead weight was found.",
        "Lead pipes were found under the roof tiles.",
    ):
        assert not rp.lead(t, 1), t
    assert not [
        q
        for q in rp.missed("The house was covered with lead sheets. The house is large.", [], 1)
        if q["kind"] == "cover"
    ]  # רק לאולם יש גג משופע
    import mesh, render3d as rd

    s = period.sheets()["byzantine_judea"]
    Q = sc.Scene(6.0, 6.0, 0.125, 3)
    m = np.zeros(Q.n, bool)
    m[8:20, 8:30] = True
    Q.add(m, 0.0, 3.0, sc.WALL, sc.EXC)
    w, full = plan(L=70, W=56, posts=4)
    S, i = built(w, full, dict(name="church"))
    t = (w, full, full * 0)
    keep, got = rd.COL.clone(), []
    try:
        for q in (s, period.told(s, [f])):
            rd.look_of(q)
            o = rd.Render(S).shoot(*fr.frame(fr.points(t, dict(peak=i["peak"])), **fr.aim(i)), 40, (320, 240), 1)
            got.append(o["rgb"][o["mat"] == sc.TILE].mean(0))
            mesh.save(Q, tmp_path / "m.bin")
            assert mesh.unpack((tmp_path / "m.bin").read_bytes())[0].get("lead", False) == ("lead" in q)
    finally:
        rd.COL[:] = keep
        rd.LEAD[0], rd.ROUGH[0] = False, 1.0
    assert got[0][0] > 1.2 * got[0][2] and abs(got[1][0] - got[1][2]) < 25 and not s.get("lead")


def test_a_sheet_that_speaks_of_churches_has_a_source():
    S = {k: s["church"] for k, s in period.sheets().items() if "church" in s}
    assert (
        len(S) >= 5
        and all(q["source"] and q["grade"] in ("documented", "regional") for q in S.values())
        and [k for k, q in S.items() if q["slabs"]] == ["byzantine_hauran"]
    )


def test_a_slope_that_hides_the_building_moves_the_camera_or_lifts_it():
    w, full = plan(turn=180)
    S, i = built(w, full, dict(name="church"))
    P = np.array(fr.points((w, full, full * 0), dict(peak=i["peak"])))
    flat = S.g.copy()
    az = lambda e: float(np.degrees(np.arctan2(e[0] - P[:, 0].mean(), -(e[1] - P[:, 1].mean()))) % 360)
    e, *_ = fr.stand(S, P, i)
    assert i["raised"] == 0
    c = P.mean(0)
    y, x = np.mgrid[: S.n[0], : S.n[1]] * S.res
    d = np.hypot(x - c[0], y - c[1])
    far = np.hypot(*(np.array(e[:2]) - c[:2]))
    hill = lambda m: flat + 5 * np.exp(-(((d - far * 0.75) / 2) ** 2)) * m
    S.g = hill(np.abs((np.degrees(np.arctan2(x - c[0], -(y - c[1]))) - az(e) + 180) % 360 - 180) < 25).astype(S.g.dtype)
    q, *_ = fr.stand(S, P, i)
    assert i["raised"] == 0 and abs(az(q) - az(e)) > 25  # גבעה בצד אחד: עוברים לצד אחר
    S.g = hill(np.ones(S.n)).astype(S.g.dtype)
    q, *_ = fr.stand(S, P, i)
    assert 2 <= i["raised"] <= 15 and q[2] - sc.ground(S, *q[:2]) == pytest.approx(
        1.7 + i["raised"], abs=1e-3
    )  # גבעות מכל הצדדים: המצלמה עולה


def test_a_person_at_the_entrance_sees_the_whole_front_in_the_light():
    from render3d import project

    w, full = plan(turn=180)
    S, i = built(w, full, dict(name="church"))
    P = np.array(fr.points((w, full, full * 0), dict(peak=i["peak"])))
    assert round(i["front"]) % 360 == 90
    look = lambda: fr.stand(S, P, i)
    az = lambda e: float(np.degrees(np.arctan2(e[0] - P[:, 0].mean(), -(e[1] - P[:, 1].mean()))) % 360)
    e, l, sun = look()
    q = project(P, e, l, 40, (1536, 1024))
    g = S.g[int(e[1] / S.res), int(e[0] / S.res)]
    assert (
        e[2] - g == pytest.approx(1.7, abs=1e-3)
        and (q[:, 2] > 3).all()
        and (q[:, 0] > 60).all()
        and (q[:, 0] < 1476).all()
        and (q[:, 1] > 60).all()
        and (q[:, 1] < 900).all()
        and abs(az(e) - 90) == pytest.approx(32, abs=1)
        and sun[0] > 0.45
    )  # החזית פונה מזרחה, וגם השמש שם
    y, x = (int((v * 0.7 + m * 0.3) / S.res) for v, m in zip(e[1::-1], P.mean(0)[1::-1]))
    m = np.zeros(S.n, bool)
    m[y - 40 : y + 40, x - 3 : x + 3] = True
    S.add(m, 0.0, 9.0, sc.WALL, sc.MOOD)
    assert abs(az(look()[0]) - az(e)) > 25  # חומה גבוהה מסתירה את המבנה, ולכן עוברים לצד אחר

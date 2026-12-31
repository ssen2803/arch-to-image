"""שער של עיר, קשת מונומנטלית ורחוב עמודים: מבנים ציבוריים שהכללים של בית לא מתאימים להם.

שער בכללים של בית היה שורה של חדרים נמוכים, והמעברים שלו נשארו בלי גג. כאן השער הוא גוש אבן גבוה שעוברים דרכו
מתחת לקמרונות, ומגדלים בצדדים.
המעברים, המגדלים והעמודים נמצאים בתוכנית עצמה. הגבהים נקראים מהדו"ח (report.tall), ומה שלא כתוב בו הוא כלל ומסומן ככלל.
"""

import numpy as np
from scipy import ndimage as ni
import scene as sc

# רווח רחב מ-7 מ' בין שני גושים הוא רחבה ולא מעבר מקומר. עמוד או כן של עמוד: עד 2.6 מ"ר ועד 1.75 מ' בכל כיוון
LANE, POST = 7.0, (2.6, 1.75)
# כללים: הקיר מתחת לקמרון גבוה פי 0.7 מרוחב המעבר, ו-2.6 מ' לפחות; מעל הקמרון עוד 3 מ' של קיר; המגדלים גבוהים
# מהאמצע ב-2 מ'
RISE, LEAST, ABOVE, OVER = 0.7, 2.6, 3.0, 2.0
# שדרה: 4 עמודים לפחות בשורה, עד 8 מ' מהקיר שמאחוריהם. ברחוב שלפני כנסיית הקבר המרחק הוא 7.1 מ'
WALK, ROW = 8.0, 4


def posts(wall):
    """עמודים וכנים שעומדים לבדם."""
    L, n = ni.label(wall, np.ones((3, 3)))
    a = np.bincount(L.ravel(), minlength=n + 1) * sc.CELL**2
    return np.isin(
        L,
        [
            i
            for i, b in enumerate(ni.find_objects(L), 1)
            if a[i] <= POST[0] and max(v.stop - v.start for v in b) * sc.CELL <= POST[1]
        ],
    )


def parts(wall):
    """מה יש בתוכנית של שער: dict(turned=האם השער לאורך ציר y, body=הגושים, post=העמודים, closed=השטח שמתחת
    לבנייה, lanes=[dict(m, at, w)], rooms, niches=[מסכות], tower=העמודות של המגדלים). הכול כשהשער לאורך ציר x.
    None כשאין אף מעבר שפתוח משני הצדדים."""
    P = posts(wall)
    B = wall & ~P
    if not B.any():
        return None
    y, x = np.where(B)
    turned = bool(np.ptp(y) > np.ptp(x))
    B, P = (v.T if turned else v for v in (B, P))
    n = int(LANE / sc.CELL)
    C = ni.binary_fill_holes(ni.binary_closing(np.pad(B, n + 1), np.ones((1, n + 1)))[n + 1 : -n - 1, n + 1 : -n - 1])
    q = np.pad(C, 1)
    up, down = ~q[:-2, 1:-1], ~q[2:, 1:-1]
    L, k = ni.label(C & ~B)
    lanes, rooms, niches = [], [], []
    for i in range(1, k + 1):
        m = L == i
        a, b = (np.where(m & e)[1] for e in (up, down))
        w = min(len(a), len(b)) * sc.CELL
        if w >= 1.2:
            lanes.append(dict(m=m, at=float(np.r_[a, b].mean() + 0.5), w=w))
        else:
            (rooms if m.sum() * sc.CELL**2 >= 3 else niches).append(m)
    if not lanes:
        return None
    depth = C.sum(0)
    usual = np.median(depth[np.any([v["m"].any(0) for v in lanes], 0)])
    return dict(
        turned=turned,
        body=B,
        post=P,
        closed=C,
        lanes=lanes,
        rooms=rooms,
        niches=niches,
        tower=depth > usual + 1.5 / sc.CELL,
    )


def heights(q, T=()):
    """(הגובה של ראש כל קמרון, של האמצע ושל המגדלים), כל אחד כ-(מטרים, מקור). T: מה שהדו"ח אומר (report.tall).
    גובה ששרד הוא הגובה הקטן ביותר האפשרי, ולכן הוא לא מנמיך את מה שהכלל נותן."""
    arch = [f["v"] for f in T if f["name"] == "arch" and len(f["v"]) == 2]
    high = lambda n: max((f["v"][-1] for f in T if f["name"] == n), default=0.0)
    top = []
    for v in q["lanes"]:
        w = min(arch, key=lambda a: abs(a[0] - v["w"]), default=None)
        ok = w is not None and abs(w[0] - v["w"]) <= 0.15 * w[0] + sc.CELL
        top.append((w[1], sc.TEXT) if ok else (v["w"] / 2 + max(LEAST, RISE * v["w"]), sc.RULE))
    mid = max(max(z for z, _ in top) + ABOVE, high("gate"))
    far = max(mid + OVER, high("tower"))
    return top, (mid, sc.TEXT if mid == high("gate") else sc.RULE), (far, sc.TEXT if far == high("tower") else sc.RULE)


def facing(q, side=None):
    """לאן פונה החזית של השער, אזימוט בסצנה. side: הכיוון (x, y) של הכיכר, אם הדו"ח אומר אותו. בלעדיו: הצד שבו
    עומדים העמודים, ואם אין כאלה, הצד שאליו בולטים המגדלים. אין כל אלה: דרום או מזרח, לפי הכיוון של השער."""
    down, up = (90.0, 270.0) if q["turned"] else (180.0, 0.0)
    C, t = q["closed"], q["tower"]
    r = lambda m: np.where(m.any(1))[0]
    if side is not None:
        return down if side[0 if q["turned"] else 1] >= 0 else up
    if q["post"].any():
        return down if np.where(q["post"])[0].mean() > np.where(C)[0].mean() else up
    if t.any() and (~t & C.any(0)).any():
        a, b = r(C[:, t]), r(C[:, ~t])
        return up if b.min() - a.min() > a.max() - b.max() else down
    return down


def ways(S, q, info):
    """הדרך שעוברת במעבר הרחב ביותר, משני צדי השער ועד קצה הסצנה: [(מאיפה, לאן, רוחב)]."""
    H, W = (n * S.res for n in S.n)
    (a, b), w = info["mouths"][0], max(v["w"] for v in q["lanes"])
    end = lambda p, far: (W if far else 0.0, p[1]) if q["turned"] else (p[0], H if far else 0.0)
    return [(a, end(a, True), min(3.2, 0.7 * w)), (b, end(b, False), min(3.2, 0.7 * w))]


def road(S, way, x0, y0):
    """הרחוב הפתוח של walks, מקצה הסצנה ועד הקצה שלו: הקטע שנחפר הוא חלק מרחוב ארוך יותר. מסכה ברשת העדינה."""
    m = np.zeros(S.n, bool)
    y, x = np.where(way[1])
    if len(y):
        k = lambda v, o: int(round((o + v * sc.CELL) / S.res))
        m[
            (slice(None), slice(k(x.min(), x0), k(x.max() + 1, x0)))
            if way[2]
            else (slice(k(y.min(), y0), k(y.max() + 1, y0)), slice(None))
        ] = True
    return m


def gate(S, q, x0, y0, known, T=(), seed=0, front=None):
    """בונה את השער q (parts) בסצנה. known: תאי הקיר שנחפרו. T: הגבהים שבדו"ח. front: לאן פונה החזית, אזימוט.
    מחזיר אותם שדות כמו scene.house."""
    f = int(round(sc.CELL / S.res))
    at = (int(round(y0 / S.res)), int(round(x0 / S.res)))
    big = lambda m: np.kron(m, np.ones((f, f), bool))
    put = lambda m, lo, hi, mat, src: S.add(
        *(v.T if q["turned"] and isinstance(v, np.ndarray) else v for v in (m, lo, hi, mat, src)), at
    )
    tops, mid, far = heights(q, T)
    K = known.T if q["turned"] else known
    B, C, P = (big(q[k]) for k in ("body", "closed", "post"))
    tw = np.zeros_like(C)
    tw[:] = np.repeat(q["tower"], f)
    H = np.where(tw, far[0], mid[0]).astype(np.float32)
    src = np.where(tw, far[1], mid[1]).astype(np.uint8)
    X = (np.arange(C.shape[1]) + 0.5) * S.res
    edge = lambda m, d: m & (ni.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1] * S.res <= d)
    rim = edge(C, 0.55) | edge(C & tw, 0.55)
    face = edge(C, 0.5)
    wall = H + np.where(rim, 0.9 if tw.any() else 0.5, 0).astype(np.float32)
    cap = np.where(rim, sc.WALL, sc.ROOF).astype(np.uint8)
    dig = np.where(big(K), sc.EXC, sc.MODEL).astype(np.uint8)
    ring = np.zeros_like(C)
    lo, hi = np.zeros_like(H), np.zeros_like(H)

    def rise(m, z):
        """קיר מהגובה z ועד הראש, ובו גג שטוח בפנים ומעקה בשפה."""
        put(m, z, H - 0.3, sc.WALL, src)
        put(m, H - 0.3, wall, cap, sc.RULE)

    for v, (z, s_) in zip(q["lanes"], tops):
        u = np.abs(X - v["at"] * sc.CELL)[None].repeat(len(C), 0)
        r = v["w"] / 2
        base = z - r
        bow = lambda e: (base + np.sqrt(np.clip((r + e) ** 2 - u**2, 0, None))).astype(np.float32)
        m = big(v["m"])
        lane = m & (u <= r + S.res)
        side = m & ~lane
        put(lane, bow(0.0), bow(0.55), sc.LINTEL, s_)
        rise(lane, bow(0.55))
        rise(side, H - 0.6)
        e = B & face & (u < r + 0.55) & ni.binary_dilation(m, iterations=int(0.7 / S.res))
        ring |= e
        lo[e] = base
        hi[e] = bow(0.55)[e]
        y, x = np.where(m.T if q["turned"] else m)
        S.gm[y + at[0], x + at[1]] = sc.COURT
    put(B, 0.0, 0.6, sc.WALL, dig)
    put(ring, 0.6, lo, sc.WALL, sc.RULE)
    put(ring, lo, hi, sc.LINTEL, sc.RULE)
    rise(ring, hi)
    rise(B & ~ring, 0.6)
    for m in q["rooms"]:
        core = ni.binary_dilation(ni.binary_opening(np.pad(m, 9), np.ones((9, 9))), np.ones((3, 3)))[9:-9, 9:-9] & m
        rise(big(core), H - 0.6)
        rise(big(m & ~core), 2.2)  # core: החדר עצמו, בלי הפתח שלו
    for m in q["niches"]:
        put(big(m), 0.0, 0.9, sc.WALL, sc.RULE)
        rise(big(m), 2.7)
    if tw.any():
        Y = np.arange(len(C))[:, None] * S.res
        put(rim & (((X[None] + Y) / 0.9).astype(int) % 2 == 0), wall, wall + 0.7, sc.WALL, sc.RULE)
        sc.slits(
            S,
            *((v.T if q["turned"] else v) for v in (B & tw, C & tw, np.zeros_like(C))),
            at,
            far[0] - 3.0,
            np.random.default_rng(seed),
        )
    L, n = ni.label(q["post"], np.ones((3, 3)))
    long = max(z for z, _ in tops) + 0.9
    band = ni.binary_dilation(C, iterations=2) & ~C
    near = np.full_like(H, long + 1.1) if n else ni.maximum_filter(np.where(C, H, 0), 5)
    put(
        band, near - 0.55, near - 0.2, sc.LINTEL, sc.RULE
    )  # כרכוב. כשיש עמודים הוא ממשיך את הקורה שמעליהם, כמו בקשתות ניצחון, ומעליו עוד קטע של קיר
    for i, b in enumerate(ni.find_objects(L), 1):  # עמוד על כן גבוה, וקורה שמחברת אותו לשער
        c = [(v.start + v.stop) / 2 * sc.CELL for v in b]
        side = min(v.stop - v.start for v in b) * sc.CELL
        yy, xx = np.mgrid[: C.shape[0], : C.shape[1]]
        d = np.hypot((yy + 0.5) * S.res - c[0], (xx + 0.5) * S.res - c[1])
        m = big(L == i)
        r = float(np.clip(0.32 * side, 0.2, 0.5))
        put(m, 0.0, 0.6, sc.WALL, dig)
        put(m, 0.6, 1.5, sc.WALL, sc.RULE)
        put(d < r, 1.5, long - 0.5, sc.LINTEL, sc.RULE)
        put(d < 1.35 * r, long - 0.5, long, sc.LINTEL, sc.RULE)
        u, v = c if q["turned"] else c[::-1]
        S.round(at[1] * S.res + u, at[0] * S.res + v, 1.35 * r, 1.5, long)
        lone = lambda m, *e: S.lone(m.T if q["turned"] else m, at, *e)
        lone(m, 0.0, 1.5, 1.75)
        beam = np.zeros_like(C)
        j = np.where(C[:, int(c[1] / S.res)])[0]
        a = (b[0].start * f, b[0].stop * f)
        beam[
            min(a[0], j.max() if len(j) else a[0]) : max(a[1], j.min() if len(j) else a[1]),
            b[1].start * f : b[1].stop * f,
        ] = True
        put(beam & ~C, long, long + 0.9, sc.LINTEL, sc.RULE)
        lone(beam & ~C, long, long + 0.9, 4.0)
    order = sorted(q["lanes"], key=lambda v: -v["w"])
    y = np.where(C.any(1))[0]
    place = lambda u, v: (float(x0 + v), float(y0 + u)) if not q["turned"] else (float(x0 + u), float(y0 + v))
    mouths = [
        (place((y.max() + 1) * S.res + 1.0, v["at"] * sc.CELL), place(y.min() * S.res - 1.0, v["at"] * sc.CELL))
        for v in order
    ]
    return dict(
        columns=n,
        exposed=None,
        gates=[],
        mouths=mouths,
        peak=round(float((far if tw.any() else mid)[0]) + (1.6 if tw.any() else 0.5), 2),
        hall=None,
        front=front,
        upper=0,
        rooms=len(q["rooms"]),
        court=False,
        chambers=len(q["rooms"]),
        doors_plan=len(q["lanes"]),
        doors_rule=0,
        top=round(float(mid[0]), 2),
        lanes=[
            dict(w=round(v["w"], 2), high=round(float(z), 2), text=s_ == sc.TEXT)
            for v, (z, s_) in zip(q["lanes"], tops)
        ],
        tower=round(float(far[0]), 2) if tw.any() else None,
        tower_text=bool(tw.any() and far[1] == sc.TEXT),
    )


def colonnades(wall):
    """שורות של ROW עמודים לפחות שמאחוריהן קיר עד WALK מטרים. לכל ציר (0: השורה לאורך ציר y): [(תחילת השורה,
    הסוף שלה, הקצוות של העמודים לרוחב, באיזה צד הקיר, המרחק שלו)], בתאים."""
    P = posts(wall)
    B = wall & ~P
    L, n = ni.label(P, np.ones((3, 3)))
    o = [], []
    if n < ROW or not B.any():
        return o
    O = ni.find_objects(L)
    c = np.array([[(v.start + v.stop) / 2 for v in b] for b in O])
    n_ = int(WALK / sc.CELL)
    for ax in (0, 1):
        k = np.argsort(c[:, 1 - ax])
        rows = np.split(k, np.flatnonzero(np.diff(c[k, 1 - ax]) > 4) + 1)
        V = B if ax == 0 else B.T
        for r in rows:
            if len(r) < ROW or np.ptp(c[r, ax]) <= 4 * np.ptp(c[r, 1 - ax]) + 20:
                continue
            a, b = min(O[i][ax].start for i in r), max(O[i][ax].stop for i in r)
            lo, hi = (int(round(np.median([getattr(O[i][1 - ax], q) for i in r]))) for q in ("start", "stop"))
            near = V[a:b, hi : hi + n_], V[a:b, max(0, lo - n_) : lo][:, ::-1]
            share = [float(v.any(1).mean()) if v.size else 0.0 for v in near]
            far = [int(np.median(v.argmax(1)[v.any(1)])) if v.any() else n_ for v in near]
            ok = [i for i in (0, 1) if share[i] >= max(0.4, 0.7 * max(share))]  # קיר משני הצדדים: הקרוב מביניהם
            if ok:
                side = min(ok, key=lambda i: far[i])
                o[ax].append((a, b, lo, hi, side, far[side]))
    return o


def walks(wall):
    """שדרות של רחוב עמודים: (מסכה של המעברים המקורים, מסכה של הרחוב הפתוח שביניהם, האם הרחוב לאורך ציר y).
    None כשאין שורת עמודים (colonnades)."""
    B = wall & ~posts(wall)
    best = None
    for ax, at in enumerate(colonnades(wall)):
        W, M = np.zeros_like(wall), np.zeros_like(wall)
        for a, b, lo, hi, side, e in at:
            (W if ax == 0 else W.T)[a:b, slice(lo, hi + e) if side == 0 else slice(max(0, lo - e), hi)] = True
        if at and (best is None or W.sum() > best[0].sum()):
            right, left = [v for v in at if v[4] == 0], [v for v in at if v[4] == 1]
            if right and left and max(v[3] for v in left) < min(v[2] for v in right):
                (M if ax == 0 else M.T)[:, max(v[3] for v in left) : min(v[2] for v in right)] = True
            best = W & ~B, M, ax == 0
    return best


def porticoes(wall, court):
    """סטווים בחצר court: (השטח שבין שורת העמודים לקיר שמאחוריה, הקו של העמודים). שורה כזאת נשאה גג, והיא לא עומדת לבדה.
    הגג ממשיך מעבר לעמוד האחרון עד הקיר שבקצה, אם הוא קרוב. כך גם הפינות של חצר עם עמודים מסביב מקורות."""
    n = int(WALK / sc.CELL)
    end = lambda V, i, d, at: next(
        (j + (d < 0) for j in range(i, i + d * n, d) if 0 <= j < len(V) and V[j, at].mean() > 0.5), i + (d < 0)
    )  # השורה של הקיר הקרוב בכיוון d, או i עצמו
    W, row = np.zeros_like(wall), np.zeros_like(wall)
    P = posts(wall)
    B = wall & ~P
    L = ni.label(P, np.ones((3, 3)))[
        0
    ]  # עמודים שבתוך הכנסייה עומדים לפעמים באותו קו כמו העמודים שבחצר, והם לא חלק מהשורה
    for ax, at in enumerate(
        colonnades(wall & ~(P & ~np.isin(L, np.unique(L[ni.binary_dilation(court, iterations=2)]))))
    ):
        for a, b, lo, hi, side, e in at:
            q, r = (v if ax == 0 else v.T for v in (W, row))
            m = np.zeros_like(q)
            s = slice(lo, hi + e) if side == 0 else slice(max(0, lo - e), hi)
            V = B if ax == 0 else B.T
            m[end(V, a - 1, -1, s) : end(V, b, 1, s), s] = True
            if (m & (court if ax == 0 else court.T)).sum() >= 0.5 * (m & ~(wall if ax == 0 else wall.T)).sum():
                q |= m
                r[a:b, lo:hi] = True
    W &= court
    k = int(5 / sc.CELL)
    C = np.pad(B, k)
    L, n = ni.label(
        (ni.binary_closing(C, np.ones((1, k))) | ni.binary_closing(C, np.ones((k, 1))))[k:-k, k:-k] & court & ~wall & ~W
    )  # פתח בקיר שמאחורי הסטיו: גם העובי של הקיר מקורה, אם הפתח לא יוצא אל החצר הפתוחה
    for i, b in enumerate(ni.find_objects(L), 1):
        at = tuple(slice(max(0, v.start - 1), v.stop + 1) for v in b)
        m = L[at] == i
        e = ni.binary_dilation(m) & ~m & court[at]
        if (e & W[at]).any() and not (e & ~W[at]).any():
            W[at] |= m
    return W, row & court

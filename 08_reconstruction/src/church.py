"""כנסייה: איפה בתוכנית האולם, האפסיס ושורות העמודים, ואיזה גג מונח מעליהם. הכול כלל ולא ממצא: בתוכנית רואים
קירות, לא גג.

הגבהים והשיפוע נמדדו בחתכים ש-H. C. Butler פרסם לכנסייה הכפולה ולכנסייה הדרום-מזרחית באום אל-ג'ימאל (1913,
איורים 151 ו-154).
גג עץ דו-שיפועי מעל האולם האמצעי, וסיטראות נמוכות ושטוחות: שם, עמ' 153-154 ו-181.
איפה שקורים באבן (slabs): לוחות מגשרים רק על מרווח קצר. אולם צר, או קשתות רוחב צפופות, מכוסים בגג שטוח (עמ'
173-179, 183, 190);
כשהקשתות רחוקות זו מזו הגג הוא מעץ (עמ' 177; Early Churches in Syria, 1929).
"""

import numpy as np
from scipy import ndimage as ni
import scene as sc

CELL = 0.25
# מטרים: הקיר שמתחת לגג, השיפוע, גג הסיטרה, קיר האפסיס, הגובה של חצי הכיפה מעליו
EAVES, PITCH, AISLE, APSE, DOME = 5.6, 0.45, 5.0, 4.7, 1.9
# בזיליקה בלי קירוי אבן, כמו sc.church: קיר הסיטרה, שיפוע הגג שלה, והקיר עם החלונות שמעליו. השערה מקובלת, לא
# מדידה
SIDE, LEAN, CLEAR = 5.2, 0.32, 2.0
# SLAB: המרווח הפנוי הגדול ביותר בין קשתות שעדיין קורה באבן. NAVE: רוחב האולם האמצעי שעדיין קורה כך. BARE: חלל
# רחב מזה בלי תמיכות הוא חצר
SLAB, NAVE, BARE = 3.5, 4.3, 11.0
# POST: תמיכה שעומדת לבדה, מ"ר ומטרים לכל היותר. DOOR: מעבר של עד 2.5 מ' הוא פתח בקיר כשהוא צר מ-0.6 של החלל,
# ומעבר רחב יותר כשהוא צר מ-0.35 שלו (passage). GAPS: כמה תאים יכול להיות רחב שער (closed)
POST, DOOR, GAPS = (8.0, 3.5), (2.5, 0.6, 0.35), (12, 18, 24)
# RING: כמה תמיכות על מעגל אחד, וכמה מעלות הן מקיפות. OPEN: מטרים, חלל רחב מזה בלי תמיכות הוא חצר פתוחה גם
# כשהטקסט לא אומר. STONE: גובה הגג השטוח מעל הקמרונות של כנסיית אבן, בסיטראות ובאולם האמצעי. שלושתם כללים
RING, OPEN, STONE = (8, 200.0), 14.0, (7.5, 10.5)
EYE = 0.33  # הפתח שבראש הגג החרוטי, חלק מהרדיוס של טבעת העמודים. כלל
BIG = 6.0  # מ"ר: קצה גדול מזה הוא לא פתח של דלת, ולכן מספיק שחצי ממנו סגור בקיר


def lean(w):
    """הכיוון של קירות ישרי זווית, ברדיאנים (0 עד 90 מעלות): שם ההיטלים של הקירות על הצירים הכי מרוכזים."""
    y, x = np.where(w)
    best = (-1, 0.0)
    for t in np.radians(np.arange(0, 90, 1.5)):
        q = [
            np.bincount((v - v.min()).round().astype(int))
            for v in (x * np.cos(t) + y * np.sin(t), y * np.cos(t) - x * np.sin(t))
        ]
        best = max(best, (sum(float((h.astype(float) ** 2).sum()) for h in q), t))
    return best[1]


def axes(m, w):
    """הציר הארוך של החלל m לפי כיוון הקירות סביבו (w). מחזיר (זווית ברדיאנים, מרכז x, y בתאים)."""
    t = lean(w & ni.binary_dilation(m, iterations=5))
    y, x = np.where(m)
    u, v = x * np.cos(t) + y * np.sin(t), y * np.cos(t) - x * np.sin(t)
    return float(t if np.ptp(u) >= np.ptp(v) else t + np.pi / 2), float(x.mean()), float(y.mean())


def turned(shape, a, cx, cy, step=1.0):
    """(u לאורך, v לרוחב) של כל תא, במטרים מהמרכז. step: תאים של 0.25 מ' לתא אחד ברשת."""
    Y, X = np.mgrid[: shape[0], : shape[1]].astype(float)
    X, Y = ((q + 0.5) * step - 0.5 for q in (X, Y))
    X -= cx
    Y -= cy
    return (X * np.cos(a) + Y * np.sin(a)) * CELL, (-X * np.sin(a) + Y * np.cos(a)) * CELL


def runs(b):
    """קטעים רצופים של אמת: [(התחלה, סוף)]."""
    d = np.diff(np.r_[0, np.asarray(b, int), 0])
    return list(zip(np.where(d > 0)[0], np.where(d < 0)[0]))


def standing(wall):
    """תמיכות שעומדות לבדן: חתיכת קיר של עד POST[0] מ"ר ועד POST[1] מ' לכל כיוון, שהקיר הקרוב אליה רחוק יותר
    מ-1.6 מ'. קטע קיר בין שתי דלתות קרוב יותר לשכניו, ולכן הוא לא תמיכה. במרחק כזה scene.rooms ממילא רואה חלל
    אחד מכל צדי התמיכה."""
    C, n = ni.label(wall, np.ones((3, 3)))
    o = np.zeros(n + 1, bool)
    for i, s in enumerate(ni.find_objects(C), 1):
        if max(v.stop - v.start for v in s) * CELL <= POST[1]:
            q = C[tuple(slice(max(0, v.start - 7), v.stop + 7) for v in s)]
            m = q == i
            o[i] = (
                m.sum() * CELL**2 <= POST[0] and not (ni.distance_transform_edt(~m)[(q > 0) & ~m] * CELL <= 1.6).any()
            )
    return o[C]


def passage(a, b, core):
    """האם המעבר בין החללים a ו-b רחב מכדי להיות פתח בקיר: 1 ומעלה כשכן. נמדד הרוחב שלו ביחס לצר מבין שניהם,
    לאורך הקיר שהמעבר נמצא בו, מול DOOR. יש כמה מעברים: הרחב מביניהם. core: איפה הם נוגעים זה בזה באמצע
    המעבר."""
    K, n = ni.label(a & ni.binary_dilation(b) & ni.binary_dilation(core, iterations=12), np.ones((3, 3)))
    A, B, best = np.argwhere(a), np.argwhere(b), 0.0
    for i in range(1, n + 1):
        k = np.argwhere(K == i)
        if len(k) < 3:
            continue
        c = k.mean(0)
        u = np.linalg.svd(k - c, full_matrices=False)[2][0]
        v = np.array([-u[1], u[0]])
        w = []
        for q in (A, B):
            t = (q - c) @ v
            near = np.abs(t) <= 10
            g = np.sign(np.median(t[near & (np.hypot(*(q - c).T) < 14)])) if near.any() else 0
            r = np.floor(((q - c) @ u)[near & (t * g > 0.5)] + 0.501).astype(int)
            m = np.zeros(4 * max(a.shape) + 1, bool)
            m[r + 2 * max(a.shape)] = True
            h = next(((x, y) for x, y in runs(m) if x - 2 <= 2 * max(a.shape) < y + 2), None)
            w.append(h[1] - h[0] if h else np.inf)
        wide = float(np.ptp((k - c) @ u)) + 1
        best = max(best, wide / min(w) / DOOR[1 if wide * CELL <= DOOR[0] else 2])
    return best


def blobs(C, s, same=0.88):
    """מאחד שכנים שהמעבר ביניהם רחוק מקירות כמעט כמו אמצע החלל שלהם: אותו חדר, או אולם עם קשתות רוחב צפופות.
    C: החלוקה, s: המרחק מהקיר בכל תא."""
    top = np.r_[0.0, ni.maximum(s, C, np.arange(1, C.max() + 1))]
    way = {}
    for ax in (0, 1):
        a, b = (np.take(C, range(k, C.shape[ax] - 1 + k), ax) for k in (0, 1))
        m = (a > 0) & (b > 0) & (a != b)
        h = np.minimum(*(np.take(s, range(k, s.shape[ax] - 1 + k), ax) for k in (0, 1)))
        for x, y, v in zip(a[m].tolist(), b[m].tolist(), h[m].tolist()):
            k = (min(x, y), max(x, y))
            way[k] = max(way.get(k, 0), v)
    up = list(range(len(top)))

    def root(i):
        while up[i] != i:
            i = up[i]
        return i

    for (a, b), v in sorted(way.items(), key=lambda t: -t[1]):
        a, b = root(a), root(b)
        if a != b and v >= same * min(top[a], top[b]):
            up[b] = a
            top[a] = max(top[a], top[b])
    return np.array([root(i) for i in range(len(up))])[C]


def parts(wall, full):
    """כמו scene.rooms, למבנה ציבורי: מספר החלל של כל תא. הוא שונה מבית בשני דברים. תמיכה שעומדת לבדה לא מחלקת
    חלל. ופתח רחב כן מחלק: שער של 3 מ' בין חצר לאולם הוא עדיין פתח בקיר.
    לכן שני חללים שהמעבר ביניהם צר ביחס אליהם (passage) הם שני חללים. אפסיס, סיטרה והמפתח של קשת רוחב רחבים
    מזה, ונשארים חלק מהאולם."""
    P = standing(wall)
    free = np.pad((full | P & ni.binary_fill_holes(full)) & ~(wall & ~P), 3)
    d = ni.distance_transform_edt(free) * CELL
    core = d > 0.8
    s = np.where(core, ni.gaussian_filter(d, 1.0), -1.0)
    at = np.arange(s.size).reshape(s.shape)
    up, top = at.copy(), s.copy()
    for q in np.ndindex(3, 3):  # כל תא מטפס אל השכן הרחוק ביותר מקירות, עד אמצע החלל שלו
        t, j = (np.roll(m, (q[0] - 1, q[1] - 1), (0, 1)) for m in (s, at))
        b = core & (t > top)
        top[b], up[b] = t[b], j[b]
    up = up.ravel()
    while (up[up] != up).any():
        up = up[up]
    ids, L = np.unique(np.where(core.ravel(), up, -1), return_inverse=True)
    L = L.reshape(s.shape)
    C = L if ids[0] < 0 else L + 1
    C = blobs(C, s)
    L = (
        np.where(free, C[tuple(ni.distance_transform_edt(C == 0, return_distances=False, return_indices=True))], 0)
        if core.any()
        else np.zeros_like(C)
    )
    score = {}

    def pairs(C):
        o = set()
        for ax in (0, 1):
            a, b = (np.take(C, range(k, C.shape[ax] - 1 + k), ax) for k in (0, 1))
            m = (a > 0) & (b > 0) & (a != b)
            o |= {tuple(sorted(v)) for v in zip(a[m].tolist(), b[m].tolist())}
        return o

    while True:
        for a, b in pairs(C):
            if (a, b) not in score:
                x, y = C == a, C == b
                score[a, b] = passage(L == a, L == b, x & ni.binary_dilation(y))
        (a, b), v = max(score.items(), key=lambda t: t[1], default=((0, 0), 0.0))
        if v < 1:
            break
        C[C == b] = a
        L[L == b] = a
        score = {k: v for k, v in score.items() if not {a, b} & set(k)}
    L = L[3:-3, 3:-3] * (full & ~wall)
    m = np.bincount(L.ravel()) * CELL**2 >= 3
    m[0] = False
    new = np.cumsum(m) * m
    return new[L]


def ring(wall, tries=1500):
    """כנסייה עגולה: מעגל של RING[0] תמיכות לפחות, שמקיף RING[1] מעלות לפחות. מחזיר dict(at=(x, y) בתאים,
    r=הרדיוס במטרים, out=הרדיוס של הקיר שסביבו), או None."""
    C, n = ni.label(wall, np.ones((3, 3)))
    P = np.array(
        [
            [(v[1].start + v[1].stop - 1) / 2, (v[0].start + v[0].stop - 1) / 2]
            for i, v in enumerate(ni.find_objects(C), 1)
            if max(q.stop - q.start for q in v) * CELL <= POST[1]
        ]
    )
    if len(P) < RING[0]:
        return None
    r = np.random.default_rng(0)
    A, B, D = (P[k] for k in np.array([r.choice(len(P), 3, False) for _ in range(tries)]).T)
    b, d = B - A, D - A
    q = 2 * (b[:, 0] * d[:, 1] - b[:, 1] * d[:, 0])
    ok = np.abs(q) > 1e-6
    b, d, q, A = b[ok], d[ok], q[ok], A[ok]
    bb, dd = (b**2).sum(1), (d**2).sum(1)
    c = A + np.stack([(d[:, 1] * bb - b[:, 1] * dd) / q, (b[:, 0] * dd - d[:, 0] * bb) / q], 1)
    R = np.hypot(*(c - A).T)
    ok = (R * CELL > 3.0) & (R * CELL < 16.0)
    c, R = c[ok], R[ok]
    if not len(c):
        return None
    near = np.abs(np.hypot(*np.moveaxis(P[None] - c[:, None], 2, 0)) - R[:, None]) * CELL <= 0.5
    k = int(near.sum(1).argmax())
    m = near[k]
    if m.sum() < RING[0]:
        return None
    x, y = P[m].T
    s = np.linalg.lstsq(np.c_[2 * x, 2 * y, np.ones(len(x))], x**2 + y**2, rcond=None)[0]
    r0 = float(np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2))
    t = np.sort(np.degrees(np.arctan2(y - s[1], x - s[0])) % 360)
    if 360 - max(np.diff(np.r_[t, t[0] + 360])) < RING[1] or (np.hypot(*(P - s[:2]).T) < r0 - 1.0 / CELL).sum() > 2:
        return None  # עמודים גם בתוך המעגל: אלה שורות ישרות של בזיליקה, שמעגל עובר ביניהן במקרה
    big = wall & ~np.isin(
        C, [i for i, v in enumerate(ni.find_objects(C), 1) if max(q.stop - q.start for q in v) * CELL <= POST[1]]
    )
    g = np.arange(r0 + 1.5 / CELL, r0 + 12 / CELL, 0.5)
    o = []
    for a in np.radians(np.arange(0, 360, 5)):
        i, j = np.round(s[1] + g * np.sin(a)).astype(int), np.round(s[0] + g * np.cos(a)).astype(int)
        v = (i >= 0) & (j >= 0) & (i < wall.shape[0]) & (j < wall.shape[1])
        w = np.zeros(len(g), bool)
        w[v] = big[i[v], j[v]]
        o.append(g[w.argmax()] if w.any() else np.nan)
    return (
        dict(at=(float(s[0]), float(s[1])), r=r0 * CELL, out=float(np.nanmedian(o)) * CELL)
        if np.isfinite(o).mean() > 0.5
        else None
    )


def apart(L, wall):
    """מפריד בחלוקה L בין העיגול של כנסייה עגולה לבין האולם שפתוח אליו. מחזיר (החלוקה, העיגול עם id: מספר החלל
    שלו), או (L, None)."""
    q = ring(wall)
    if q is None:
        return L, None
    Y, X = np.mgrid[: L.shape[0], : L.shape[1]]
    d = np.hypot(X - q["at"][0], Y - q["at"][1]) * CELL
    on = L[(d > q["r"] + 0.6) & (d < q["out"] - 0.4) & (L > 0)]
    if not len(on):
        return L, None
    k = int(np.bincount(on).argmax())
    rest = (L == k) & (d > q["out"] + 0.5)
    C, n = ni.label(rest)
    a = np.bincount(C.ravel(), minlength=n + 1)
    a[0] = 0
    far = np.isin(C, np.flatnonzero(a * CELL**2 >= 60)) & rest
    if not far.any():
        return L, dict(q, id=k)
    L = L.copy()
    L[(L == k) & ~far] = L.max() + 1
    return L, dict(q, id=int(L.max()))


def span(m):
    """הקוטר של העיגול הגדול ביותר שנכנס לחלל m בלי לגעת בקיר או בעמוד, במטרים."""
    return 2 * float(ni.distance_transform_edt(np.pad(m, 1)).max()) * CELL


def closed(wall):
    """השטח שהקירות של מבנה ציבורי סוגרים (straight.area). לכנסייה גדולה יש שערים של 4 עד 6 מ', ובלי לסגור
    אותם האולם שלה נשאר בלי גג. לכן מתחילים מפרצה של 3 מ', כמו בבית, ומרחיבים רק כשהחלל הגדול ביותר קטן מחצי
    ממה שהוא בפרצה רחבה יותר."""
    import straight as st

    o = []
    for g in GAPS:
        f = st.area(wall, g)
        o.append((int(np.bincount(parts(wall, f).ravel())[1:].max(initial=0)), f))
    return next(f for a, f in o if 2 * a >= max(o, key=lambda t: t[0])[0])


def hall(wall, full, yard=None, L=None):
    """האולם הוא החלל המקורה הגדול ביותר, ומבין חללים בגודל דומה (עד פי שלושה) זה שיש לו אפסיס. None כשאין חלל
    של 25 מ"ר שאפשר לקרות.
    מחזיר: mask, body (בלי האפסיס), apse, axis (זווית, מרכז), nave ((v0, v1) כשיש שתי שורות תמיכות), bays
    (המרווחים בין קשתות הרוחב), cells (החלוקה של המבנה כולו לחללים, parts). L: החלוקה הזאת, אם היא כבר
    ידועה."""
    L = parts(wall, full) if L is None else L
    L, disc = apart(L, wall)
    a = np.bincount(L.ravel())
    o = []
    if disc:
        a[disc["id"]] = 0
    for k in np.argsort(-a[1:]) + 1:
        if a[k] * CELL**2 < 25 or o and 3 * a[k] < o[0][0]:
            break
        if yard is None or yard[L == k].mean() < 0.5:
            h = shape(L == k, wall)
            if h is None:
                continue  # חלל בלי שני קירות ארוכים, כמו מעבר בתוך שער: אין לו אולם
            if h["nave"] or h["width"] <= BARE:
                o.append((a[k], h))
    return (
        dict(
            next((h for _, h in o if h["apse"].sum() * CELL**2 >= 3), o[0][1]),
            cells=np.where(full & ~wall, L, -1),
            disc=disc,
        )
        if o
        else None
    )


def court(L, wall, f, off=0.15):
    """המספר של החלל הסגור שמתאים לחצר שהטקסט מתאר, או None. f: השורה של החצר (report.rows). הסטייה המותרת היא
    15%, כמו ב-from_report.check, והטקסט יכול לכלול את הקירות: עד 3 מ' יותר מהחלל עצמו."""
    if not f[5]:
        return None
    y, x = np.where(wall)
    mid, half = np.array([x.max() + x.min(), y.max() + y.min()]) / 2, np.array([np.ptp(x), np.ptp(y)]) / 2 + 1e-6
    o = []
    for i in np.unique(L)[1:]:
        m = L == i
        a, cx, cy = axes(m, wall)
        d = np.sort([float(np.ptp(q[m])) + CELL for q in turned(m.shape, a, cx, cy)])[::-1]
        p = (np.array([cx, cy]) - mid) / half
        p = np.where(np.abs(p) < 0.33, 0, np.sign(p))
        e = min(float(np.max(np.abs(d + k - f[1:3]) / f[1:3])) for k in (0.0, 0.75, 1.5, 3.0))
        if e <= off and (not f[6] or all(u == v for u, v in zip(f[3:5], p) if u)):
            o.append((e, int(i)))
    return min(o)[1] if o else None


def line(u, v):
    """קו ישר דרך שפה משוננת: (שיפוע, היסט) חציוניים, ולכן פתח או גומחה לא מטים אותו."""
    i, j = np.triu_indices(len(u), 1)
    k = np.abs(u[i] - u[j]) > 1.0
    s = float(np.clip(np.median((v[i] - v[j])[k] / (u[i] - u[j])[k]), -0.12, 0.12)) if k.any() else 0.0
    return s, float(np.median(v - s * u))


def beyond(wall, P, d, cell=CELL):
    """כמה מטרים נמשך הקיר מהנקודות P (x, y בתאים) בכיוון d. חציון, ו-0.8 מ' כשאין קיר."""
    t = np.arange(-0.375, 2.6, cell / 2)
    o = []
    for x, y in P:
        i, j = np.round(y + d[1] * t / cell).astype(int), np.round(x + d[0] * t / cell).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < wall.shape[0]) & (j < wall.shape[1])
        b = np.zeros(len(t), bool)
        b[ok] = wall[i[ok], j[ok]]
        if not b[t < 0.8].any():
            continue
        k = last = int(b.argmax())
        while k < len(b) and (k - last) * cell <= 0.5:
            last = k if b[k] else last
            k += 1
        o.append(t[last] + cell / 4)
    return float(np.clip(np.median(o), 0.4, 1.6)) if len(o) > 2 else 0.8


def thickness(h, wall, pad=0, f=1):
    """עובי הקירות סביב האולם במטרים: (צד, צד, קצה, קצה). wall: קירות ברשת של f תאים לתא של 0.25 מ', עם שוליים
    של pad תאים.
    קצה שיש בו קשת ניצחון הוא הקיר של הקשת. ליד האפסיס מודדים רק את הקיר שמשני צדיו."""
    a, cx, cy = h["axis"]
    pt = lambda u, v: (
        (cx + pad + (u * np.cos(a) - v * np.sin(a)) / CELL + 0.5) * f - 0.5,
        (cy + pad + (u * np.sin(a) + v * np.cos(a)) / CELL + 0.5) * f - 0.5,
    )
    go = lambda P, d: beyond(wall, P, d, CELL / f)
    L = h["sides"]
    R = np.arange(L[0][1] + 0.4, L[1][1] - 0.3, CELL)
    q = turned(h["apse"].shape, a, cx, cy)[1][h["apse"]]
    by = R[(R < q.min() - 0.3) | (R > q.max() + 0.3)] if len(q) else R
    return (
        *(go([pt(x, k * x + c) for x in h["along"]], (-g * np.sin(a), g * np.cos(a))) for g, (k, c) in zip((-1, 1), L)),
        *(
            h["chancel"]
            if h["chancel"] and g == h["east"]
            else go([pt(x, v) for v in (by if g == h["east"] else R)], (g * np.cos(a), g * np.sin(a)))
            for g, x in zip((-1, 1), h["ends"])
        ),
    )


def shut(m, f, wall, a, g, gap=6):
    """איזה חלק מהקצה m של האולם f סגור בקיר, בכיוון g לאורך הציר a. באפסיס, שגדול מ-BIG מ"ר, גם חלונות של עד
    gap תאים נחשבים סגורים."""
    if m.sum() * CELL**2 >= BIG:
        k = gap // 2 + 1
        wall = (
            wall
            | ni.binary_closing(np.pad(wall, 2 * k), ni.generate_binary_structure(2, 1), iterations=k)[
                2 * k : -2 * k, 2 * k : -2 * k
            ]
        )
    y, x = np.where(m)
    i, j = (np.round(v + 1.5 * g * d).astype(int) for v, d in ((y, np.sin(a)), (x, np.cos(a))))
    ok = (i >= 0) & (j >= 0) & (i < f.shape[0]) & (j < f.shape[1])
    q = np.zeros(len(y), bool)
    q[ok] = f[i[ok], j[ok]]
    k = ~q
    w = np.zeros(len(y), bool)
    w[ok] = wall[i[ok], j[ok]]
    return float(w[k].mean()) if k.any() else 0.0


def inner(p):
    """התמיכות של השורה הקרובה לאמצע. בכנסייה של חמישה אולמות יש שתי שורות בכל צד, והאולם האמצעי הוא בין הפנימיות."""
    q = sorted(p, key=abs)
    k = next((i for i in range(1, len(q)) if abs(q[i]) - abs(q[i - 1]) > 2.0), len(q))
    return q[:k] if k > 1 else p


def middle(m, wall, V, c, W, full=0.2):
    """האולם האמצעי לפי הציר של האפסיס, c: הולכים מהציר לכל צד עד הקו הראשון שחמישית מהאורך שלו (full) היא
    קיר. מחזיר את האמצע של שני הקווים, או None. לתוכנית שבה עמודים כבדים מצוירים עם פרטים קטנים, ולכן לא זוהו
    כתמיכות."""
    q = np.floor((V - c) / CELL + 0.5).astype(int)
    k = int(0.45 * W / CELL)
    at = lambda b: np.bincount(np.clip(q[b], -k - 1, k + 1) + k + 1, minlength=2 * k + 3)[1:-1]
    row = at(m & wall) / np.maximum(at(m), 1) >= full
    o = []
    for side in (row[: k + 1][::-1], row[k:]):
        i = int(side.argmax())
        if not side[i] or i * CELL < 0.1 * W:
            return None
        j = i + int((~side[i:]).argmax()) if (~side[i:]).any() else len(side)
        o.append(min((i + j - 1) / 2, i + 1.2 / CELL) * CELL)
    return c - o[0], c + o[1]


def shape(f, wall):
    """איך בנוי האולם f: האפסיס, שורות העמודים, קשתות הרוחב, והקווים הישרים של הקירות סביבו."""
    m = ni.binary_fill_holes(f)
    a, cx, cy = axes(m, wall)
    U, V = turned(m.shape, a, cx, cy)
    b = np.floor(U / CELL + 0.5 + 1e-6).astype(int)
    lo = b[f].min()
    n = b[f].max() - lo + 1
    b = b - lo
    ok = f & (b >= 0) & (b < n)
    v0, v1 = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(v0, b[ok], V[ok])
    np.maximum.at(v1, b[ok], V[ok])
    w = ni.median_filter(np.where(np.isfinite(v0), v1 - v0 + CELL, 0), 3, mode="nearest")
    W = float(np.percentile(w, 75))
    thin = w < 0.88 * W
    # קצה צר וארוך ממטר שקיר סוגר אותו הוא אפסיס. קצה קצר, או כזה שפתוח החוצה, הוא פתח של דלת: בקיר עבה גם הוא
    # ארוך ממטר. שני קצוות כאלה: הגדול מביניהם
    s, e, tips = 0, n, []
    for i, j in runs(thin):
        if i and j < n:
            continue
        g = -1 if i == 0 else 1
        s, e = (j, e) if i == 0 else (s, i)
        end = f & (b >= i) & (b < j)
        size = int(end.sum())
        if (j - i) * CELL > 1.0 and shut(end, f, wall, a, g) >= (0.5 if size * CELL**2 >= BIG else 0.6):
            tips.append((size, g))
    side = max(tips)[1] if tips else 0
    neck = [(s + i, s + j) for i, j in runs(thin[s:e]) if 0 < i and j < e - s]
    arch = next(
        (q for q in neck if side and ((q[0] - s) if side < 0 else (e - q[1])) * CELL <= 1.6), None
    )  # קשת הניצחון: הקיר שלה הוא קצה האולם, ומה שמעבר לה הוא האפסיס
    if arch:
        neck.remove(arch)
        s, e = (arch[1], e) if side < 0 else (s, arch[0])
    in_ = (b >= s) & (b < e)
    body = m & in_
    apse = (
        f & ((b < (arch[0] if arch else s)) if side < 0 else (b >= (arch[1] if arch else e)))
        if side
        else np.zeros_like(f)
    )
    mid = (np.median(v0[s:e]) + np.median(v1[s:e])) / 2
    C, q = ni.label(wall & body, np.ones((3, 3)))
    P = []
    alone = standing(wall)
    for i in range(1, q + 1):  # תמיכה: חתיכת קיר קטנה שעומדת לבדה בתוך האולם. בכנסייה צלבנית העמודים כבדים, עד 8 מ"ר
        c = C == i
        if (c.sum() * CELL**2 <= 2.5 or alone[c].all()) and not (
            ni.binary_dilation(c, np.ones((3, 3))) & wall & ~c
        ).any():
            P.append((float(V[c].mean()) - mid, float(np.ptp(V[c])) + CELL))
    A, B = (inner([p for p, _ in P if g * p > 0.1 * W]) for g in (-1, 1))
    x, y = (float(np.median(q)) if q else 0.0 for q in (A, B))
    pier = float(np.median([t for _, t in P])) if P else 0.0
    nave = (x + mid, y + mid) if A and B and len(A) + len(B) >= 3 and y - x > 0.3 * W else None
    if side and len(P) >= 3 and (nave is None or abs(sum(nave) / 2 - np.median(V[apse])) > 2.0):
        nave = middle(body, wall, V, float(np.median(V[apse])), W) or nave
    if (~thin[s:e]).sum() < 4:
        return None
    cut = [s, *[v for q in neck for v in q], e]
    bays = [round(float(q - p) * CELL, 2) for p, q in zip(cut[::2], cut[1::2])]
    at = lambda i: float((i + lo - 0.5) * CELL)
    I = np.arange(s, e)[~thin[s:e]]
    u = (I + lo) * CELL
    L = line(u, v0[I] - CELL / 2), line(u, v1[I] + CELL / 2)
    h = dict(
        mask=f,
        body=body,
        apse=apse,
        axis=(a, cx, cy),
        nave=nave,
        width=W,
        bays=bays,
        arches=[(at(i), at(j)) for i, j in neck],
        posts=len(P),
        pier=pier,
        sides=L,
        along=u,
        ends=(at(s), at(e)),
        east=side,
        chancel=at(arch[1]) - at(arch[0]) if arch else 0.0,
    )
    return dict(h, thick=thickness(h, wall))


def roof(h, slabs=False):
    """'gable' או 'flat'. slabs: באזור הזה קורים בלוחות אבן, ולכן אולם צר או קשתות צפופות מכוסים בגג שטוח."""
    if not slabs:
        return "gable"
    if h["nave"]:
        return "flat" if h["nave"][1] - h["nave"][0] - h["pier"] <= NAVE else "gable"
    return "flat" if len(h["bays"]) > 1 and np.median(h["bays"]) <= SLAB else "gable"


def raised(S, h, V, W, out, tall, at, pad, f, cap, kind, src=sc.RULE, seed=0, top=3.1):
    """מעלה את קירות האולם ומניח גג. V: האולם ברשת העדינה, W: קירות, out: רחוב וחצר, tall: גובה הקירות עד
    עכשיו, f: תאים עדינים בתא. top: הגג של החדרים הרגילים. מחזיר את הגובה העליון.
    מה שפתוח אל האולם ולא נכנס לקווים שלו, כמו סטיו בחזית, מקבל גג שטוח בגובה של חדר.
    הקירות והגג הולכים לפי קווים ישרים (h['sides'], h['ends']) ולא לפי השפה של הסריקה."""
    a, cx, cy = h["axis"]
    u, v = turned(V.shape, a, cx + pad, cy + pad, 1 / f)
    (k0, c0), (k1, c1) = h["sides"]
    t0, t1, t2, t3 = thickness(h, W, pad, f)
    x, y = h["ends"]
    A0, B0 = k0 * u + c0, k1 * u + c1
    r = np.random.default_rng(seed)
    add = lambda m, lo, hi, mat: S.add(m, lo, hi, mat, src, at)
    e = (v > A0 - t0) & (v < B0 + t1) & (u > x - t2) & (u < y + t3)
    hollow = (v > A0) & (v < B0) & (u > x) & (u < y)
    shell = e & ~hollow
    stone = kind != "gable" or h.get("slabs")
    vault = kind == "vault"
    eaves, aisle, bowl = (STONE[0] + 0.6, STONE[0], STONE[0] - 1.3) if vault else (EAVES, AISLE, APSE)
    up = shell & ~out
    gap = up & V
    P = sc.P
    add(gap, P["door_h"], P["door_h"] + 0.4, sc.LINTEL)
    add(gap, P["door_h"] + 0.4, tall, sc.WALL)  # מעל דלת: משקוף וקיר
    if kind in ("gable", "vault") and h["nave"]:
        n0, n1 = h["nave"]
        mid, half = (n0 + n1) / 2, (n1 - n0) / 2 + 0.35
        N = e & (np.abs(v - mid) < half)
    else:
        N = e if kind == "gable" else np.zeros_like(e)
        mid, half = (A0 - t0 + B0 + t1) / 2, (B0 + t1 - A0 + t0) / 2
    low = e & ~N
    lean = SIDE + np.clip(np.minimum(v - A0 + t0, B0 + t1 - v), 0, None) * LEAN
    spring = EAVES if stone or not low.any() else float(lean[low].max()) + CLEAR
    z = (
        np.full(e.shape, STONE[1], np.float32)
        if vault
        else (spring + np.clip(half - np.abs(v - mid), 0, None) * PITCH).astype(np.float32)
    )
    rib = N & hollow & (np.abs(v - mid) > half - 0.7) if low.any() else np.zeros_like(e)
    under = np.where(N, z - 0.25, aisle - 0.3 if stone else lean - 0.2).astype(np.float32)
    arch = np.zeros_like(e)
    for p, q in h["arches"]:
        arch |= hollow & (u > p) & (u < q)  # קשת רוחב נושאת את הגג: קיר מעל הפתח שלה
    add(W & hollow, tall, np.where(arch, under, np.where(rib, 4.2, tall)), sc.WALL)
    add(rib & ~arch, 4.2, under, sc.WALL)
    add(arch & ~W, 4.6, under, sc.WALL)
    if stone:
        add(up & low, tall, eaves, sc.WALL)
        add(low & hollow, aisle - 0.3, aisle, cap)
    else:
        add(up & low, tall, under, sc.WALL)
        add(low, lean - 0.2, lean, sc.TILE)
    add(up & N, tall, under, sc.WALL)
    rail = vault & N & (rib | shell)
    add(rail, z - 0.25, z + 0.6, sc.WALL)
    add(N & ~rail, z - 0.25, z, cap if vault else sc.TILE)
    A = V & np.kron(np.pad(h["apse"], pad), np.ones((f, f), bool)) & ~e
    far = ~ni.binary_dilation(A, iterations=int(1.5 / S.res))
    sc.slits(S, up & far, e, np.zeros_like(e), at, eaves if stone or not low.any() else SIDE, r)
    if low.any() and (vault or not stone):
        sc.slits(S, rib, N, np.zeros_like(e), at, spring, r)
    if A.any():
        g = ni.gaussian_filter((sc.flush(A, W, out | e, 0.85, S.res) | e).astype(np.float32), 0.3 / S.res) > 0.5
        d = ni.distance_transform_edt(np.pad(g, 1))[1:-1, 1:-1] * S.res
        g &= ~e
        s = g & (d < 0.85)
        R = d[g].max()
        t = (bowl + (DOME * (1 - (1 - np.minimum(d / R, 1)) ** 1.5) if stone else d * PITCH)).astype(np.float32)
        add(s, tall, bowl, sc.WALL)
        add(g, np.where(s, bowl, t - 0.3), t, cap if stone else sc.TILE)
    else:
        g = A
    add(V & ~e & ~g, top - P["slab"], top, cap)
    peak = float(z[N].max()) if N.any() else eaves
    # כיפה שכתובה בדו"ח: מעל המפתח של האולם האמצעי שלפני האפסיס, ואם כתוב שהיא מעל ההצטלבות (crossing), מעל
    # המפתח הרחב ביותר. הגודל שלה הוא הרוחב של האולם האמצעי, עד קוטר של 12 מ', והגובה הוא כלל
    if h.get("dome") and h["nave"]:
        R = min(half - 0.5, 6.0)
        c = y - R - 0.5 if h["east"] > 0 else x + R + 0.5 if h["east"] else (x + y) / 2
        if h["dome"] == "crossing":
            d = np.where(
                hollow & (np.abs(v - mid) < half / 3) & (u > x + R) & (u < y - R), ni.distance_transform_edt(~W), 0
            )
            c = float(u.flat[d.argmax()]) if d.any() else c
        w = np.hypot(u - c, v - mid)
        drum = peak + (1.4 if vault else 0.5)
        S.add(w < R + 0.35, z - 0.1, drum, sc.WALL, sc.TEXT, at)
        k = 1.133 * R
        S.add(
            w < R,
            drum,
            (drum + 0.05 + np.sqrt(np.clip(k**2 - w**2, 0, None)) - (k - 0.6 * R)).astype(np.float32),
            cap,
            sc.TEXT,
            at,
        )
        peak = drum + 0.6 * R  # כיפה בגובה 0.6 מהרדיוס
    return peak


def rotunda(S, q, V, W, tall, at, pad, f, free, seed=0, eye=False):
    """הגג של כנסייה עגולה: גג משופע מעל המעבר שמסביב, ומעל טבעת העמודים קיר עם חלונות וגג חרוטי. הכול כלל. q:
    מה ש-apart החזיר, V: העיגול ברשת העדינה, W: הקירות, free: איפה אסור לבנות. eye: הדו"ח אומר שבראש הגג היה
    פתח עגול, והגודל שלו הוא כלל. מחזיר את הגובה העליון."""
    Y, X = np.mgrid[: V.shape[0], : V.shape[1]]
    w = np.hypot((X + 0.5) / f - 0.5 - pad - q["at"][0], (Y + 0.5) / f - 0.5 - pad - q["at"][1]) * CELL
    a, b = q["r"], q["out"]
    add = lambda m, lo, hi, mat: S.add(m & ~free, lo, hi, mat, sc.RULE, at)
    foot = 5.6
    lean = 0.3
    z = (foot + np.clip(b - np.maximum(w, a), 0, None) * lean).astype(np.float32)
    high = foot + (b - a) * lean + 2.6
    near = W & (ni.distance_transform_edt(~V) * S.res < 1.8)
    lobe = w > b + 1.6
    z = np.where(lobe, foot - 1.4, z).astype(np.float32)
    drum = np.abs(w - a) <= 0.5
    o = EYE * a if eye else 0.0
    cone = (w <= a + 0.75) & (w >= o)
    top = (high + (a + 0.75 - w) * 0.6).astype(np.float32)
    wall = (W & ni.binary_dilation(V, iterations=2) | near) & ~drum & (w > a)
    mouth = V & ~W & (w > b - 0.5) & ~lobe
    add(mouth, foot - 1.65, z - 0.25, sc.WALL)  # מעל הפתח של כל גומחה, שהגג שלה נמוך יותר
    add(wall, tall, z - 0.25, sc.WALL)
    add((V | wall) & ~drum & (w > a), z - 0.25, z, sc.TILE)
    add(drum & W, tall, high, sc.WALL)
    add(drum & ~W, 4.4, high, sc.WALL)
    add(cone, np.where(drum, high, top - 0.3).astype(np.float32), top, sc.TILE)
    eye and add(cone & (w < o + 0.4), top, (top + 0.3).astype(np.float32), sc.WALL)
    sc.slits(S, drum & ~free, w <= a + 0.5, np.zeros_like(V), at, high, np.random.default_rng(seed))
    return float(top[cone].max())


def facade(h):
    """הכיוון שממנו רואים את החזית, מול האפסיס (מעלות, כמו render3d.orbit). None כשאין אפסיס."""
    a = h["axis"][0]
    return float(np.degrees(np.arctan2(-h["east"] * np.cos(a), h["east"] * np.sin(a))) % 360) if h["east"] else None

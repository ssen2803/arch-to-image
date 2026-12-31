"""תוכנית (מסכות קיר ורצפה) -> סצנה תלת-ממדית. כל עמודה בקרקע היא עד K מקטעי גובה מלאים [lo, hi) עם חומר ומקור.

מקור (src) מפריד בין מה שנחפר למה שלא: 1 נחפר, 2 המודל השלים, 3 כלל או הנחה (גובה, גג, דלת), 4 אווירה (צמחים, שטח).
גבהים ומידות: PARAMS. לכל ערך כתוב מאיפה הוא.
"""

import json
from pathlib import Path
import numpy as np
from contourpy import contour_generator
from PIL import Image, ImageDraw
from scipy import ndimage as ni

ROOT = Path(__file__).resolve().parents[2]
UNITS = ROOT / "data/external/shivta_roehl2010/units"
CELL = 0.25
PXM = 12.74 / 2
(
    AIR,
    GROUND,
    WALL,
    ROOF,
    COURT,
    WOOD,
    CLOTH,
    LEAF,
    TRUNK,
    WATER,
    LINTEL,
    VINE,
    TILE,
    EARTH,
    RUBBLE,
    GRAIN,
    SOIL,
    GRASS,
    FLEECE,
    PATH,
) = range(20)
K = 5
MAP = 6  # MAP: שטח שנמדד במפת גבהים
EXC, MODEL, RULE, MOOD, TEXT = 1, 2, 3, 4, 5  # TEXT: כתוב בדו"ח, המקום המדויק לא ידוע
PARAMS = {  # ערך, מקור
    "room_h": (2.8, "הנחה. Röhl 2010 מצטטת גובה פנים של עד 3.00 מ' באתר שכן בנגב"),
    "slab": (0.3, "הנחה. גג שטוח מקורות אבן על קשתות (Röhl III.3)"),
    "parapet": (0.45, "הנחה. הגג היה בשימוש, לפי המדרגות בחצרות (Röhl III.4)"),
    "door_w": (0.8, "Röhl III.4: רוחב פתחים אחיד, כ-0.80 מ'"),
    "door_h": (1.9, "הנחה"),
    "slit": ((0.3, 0.6), "Röhl III.4: חלונות חריץ של כ-0.30×0.60 מ', תועדו במבנה 117"),
    "stairs": (0.9, "Röhl III.4: מדרגות בחצר תועדו בשמונה מבנים. בבית אחר זו השערה"),
}
P = {k: v[0] for k, v in PARAMS.items()}


def shades(v):
    """גוון הכתום של קיר מוצע לפי האחוז שלו (from_report.load_plan): בהיר ב-0, כהה ב-100. אותם גוונים כמו
    ב-app/viewer.js."""
    k = np.asarray(v, float)[..., None] / 100
    return np.array([249, 215, 183]) * (1 - k) + np.array([188, 88, 15]) * k


def up(m, f, s=0.9):
    """מסכה ברשת 0.25 מ' -> רשת עדינה פי f, עם שפה חלקה במקום מדרגות."""
    return ni.zoom(ni.gaussian_filter(m.astype(np.float32), s), f, order=1, grid_mode=True, mode="nearest") > 0.5


def curved(lo, hi, mat, g):
    """תאים של גג טיח שלא אופקי: כיפה או קמרון. הגג שלהם ושל כל השכנים הוא החומר העליון, והגובה משתנה בלי
    קפיצה. האור עליהם מחושב לפי השיפוע ולא לפי מדרגות התאים."""
    z = np.where(mat > 0, hi, -np.inf)
    k = z.argmax(0)[None]
    t = np.take_along_axis(z, k, 0)[0]
    m = (np.take_along_axis(mat, k, 0)[0] == ROOF) & (t > g)
    q = np.where(m, t, 0)
    s = ni.maximum_filter(q, 3) - ni.minimum_filter(q, 3)
    e = ni.binary_erosion(m, np.ones((3, 3))) & (s > 0.01)
    c = e & (s < 0.45)
    return (
        ni.binary_fill_holes(ni.binary_propagation(c, np.ones((3, 3)), e & (s < 0.9))) & m if c.any() else c
    )  # גם השוליים התלולים של כיפה, וגם ראש הכיפה שהוא כמעט שטוח


def under(lo, hi, mat, g, cell, unit=1.0):
    """עד איזה גובה כל עמודה ריקה: מתחת לגג שצד אחד שלו לפחות פתוח, כמו אכסדרה. חלל סגור נחשב מלא, וגם דלת
    וחלון (צרים מ-1.6 מ'). עמודה מלאה: גובה הקרקע. unit: כמה מטרים ביחידה של lo."""
    low = np.where(mat > 0, lo, np.inf).min(0)
    k = int(round(1.6 / cell)) | 1
    m = (np.isfinite(low) & (low - g > 1.5 / unit)).astype(np.uint8)
    if not m.any():
        return g
    m = ni.maximum_filter(ni.minimum_filter(m, k), k) > 0
    air = np.where(mat > 0, hi, -np.inf).max(0) - g < 0.5 / unit
    L, n = ni.label(m)
    a = np.bincount(L[ni.binary_dilation(air) & m], minlength=n + 1) * cell > 1.6
    a[0] = False
    return np.where(a[L], low, g)


def rooms(wall, full):
    """חללים סגורים. הפתחים הצרים בקירות נסתמים קודם, אחרת שני חדרים מתאחדים."""
    f = np.pad(full & ~wall, 3)
    d = ni.distance_transform_edt(f) * CELL
    core, n = ni.label(d > 0.8)
    ix = ni.distance_transform_edt(core == 0, return_distances=False, return_indices=True)
    L = np.where(f, core[tuple(ix)], 0)[3:-3, 3:-3]
    a = np.bincount(L.ravel(), minlength=n + 1) * CELL**2
    for i in range(1, n + 1):
        if a[i] < 3:
            L[L == i] = 0
    return L


class Plan(tuple):
    """(קיר, פנים, חצר). cells: החלוקה לחדרים שנקבעה בתוכנית כמו שנמדדה, לפני שסובבו אותה (turn.py): מספר
    החדר, 0 בחלל שהוא לא חדר, ומינוס 1 בקיר ובחוץ. None: מחלקים לפי הקירות עצמם."""

    cells = None


def carry(cells, free):
    """החלוקה cells על התאים הפנויים free, אחרי שקירות זזו בתא: כל תא שייך לחלל הקרוב אליו. כך פתח שרוחבו קרוב
    לגבול לא מאחד שני חדרים רק בגלל הסיבוב."""
    return (
        np.where(
            free, cells[tuple(ni.distance_transform_edt(cells < 0, return_distances=False, return_indices=True))], 0
        )
        if (cells >= 0).any()
        else np.zeros_like(cells)
    )


def simplify(p, eps):
    """Douglas-Peucker."""
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    v = b - a
    n = np.hypot(*v)
    d = np.hypot(*(p - a).T) if n < 1e-9 else np.abs(v[0] * (p[:, 1] - a[1]) - v[1] * (p[:, 0] - a[0])) / n
    k = int(d.argmax())
    return np.array([a, b]) if d[k] <= eps else np.r_[simplify(p[: k + 1], eps)[:-1], simplify(p[k:], eps)]


def corners(c, s, least=1.0, most=1.0):
    """קו מתאר צפוף c והקודקודים s שנבחרו ממנו -> קודקודים שיושבים על הפינות האמיתיות. בתוכנית מסובבת הפינה
    נחתכת על ידי המשבצות, ולכן כל צלע של least מטר לפחות מותאמת לכל הנקודות שלה, והפינה היא החיתוך של שתי
    צלעות.
    קצה של קיר דק ומדרגה בקיר נשארים כמו שהם: שם שתי הצלעות הארוכות מקבילות."""
    i = [0]
    for v in s[1:-1]:
        i.append(i[-1] + 1 + int(np.hypot(*(c[i[-1] + 1 :] - v).T).argmin()))
    n = len(s) - 1
    i.append(len(c) - 1)
    E = []
    for k in range(n):
        q = c[i[k] : i[k + 1] + 1]
        t = np.minimum(np.hypot(*(q - s[k]).T), np.hypot(*(q - s[k + 1]).T))
        q = q[t > min(1.5, 0.3 * np.hypot(*(s[k + 1] - s[k])))]
        if np.hypot(*(s[k + 1] - s[k])) >= least / CELL and len(q) > 2:
            m = q.mean(0)
            d = np.linalg.svd(q - m, full_matrices=False)[2][0]
            E.append((k, m, d * np.sign(d @ (s[k + 1] - s[k]))))
    if len(E) < 3:
        return s
    o = []
    for (a, m, d), (b, p, e) in zip(E, E[1:] + E[:1]):  # מסוף צלע a ועד תחילת צלע b
        v = [s[j % n] for j in range(a + 1, (b if b > a else b + n) + 1)]
        x = d[0] * e[1] - d[1] * e[0]
        if abs(x) > 0.42 and np.hypot(*np.diff(v, axis=0).T).sum() <= most / CELL if len(v) > 1 else abs(x) > 0.42:
            q = m + d * ((p - m)[0] * e[1] - (p - m)[1] * e[0]) / x
            if max(np.hypot(*(q - w)) for w in v) <= most / CELL:
                v = [q]
        o += v
    o = np.array(o + o[:1])
    area = lambda c: abs(np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1])) / 2
    return o if len(o) > 3 and abs(area(o) / max(area(c), 1e-6) - 1) < 0.1 else s


def poly(m, f, eps=0.3):
    """מסכה ברשת 0.25 מ' -> מצולע עם צלעות ישרות, מצויר ברשת עדינה פי f."""
    q = np.pad(ni.gaussian_filter(np.pad(m, 1).astype(np.float32), 0.5), 1)
    L = contour_generator(z=q).lines(0.5)
    o = Image.new("L", (m.shape[1] * f, m.shape[0] * f))
    if L:
        c = max(L, key=lambda c: np.abs(np.sum(c[:-1, 0] * c[1:, 1] - c[1:, 0] * c[:-1, 1])))
        k = int(((c - c.mean(0)) ** 2).sum(1).argmax())
        c = np.r_[c[k:-1], c[: k + 1]]
        j = int(((c - c[0]) ** 2).sum(1).argmax())
        c = corners(c, np.r_[simplify(c[: j + 1], eps / CELL)[:-1], simplify(c[j:], eps / CELL)])
        if len(c) > 3:
            ImageDraw.Draw(o).polygon([tuple((v - 2 + 0.5) * f - 0.5) for v in c], fill=1)
    return np.asarray(o) > 0


def slanted(w, off=9.0, sure=0.55, wide=0.9, least=1.5):
    """האזור שסביב קירות אלכסוניים ומעוגלים, כמו אפסיס: כיוון השפות בסביבה של מטר (טנזור המבנה) רחוק off מעלות
    לפחות מהצירים, והוא ברור. בפינה ובצומת הכיוון לא ברור, ולכן הן לא נכללות. least: שטח הקיר הקטן ביותר,
    במ"ר."""
    g = ni.gaussian_filter(np.pad(w, 8).astype(np.float32), 1.0)
    y, x = np.gradient(g)
    a, b, c = (ni.gaussian_filter(v, 3.0)[8:-8, 8:-8] for v in (x * x, x * y, y * y))
    t = np.degrees(0.5 * np.arctan2(2 * b, a - c))
    t = np.abs((t + 45) % 90 - 45)
    k = np.hypot(a - c, 2 * b) / (a + c + 1e-6)
    m = w & (t > off) & (k > sure) & (a + c > 1e-3)
    L, n = ni.label(ni.binary_dilation(m, np.ones((3, 3))))
    m &= (np.bincount(L[m], minlength=n + 1) * CELL**2 >= least)[L]
    return ni.distance_transform_edt(~m) * CELL < wide if m.any() else m


def outline(m, f, eps, slant):
    """כמו poly, לתוכנית שהקירות שלה לאורך הרשת (turn.py): שם כל הפינות מדויקות. רק באזור slant הקו בא מהמצולע."""
    k = np.kron(m, np.ones((f, f), bool))
    return np.where(np.kron(slant, np.ones((f, f), bool)), poly(m, f, eps), k) if slant.any() else k


def line(m, near=None, r=7):
    """כיוון קטע הקיר m בסביבת הנקודה near (או סביב מרכזו), והנקודה עצמה. קיר אחר שמתחבר אליו שם לא משתתף: בכל
    סיבוב נשארים רק התאים שקרובים לקו."""
    y, x = np.where(m)
    c = np.array([y.mean(), x.mean()]) if near is None else np.array(near, float)
    d = np.hypot(y - c[0], x - c[1])
    if near is None:
        k = d.argmin()
        c = np.array([y[k], x[k]], float)
        d = np.hypot(y - c[0], x - c[1])
    k = d < r
    q = Q = np.c_[y, x][k]
    for _ in range(6):
        u = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]
        n = np.array([-u[1], u[0]])
        near_ = np.abs((Q - q.mean(0)) @ n) < 3.2
        q = Q[near_] if near_.sum() >= 8 else q
    c = c + n * ((q.mean(0) - c) @ n)
    return c[0], c[1], float(np.arctan2(u[0], u[1]))


def spans(solid, seams, res):
    """מה שבין שני קצות הקיר בכל פרצה, ברשת העדינה: (המשך הקיר, מה שנשאר פתוח מתחת למשקוף, הפרצות שטופלו).
    הקיר נמשך לאורך הכיוון שלו ובעובי שלו. בדלת כל מה שפנוי בין שני הקירות נשאר פתוח, ופרצה צרה מדלת נסגרת.
    פתח נקי רחב מ-2.2 מ' הוא לא דלת, ומעליו אין קיר."""
    go, hole, seen = np.zeros_like(solid), np.zeros_like(solid), set()
    Y, X = (np.mgrid[: solid.shape[0], : solid.shape[1]] + 0.5) * res - CELL / 2
    n = int(2 / res) + 1
    for (
        y,
        x,
        a,
        w,
        # l, r: הקיר הקרוב משני הצדדים, בכל פס לאורך הקיר. פס שהפרצה בו ארוכה יותר הוא לא הקיר עצמו, אלא שתי
        # בליטות. פס שאין בו קיר משני הצדדים הוא רק העיגול של קו המתאר, ולכן הוא נפתח רק ברוחב הפתח עצמו (A עד B)
    ) in seams:
        u, v = np.cos(a), np.sin(a)
        dx, dy = X - x * CELL, Y - y * CELL
        s, t = dx * u + dy * v, dy * u - dx * v
        by = (np.abs(t) < 0.9) & (np.abs(s) < w / 2 + 1)
        k = np.round((t + 1) / res).astype(int).clip(0, n - 1)
        l, r = np.full(n, -9.0), np.full(n, 9.0)
        h = by & solid
        np.maximum.at(l, k[h & (s < 0)], s[h & (s < 0)])
        np.minimum.at(r, k[h & (s > 0)], s[h & (s > 0)])
        if (r - l).min() > 2.2:
            continue
        seen.add((y, x))
        free = by & (s > l[k]) & (s < r[k]) & ~solid
        ok = (l > -9) & (r < 9)
        A, B = (l[ok].max(), r[ok].min()) if ok.any() else (-w / 2, w / 2)
        hole |= free & (w >= 0.65) & (ok[k] | (s > A) & (s < B))
        go |= free & (r - l <= min((r - l).min() + 0.6, 9.0))[k]
    return go, hole, seen


def doors(wall, full, L, court, known=None, seams=None):
    """פתחים: אלה שנראים בתוכנית (EXC), ואלה שהכלל מוסיף כדי שלכל חדר תהיה דרך אל החצר או הרחוב (RULE). [(y,
    x, זווית, רוחב, מקור)]. יחידות: תאים, רדיאנים, מטרים.
    known: קירות שנחפרו. הכלל לא פורץ בהם פתח כל עוד יש קיר משוער שאפשר לעבור בו. פרצה של עד חצי מטר היא מקום
    שבו הציור דק, ולא דלת. seams: כל הפרצות והרוחב של כל אחת, כדי שהקיר שמעליהן ולצדן יהיה רצוף (spans)."""
    dig = known is not None and known.any()
    loose = wall & ~known if dig else wall
    NEED = 8 if dig else 0
    ids = [i for i in np.unique(L) if i]
    D = {i: ni.binary_dilation(L == i, iterations=5) for i in ids}
    free = full & ~ni.binary_closing(np.pad(wall, 3), np.ones((3, 3)))[3:-3, 3:-3]
    res = []
    link = {i: set() for i in ids}
    big = ni.maximum_filter(L, 3)
    low = ni.minimum_filter(np.where(L > 0, L, 10**6), 3)
    out1 = full & ~ni.binary_erosion(full, iterations=2)
    G = free & ((L == 0) | ((L > 0) & (low != big)) | out1)
    q, n = ni.label(G)
    outside = ni.binary_dilation(~full, iterations=1)
    street = []
    for k, o in enumerate(ni.find_objects(q), 1):  # פער = תאים בלי קיר, בין שני חדרים או בין חדר לרחוב
        o = tuple(slice(max(0, v.start - 9), v.stop + 9) for v in o)
        g = q[o] == k
        near = ni.binary_dilation(g, iterations=2)
        t = [i for i in np.unique(L[o][near]) if i]
        y, x = np.where(g)
        at = (y.mean(), x.mean())
        st = bool((g & outside[o]).any())
        if g.sum() < 3 or not t or (len(t) < 2 and not st):
            continue
        w = wall[o]
        wy, wx = np.where(w & (ni.distance_transform_edt(~g) < 7))
        if (np.hypot(wy - at[0], wx - at[1]) < 12).sum() < 6:
            continue  # פרצה ארוכה: אין קיר לידה, וזה לא פתח
        c = line(w & (ni.distance_transform_edt(~g) < 7), at, 12)
        u = np.array([np.sin(c[2]), np.cos(c[2])])
        W_ = (np.ptp(np.c_[y, x] @ u) + 1) * CELL
        if seams is not None and W_ <= 3.5:
            seams.append((c[0] + o[0].start, c[1] + o[1].start, c[2], W_))
        if not 0.65 <= W_ <= 3.5:
            continue
        d = (c[0] + o[0].start, c[1] + o[1].start, c[2], float(np.clip(W_, P["door_w"], 1.4)), EXC)
        if st:
            street.append((W_, d))
        else:
            res.append(d)
            [link[a].add(b) for a in t for b in t if a != b]
    street = [d for _, d in sorted(street, key=lambda v: abs(v[0] - 1.1))[:3]]
    seen = set()

    def flood(q):
        while q:
            i = q.pop()
            if i not in seen:
                seen.add(i)
                q += link[i]

    flood([court] if court in ids else ids[:1])
    while len(seen) < len(ids):
        c = [
            (
                bool((D[i] & D[j] & loose).sum() >= NEED),
                int((D[i] & D[j] & (loose if (D[i] & D[j] & loose).sum() >= NEED else wall)).sum())
                * (3 if i == court else 1),
                i,
                j,
            )
            for i in seen
            for j in ids
            if j not in seen
        ]
        ok, n, i, j = max(c)
        if n < 6:
            seen.add(j)
            continue
        res.append((*line(D[i] & D[j] & (loose if ok else wall)), P["door_w"], RULE))
        flood([j])
    rim = full & ~ni.binary_erosion(full, iterations=4)
    if not street:  # הכניסה: דרך החצר אם אפשר, אבל קודם בקיר משוער ורק אחר כך בקיר שנחפר
        O = [court] if court in ids and (D[court] & rim).sum() > 20 else []
        O += sorted((i for i in ids if i not in O), key=lambda i: -(D[i] & rim).sum())
        c = next((i for i in O if dig and (D[i] & rim & loose).sum() > 20), O[0])
        m = D[c] & rim
        m = m & loose if dig and (m & loose).sum() > 20 else m
        y, x = np.where(m)
        k = np.argsort((y - np.median(y)) ** 2 + (x - np.median(x)) ** 2)[0]
        street = [(*line(m, (y[k], x[k])), 1.1, RULE)]
    return res, street


def porch(wall, full, known):
    """אכסדרה: עמודים שנמצאו (known) על קו המתאר, כל אחד לבדו (עד מ"ר אחד). שבר של קיר שההשלמה ממשיכה אותו הוא
    לא עמוד, וגם לא קטע ארוך וצר. מחזיר (העמודים, הצד הפתוח שביניהם, מרכז ורדיוס של כל עמוד בתאים)."""
    C, n = ni.label(wall, np.ones((3, 3)))
    a = np.bincount(C.ravel(), minlength=n + 1) * CELL**2
    edge = (
        np.r_[0, np.atleast_1d(ni.minimum(ni.distance_transform_edt(np.pad(full, 1))[1:-1, 1:-1], C, range(1, n + 1)))]
        if n
        else np.zeros(1)
    )
    ok = (a <= 1.0) & (edge <= 2) & (np.bincount(C[wall & ~known], minlength=n + 1) == 0)
    ok[0] = False
    for i in np.where(ok)[0]:
        q = np.argwhere(C == i)
        ok[i] = (
            len(q) >= 0.3 * (np.hypot(*(q[:, None] - q[None]).transpose(2, 0, 1)).max() + 1) ** 2
        )  # עמוד הוא עגול או ריבועי
    post = ok[C]
    if not post.any() or post.sum() == wall.sum():
        return np.zeros_like(wall), np.zeros_like(wall), []
    rim = full & (~wall | post) & (ni.distance_transform_edt(np.pad(full, 1))[1:-1, 1:-1] <= 2.3)
    q, m = ni.label(rim, np.ones((3, 3)))
    open_ = np.isin(q, [k for k in np.unique(q[post]) if k and (q == k).sum() >= 12])
    post &= open_
    r = float(np.clip(np.sqrt(np.median(a[ok]) / np.pi), 0.18, 0.45))
    return post, open_, [(*c, r) for c in ni.center_of_mass(post, C, [k for k in np.unique(C[post]) if k])]


def lines(P, most):
    """שורות ישרות של שלושה עמודים לפחות, לאורך ציר x: [מסכת העמודים של השורה]. most: הרווח הגדול ביותר בין
    שני עמודים, בתאים."""
    C, n = ni.label(P, np.ones((3, 3)))
    B = ni.find_objects(C)
    mid = [(b[0].start + b[0].stop) / 2 for b in B]
    o = []
    left = sorted(range(n), key=lambda i: (mid[i], B[i][1].start))
    while left:
        row = sorted((i for i in left if mid[i] - mid[left[0]] <= 2), key=lambda i: B[i][1].start)
        left = [i for i in left if i not in row]
        k = np.flatnonzero([B[b][1].start - B[a][1].stop > most for a, b in zip(row, row[1:])]) + 1
        o += [np.isin(C, [i + 1 for i in part]) for part in np.split(np.array(row), k) if len(part) >= 3]
    return o


def fronted(full, post, open_, most=20):
    """השפה של אכסדרה ישרה גם בין העמודים. בתוכנית הרצפה מגיעה רק עד אמצע העמוד, ולכן הקורה שמעל העמודים בלטה
    ליד כל אחד מהם. most: הרווח הגדול ביותר בין שני עמודים, בתאים. מחזיר (השטח המקורה, הצד הפתוח).
    חצר שמוקפת עמודים: כל צד שלה הוא שורה בפני עצמה."""
    full, open_ = full.copy(), open_.copy()
    q, m = ni.label(open_, np.ones((3, 3)))
    for i in range(1, m + 1):
        here = post & (q == i)
        y, x = np.where(here)
        R = [[(t, r) for r in lines(here.T if t else here, most)] for t in (False, True)]
        band = np.zeros_like(full)
        cuts = []  # band: הקווים הישרים של כל השורות. עמוד בפינה שייך לשתי שורות
        for turned, P in R[0] + R[1] if R[0] and R[1] else [(bool(len(y) and np.ptp(y) > np.ptp(x)), None)]:
            F, G = (v.T if turned else v for v in (full, open_))
            P = (here.T if turned else here) if P is None else P
            C, n = ni.label(P, np.ones((3, 3)))  # F, G: מבטים על אותו זיכרון
            if n < 2:
                continue
            B = ni.find_objects(C)
            lo, hi = (int(round(np.median([getattr(b[0], k) for b in B]))) for k in ("start", "stop"))
            a, b = max(0, min(v[1].start for v in B) - most), max(v[1].stop for v in B) + most
            g = ni.binary_closing(np.pad(F[lo:hi], ((0, 0), (most, most))), np.ones((1, most + 1)))[:, most:-most]
            g[:, :a] = g[:, b:] = False
            new = g & ~F[lo:hi]
            F[lo:hi] |= new
            G[lo:hi] |= new
            side = np.zeros_like(F)
            side[np.s_[:lo] if F[max(0, lo - 4) : lo, a:b].mean() < F[hi : hi + 4, a:b].mean() else np.s_[hi:]] = True
            (band.T if turned else band)[lo:hi, min(v[1].start for v in B) : max(v[1].stop for v in B)] = True
            cuts.append((side & P).T if turned else side & P)  # side: הצד הפתוח. תא של עמוד שבולט לשם מהקו לא נושא קורה
        for c in cuts:
            full &= ~(c & ~band)
            open_ &= ~(c & ~band)
    return full, open_


def centres(S, cell=None):
    """עמודים עגולים וגושים מרובעים צרים (Scene.round), שהכיוון של הפאות שלהם לא נמדד מהסביבה: (שכבות של מספרי
    שורות לכל תא, טבלה). None כשאין.
    שורה: x, y של המרכז, הגבהים שביניהם זה נכון, חצי האורך וחצי הרוחב של גוש מרובע (0 בעמוד עגול), והכיוון של
    האורך (cos, sin). שורה 0 ריקה. עמוד, הכן שמתחתיו והקורה שמעליו חולקים תאים, ולכן יש כמה שכבות."""
    c = cell or S.res
    C = getattr(S, "cores", None)
    if not C:
        return None
    H, W = (int(round(n * S.res / c)) for n in S.n)
    L = [np.zeros((H, W), np.int32)]
    T = [(0, 0, 1e9, -1e9, 0, 0, 1, 0)]
    for x, y, r, z0, z1, side in C:
        b, e = zip(*((max(0, int((v - r) / c) - 1), min(n, int((v + r) / c) + 3)) for v, n in ((y, H), (x, W))))
        Y, X = np.mgrid[b[0] : e[0], b[1] : e[1]]
        X_, Y_ = (X + 0.5) * c - x, (Y + 0.5) * c - y
        h, w, a = side or (0.0, 0.0, 0.0)
        u, v = np.cos(a), np.sin(a)
        k = 0.5 * c - 0.1 * S.res
        m = (np.abs(X_ * u + Y_ * v) < h + k) & (np.abs(Y_ * u - X_ * v) < w + k) if side else np.hypot(X_, Y_) < r + c
        y_, x_ = Y[m], X[m]
        q = next((q for q in L if not q[y_, x_].any()), None)
        if q is None:
            q = np.zeros((H, W), np.int32)
            L.append(q)
        q[y_, x_] = len(T)
        T.append((x, y, z0, z1, h, w, u, v))
    return np.stack(L), np.array(T, np.float32)


class Scene:
    """מפות ברשת עדינה. x מזרחה, y דרומה, z למעלה, במטרים."""

    def __init__(self, w, h, res=0.0625, k=None):
        K = k or globals()["K"]
        self.res = res
        self.n = (int(round(h / res)), int(round(w / res)))
        self.lo = np.zeros((K, *self.n), np.float32)
        self.hi = np.zeros((K, *self.n), np.float32)
        self.mat = np.zeros((K, *self.n), np.uint8)
        self.src = np.zeros((K, *self.n), np.uint8)
        self.g = np.zeros(self.n, np.float32)
        self.gm = np.full(self.n, GROUND, np.uint8)
        self.cams = {}
        self.cores = []
        self.far = None
        self.gs = MOOD
        self.share = self.trust = None
        self.marks = []
        self.places = []  # מה שלחיצה עליו במודל מראה משפט מהדו"ח: מספרים (loci.pins) ומתקנים (features.mark)
        self.steps = None  # (x, y) של אמצע המדרגות האחרונות שנבנו
        # marks: (סוג, x, y, z) של דמויות, ולבעל חיים גם (לאן הוא פונה במעלות, האם הוא עז). figs: המקטעים שהן
        # תופסות, כדי שאפשר יהיה להחליף אותן בדמויות חלקות (figures). share: האחוז של קיר מוצע בכל עמודה
        # (from_report.load_plan), ועוד 1
        self.figs = []

    def clear(self, m, at):
        y, x = np.where(m)
        y, x = y + at[0], x + at[1]
        self.mat[:, y, x] = 0
        self.lo[:, y, x] = 0
        self.hi[:, y, x] = 0
        self.gm[y, x] = COURT

    def add(self, m, lo, hi, mat, src, at=(0, 0), fig=False):
        """מקטע חדש במקום הפנוי הראשון בכל עמודה. m: מסכה, at: פינה (שורה, עמודה). fig: חלק מדמות."""
        y, x = np.where(m)
        v = lambda q: q[y, x] if isinstance(q, np.ndarray) else np.full(len(y), q)
        lo, hi, mat, src = map(v, (lo, hi, mat, src))
        y, x = y + at[0], x + at[1]
        ok = (y >= 0) & (x >= 0) & (y < self.n[0]) & (x < self.n[1]) & (hi > lo)
        y, x, lo, hi, mat, src = (q[ok] for q in (y, x, lo, hi, mat, src))
        for k in range(len(self.mat)):
            f = self.mat[k, y, x] == 0
            a, b = y[f], x[f]
            self.lo[k, a, b], self.hi[k, a, b], self.mat[k, a, b], self.src[k, a, b] = lo[f], hi[f], mat[f], src[f]
            fig and self.figs.append((np.full(len(a), k), a, b))
            y, x, lo, hi, mat, src = (q[~f] for q in (y, x, lo, hi, mat, src))
            if not len(y):
                break

    def round(self, x, y, r, z0, z1, side=None):
        """עמוד עגול במרכז (x, y), מהגובה z0 עד z1. ברשת הוא בנוי ממדרגות, והתאורה צריכה לדעת מה המרכז שלו
        (centres). r: הרדיוס עם הבסיס והכותרת. side: גוש מרובע ולא עמוד עגול, (חצי האורך, חצי הרוחב, הזווית של
        האורך)."""
        self.cores.append((float(x), float(y), float(r), float(z0), float(z1), side))

    def lone(self, m, at, z0, z1, most=1.5):
        """רושם את הגושים במסכה m שעומדים לבדם ואינם ארוכים מ-most מטרים: עמוד מרובע, כן, קורה קצרה. הכיוון של
        קיר נמדד בחלון רחב מהם, ולכן הם יצאו מפוספסים.
        גוש שממלא את המלבן שסביבו מקבל פאות ישרות. גוש צר אחר, כמו עמוד שעומד באלכסון, מואר כמו עמוד עגול."""
        L, _ = ni.label(m, np.ones((3, 3)))
        for i, (a, b) in enumerate(ni.find_objects(L), 1):
            h, w = ((v.stop - v.start) * self.res for v in (a, b))
            flat = (L[a, b] == i).mean() > 0.9
            if max(h, w) <= (most if flat else min(most, 1.75)):
                self.round(
                    (at[1] + b.start) * self.res + w / 2,
                    (at[0] + a.start) * self.res + h / 2,
                    0.75 * max(h, w),
                    z0,
                    z1,
                    (w / 2, h / 2, 0.0) if flat else None,
                )

    def stamp(self, o, c, turn=0.0, free=None):
        """מעתיק לכאן סצנה ישרה o, כשהמרכז שלה בנקודה c (מטרים) אחרי סיבוב של turn מעלות נגד השעון. כל עמודה
        באה מהתא הקרוב, ולכן קיר ישר נשאר ישר. free: איפה מותר לבנות."""
        a = np.radians(turn)
        H, W = (n * o.res for n in o.n)
        r = np.hypot(H, W) / 2
        y0, x0 = (max(0, int((v - r) / self.res)) for v in (c[1], c[0]))
        y1, x1 = (min(n, int((v + r) / self.res) + 2) for n, v in zip(self.n, (c[1], c[0])))
        y, x = np.mgrid[y0:y1, x0:x1]
        dx, dy = (x + 0.5) * self.res - c[0], (y + 0.5) * self.res - c[1]
        i, j = (
            np.floor((dx * np.sin(a) + dy * np.cos(a) + H / 2) / o.res).astype(int),
            np.floor((dx * np.cos(a) - dy * np.sin(a) + W / 2) / o.res).astype(int),
        )
        ok = (i >= 0) & (j >= 0) & (i < o.n[0]) & (j < o.n[1])
        ok = ok if free is None else ok & free[y0:y1, x0:x1]
        i, j = i.clip(0, o.n[0] - 1), j.clip(0, o.n[1] - 1)
        F = np.zeros(o.mat.shape, bool)
        for q in o.figs:
            F[q] = True
        for k in range(len(o.mat)):
            m = ok & (o.mat[k][i, j] > 0)
            for e, fig in ((m & ~F[k][i, j], False), (m & F[k][i, j], True)):
                e.any() and self.add(e, o.lo[k][i, j], o.hi[k][i, j], o.mat[k][i, j], o.src[k][i, j], (y0, x0), fig)
        g = ok & (o.gm[i, j] != GROUND)
        self.gm[y0:y1, x0:x1][g] = o.gm[i, j][g]
        for n, x, y, z, *e in o.marks:
            u, v = x - W / 2, y - H / 2
            self.marks.append(
                (
                    n,
                    c[0] + u * np.cos(a) + v * np.sin(a),
                    c[1] - u * np.sin(a) + v * np.cos(a),
                    z,
                    *([e[0] - turn, *e[1:]] if e else []),
                )
            )
        for x, y, *e, side in getattr(o, "cores", ()):
            u, v = x - W / 2, y - H / 2
            self.round(
                c[0] + u * np.cos(a) + v * np.sin(a),
                c[1] - u * np.sin(a) + v * np.cos(a),
                *e,
                side and (*side[:2], side[2] - a),
            )


def exposed(S, U, at, top):
    """בדיקה עצמית: כמה מ"ר בתוך הבית מגיעים אליהם מבחוץ מעל הדלתות, בגובה המשקוף ובגובה המעקה. בבית שלם 0.
    חלונות נמצאים בגבהים אחרים, ואכסדרה פתוחה נספרת. U: שטח הבית, והפינה שלו at."""
    q = int(1.25 / S.res)
    a, b = (max(0, v - 4) for v in at)
    c = np.s_[a : max(0, at[0] + U.shape[0] + 4), b : max(0, at[1] + U.shape[1] + 4)]
    m = S.mat[(slice(None), *c)] > 0
    lo, hi = (v[(slice(None), *c)] for v in (S.lo, S.hi))
    core = np.zeros(m.shape[1:], bool)
    e = ni.binary_erosion(np.pad(U, 1), iterations=q)[1:-1, 1:-1]
    y, x = np.where(e)
    y, x = y + at[0] - a, x + at[1] - b
    ok = (y >= 0) & (x >= 0) & (y < core.shape[0]) & (x < core.shape[1])
    core[y[ok], x[ok]] = True
    out = []
    for z in (P["door_h"] + 0.1, top + 0.1):
        L, _ = ni.label(np.pad(~(m & (lo <= z) & (hi > z)).any(0), 1, constant_values=True))
        out.append((L == L[0, 0])[1:-1, 1:-1] & core)
    return round(float(np.any(out, 0).sum()) * S.res**2, 1)


def pillar(S, x, y, r, X, Y, at, top, stone, src=EXC):
    """עמוד עגול עם בסיס וכותרת, מהקרקע עד top. (x, y) ו-r בתאים ובמטרים, X ו-Y: התאים של הרשת העדינה, והפינה
    שלה at. src: המקור של החלק שליד הקרקע. הגובה הוא כלל."""
    q = np.hypot((X - x) * CELL, (Y - y) * CELL)
    S.round((at[1] + 0.5) * S.res + (x + 0.5) * CELL, (at[0] + 0.5) * S.res + (y + 0.5) * CELL, 1.3 * r, 0.0, top)
    S.add(q < r, 0.0, 0.6, stone, src, at)
    S.add(q < r, 0.6, top, stone, RULE, at)
    q = (q >= r) & (q < 1.3 * r)
    S.add(q, 0.0, max(0.3, 0.6 * r), stone, RULE, at)
    S.add(q, top - max(0.3, 1.1 * r), top, stone, RULE, at)


def house(
    S,
    wall,
    region,
    x0,
    y0,
    court_xy=None,
    known=None,
    floors=1,
    seed=0,
    stairs=True,
    upper=0,
    roof="plaster",
    low=None,
    crisp=False,
    high=1,
    corbel=False,
    stucco=False,
    yard=None,
    beside="",
    hall=None,
    halves=None,
    arches=(),
    cells=None,
):
    """מוסיף בית. wall, region ברשת 0.25 מ'. known: תאי קיר שנחפרו (None = כולם). court_xy: מטרים בתוך הבית.
    low: תאי גדר של חצר, גובהם 2.2 מ' ואין מעליהם גג. upper: כמה חדרים בקומה עליונה, או מסכת תאים של חדרים כאלה.
    crisp: הקירות רצופים ומדויקים, ולכן לא סוגרים פרצות בקו המתאר (הסגירה מעגלת פינות פנימיות).
    high: גובה קומה ביחידות של חדר רגיל. חדר עם קשת בחורן: 2. זה כלל של בתים, ובמבנה שיש לו hall הוא לא חל.
    stairs: True, או המקור שיסומן במדרגות (TEXT כשהדו"ח מזכיר אותן). corbel: מדרגות של לוחות אבן שבולטים
    מהקיר. stucco: הקירות מטויחים, ואז גם העמודים, ולא רק המשקופים חשופים.
    yard: תאי חצר. במבנה גדול יכולות להיות כמה חצרות, וכל חלל שרובו חצר נשאר בלי גג. אין כזה: החלל שיש בו הכי
    הרבה חצר, אם היא 2.5 מ"ר לפחות.
    beside: הצד שבו החצר, כשהדו"ח אומר שהיא מחוץ לבית. אז המדרגות נשענות מבחוץ על הקיר שפונה אליה.
    hall: (church.hall, סוג הגג, המקור שלו). האולם של כנסייה גבוה מהחדרים שלידו, ויש לו גג משלו.
    cells: החלוקה לחדרים, כמו ב-Plan.
    halves: מפה של חדרים שמחולקים לקומות נמוכות כש-high גדול מ-1 (match.halves). arches: [(רצועה, ציר, מקור)]
    של קשתות שנושאות תקרה (match.arch)."""
    pad = 4
    high = 1 if hall else high
    dug = None if known is None else np.pad(known, pad)
    wall_ = (wall,)
    wall = np.pad(wall, pad)
    region = np.pad(region, pad)
    known = wall if known is None else np.pad(known, pad) & wall
    full = (
        wall | region
        if crisp
        else ni.binary_fill_holes(ni.binary_closing(np.pad(wall | region, 8), iterations=5)[8:-8, 8:-8])
    )
    post, front, columns = porch(wall, full, known)
    full, front = fronted(full, post, front) if columns else (full, front)
    wall, known = wall & ~post, known & ~post
    dug = None if dug is None else dug & ~post
    mend = ni.binary_closing(np.pad(wall, 3), np.ones((3, 3)))[3:-3, 3:-3] & full & ~wall & ~post
    wall = wall | mend
    L = rooms(wall, full) if cells is None else carry(np.pad(cells, pad, constant_values=-1), full & ~wall)
    court = 0
    seams = []  # mend: פרצה של עד חצי מטר היא מקום שבו הציור דק. סוגרים אותה, והמקור הוא כלל
    for i in np.unique(L)[1:]:
        m = L == i
        o = ni.binary_opening(m, iterations=2) | ni.binary_opening(m, np.ones((5, 5)))
        L[m & ~ni.binary_dilation(o, iterations=1)] = 0
    ids = [i for i in np.unique(L) if i]
    if not ids:  # אף חלל לא סגור, ולכן אין מה לקרות. מה שנמצא נשאר קיר נמוך ולא נעלם
        a = wall_[0]
        e = a if dug is None else a & dug[pad:-pad, pad:-pad]
        o = remains(S, e, x0, y0)
        (a & ~e).any() and remains(S, a & ~e, x0, y0, src=MODEL)
        return dict(o, rooms=0)
    if court_xy is not None:
        court = int(
            L[min(L.shape[0] - 1, int(court_xy[1] / CELL) + pad), min(L.shape[1] - 1, int(court_xy[0] / CELL) + pad)]
        )
    open_ = []
    if yard is not None:
        q = np.pad(yard, pad)
        most = max(ids, key=lambda i: q[L == i].sum())
        more = [i for i in ids if q[L == i].mean() > 0.5] or [most] * bool(q[L == most].sum() >= 40)
        court = court or max(more, key=lambda i: (L == i).sum(), default=0)
        open_ = [L == i for i in {court, *more} - {0}]
        for m in open_:
            L[m] = court
        ids = [i for i in ids if i == court or i not in more]
    dig = dug is not None and dug.any()
    dr, street = doors(wall, full, L, court, dug, seams)
    f = int(round(CELL / S.res))
    at = (int(round(y0 / S.res)) - pad * f, int(round(x0 / S.res)) - pad * f)
    go, hole, seen = spans(np.kron(wall, np.ones((f, f), bool)), seams, S.res)
    bar = go.reshape(wall.shape[0], f, wall.shape[1], f).mean((1, 3)) >= 0.5
    slant = slanted(wall) if crisp else None
    trace = (lambda m, f, eps=0.3: outline(m, f, eps, slant)) if crisp else poly
    U = trace(full | bar, f, 0.4)
    Q = {
        i: trace((L == i) & ~bar, f) & U for i in ids
    }  # bar: הפתח נסגר לפני שמחשבים את המצולעים. בלי זה החדר גולש לתוכו, הקיר שלידו נעשה דק, ומעליו נשאר חור
    if len(open_) > 1:
        Q[court] = np.any([trace(m & ~bar, f) for m in open_], 0) & U  # כל חצר היא מצולע משלה
    inner = np.any(list(Q.values()), 0)
    W = U & ~inner
    if dig:  # קיר שנחפר נשאר גם במקום שבו החלקת הקווים מחקה אותו
        big = lambda m: np.kron(m, np.ones((f, f), bool))
        DUG = big(known)
        miss = big(known & (W.reshape(W.shape[0] // f, f, W.shape[1] // f, f).mean((1, 3)) < 0.5))
        U = U | miss
        Q = {i: q & ~miss for i, q in Q.items()}
        inner = inner & ~miss
        W = W | miss
    if columns:
        N = lambda m: ni.distance_transform_edt(~np.kron(m, np.ones((f, f), bool))) * S.res
        front = U & (N(front) < N(wall)) & (N(front) < 0.5)
        W = W & ~front
        inner = inner | front
        beam = front & (ni.distance_transform_edt(np.pad(U, 1))[1:-1, 1:-1] * S.res < 0.6)
    solid = np.kron(wall, np.ones((f, f), bool))
    void = (
        W
        & (ni.distance_transform_edt(~solid) * S.res > 0.3)
        & (ni.distance_transform_edt(np.pad(U, 1))[1:-1, 1:-1] * S.res > 0.75)
    )
    q, n = ni.label(void)
    void &= (np.bincount(q.ravel(), minlength=n + 1) * S.res**2 >= 0.5)[q]
    void = ni.binary_dilation(void, np.ones((3, 3)), iterations=int(np.ceil(0.3 / S.res))) & W & ~solid
    inner = inner | void
    W = (
        W & ~void
    )  # מעבר צר או תא קטן, שלא נספר כחדר: חלל מתחת לגג, ולא גוש אבן. מזהים אותו לפי הליבה שלו, והוא מגיע עד הקיר עצמו
    e = (go | ni.binary_closing(np.pad(W, 3), np.ones((3, 3)))[3:-3, 3:-3] & U & (~front if columns else True)) & ~W
    U = U | e
    W = W | e
    inner = inner & ~e
    Q = {i: q & ~e for i, q in Q.items()}
    Y, X = np.mgrid[: W.shape[0], : W.shape[1]] / f - 0.5
    C = Q[court] if court else np.zeros_like(U)
    legs = []
    if hall and court:  # עמודי הסטיו שבחצר של כנסייה עומדים לבדם: עמודים עגולים, ולא קטעי קיר
        import gate

        walk, row = gate.porticoes(wall, L == court)
        N, n = ni.label(gate.posts(wall), np.ones((3, 3)))
        N[~np.isin(N, np.unique(N[ni.binary_dilation(row)]))] = 0
        legs = [
            (
                (b[0].start + b[0].stop - 1) / 2,
                (b[1].start + b[1].stop - 1) / 2,
                float(np.clip(np.sqrt((N[b] == i).sum() / np.pi) * CELL / 1.3, 0.18, 0.45)),
            )
            for i, b in enumerate(ni.find_objects(N), 1)
            if b
        ]
        row = row | (N > 0)
        walk, row, q = (np.kron(m, np.ones((f, f), bool)) for m in (walk, row, N > 0))
        W = W & ~q
        C = C | q & U
    D = hole
    cut = np.zeros_like(W)
    for y, x, a, w, s_ in dr + street:
        if s_ == EXC and (y, x) in seen:
            continue  # hole כבר פתח אותה בצורה המדויקת שלה
        u, v = np.cos(a), np.sin(a)
        dx, dy = (X - x) * CELL, (Y - y) * CELL
        one = (np.abs(dx * u + dy * v) < w / 2) & (np.abs(-dx * v + dy * u) < 0.75)
        one = one & ~DUG if dig and s_ == EXC else one
        D |= one  # פתח שנראה בתוכנית לא אוכל מהקירות שלידו
        if s_ == RULE:
            cut |= one
    D &= W
    near = lambda m: ni.distance_transform_edt(~np.kron(np.pad(m, pad), np.ones((f, f), bool)))
    LOW = np.zeros_like(W) if low is None else W & (near(low) < near(wall_[0] & ~low))
    h1 = (P["room_h"] + P["slab"]) * high
    top = floors * h1
    new = wall & ~known & ~mend
    KN = (
        (DUG | (ni.distance_transform_edt(~DUG) <= 1.01) & ~big(new | mend))
        if dig
        else up(ni.binary_dilation(known, iterations=2), f, 0.5)
    )
    src = np.where(
        KN,
        EXC,
        np.where(ni.distance_transform_edt(~big(new)) <= ni.distance_transform_edt(~DUG), MODEL, RULE)
        if dig
        else RULE
        if known is wall
        else MODEL,
    ).astype(np.uint8)
    rim = ni.distance_transform_edt(np.pad(U & ~LOW, 1))[1:-1, 1:-1] * S.res < 0.45
    cw = ni.binary_dilation(C, iterations=int(0.45 / S.res)) & ~C
    tall = np.where(LOW, 2.2, top + np.where(rim, P["parapet"], np.where(cw, 0.25, 0))).astype(np.float32)
    src[LOW] = RULE
    rim = rim | LOW
    solid = W & ~D
    # מה שנחפר הוא קו הקיר. הגובה שלו הוא כלל, ולכן רק 0.6 המטרים התחתונים מסומנים במקור של הקיר
    edge = rim | cw
    over = D & edge & ~LOW
    bear = (
        ni.binary_dilation(over, iterations=2) & solid & edge & ~LOW
    )  # bear: המשקוף הוא אבן אחת, והקצוות שלה נשענים על הקיר משני צדי הפתח
    S.add(solid, 0.0, 0.6, np.where(LOW, RUBBLE, WALL).astype(np.uint8), src, at)
    S.add(bear, 0.6, P["door_h"], WALL, RULE, at)
    S.add(
        solid & ~bear,
        0.6,
        tall,
        np.where(LOW, RUBBLE, np.where(rim | cw, WALL, EARTH if roof == "earth" else ROOF)).astype(np.uint8),
        RULE,
        at,
    )
    S.lone(W, at, 0.0, top)
    if dig:
        S.add(D & cut & DUG, 0.0, 0.25, WALL, EXC, at)  # פתח של הכלל בקיר שנחפר: מה שנמצא נשאר, כסף מתחת לפתח
    cap = EARTH if roof == "earth" else ROOF
    S.add(over | bear, P["door_h"], P["door_h"] + 0.4, LINTEL, RULE, at)
    S.add(over | bear, P["door_h"] + 0.4, tall, WALL, RULE, at)
    S.add(D & ~edge, P["door_h"], top - 0.05, LINTEL, RULE, at)
    S.add(D & ~edge, top - 0.05, tall, cap, RULE, at)
    up_ = np.full(W.shape, top, np.float32)
    if roof == "vault":  # קמרון חבית: קשת לרוחב הצד הקצר של כל חדר. הצורה מבחוץ היא השערה
        for i in ids:
            if i != court:
                d = ni.distance_transform_edt(Q[i]) * S.res
                h = d.max()
                up_ = np.where(
                    Q[i], top + 0.45 * h * np.sqrt(np.clip(1 - (1 - np.minimum(d / max(h, 0.1), 1)) ** 2, 0, 1)), up_
                ).astype(np.float32)
    hid = max(ids, key=lambda i: (np.pad(hall[0]["mask"], pad) & (L == i)).sum()) if hall else 0
    HALL = Q[hid] if hid and hid != court else np.zeros_like(C)
    did = (hall[0].get("disc") or {}).get("id", 0) if hall else 0
    DISC = Q[did] if did in Q and did not in (hid, court) else np.zeros_like(C)  # DISC: העיגול של כנסייה עגולה
    # עמוד הוא אבן חלקה: עם המרקם של קיר הוא נראה בנוי מלבנים. בחורן האבן החשופה היא בזלת כהה, והעמודים יצאו
    # שחורים ליד קירות מטויחים
    stone = WALL if stucco else LINTEL
    if columns:
        # העמודים במקום שבו נמצאו, קורה מעליהם, והשאר פתוח
        for y, x, r in columns:
            pillar(S, x, y, r, X, Y, at, top - 0.5, stone)
        S.add(beam, top - 0.5, top, LINTEL, RULE, at)
        S.add(beam, top, top + P["parapet"], WALL, RULE, at)
        inner = inner & ~beam
    S.add(inner & ~C & ~HALL & ~DISC, top - P["slab"], up_, cap, RULE, at)
    y, x = np.where(C)
    y, x = y + at[0], x + at[1]
    ok = (y >= 0) & (x >= 0) & (y < S.n[0]) & (x < S.n[1])
    S.gm[y[ok], x[ok]] = COURT
    if hall and court:  # בחצר של כנסייה: גג מעל השטח שבין שורת עמודים לקיר. שורה בלי גג נראית כמו חורבה
        for y, x, r in legs:
            pillar(S, x, y, r, X, Y, at, top - 0.5, stone, int(src[int((y + 0.5) * f), int((x + 0.5) * f)]))
        walk, row = walk & C, row & C
        S.add(walk & ~row, top - P["slab"], top, cap, RULE, at)
        S.add(row, top - 0.5, top, LINTEL, RULE, at)
        S.add(row, top, top + 0.25, WALL, RULE, at)
    ri = [i for i in ids if i != court and not (HALL.any() and i == hid) and not (DISC.any() and i == did)]
    r = np.random.default_rng(seed)
    pick = upper if isinstance(upper, np.ndarray) else None
    upper = int(pick.any()) if pick is not None else upper
    if upper and ri:  # קומה עליונה: כמה חדרים כאלה תועדו ידוע, אילו מהם בתוכנית לא ידוע
        ok = [i for i in ri if carries(L == i, wall)] or ri
        a = ok[int(r.integers(len(ok)))]
        ca = np.array(ni.center_of_mass(L == a))
        sel = sorted(ok, key=lambda i: np.hypot(*(np.array(ni.center_of_mass(L == i)) - ca)))[:upper]
        sel = sel if pick is None else [i for i in ri if np.pad(pick, pad)[L == i].mean() > 0.5]
        upper = len(sel)
    if upper and ri:
        V = np.any([Q[i] for i in sel], 0)
        q = int(1.2 / S.res)
        V = ni.binary_closing(np.pad(V, q), np.ones((3, 3)), iterations=q)[q:-q, q:-q] & U & ~C
        e = flush(V, W & ~LOW, ~U | C, 0.85 if crisp else 0.6, S.res)
        t2 = top + h1
        shell = e & ~ni.binary_erosion(V, iterations=2)
        S.add(shell, tall, t2 + P["parapet"], WALL, RULE, at)
        S.add(e & ~shell, t2 - P["slab"], t2, cap, RULE, at)
        q = V & ~shell & ~np.any([Q[i] for i in sel], 0)
        S.add(q & ~D, tall, t2 - P["slab"], WALL, RULE, at)
        S.add(q & D, np.maximum(tall, top + P["door_h"]), t2 - P["slab"], WALL, RULE, at)
        [slits(S, shell, e, C, at, t2 - i * h1 / high, r) for i in range(high)]
    base = lambda i: [k * h1 for k in range(floors)] + [top] * bool(upper and ri and i in sel)
    split = set()  # הרצפות של חדר i
    if high > 1:
        G = np.pad(np.zeros_like(wall_[0], np.uint8) if halves is None else halves, pad)
        for i in ri:
            s_ = int(np.bincount(G[L == i]).argmax())
            s_ and split.add(i)
            for z in base(i) if s_ else ():
                [
                    S.add(Q[i] & inner, z + k * h1 / high - P["slab"], z + k * h1 / high, cap, s_, at)
                    for k in range(1, high)
                ]
        for m, ax, s_ in arches:
            m = np.pad(m, pad)
            i = int(np.bincount(L[m & (L > 0)]).argmax()) if (m & (L > 0)).any() else 0
            for z in base(i) if i in ri else ():
                span(S, np.kron(m, np.ones((f, f), bool)) & Q[i] & inner, ax, z, h1 - P["slab"], at, s_)
    if HALL.any():
        import church

        crown = church.raised(S, hall[0], HALL, W & ~LOW, ~U | C, tall, at, pad, f, cap, hall[1], hall[2], seed, top)
        crown = (
            max(
                crown,
                church.rotunda(
                    S, hall[0]["disc"], DISC, W & ~LOW, tall, at, pad, f, C | HALL, seed, hall[0].get("eye", False)
                ),
            )
            if DISC.any()
            else crown
        )  # גם העיגול
    if columns:
        street = [ni.center_of_mass(post), *street]
    info = dict(
        columns=len(columns),
        exposed=exposed(S, U, at, top),
        gates=[(float(x0 + (x + 0.5 - pad) * CELL), float(y0 + (y + 0.5 - pad) * CELL)) for y, x, *_ in street],
        peak=round(max(top + (h1 if upper and ri else 0) + P["parapet"], crown if HALL.any() else 0), 2),
        hall=hall[1] if HALL.any() else None,
        dome=bool(HALL.any() and hall[0].get("dome") and hall[0]["nave"]),
        round=bool(DISC.any()),
        front=church.facade(hall[0]) if HALL.any() else None,
        upper=int(upper),
        rooms=len(ids) - bool(court),
        court=bool(court),
        chambers=sum((high if i in split else 1) * len(base(i)) for i in ri) + bool(HALL.any()),
        doors_plan=sum(d[4] == EXC for d in dr + street if len(d) > 4),
        doors_rule=sum(d[4] == RULE for d in dr + street if len(d) > 4),
        top=round(top, 2),
    )
    slits(
        S,
        solid & ~LOW & ~ni.binary_dilation(bear, iterations=4),
        U,
        C,
        at,
        top,
        r,
        ni.binary_dilation(front, iterations=4) if columns else None,
    )
    if stairs and (court or beside):  # קודם במקום שבו המדרגות לא חוסמות פתח. אין כזה: גם מול פתח
        T = lambda c, at, *no: any(
            stair(S, c, at, f, top, r, q, corbel, MOOD if stairs is True else stairs, h1 / high) for q in no
        )
        if court:
            info["stairs"] = T(L == court, at, LOW | D, LOW)
        else:
            q = 16
            g = np.pad(full, q)
            more = lambda m: np.pad(m, q * f)
            far = ~ni.binary_dilation(more(U), iterations=3)
            info["stairs"] = T(side(g, beside, q), (at[0] - q * f, at[1] - q * f), more(LOW | D) | far, more(LOW) | far)
    return info


def span(S, m, ax, z, h, at, src, crown=0.45):
    """קשת אבן שנושאת תקרה. m: הרצועה שלה ברשת העדינה, ax: הציר שלאורכו היא נמתחת מקיר לקיר, z: הרצפה, h: גובה החלל."""
    if not m.any():
        return
    u = np.indices(m.shape)[ax] * S.res
    a, b = u[m].min(), u[m].max() + S.res
    r = (b - a) / 2
    rise = min(r, h - crown - 0.6)
    lo = z + h - crown - rise * (1 - np.sqrt(np.clip(1 - ((u + S.res / 2 - (a + b) / 2) / r) ** 2, 0, 1)))
    S.add(m, lo.astype(np.float32), z + h, WALL, src, at)


def side(full, d, n=16):
    """רצועה של n תאים צמודה לבניין מבחוץ, בצד d ('W', 'NE')."""
    s = lambda a: (
        (np.arange(len(a))[:, None] < a.argmax(0)) & (np.arange(len(a))[:, None] >= a.argmax(0) - n) & a.any(0)
    )
    return (
        np.any(
            [
                dict(
                    N=lambda: s(full),
                    S=lambda: s(full[::-1])[::-1],
                    W=lambda: s(full.T).T,
                    E=lambda: s(full[:, ::-1].T).T[:, ::-1],
                )[k]()
                for k in d
            ],
            0,
        )
        & ~full
    )


def carries(m, w):
    """האם על החדר m אפשר להעמיד קומה: הוא קרוב למלבן (השטח שלו חלקי המלבן הקטן ביותר שמכיל אותו), וקירות (w)
    מקיפים אותו."""
    y, x = np.where(m)
    p = np.c_[x, y]
    A = [np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) for t in np.radians(range(0, 90, 5))]
    r = ni.binary_dilation(m) & ~m
    return len(p) > 0.6 * min(float((np.ptp(p @ R, 0) + 1).prod()) for R in A) and (r & w).sum() > 0.78 * r.sum()


def flush(V, W, out, thick, res):
    """הקירות של קומה עליונה מעל חדרים V: בעובי thick, ועד הפאה החיצונית של הקיר שמתחתיהם (W) גם כשהוא עבה
    יותר. אחרת נשאר מדף צר לאורך הקיר ופינה קטומה."""
    n = lambda m: int(round(m / res))
    e = ni.maximum_filter(V, 2 * n(thick) - 1) & ~out
    K = n(1.0)

    def far(m, free, a, k):
        """כמה תאים פנויים צריך לעבור בכיוון אחד עד המסכה."""
        D = np.full(m.shape, 2 * K)
        for i in range(1, K + 1):
            m = np.roll(m, k, a) & free
            D[m & (D > K)] = i
        return D

    for _ in range(2):  # בסיבוב השני נסגרות הפינות
        f = W & ~out & ~e
        e = e | f & np.any([far(e, f, a, k) + far(out, f, a, -k) <= K + 1 for a in (0, 1) for k in (1, -1)], 0)
    return e


def remains(S, wall, x0, y0, h=0.5, src=EXC):
    """מה שנחפר, כפי שנחפר: קירות נמוכים בלי שום השלמה. הגובה שנשמר לא נקרא מהתוכנית, ולכן הוא אחיד."""
    f = int(round(CELL / S.res))
    W = up(np.pad(wall, 2), f, 0.5)
    S.add(W, 0.0, h, WALL, src, (int(round(y0 / S.res)) - 2 * f, int(round(x0 / S.res)) - 2 * f))
    return dict(peak=h, top=h)


def slits(S, W, U, C, at, top, r, off=None):
    """חלונות חריץ בחלק העליון של הקיר החיצוני, כל 3.5 מ' בערך, ולא בפינות. חותך את מקטע הקיר העליון לשניים.
    off: מקום בלי חלונות, כמו הקצה של אכסדרה: שם נשאר חצי חלון."""
    e = U & ~ni.binary_erosion(U, iterations=2)
    y, x = np.where(e & W)
    if not len(y):
        return
    H = ni.gaussian_filter(U.astype(np.float32), 0.75 / S.res)
    k = (H[y, x] > 0.5) & (H[y, x] < 0.66)
    y, x = (y[k], x[k]) if k.any() else (y, x)
    pick = []
    o = r.permutation(len(y))  # על קיר ישר בערך חצי מהסביבה היא בפנים, בפינה רק רבע
    for i in o:
        if all((y[i] - a) ** 2 + (x[i] - b) ** 2 > (3.2 / S.res) ** 2 for a, b in pick):
            pick.append((y[i], x[i]))
    m = np.zeros_like(W)
    n = int(0.55 / S.res)
    w = int(P["slit"][0] / S.res / 2)
    gy, gx = np.gradient(H)
    for a, b in pick:
        if off is not None and off[a, b]:
            continue
        g = np.array([gy[a, b], gx[a, b]])
        g /= np.hypot(*g) + 1e-9
        t = np.arange(-2, n)
        s = np.arange(-w, w + 1)
        q = (
            (
                np.array([a, b])[:, None, None]
                + g[:, None, None] * t[None, :, None]
                + np.array([-g[1], g[0]])[:, None, None] * s[None, None, :]
            )
            .round()
            .astype(int)
        )
        ok = (q[0] >= 0) & (q[1] >= 0) & (q[0] < m.shape[0]) & (q[1] < m.shape[1])
        m[q[0][ok], q[1][ok]] = True
    carve(S, ni.binary_closing(m) & W, at, top - 0.95, P["slit"][1])


def carve(S, m, at, z, high):
    """פותח בקיר חור מגובה z עד z + high, ומשאיר את הקיר שמתחתיו ומעליו. קיר שבנוי מקטע מעל קטע, כמו במעבר בין
    קומות, נפתח בכולם. מקום שאין בו קיר לכל גובה החור נשאר כמו שהוא. מחזיר את התאים שנפתחו."""
    y, x = np.where(m)
    y, x = y + at[0], x + at[1]
    ok = (y >= 0) & (x >= 0) & (y < S.n[0]) & (x < S.n[1])
    y, x = y[ok], x[ok]
    t = z + high
    cover = lambda: (
        (S.mat[:, y, x] == WALL) * (np.minimum(S.hi[:, y, x], t) - np.maximum(S.lo[:, y, x], z)).clip(0)
    ).sum(0)
    ok = cover() > high - 0.02
    y, x = y[ok], x[ok]
    for k in range(len(S.mat)):
        w = S.mat[k, y, x] == WALL
        lo, hi, src = S.lo[k, y, x], S.hi[k, y, x], S.src[k, y, x]
        w &= (lo < t) & (hi > z)
        under, over = w & (lo < z), w & (hi > t)
        a, b = y[under], x[under]
        S.hi[k, a, b] = z
        a, b = y[w & over & ~under], x[w & over & ~under]
        S.lo[k, a, b] = t
        a, b = y[w & ~over & ~under], x[w & ~over & ~under]
        S.mat[k, a, b] = S.src[k, a, b] = 0
        S.lo[k, a, b] = S.hi[k, a, b] = 0
        both = under & over
        if both.any():
            q = np.zeros(S.n, bool)
            q[y[both], x[both]] = True
            h = np.zeros(S.n, np.float32)
            h[y[both], x[both]] = hi[both]
            c = np.zeros(S.n, np.uint8)
            c[y[both], x[both]] = src[both]
            S.add(q, t, h, WALL, c)  # הקיר שמעל החלון שומר על המקור שלו
    q = np.zeros(S.n, bool)
    q[y, x] = True
    return q


def stair(S, c, at, f, top, r, low=None, corbel=False, src=MOOD, level=None):
    """מדרגות צמודות לקיר של הבית בצד החצר, ולא לגדר נמוכה (low), עד המפלס (level) הגבוה ביותר שאפשר להגיע
    אליו בשיפוע של עד 52 מעלות. הראש בפינה פנימית אם יש כזאת.
    כשיש קיר מעל הראש, כלומר מתחת לגג או לפני קומה עליונה, נפתחת בו דלת. corbel: כל מדרגה היא לוח שבולט מהקיר,
    ומתחתיו ריק."""
    y, x = np.where(ni.binary_erosion(c, iterations=1))
    p = np.c_[x, y] * CELL
    best = None
    B = 0.25
    if len(p) < 40:
        return False
    for t in np.radians(range(0, 180, 3)):
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        e = np.ptp(p @ R, 0)
        if best is None or e.prod() < best[0]:
            best = (e.prod(), R)
    m = np.kron(c, np.ones((f, f), bool))
    _, near = ni.distance_transform_edt(m, return_indices=True)
    fence = np.zeros_like(m) if low is None else ni.binary_dilation(low, iterations=2)[tuple(near)]
    Y, X = np.mgrid[: m.shape[0], : m.shape[1]] * S.res
    level = level or top
    o = []
    for J in (np.eye(2), np.array([[0, 1], [1, 0]])):
        for g in (1, -1):
            R = best[1] @ J
            u = X * R[0, 0] + Y * R[1, 0]
            v = g * (X * R[0, 1] + Y * R[1, 1])
            u = u - u[m].min()
            k = (u / B).astype(int)
            N = int(k[m].max()) + 1
            v0 = np.full(N, np.inf)
            np.minimum.at(v0, k[m], v[m])
            k = k.clip(0, N - 1)
            strip = m & (u >= 0) & (v < v0[k] + 0.3)
            bad = np.bincount(k[strip & fence], minlength=N) > 0.5 * np.bincount(k[strip], minlength=N)
            v0 = ni.median_filter(v0, 3, mode="nearest")
            i = 0  # v0: איפה הקיר מתחיל בכל רבע מטר לאורך הצד
            while i < N:
                j = i + 1
                while j < N and not bad[i] and not bad[j] and abs(v0[j] - v0[j - 1]) < 0.3:
                    j += 1
                long = (j - i) * B - 0.3
                end = min(top, max(level * int(long * 1.28 / level + 0.05), min(2.0, long * 1.28)))
                run = min(long, end * 1.23)
                if not bad[i] and long >= 2.0:
                    up_ = [i > 0 and v0[i - 1] > v0[i] + 0.3, j < N and v0[j] > v0[j - 1] + 0.3]
                    o.append((end, long, run, r.random(), i * B + 0.15, j * B - 0.15, up_, u, v, v0, k))
                i = j
    if not o:
        return False
    end, _, run, q, a, b, up_, u, v, v0, k = max(o, key=lambda w: w[:4])
    back = up_[0] > up_[1] or (up_[0] == up_[1] and q < 0.5)
    w = (a + run - u if up_[0] else b - u) if back else (u - (b - run) if up_[1] else u - a)
    n = max(1, int(round(end / 0.22)))
    s = m & (w > 0) & (w < run) & (v < v0[k] + P["stairs"]) & (v >= v0[k] - 0.3)
    if not s.any():
        return False
    h = (np.floor(w / run * n) + 1).clip(1, n).astype(np.float32) * end / n
    S.add(s, np.maximum(h - 0.24, 0) if corbel else 0.0, h, LINTEL if corbel else WALL, src, at)
    y, x = (v.mean() + 0.5 for v in np.where(s))
    S.steps = ((x + at[1]) * S.res, (y + at[0]) * S.res)
    q = ~m & (w > run - 0.95) & (w < run - 0.1) & (v < v0[k] + 0.1) & (v > v0[k] - 1.0)
    H = P["door_h"]
    c = carve(S, q, at, end, H + 0.3)
    if c.any():
        S.add(c, end + H, end + H + 0.3, LINTEL, RULE)
        y, x = np.where(q & (v < v0[k] - 0.2) & (v > v0[k] - 0.46))
        d = np.zeros_like(c)
        y, x = y + at[0], x + at[1]
        ok = (y >= 0) & (x >= 0) & (y < S.n[0]) & (x < S.n[1])
        d[y[ok], x[ok]] = True
        S.add(d & c, end, end + H, WOOD, RULE)  # משקוף ודלת עץ
    return True


def shivta(uid):
    z = np.load(UNITS / f"{uid:03d}.npz")
    L = [r for r in json.loads((UNITS / "link.json").read_text(encoding="utf-8")) if r["plan_id"] == uid]
    M = json.loads((UNITS / "meta.json").read_text(encoding="utf-8"))[uid]
    return z["wall"], z["region"] | z["wall"], (L[0]["courts_m"][0] if L and L[0].get("courts_m") else None), M


def tree(S, x, y, h, rad, r, mat=LEAF, z=0.0):
    """כתר כמה כדורים, וגזע."""
    n = int((rad + 1) / S.res)
    Y, X = np.mgrid[-n : n + 1, -n : n + 1] * S.res
    lo = np.full(X.shape, 99.0, np.float32)
    hi = np.full(X.shape, -99.0, np.float32)
    for _ in range(7):
        a, b, c = r.normal(0, rad * 0.4, 2).tolist() + [h - rad * 0.8 + r.normal(0, rad * 0.25)]
        q = rad * r.uniform(0.45, 0.7)
        d = q * q - (X - a) ** 2 - (Y - b) ** 2
        e = np.sqrt(d.clip(0))
        k = d > 0
        lo[k] = np.minimum(lo, c - e)[k]
        hi[k] = np.maximum(hi, c + e)[k]
    at = (int(y / S.res) - n, int(x / S.res) - n)
    S.add(hi > lo, lo + z, hi + z, mat, MOOD, at)
    S.add(X**2 + Y**2 < 0.16**2, z, z + h - rad, TRUNK, MOOD, at)


def ground(S, x, y):
    """גובה הקרקע בנקודה. מחוץ לסצנה: לפי הטבעת העדינה ביותר שהנקודה בתוכה (terrain.rings), ובלי טבעות, לפי
    הקצה הקרוב."""
    i, j = int(np.floor(y / S.res)), int(np.floor(x / S.res))
    if not (0 <= i < S.n[0] and 0 <= j < S.n[1]):
        for q in S.far or ():
            a, b = (int(np.floor((v - q["at"]) / q["res"])) for v in (y, x))
            n = len(q["base"])
            if 0 <= a < n and 0 <= b < n:
                return float(q["base"][a, b])
    return float(S.g[min(max(i, 0), S.n[0] - 1), min(max(j, 0), S.n[1] - 1)])


def grounds(S, x, y):
    """גובה הקרקע בהרבה נקודות יחד, כמו ground."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = S.g[(y / S.res).astype(int).clip(0, S.n[0] - 1), (x / S.res).astype(int).clip(0, S.n[1] - 1)].astype(float)
    left = ~((x >= 0) & (y >= 0) & (x < S.n[1] * S.res) & (y < S.n[0] * S.res))
    for q in S.far or ():
        i, j, n = (
            np.floor((y - q["at"]) / q["res"]).astype(int),
            np.floor((x - q["at"]) / q["res"]).astype(int),
            len(q["base"]),
        )
        k = left & (i >= 0) & (j >= 0) & (i < n) & (j < n)
        o[k] = q["base"][i[k], j[k]]
        left = left & ~k
    return o


def rect(S, c, L, W, ang):
    """רשת מקומית: (u לאורך, v לרוחב) במטרים סביב c, רק בחלון שצריך. מחזיר u, v, פינה."""
    n = int((np.hypot(L, W) / 2 + 1) / S.res)
    at = (int(c[1] / S.res) - n, int(c[0] / S.res) - n)
    Y, X = np.mgrid[-n : n + 1, -n : n + 1] * S.res
    a = np.radians(ang)
    return X * np.cos(a) + Y * np.sin(a), -X * np.sin(a) + Y * np.cos(a), at


def church(S, c, L, W, ang, cols=6, nave=0.46, h=(5.2, 8.6), seed=0):
    """בזיליקה: אולם גבוה עם גג עץ דו-שיפועי וחלונות עליונים, ושתי סיטראות נמוכות. המידות מהמקור; הגובה והגג
    הם השערה מקובלת לבזיליקות."""
    u, v, at = rect(S, c, L, W, ang)
    box = (np.abs(u) < L / 2) & (np.abs(v) < W / 2)
    n = W * nave / 2
    mid = box & (np.abs(v) < n + 0.35)
    S.clear(box, at)
    wall = box & ((np.abs(u) > L / 2 - 0.7) | (np.abs(v) > W / 2 - 0.7))
    d = box & (u < -L / 2 + 0.7) & ((np.abs(v) < 0.9) | (np.abs(np.abs(v) - W * 0.36) < 0.55))
    ha, hn = h
    S.add(wall & ~d, 0.0, 0.6, WALL, EXC, at)
    S.add(wall & ~d & ~mid, 0.6, ha - 0.1, WALL, RULE, at)
    S.add(d, np.where(np.abs(v) < 1, 2.8, 2.2), np.where(mid, hn - 0.1, ha - 0.1), LINTEL, RULE, at)
    S.add(wall & ~d & mid, 0.6, hn - 0.1, WALL, RULE, at)
    k = box & ~mid
    S.add(k, ha - 0.1, ha + (W / 2 - np.abs(v)) * 0.32, TILE, RULE, at)
    S.add(mid, hn, hn + (n + 0.35 - np.abs(v)) * 0.5 + 0.12, TILE, RULE, at)
    side = mid & (np.abs(v) > n - 0.35) & ~wall
    win = side & (np.abs((u + L / 2) % (L / (cols + 1)) - L / (cols + 1) / 2) < 0.4)
    S.add(side & ~win, ha, hn, WALL, RULE, at)
    S.add(win, ha, ha + 1.6, WALL, RULE, at)
    S.add(win, hn - 0.5, hn, WALL, RULE, at)


def pool(S, P_, depth=3.2):
    P_ = np.array(P_) / S.res
    o = P_.min(0) - 12
    im = Image.new("L", tuple(int(q) for q in np.ptp(P_, 0) + 24))
    ImageDraw.Draw(im).polygon([tuple(q) for q in P_ - o], fill=1)
    m = np.asarray(im) > 0
    at = (int(o[1]), int(o[0]))
    y, x = np.where(m)
    S.g[y + at[0], x + at[1]] = -1.6
    S.gm[y + at[0], x + at[1]] = WATER
    S.add(ni.binary_dilation(m, iterations=int(0.5 / S.res)) & ~m, 0.0, 0.5, WALL, RULE, at)


# החומרים שאנשים לבושים בהם: בד צבוע, או בד בהיר בצבע של טיח הגג. מי שמחליף את העמוד בדמות (detail) צריך להכיר
# את כולם
CLOTHES = (CLOTH, ROOF)


def person(S, x, y, r, mat=CLOTH, z=0.0):
    n = int(0.4 / S.res) + 1
    Y, X = np.mgrid[-n : n + 1, -n : n + 1] * S.res
    d = np.hypot(X, Y)
    h = r.uniform(1.55, 1.75)
    at = (int(y / S.res) - n, int(x / S.res) - n)
    S.marks.append(("person", x, y, z))
    S.add(d < 0.27, z, z + 0.8, mat, MOOD, at, True)
    S.add(d < 0.2, z + 0.8, z + h - 0.25, mat, MOOD, at, True)
    S.add(d < 0.13, z + h - 0.25, z + h, WOOD, MOOD, at, True)


# אורך הגוף, חצי רוחב, גובה הבטן, גובה הגב, אורך הראש
BODY = dict(sheep=(1.05, 0.27, 0.34, 0.82, 0.2), cattle=(1.9, 0.4, 0.62, 1.38, 0.3))


def animal(S, x, y, r, kind="sheep", z=0.0):
    """גוף מעוגל, ארבע רגליים וראש. כבשה: צמר בהיר ופנים כהות; כל שלישית היא עז כהה וצרה."""
    L, w, a, b, h = BODY[kind]
    goat = kind == "sheep" and r.random() < 0.33
    w = w * (0.75 if goat else 1)
    coat = WOOD if goat or kind == "cattle" else FLEECE
    deg = r.uniform(0, 360)
    u, v, at = rect(S, (x, y), L + 3 * h, 1.2, deg)
    S.marks.append((kind, x, y, z, deg, goat))
    q = (u / (L / 2)) ** 2 + (v / w) ** 2
    S.add(
        (np.abs(np.abs(u) - L * 0.33) < 0.055) & (np.abs(np.abs(v) - w * 0.5) < 0.055),
        z,
        z + a + 0.08,
        WOOD,
        MOOD,
        at,
        True,
    )
    S.add(q < 1, z + a, z + a + (b - a) * (0.45 + 0.55 * np.sqrt(np.clip(1 - q, 0, 1))), coat, MOOD, at, True)
    d = ((u - L / 2 - h * 0.45) / (h * 0.75)) ** 2 + (v / (w * 0.42)) ** 2
    S.add(d < 1, z + b * 0.72, z + b * 0.72 + h * (0.55 + 0.6 * np.sqrt(np.clip(1 - d, 0, 1))), WOOD, MOOD, at, True)

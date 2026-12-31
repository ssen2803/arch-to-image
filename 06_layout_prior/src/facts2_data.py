"""עובדות מודל 2: מה דו"ח מתאר, ואיפה זה בתוכנית. כל עובדה היא שורה עם סוג, ערכים וכיוון, ולכל חפץ גם מסכה של מקומו.

סוגים: SIZE מידות חוץ; ROOMS מספר חללים; COURT חצר או אטריום; ROOM חדר; APSE אפסיס (קוטר); COLS קבוצת עמודים
(כמה, מרווח).
שורה: [סוג, v1, v2, dx, dy, יש ערכים, יש כיוון, חלק גלוי]. dx מזרחה, dy דרומה, יחסית למרכז המבנה.
אין שם תקופה בשום מקום: המודל מקבל רק את מה שמאפיין אותה.
"""

import random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from facts_data import turn  # noqa: F401  אותו סיבוב
from groups_data import MAKE, ROOT, calibrate, draw
from house_stats import compartments, rect

NONE, SIZE, ROOMS, COURT, ROOM, APSE, COLS = range(7)
WORDS = ["", "size", "rooms", "court", "room", "apse", "columns"]
# שורות: 0 מידות, 1 מספר, 2 חצר, 3-5 אפסיס, 6-9 עמודים, 10-21 חדרים. G: רשת המסכה
AP, CO, RO, M, W, G = 3, 6, 10, 22, 8, 16
OBJ = (COURT, ROOM, APSE, COLS)


def columns(w):
    """כתמי קיר קומפקטיים של עד 1.5 מ', מקובצים כשהמרחק ביניהם עד 6 מ' (בכנסיות אום אל-ג'ימאל המרווח 5.6 מ').
    קבוצה = 3 עמודים לפחות."""
    L, n = ni.label(w, np.ones((3, 3)))
    b = [i for i, o in enumerate(ni.find_objects(L), 1) if max(v.stop - v.start for v in o) <= 6]
    c = np.array(ni.center_of_mass(w, L, b)).reshape(-1, 2)
    m = np.isin(L, b) if b else np.zeros_like(w)
    out = []
    if len(b) < 3:
        return m, out
    d = np.hypot(*(c[:, None] - c[None]).transpose(2, 0, 1))
    from scipy.sparse.csgraph import connected_components

    k, g = connected_components(d <= 24)
    for j in range(k):
        q = np.where(g == j)[0]
        if len(q) >= 3:
            e = d[np.ix_(q, q)] + np.eye(len(q)) * 1e9
            out.append((len(q), float(np.median(e.min(1))) * 0.25, np.isin(L, [b[i] for i in q])))
    return m, sorted(out, key=lambda v: -v[0])


# אפסיסים בכנסיות המבחן (אום אל-ג'ימאל), נקראו מהתוכניות שפורסמו: מרכז x, y ורדיוס בתאים, וכיוון. זיהוי
# אוטומטי נוסה ונכשל.
UEJ_APSES = {
    "cathedral": [(104, 70, 12, "E")],
    "chapel_e": [(55, 38, 10, "N")],
    "double": [(43, 33, 12, "N"), (81, 30, 13, "N")],
    "klaudianos": [(21, 60, 9, "N")],
    "masechos": [(62, 16, 9, "N")],
    "north": [(53, 36, 12, "N")],
    "northeast": [(53, 33, 11, "N")],
    "numerianos": [(99, 31, 10, "N")],
    "southeast": [(65, 35, 12, "N")],
    "west": [(66, 15, 14, "N")],
}


def arcs_of(name):
    return [
        np.array(
            [
                (
                    x + r * np.cos(a + (0 if d == "N" else -np.pi / 2)),
                    y - r * np.sin(a + (0 if d == "N" else -np.pi / 2)),
                )
                for a in np.linspace(0, np.pi, 17)
            ]
        )
        for x, y, r, d in UEJ_APSES.get(name, [])
    ]


def small(m, frac=0.0):
    g = len(m) // 8
    q = m.reshape(g, 8, g, 8).mean((1, 3))
    return q > frac if q.max() > frac else q > 0


def facts(t, arcs=None, vis=None):
    """t: (3,128,128), או רשת רחבה יותר שצלעה כפולה של 8. arcs: קשתות האפסיסים אם ידועות. מחזיר (M, W) ומסכות
    (M, G, G)."""
    w, r, c = t
    r = r | w
    n = len(w)
    F = np.zeros((M, W), np.float32)
    Z = np.zeros((M, n // 8, n // 8), bool)
    ys, xs = np.where(r)
    if len(ys) < 60:
        return F, Z
    dots, groups = columns(w)
    w0 = w & ~dots
    L, ids, a = compartments(w0, r)
    mid = np.array([xs.max() + xs.min(), ys.max() + ys.min()]) / 2
    half = np.array([np.ptp(xs), np.ptp(ys)]) / 2 + 1e-6
    cut = ys.min() == 0 or xs.min() == 0 or ys.max() == n - 1 or xs.max() == n - 1

    def put(i, kind, m, v1, v2, wall):
        y, x = np.where(m)
        p = (np.array([x.mean(), y.mean()]) - mid) / half
        F[i] = [kind, v1, v2, p[0], p[1], 1, 1, 0 if vis is None else (wall & vis).sum() / max(1, wall.sum())]
        Z[i] = small(m, 0.25)

    ring = lambda m: ni.binary_dilation(m, iterations=4) & w
    if not cut:
        e = rect(ys, xs)[0]
        F[0] = [SIZE, e.max(), e.min(), 0, 0, 1, 0, 0]  # מבנה שנחתך: מידות החוץ לא ידועות
    ci = None
    if c.any() and ids:
        v = np.bincount(L[c], minlength=len(a))
        v[0] = 0
        ci = int(v.argmax()) if v.max() > 0.5 * c.sum() and v.argmax() in ids else None
    if not cut:
        F[1] = [ROOMS, len([i for i in ids if i != ci]), 0, 0, 0, 1, 0, 0]
    if ci is not None:
        m = L == ci
        d = rect(*np.where(m))[0]
        put(2, COURT, m, d.max(), d.min(), ring(m))
    for j, q in enumerate(sorted(arcs or [], key=lambda q: -np.ptp(q))[:3]):
        im = Image.new("L", w.shape[::-1])
        ImageDraw.Draw(im).polygon([tuple(p) for p in q], fill=1)
        m = np.asarray(im) > 0
        if m.any():
            put(AP + j, APSE, m, np.hypot(*(q[0] - q[-1])) * 0.25, 0, ring(m))
    for j, (k, s, m) in enumerate(groups[: RO - CO]):
        put(CO + j, COLS, m, k, s, m)
        y, x = np.where(m)
        Z[CO + j][:] = False
        Z[CO + j][y // 8, x // 8] = True
    for j, i in enumerate(sorted((i for i in ids if i != ci), key=lambda i: -a[i])[: M - RO]):
        m = L == i
        d = rect(*np.where(m))[0]
        put(RO + j, ROOM, m, d.max(), d.min(), ring(m))
    return F, Z


def quant(F):
    """כיוון -> צפון, דרום, מזרח, מערב או מרכז. מידות -> חצי מטר, כמו שכותבים בדו"ח."""
    F = F.copy()
    F[..., 3:5] = np.where(np.abs(F[..., 3:5]) < 0.33, 0, np.sign(F[..., 3:5]))
    h = lambda v: np.maximum(0.5, np.round(v * 2) / 2)
    k = F[..., 0]
    m = np.isin(k, (SIZE, COURT, ROOM))
    F[..., 1:3] = np.where(m[..., None], h(F[..., 1:3]), F[..., 1:3])
    F[..., 1] = np.where(k == APSE, h(F[..., 1]), F[..., 1])
    F[..., 2] = np.where((k == COLS) & (F[..., 2] > 0), h(F[..., 2]), F[..., 2])
    return F  # מרווח 0 = לא נאמר


def drop(F, r):
    """באימון: דו"ח חלקי. לפעמים אין עובדות, לפעמים חסרה מידה או חסר כיוון."""
    F = F.copy()
    if r.random() < 0.15:
        return np.zeros_like(F)
    keep = np.r_[r.random(RO) < 0.65, r.random(M - RO) < (r.random() if r.random() < 0.6 else 0)]
    m = np.isin(F[:, 0], (SIZE, COURT, ROOM, APSE))
    F[m, 1:3] *= r.uniform(0.94, 1.06, (m.sum(), 2))
    F = quant(F)
    o = np.isin(F[:, 0], OBJ)
    F[(F[:, 0] == COLS) & (r.random(M) < 0.4), 2] = 0  # "16 עמודים", בלי מרווח
    nv = o & (r.random(M) < 0.3)
    F[nv, 1:3] = 0
    F[nv, 5] = 0
    nd = o & (r.random(M) < 0.25)
    F[nd, 3:5] = 0
    F[nd, 6] = 0
    F[~keep] = 0
    F[:, 7] = 0
    return F


def level(F, name):
    """none: בלי. report: מידות, מספר חללים, חצר, אפסיסים, עמודים ושלושת החדרים הגדולים. excavated: רק חפצים
    ש-70% מהם גלויים."""
    k = F[:, 0]
    keep = dict(none=k < 0, report=(np.arange(M) < RO + 3) & (k > 0), excavated=np.isin(k, OBJ) & (F[:, 7] >= 0.7))[
        name
    ]
    o = quant(F)
    o[~keep] = 0
    o[:, 7] = 0
    return o


def say(F):
    """עובדות -> משפטים. לביקורת בעין, כדי שאפשר יהיה לקרוא מה המודל קיבל."""
    side = {
        (0, 0): "במרכז",
        (0, -1): "בצפון",
        (0, 1): "בדרום",
        (1, 0): "במזרח",
        (-1, 0): "במערב",
        (1, -1): "בצפון-מזרח",
        (-1, -1): "בצפון-מערב",
        (1, 1): "בדרום-מזרח",
        (-1, 1): "בדרום-מערב",
    }
    o = []
    for k, a, b, x, y, v, d, _ in F:
        if k == 0:
            continue
        s = {
            SIZE: f"מידות המבנה {a:g}×{b:g} מ'",
            ROOMS: f"{a:g} חללים",
            COURT: "חצר" + (f" {a:g}×{b:g} מ'" if v else ""),
            ROOM: "חדר" + (f" {a:g}×{b:g} מ'" if v else ""),
            APSE: "אפסיס" + (f" בקוטר {a:g} מ'" if v else ""),
            COLS: (f"{a:g} עמודים" + (f" במרווח {b:g} מ'" if b else "") if v else "עמודים"),
        }[int(k)]
        o.append(s + (" " + side[(int(x), int(y))] if d else ""))
    return "; ".join(o)


def _chunk(a):
    g, n, seed = a
    C = calibrate()
    X, F, Z = [], [], []
    s = seed
    while len(X) < n:
        s += 1
        rng = random.Random(s * 5 + g)
        info = []
        t = draw(MAKE[g](rng, C), rng, info)  # אותם זרעים ואותו סדר כמו groups_data.make
        if t is not None:
            f, z = facts(t, info)
            X.append(t)
            F.append(f)
            Z.append(z)
    return np.packbits(np.array(X), axis=-1), np.array(F), np.packbits(np.array(Z), axis=-1)


def pool(n, seed, workers=8):
    """n לכל קבוצה."""
    p = ROOT / f"runs/facts2_pool_{n}_{seed}.npz"
    if not p.exists():
        k = max(1, n // 100)
        q = [(g, n // k + (i < n % k), (seed + 1) * 10_000_000 + i * 20_000) for g in range(1, 5) for i in range(k)]
        with ProcessPoolExecutor(workers) as ex:
            r = list(ex.map(_chunk, q))
        np.savez(
            p,
            X=np.concatenate([v[0] for v in r]),
            F=np.concatenate([v[1] for v in r]),
            Z=np.concatenate([v[2] for v in r]),
        )
    z = np.load(p)
    return np.unpackbits(z["X"], axis=-1).astype(bool), z["F"], np.unpackbits(z["Z"], axis=-1).astype(bool)


# עובדות מתוך הטקסט של Mau (1899, נחלת הכלל), כפי שהן כתובות. (סוג, v1, v2, מיקום לאורך הבית: 0 חזית 1 סוף). 0
# = לא נאמר. רגל אוסקית 0.275 מ', רגל 0.3048.
FT = 0.3048
MAU = {  # שם: (הצד של הכניסה בציור, עובדות)
    "surgeon": ("S", [(COURT, 35 * 0.275, 30 * 0.275, 0.35), (COLS, 0, 0, 0.8)]),
    "sallust": ("S", [(COLS, 0, 0, 0.9)]),
    "faun": (
        "W",
        [(SIZE, 315 * FT, 115 * FT, 0), (COURT, 53 * FT, 33 * FT, 0.15), (COLS, 0, 0, 0.42), (COLS, 0, 0, 0.78)],
    ),
    "porta_marina": ("W", [(COURT, 41 * FT, 29 * FT, 0.3), (COLS, 0, 0, 0.8)]),
    "silver_wedding": ("S", [(SIZE, 150 * FT, 130 * FT, 0), (COURT, 54 * FT, 40 * FT, 0.3), (COLS, 0, 0, 0.75)]),
    "epidius_rufus": ("S", [(COLS, 16, 0, 0.25), (COLS, 0, 0, 0.5)]),
    "tragic_poet": ("W", [(COURT, 0, 0, 0.4), (COLS, 0, 0, 0.8)]),
    "vettii": ("E", [(COURT, 0, 0, 0.3), (COLS, 0, 0, 0.75)]),
    "no_compluvium": ("W", [(COURT, 0, 0, 0.6)]),
    "joseph2": ("N", [(COURT, 0, 0, 0.25), (COLS, 0, 0, 0.75)]),
    "pansa": ("W", [(COURT, 0, 0, 0.2), (COLS, 0, 0, 0.5), (COLS, 0, 0, 0.95)]),
    "diomedes": ("S", [(COLS, 0, 0, 0.25), (COLS, 0, 0, 0.7)]),
}


def mau_text(name, shape, off, t):
    """עובדות הטקסט, מתורגמות לחיתוך: חפץ שמיקומו מחוץ לחיתוך נשמט, והכיוון מחושב יחסית למה שבתוך החיתוך."""
    f, L = MAU[name]
    H, Wd = shape
    F = np.zeros((M, W), np.float32)
    ys, xs = np.where(t[1])
    mid = np.array([xs.max() + xs.min(), ys.max() + ys.min()]) / 2
    half = np.array([np.ptp(xs), np.ptp(ys)]) / 2 + 1e-6
    whole = max(H, Wd) <= 126
    c = 0
    for k, a, b, s in L:
        if k == SIZE:
            if whole:
                F[0] = [SIZE, a, b, 0, 0, 1, 0, 0]
            continue
        x, y = {"S": (Wd / 2, H * (1 - s)), "N": (Wd / 2, H * s), "W": (Wd * s, H / 2), "E": (Wd * (1 - s), H / 2)}[f]
        p = (np.array([x - off[1], y - off[0]]) - mid) / half
        if (np.abs(p) > 1).any():
            continue
        i = 2 if k == COURT else CO + c
        c += k == COLS
        F[i] = [k, a, b, p[0], p[1], a > 0, 1, 0]
    return quant(np.where(F[:, 5:6] > 0, F, F * np.array([1, 0, 0, 1, 1, 1, 1, 1], np.float32))) * np.where(
        (F[:, 5:6] > 0), 1, np.array([1, 0, 0, 1, 1, 0, 1, 1], np.float32)
    )

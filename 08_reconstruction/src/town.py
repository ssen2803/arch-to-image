"""כל היישוב: מבני שבטה במקומם בתוכנית הכללית של Röhl, שלוש הכנסיות, הבריכות והסביבה. נשמר במטמון.

קואורדינטות: מטרים בתוכנית, x מזרחה ו-y דרומה. OFF = השוליים שנוספו.
"""

import json, pickle, re, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import scene as sc

OUT = Path(__file__).parents[1] / "out"
EXT = sc.UNITS.parent
listed = lambda f: (
    json.loads((sc.UNITS / f).read_text(encoding="utf-8")) if (sc.UNITS / f).exists() else []
)  # תוכנית העיר של שבטה לא במאגר הציבורי. בנייה של מבנה אחד לא צריכה אותה
META = listed("meta.json")
LINK = {r["plan_id"]: r for r in listed("link.json") if r["plan_id"] is not None}
CHURCH = dict(
    north=((235.5, 42.9), 20.0, 13.0, -5.7, 6),
    middle=((186.0, 174.0), 22.37, 15.6, -28.0, 4),
    south=((225.7, 305.3), 23.35, 17.3, -17.0, 6),
)  # מרכז וזווית נמדדו בתוכנית; מידות ומספר עמודים: Röhl III.7-III.9
POOLS = [
    [(170.5, 278.5), (198, 277.9), (200.7, 283.5), (185.7, 298), (166.7, 287.3)],
    [(196.3, 289.3), (201, 292), (206.5, 306), (204.5, 312.2), (190.3, 313), (186.5, 298.5)],
]
BLOCKS = {
    "south church": (
        [
            (205.8, 277),
            (231, 277.9),
            (238.6, 293),
            (240.6, 301),
            (239, 308.7),
            (225.5, 318.8),
            (225, 323.8),
            (219.4, 325),
            (214.8, 320.8),
            (212.3, 310.7),
            (208.3, 294),
        ],
        None,
    ),
    "north church": ([(194.5, 38), (250, 32), (252, 50), (248, 53), (239, 60), (222, 62), (198, 64)], (212, 46)),
    "block 10": ([(206, 219), (224, 254), (211, 259), (199, 228)], None),
    "block 24": ([(108, 341), (161, 349), (152, 375), (136, 385), (101, 370)], None),
}


def floors():
    """מבנה בטקסט -> בכמה חדרים תועדה קומה עליונה (Röhl, סעיף Erhaltung)."""
    T = (EXT / "Band_1_Text.txt").read_text(encoding="utf-8")
    o = {}
    for m in re.finditer(
        r"Gebäudeeinheit\s+(\d+[a-z]?)\s*\([^)]*\)\s*\n(.*?)(?=\n\s*(?:\d+\.\s*)?Gebäudeeinheit\s+\d+[a-z]?\s*\(|\Z)",
        T,
        re.S,
    ):
        q = re.search(r"Erhaltung:(.*?)(?:Mauerwerk|Grundriss):", m[2], re.S)
        if not q:
            continue
        for s in re.split(r"(?<=[a-z])\. ", re.sub(r"\s+", " ", q[1])):
            if "bergeschoss" in s and not re.search("keine|nicht", s):
                n = 0
                for a, b in re.findall(r"R (?:\d+\.)?(\d+)(?: – R \d+\.(\d+)| - R \d+\.(\d+))?", s) and [
                    (x[0], x[1] or x[2])
                    for x in re.findall(r"R (?:\d+\.)?(\d+)(?: – R \d+\.(\d+)| - R \d+\.(\d+))?", s)
                ]:
                    n += int(b) - int(a) + 1 if b else 1
                o[m[1]] = max(1, n)
    return o


def mask(pts, res, pad=2.0):
    p = np.array(pts, float)
    o = p.min(0) - pad
    im = Image.new("L", tuple(int(v) for v in (np.ptp(p, 0) + 2 * pad) / res))
    ImageDraw.Draw(im).polygon([tuple(q) for q in (p - o) / res], fill=1)
    return np.asarray(im) > 0, o


def traced(pts):
    """גוש שאינו צבוע בתוכנית: הקירות הם הקווים השחורים העבים בתוך המצולע."""
    m, o = mask(pts, sc.CELL)
    a = np.load(EXT / "plan_rgb.npy", mmap_mode="r")
    k = 12.74
    x, y = (o * k).astype(int)
    q = np.array(a[y : y + int(m.shape[0] * sc.CELL * k), x : x + int(m.shape[1] * sc.CELL * k)]).max(2) < 90
    q = ni.binary_opening(q, np.ones((5, 5)))
    z = np.asarray(Image.fromarray((q * 255).astype(np.uint8)).resize(m.shape[::-1], Image.BOX)) > 90
    return z & m, m, o


def ground(S, lo, hi, off, r):
    """שטח עדין ליד היישוב וגבעות במרחק. אווירה בלבד: אין לנו עדיין מודל גבהים של האתר."""
    b = 8
    h, w = S.n[0] // b + 1, S.n[1] // b + 1
    f = sum(
        ni.gaussian_filter(r.standard_normal((h, w)), s, mode="nearest") * s * a
        for s, a in ((60, 5.0), (25, 1.6), (8, 0.25))
    )
    Y, X = np.mgrid[:h, :w] * b * S.res
    d = np.hypot(
        np.maximum(0, np.maximum(lo[0] + off - X, X - hi[0] - off)),
        np.maximum(0, np.maximum(lo[1] + off - Y, Y - hi[1] - off)),
    )
    g = np.clip((d - 15) / 110, 0, 1)
    return ni.zoom((f * g + 9 * g**2).astype(np.float32), b, order=1)[: S.n[0], : S.n[1]]


def build(res=0.125, off=110, seed=0):
    b = np.array([m["box"] for m in META]) / sc.PXM
    lo, hi = b[:, :2].min(0), b[:, 2:].max(0)
    hi = np.maximum(hi, (260, 0))
    lo = np.minimum(lo, (1e9, 30))
    base = lo - off
    S = sc.Scene(*(hi - lo + 2 * off), res)
    r = np.random.default_rng(seed)
    T, U = [], floors()
    S.base = base
    used = {}
    for m in META:
        w, q, c, _ = sc.shivta(m["id"])
        k = LINK.get(m["id"], {})
        up = U.get(k.get("text_unit"), 0) if k.get("match") in ("exact", "exact_tied") else 0
        used[m["id"]] = up
        x, y = np.array(m["box"][:2]) / sc.PXM - base
        T.append(
            dict(
                sc.house(S, w, q, x, y, c, seed=m["id"], stairs=m["id"] % 2 == 0, upper=up),
                id=m["id"],
                x=float(x),
                y=float(y),
            )
        )
    for n, (p, c) in BLOCKS.items():
        w, q, o = traced(p)
        T.append(
            dict(sc.house(S, w, q, *(o - base), None if c is None else np.array(c) - o, seed=7, stairs=False), id=n)
        )
    for c, L, W, a, k in CHURCH.values():
        sc.church(S, np.array(c) - base, L, W, a, k)
    for p in POOLS:
        sc.pool(S, np.array(p) - base)
    built = ni.binary_dilation((S.mat > 0).any(0)[::8, ::8], iterations=1)
    free = ~ni.binary_dilation(built, iterations=4)
    g = ground(S, lo - base - off, hi - base - off, off, r)
    wet = S.gm == sc.WATER
    S.g = np.where(wet, S.g, g)
    in_town = ni.binary_closing(built, iterations=14)
    env(S, r, built, free, in_town)
    return S, T, {k: v for k, v in used.items() if v}


# ברירת המחדל: שבטה הביזנטית
LAND = dict(fields=dict(vine=0.55, orchard=0.45), wild=(90, 0.25), herd=dict(sheep=12), grass=0.0)


def dry(d, seed, thick=0.5, high=0.8):
    """גדר של אבנים בלי מלט. d: מרחק מהשפה החיצונית, במטרים. מחזיר איפה היא עומדת ומה גובהה. האבנים בולטות
    קצת, כל אחת אחרת: שפה ישרה בזווית לרשת היא שורת שיניים זהות."""
    r = np.random.default_rng(seed)
    n = [(lambda a: (a / a.std()).clip(-2, 2))(ni.gaussian_filter(r.standard_normal(d.shape), 1.5)) for _ in range(3)]
    return (d > 0.08 * n[0]) & (d < thick + 0.04 * n[1]), high + 0.09 * n[2]


def env(S, r, built, free, town, nplots=26, groups=170, herds=3, fields=None, land=None):
    """חלקות מגודרות, אנשים ובעלי חיים. מה גדל ומי רועה: לפי הגיליון (land); בלעדיו גפנים, תאנים, רימונים
    וזיתים (Röhl I.4.14-I.4.16). הבחירה מתועדת, המיקום הוא אווירה.
    land: fields = חלקו של כל גידול (vine, orchard, grain, ploughed), wild = (כמה צמחי בר, חלקם של העצים),
    herd = כמה ראשים מכל סוג, grass = חלק הקרקע שמכוסה עשב."""
    land = {**LAND, **{k: v for k, v in (land or {}).items() if k in LAND}}
    crops = list(land["fields"])
    edge = np.cumsum(list(land["fields"].values()))
    free = free.copy()
    fence = np.zeros_like(free)
    H, W = np.array(S.n) * S.res
    G = S.g
    at = lambda x, y: float(G[min(S.n[0] - 1, int(y / S.res)), min(S.n[1] - 1, int(x / S.res))])
    ok = lambda M, x, y: 0 < y < H - 1 and 0 < x < W - 1 and M[min(M.shape[0] - 1, int(y)), min(M.shape[1] - 1, int(x))]
    plots = []
    for _ in range(900):
        if len(plots) >= nplots:
            break
        c = r.uniform((10, 10), (W - 10, H - 10))
        L, w, a = r.uniform(24, 48), r.uniform(18, 32), r.uniform(-30, 30)
        R = np.array([[np.cos(np.radians(a)), np.sin(np.radians(a))], [-np.sin(np.radians(a)), np.cos(np.radians(a))]])
        P = lambda u, v: c + np.array([u, v]) @ R
        if not all(
            ok(free if fields is None else fields, *P(u, v))
            for u in np.linspace(-L / 2, L / 2, 6)
            for v in np.linspace(-w / 2, w / 2, 5)
        ) or any(np.hypot(*(c - p)) < (L + q) / 2 + 3 for p, q in plots):
            continue
        for u in np.arange(
            -L / 2 - 2.1, L / 2 + 2.2, 0.7
        ):  # צמחי בר לא גדלים בתוך חלקה, וגם לא על הגדר שלה: שיח על גדר צויר כבקתה
            for v in np.arange(-w / 2 - 2.1, w / 2 + 2.2, 0.7):
                x, y = P(u, v)
                j = int(np.clip(y, 0, free.shape[0] - 1)), int(np.clip(x, 0, free.shape[1] - 1))
                free[j] = False
                fence[j] |= min(L / 2 - abs(u), w / 2 - abs(v)) < 1.5
        plots.append((c, L))
        u, v, o = sc.rect(S, c, L, w, a)
        y0, x0 = o
        m, up = dry(np.minimum(L / 2 - np.abs(u), w / 2 - np.abs(v)), len(plots))
        yy, xx = np.mgrid[: u.shape[0], : u.shape[1]]
        gz = G[np.clip(yy + y0, 0, S.n[0] - 1), np.clip(xx + x0, 0, S.n[1] - 1)]
        S.add(m, gz - 0.3, (gz + up).astype(np.float32), sc.RUBBLE, sc.MOOD, o)
        crop = crops[min(len(crops) - 1, int(np.searchsorted(edge, r.random(), "right")))]
        if crop == "vine":
            d, e = (v + 1.2) % 2.4 - 1.2, (u + 0.9) % 1.8 - 0.9
            q = (np.abs(v - d) < w / 2 - 1.95) & (np.abs(u - e) < L / 2 - 2.25)
            d, e = np.abs(d), np.abs(e)
            S.add(
                q & (d < 0.45) & (e < 0.75), gz + 0.25, gz + 1.15 - d * 0.7 - e * 0.3, sc.VINE, sc.MOOD, o
            )  # רק שורות ושיחים שלמים: שורה שנחתכת בגדר נראית כמו פירורים
        elif crop == "grain":  # קמה, ומעבר לקו הקציר שלף
            q = (np.abs(u) < L / 2 - 1) & (np.abs(v) < w / 2 - 1)
            cut = u > r.uniform(-0.1, 0.45) * L
            h = ni.gaussian_filter(r.standard_normal(u.shape), 4)
            h = 0.72 + 0.1 * h / h.std() + 0.015 * r.standard_normal(u.shape)
            S.add(q, gz - 0.05, gz + np.where(cut, 0.1, h).astype(np.float32), sc.GRAIN, sc.MOOD, o)
        elif crop == "ploughed":
            q = (np.abs(u) < L / 2 - 1) & (np.abs(v) < w / 2 - 1)
            d = np.abs((v + 100) % 1.0 - 0.5)
            S.add(
                q,
                gz - 0.05,
                (gz + 0.16 - 0.3 * d + 0.02 * r.standard_normal(u.shape)).astype(np.float32),
                sc.SOIL,
                sc.MOOD,
                o,
            )
        else:
            for a_ in np.arange(-L / 2 + 4, L / 2 - 3, 6.5):
                for b_ in np.arange(-w / 2 + 4, w / 2 - 3, 6.5):
                    if r.random() < 0.85:
                        x, y = P(a_, b_) + r.normal(0, 0.5, 2)
                        sc.tree(S, x, y, r.uniform(3.0, 4.6), r.uniform(1.5, 2.2), r, z=at(x, y))
    n = 0
    while n < land["wild"][0]:  # שיחים ועצים בודדים
        x, y = r.uniform((3, 3), (W - 3, H - 3))
        n += 1
        if ok(free, x, y):
            sc.tree(
                S,
                x,
                y,
                *(
                    (r.uniform(0.7, 1.2), r.uniform(0.5, 0.9))
                    if r.random() < 1 - land["wild"][1]
                    else (r.uniform(3, 5), r.uniform(1.4, 2.2))
                ),
                r,
                z=at(x, y),
            )
    st = town & ~built
    y, x = np.where(st[4:-4, 4:-4])
    for k in r.integers(len(y), size=groups):
        q = np.array([x[k] + 4.5, y[k] + 4.5])
        j = tuple((q[::-1] / S.res).astype(int))
        if S.gm[j] != sc.WATER:
            [
                sc.person(S, *p, r, sc.CLOTHES[int(r.integers(2))], z=at(*p))
                for p in [q + r.normal(0, 0.7, 2) for _ in range(int(r.integers(1, 3)))]
            ]
    near = ni.binary_dilation(built, iterations=1) | fence
    for _ in range(herds):
        for kind, m in land["herd"].items():  # לא בתוך קיר או גדר, ולא זה על זה
            k = int(r.integers(len(y)))
            d, gap = (2, 1.7) if kind == "sheep" else (3, 2.8)
            put = 0
            for q in r.normal((x[k] + 4.5, y[k] + 4.5), d, (12 * m, 2)):
                if put < m and ok(~near, *q) and all(np.hypot(q[0] - c[1], q[1] - c[2]) > gap for c in S.marks):
                    sc.animal(S, *q, r, kind, at(*q))
                    put += 1
    if land["grass"]:
        h, w = S.n[0] // 8 + 1, S.n[1] // 8 + 1
        f = sum(ni.gaussian_filter(r.standard_normal((h, w)), s) * s * a for s, a in ((9, 1.0), (3, 0.5)))
        f = ni.zoom((f / f.std()).astype(np.float32), 8, order=1)[: S.n[0], : S.n[1]] + 0.35 * r.standard_normal(S.n)
        S.gm[(f > np.quantile(f, 1 - land["grass"])) & (S.gm == sc.GROUND)] = sc.GRASS


def crowd(S, r, m, most=8, area=90.0, gap=5.0):
    """אנשים ברחוב או בכיכר: קבוצה של אחד עד שלושה לכל area מ"ר של המסכה m (ברשת העדינה), עד most קבוצות, ורק
    במקום פנוי. אווירה."""
    k = int(round(1 / S.res))
    free = m & (ni.distance_transform_edt(~(S.mat > 0).any(0)) * S.res > 1.2)
    y, x = np.where(free[k // 2 :: k, k // 2 :: k])
    n, put = min(most, int(round(len(y) / area))), []
    for i in r.permutation(len(y)):
        q = np.array([x[i] + 0.5, y[i] + 0.5])
        if len(put) >= n:
            break
        if all(np.hypot(*(q - p)) > gap for p in put):
            put.append(q)
            [
                sc.person(S, *p, r, sc.CLOTHES[int(r.integers(2))], z=sc.ground(S, *p))
                for p in [q + d for d in ((0, 0), (0.75, 0.2), (-0.3, 0.8))[: int(r.integers(1, 4))]]
            ]
    return put


def way(cost, a, b):
    """הדרך הזולה ביותר בין שני תאים ברשת של מטר (Dijkstra). מחזיר [(y, x)] או None."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    h, w = cost.shape
    i = np.arange(h * w).reshape(h, w)
    E = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        p = np.s_[: h - dy, max(0, -dx) : w - max(0, dx)]
        q = np.s_[dy:, max(0, dx) : w - max(0, -dx)]
        E.append((i[p].ravel(), i[q].ravel(), ((cost[p] + cost[q]) / 2 * np.hypot(dy, dx)).ravel()))
    u, v, c = (np.concatenate(k) for k in zip(*E))
    d, e = dijkstra(coo_matrix((c, (u, v)), (h * w,) * 2).tocsr(), False, int(i[a]), return_predecessors=True)
    k, o = int(i[b]), []
    if not np.isfinite(d[k]):
        return None
    while k >= 0:
        o.append(divmod(k, w))
        k = int(e[k])
    return o[::-1]


def lump(S, r, y, x, rad, high, flat, mat):
    """גוש קטן על הקרקע: אבן או צמח נמוך. y, x, rad ו-high במטרים, flat: כמה הוא צר מאורכו."""
    n = int(rad / S.res) + 2
    Y, X = np.mgrid[-n : n + 1, -n : n + 1] * S.res
    t = r.uniform(0, np.pi)
    u, v = X * np.cos(t) + Y * np.sin(t), Y * np.cos(t) - X * np.sin(t)
    d = (u / rad) ** 2 + (v / (rad * flat)) ** 2
    i, j = int(y / S.res), int(x / S.res)
    z = S.g[min(S.n[0] - 1, i), min(S.n[1] - 1, j)]
    S.add(d < 1, z - 0.1, z + high * np.sqrt(np.clip(1 - d, 0, 1)) + 0.02, mat, sc.MOOD, (i - n, j - n))


def tread(S, r, m, ok):
    """קווי שביל (מסכה ברשת העדינה) -> קרקע דרוכה עם שוליים לא ישרים, רק במקומות שמותר (ok)."""
    k = int(round(1 / S.res))
    h, w = S.n[0] // k, S.n[1] // k
    e = ni.zoom(ni.gaussian_filter(r.standard_normal((h * 2, w * 2)), 1.0), k / 2, order=1)
    e = np.pad(e, [(0, n - s) for n, s in zip(S.n, e.shape)], "edge")[: S.n[0], : S.n[1]]
    m = (
        (ni.gaussian_filter(m.astype(np.float32), 0.35 * k) + 0.12 * e / e.std() > 0.5)
        & np.isin(S.gm, (sc.GROUND, sc.GRASS))
        & ok
    )
    S.gm[m] = sc.PATH
    return m


def wear(S, r, foot, yard, gates, goals=(), stones=260, tufts=0, ways=()):
    """מה שחיי יום יום והטבע משאירים על הקרקע: שביל מכל כניסה אל קצה הסצנה שמול הצופה ואל המתקנים שבחוץ, אבנים
    וצמחייה נמוכה. הכול אווירה, ומסומן ככזה.
    foot: השטח הבנוי של השחזור, yard: החצרות שלו, שאין בהן כל אלה. גם במבט "מה שנמצא" השביל עוקף אותם, ולכן
    הסביבה זהה בשני המבטים."""
    k = int(round(1 / S.res))
    h, w = S.n[0] // k, S.n[1] // k
    low = lambda a: a[: h * k, : w * k].reshape(h, k, w, k).max((1, 3))
    full = low(np.where(ni.binary_dilation(foot, iterations=3), foot, (S.mat > 0).any(0)))
    near = ni.distance_transform_edt(~full)
    z = ni.gaussian_filter(r.standard_normal((h, w)), 6)
    cost = 1 + 1.2 * (z - z.min()) / np.ptp(z) + 3 * (near < 2) + 400.0 * full
    m = np.zeros(S.n, np.float32)
    cell = lambda p: (int(np.clip(p[1], 0, h - 1)), int(np.clip(p[0], 0, w - 1)))
    for g in gates[:4]:
        for b, wide in [((np.clip(g[0] + r.uniform(-35, 35), 5, w - 5), h - 1), 1.9), *((q, 1.2) for q in goals)]:
            q = way(cost, cell(g), cell(b))
            if q is None or len(q) < 4:
                continue
            q = np.pad(np.array(q, float) + 0.5, ((8, 8), (0, 0)), "edge")
            q = ni.gaussian_filter1d(q, 2.5, axis=0)[4:-4] * k
            im = Image.new("L", S.n[::-1])
            ImageDraw.Draw(im).line([(x, y) for y, x in q], fill=1, width=int(wide * k), joint="curve")
            m = np.maximum(m, np.asarray(im))
    if ways:
        im = Image.new("L", S.n[::-1])
        d = ImageDraw.Draw(im)
        [d.line([tuple(v / S.res for v in p) for p in w[:2]], fill=1, width=int(w[2] / S.res)) for w in ways]
        m = np.maximum(
            m, ni.gaussian_filter(np.asarray(im).astype(np.float32), 6)
        )  # ways: דרך ישרה שעוברת בשער, (מאיפה, לאן, רוחב)
    m = tread(S, r, m, ~foot & ~yard)
    bare = ~(full | low(m) | low(yard)) & (near > 1.5)
    y, x = np.where(bare)
    d = near[bare]

    def strew(n, c):
        # בתוך עיר נשאר מעט שטח פנוי, ושם הצפיפות נשארת כמו בשדה
        n = min(n, len(y), max(1, int(4 * n * len(y) / bare.size)))
        if not len(y):
            return ()
        j = r.choice(len(y), n, False, c / c.sum())
        return zip(y[j] + r.random(len(j)), x[j] + r.random(len(j)))

    for q in strew(stones, np.minimum(1, 6 / np.maximum(d, 1)) ** 2 + 0.08):
        a = r.uniform(0.13, 0.34)
        lump(S, r, *q, a, 0.8 * a, r.uniform(0.55, 0.95), sc.RUBBLE)  # יותר אבנים ליד קירות
    c = ni.gaussian_filter(r.standard_normal((h, w)), 3)[bare]
    for q in strew(tufts, np.exp(1.4 * c / max(float(c.std()), 1e-6)) * np.minimum(1, d / 8)):
        a, dry = r.uniform(0.14, 0.42), r.random() < 0.7
        dry and S.gm[int(q[0] * k), int(q[1] * k)] == sc.GRASS or lump(
            S, r, *q, a, r.uniform(0.5, 0.9) * a, r.uniform(0.6, 1.0), sc.GRASS if dry else sc.LEAF
        )  # צמחים נמוכים גדלים בכתמים, ופחות מהם במקום שדורכים בו. צמח בצבע הדשא, על דשא, נראה רק כקשת כהה של צל


def load():
    return pickle.load(open(OUT / "town.pkl", "rb"))


VIEWS = dict(
    all=((197, 235), 330, 205, 36, 42),
    south=((200, 285), 120, 200, 30, 42),
    north=((225, 60), 95, 165, 28, 42),
    house=(None, 62, 200, 32, 38),
)


def target(S, k):
    c = VIEWS[k][0]
    m = META[96]
    c = np.array(c) if c else np.array([m["box"][0] + m["box"][2], m["box"][1] + m["box"][3]]) / 2 / sc.PXM
    return (*(c - S.base), 1.0)


if __name__ == "__main__":
    t = time.time()
    S, T, up = build()
    OUT.mkdir(exist_ok=True)
    pickle.dump((S, T, up), open(OUT / "town.pkl", "wb"))
    print(round(time.time() - t), "s", S.n, "upper floors", up, "K full", int((S.mat > 0).all(0).sum()))

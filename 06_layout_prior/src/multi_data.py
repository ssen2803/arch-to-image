"""נתונים רב-תקופתיים: 32x32 מ', 128x128, ערוצים קיר / בתוך הבית / חצר, ותווית תקופה.

התווית היא מה שהוצהר בטקסט. UNK (0) = לא הוצהר, וזו ברירת המחדל. מאגר ה-UNK מאוזן בין המקורות, כדי שלא יטה לתקופה אחת.
רומית: מבנים אמיתיים מפומפיי (איטליה). אסלאמית קדומה: 6 בתי פוסטאט (מצרים) ומחולל לפי מידותיהם.
המבחן האסלאמי הוא מאתרים אחרים לגמרי: עמאן, ג'רש, פחל.
"""

import json, math, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from matplotlib.path import Path as MP
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import pompeii_osm as osm
from byz_house import PX, RES, SIZE
from period_data import N, tiles

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data/external"
UNK, ROM, BYZ, ISL = 0, 1, 2, 3
NAMES = ["unknown", "roman", "byzantine", "early_islamic"]


# ---------------------------------------------------------------- רומית: פומפיי
def pompeii():
    """[(קווי קיר במטרים, מצולע, id)]; מבנים עם 4 קירות לפחות ועד 45 מ'."""
    W = osm.load_walls()
    M = np.array([w.mean(0) for w in W])
    kx, ky = 111320 * math.cos(math.radians(osm.LAT0)), 111132
    out = []
    for e in json.loads(osm.SRC.read_text(encoding="utf-8"))["elements"]:
        g = e.get("geometry")
        if e.get("tags", {}).get("barrier") == "wall" or not g or g[0] != g[-1]:
            continue
        P = np.array([((q["lon"] - osm.LON0) * kx, (q["lat"] - osm.LAT0) * ky) for q in g])
        if np.ptp(P, axis=0).max() > 45:
            continue
        if MP(P).contains_points(M).sum() < 4:
            continue
        near = [W[i] for i in np.where(np.abs(M - P.mean(0)).max(1) < 60)[0]]
        if near:
            out.append((near, P, e["id"]))
    return sorted(out, key=lambda b: b[1].mean(0)[0])


def roman(b, rng, fixed=False):
    """מבנה אחד: סיבוב, שיקוף ועובי קיר אקראיים. מבנה גדול מהאריח נחתך."""
    near, P, _ = b
    c = P.mean(0)
    th = 0 if fixed else rng.uniform(0, 2 * math.pi)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    s = 1 if fixed else rng.uniform(0.92, 1.08) * rng.choice([-1, 1])
    f = lambda q: ((q - c) @ R.T) * np.array([s, abs(s)]) + SIZE / 2
    Q = f(P)
    e = np.ptp(Q, axis=0)
    mid = (Q.max(0) + Q.min(0)) / 2
    sh = SIZE / 2 - mid + (0 if fixed else np.array([rng.uniform(-1, 1) * abs(SIZE - 1 - x) / 2 for x in e]))
    n = int(SIZE * PX)
    wi, ri = Image.new("L", (n, n)), Image.new("L", (n, n))
    t = 0.45 if fixed else rng.uniform(0.38, 0.6)
    poly = [tuple(p) for p in (Q + sh) * PX]
    ImageDraw.Draw(ri).polygon(poly, fill=1)
    ImageDraw.Draw(ri).line(poly, fill=1, width=round(1.2 * PX))
    d = ImageDraw.Draw(wi)
    for w in near:
        d.line([tuple(p) for p in (f(w) + sh) * PX], fill=1, width=round(t * PX), joint="curve")
    g = lambda im: np.asarray(im, float).reshape(N, 3, N, 3).mean((1, 3)) >= 0.4
    r = g(ri)
    w = g(wi) & r
    return np.stack([w, r, np.zeros_like(w)])


# ---------------------------------------------------------------- אסלאמית קדומה: סריקות
FU = {
    "I": (275, 115, 645, 715, (335, 378, 568, 608)),
    "II": (722, 112, 1040, 592, (768, 365, 1005, 560)),
    "III": (262, 745, 642, 1236, (358, 1018, 602, 1205)),
    "IV": (725, 655, 1050, 1300, (805, 952, 988, 1215)),
    "V": (1330, 815, 2135, 1272, (1665, 848, 2000, 1212)),
    "VI": (1368, 145, 2065, 745, (1680, 283, 1950, 550)),
}


def ink(a, soft):
    if soft:
        return ni.binary_opening(ni.gaussian_filter((a < 140).astype(float), 5) > 0.36, iterations=6)  # קירות מקווקווים
    return ni.binary_opening(ni.median_filter(a < 105, 5), iterations=5)


def rastr(m, ppm, n):  # מסכת סריקה -> תאים של 0.25 מ'
    f = ni.uniform_filter(m.astype(float), max(1, round(ppm * RES)))
    i = ((np.arange(n) + 0.5) * RES * ppm).astype(int)
    y, x = i[i < m.shape[0]], i[i < m.shape[1]]
    return f[np.ix_(y, x)] >= 0.45


def filled(w, r):
    p = np.pad(w, 12)
    k = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r
    return ni.binary_fill_holes(ni.binary_closing(p, k))[12:-12, 12:-12] | w


def clean(w, k=14):
    L, n = ni.label(w, np.ones((3, 3)))
    a = np.bincount(L.ravel())
    a[0] = 0
    return a[L] >= k


def cached(name, f):
    p = EXT / f"period_check/{name}.npz"
    if not p.exists():
        np.savez_compressed(p, **f())
    z = np.load(p)
    return {k: z[k] for k in z.files}


def center(w, r, c):
    ys, xs = np.where(r)
    a = [m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1][:N, :N] for m in (w, r, c)]
    o = np.zeros((3, N, N), bool)
    h, l = a[0].shape
    y, x = (N - h) // 2, (N - l) // 2
    for i in range(3):
        o[i, y : y + h, x : x + l] = a[i]
    return o


def _fustat():
    a = np.asarray(Image.open(EXT / "period_sources/gabriel1921_fustat/p11.png"))
    out = {}
    for k, (x0, y0, x1, y1, c) in FU.items():
        ppm = 57.8 if x0 < 1200 else 56.7
        q = [round(v * 1.5) for v in (x0, y0, x1, y1)]
        w = rastr(ink(a[q[1] : q[3], q[0] : q[2]], False), ppm, 140)
        co = np.zeros_like(w)
        s = 1.5 / ppm / RES
        co[int((c[1] - y0) * s) : int((c[3] - y0) * s), int((c[0] - x0) * s) : int((c[2] - x0) * s)] = True
        r = filled(w, 9) | co
        out[k] = center(w, r, co & ~w)
    return out


def _levant():
    """מבחן בלבד. קנה המידה נקרא מהסרגל שבכל תוכנית."""
    A = EXT / "islamic_houses_ahn/pages"
    out = {}
    for k, f, soft, ppm, z, b in (
        ("amman", "p143", False, 43.5, 2.72, (240, 105, 645, 552)),
        ("jarash", "p152", True, 55.3, 2.448, (272, 225, 905, 872)),
        ("pella_G", "p177", False, 28.1, 2.112, (365, 185, 770, 470)),
        ("pella_AB", "p177", False, 28.1, 2.112, (936, 180, 1338, 412)),
    ):
        a = np.asarray(Image.open(A / f"{f}.png"))
        x0, y0, x1, y1 = (round(v * z) for v in b)
        m = a[y0:y1, x0:x1]
        w = ink(m, soft) if ppm > 30 else ni.binary_opening(ni.median_filter(m < 105, 3), iterations=3)
        w = clean(rastr(w, ppm, 140), 60 if "pella" in k else 14)
        out[k] = center(w, filled(w, 9), np.zeros_like(w))
    return out


def fustat():
    return cached("fustat", _fustat)


def levant_islamic():
    return cached("levant_islamic", _levant)


def islamic(rng):
    """חצר, אכסדרה עם שני עמודים, אולם בין שני חדרים, ועד שלושה איוואנים. הטווחים: המינימום והמקסימום של 6 בתי
    פוסטאט, מורחבים מעט."""
    u = rng.uniform
    cw, cd, pd, hd, t = u(4.6, 9.2), u(4.8, 9.4), u(2.0, 3.0), u(3.0, 6.2), u(0.5, 0.95)
    sw = [u(1.5, 3.2), u(1.5, 3.2)]
    hall = cw * u(0.42, 0.56)
    n = int(SIZE * PX)
    wi, ri, ci = (Image.new("L", (n, n)) for _ in "abc")
    R = []
    box = lambda a, b, c, d: [(a, b), (c, b), (c, d), (a, d)]
    y0, y1, y2 = cd, cd + pd, cd + pd + hd
    m = cw / 2
    hl, hr = m - hall / 2, m + hall / 2
    L, Rr = min(0, hl - sw[0]), max(cw, hr + sw[1])
    sk = [u(-1.8, 1.2) if rng.random() < 0.4 else 0 for _ in "ab"]
    R += [box(0, 0, cw, y1), [(L, y1), (Rr, y1), (Rr - sk[1], y2), (L + sk[0], y2)]]
    lines = [
        [(0, 0), (0, y1)],
        [(cw, 0), (cw, y1)],
        [(0, 0), (cw, 0)],
        [(L, y1), (L + sk[0], y2), (Rr - sk[1], y2), (Rr, y1)],
        [(L, y1), (0, y1)],
        [(cw, y1), (Rr, y1)],
        [(hl, y1), (hl, y2)],
        [(hr, y1), (hr, y2)],
    ]
    cut = []
    for side in "lrb":
        if rng.random() < 0.72:
            q, dp = u(1.8, 3.6), u(0.5, 4.2)
            L0 = cw if side == "b" else cd
            q = min(q, L0 - 1.6)
            a = u(0.8, L0 - q - 0.8) if side == "b" else L0 / 2 - q / 2 + u(-0.6, 0.6)
            c = a + q
            p = {
                "l": [(0, a), (-dp, a), (-dp, c), (0, c)],
                "r": [(cw, a), (cw + dp, a), (cw + dp, c), (cw, c)],
                "b": [(a, 0), (a, -dp), (c, -dp), (c, 0)],
            }[side]
            R.append(p)
            lines.append(p)
            cut.append((p[0], p[3]))
    piers = [(hl, y0), (hr, y0), (0, y0), (cw, y0), (hl, y1), (hr, y1)]
    if rng.random() < 0.8:
        g = u(0.8, 1.4)
        a = u(0.6, cw - g - 0.6)
        cut.append(((a, 0), (a + g, 0)))
    th = u(0, 2 * math.pi)
    co, si = math.cos(th), math.sin(th)
    fl = rng.choice([-1, 1])
    f0 = lambda p: (fl * p[0] * co - p[1] * si, fl * p[0] * si + p[1] * co)
    P = np.array([f0(p) for r in R for p in r])
    e = np.ptp(P, axis=0)
    if e.max() > SIZE - 1.4:
        return None
    off = -P.min(0) + np.array([u(0.7, SIZE - v - 0.7) for v in e])
    f = lambda p: tuple((np.array(f0(p)) + off) * PX)
    dw, dr = ImageDraw.Draw(wi), ImageDraw.Draw(ri)
    for r in R:
        dr.polygon([f(p) for p in r], fill=1)
    for l in lines:
        dw.line([f(p) for p in l], fill=1, width=round(t * PX), joint="curve")
    for a, b in cut:
        v = np.array(b) - a
        v = v / np.hypot(*v) * t / 2
        dw.line([f(np.array(a) + v), f(np.array(b) - v)], fill=0, width=round(t * PX) + 5)
    for x, y in piers:
        h = u(0.9, 1.15) * 0.6
        dw.polygon([f(p) for p in box(x - h, y - t / 2, x + h, y + t / 2)], fill=1)
    ImageDraw.Draw(ci).polygon([f(p) for p in box(0, 0, cw, cd)], fill=1)
    g = lambda im: np.asarray(im, float).reshape(N, 3, N, 3).mean((1, 3)) >= 0.4
    w = g(wi)
    return np.stack([w, g(ri) | w, g(ci) & ~w])


# ---------------------------------------------------------------- המאגר
def split_pompeii():
    B = pompeii()
    return [b for i, b in enumerate(B) if i >= 12], B[:12]  # 12 המערביים שמורים למבחן


def pool(n, seed=0):
    """n לכל מקור. מחזיר X, תווית, ודגל אם החצר ידועה. הביקורת הכללית תמיד UNK."""
    rng = random.Random(seed + 9)
    tr, _ = split_pompeii()
    F = list(fustat().values())
    X = []
    rom = np.stack([roman(tr[i % len(tr)], rng) for i in range(n)])
    isl = []
    while len(isl) < n:
        if len(isl) % 5 == 0:
            a = F[(len(isl) // 5) % 6]
            th = rng.uniform(0, 360)
            z = np.stack([ni.rotate(c.astype(float), th, reshape=False, order=1) > 0.5 for c in a])
            z[1] |= z[0]
            isl.append(z)
            continue
        z = islamic(rng)
        if z is not None:
            isl.append(z)
    X = np.concatenate([rom, tiles("period", n, seed + 1), np.stack(isl), tiles("generic", n, seed + 1)])
    return X, np.repeat([ROM, BYZ, ISL, UNK], n), np.repeat([False, True, True, True], n)


if __name__ == "__main__":
    import time

    t0 = time.time()
    F, L = fustat(), levant_islamic()
    X, Y, C = pool(16)
    tr, te = split_pompeii()
    print("pool 64 in", round(time.time() - t0, 1), "s; pompeii", len(tr), len(te))
    for k, a in {**F, **L}.items():
        print(
            k,
            "extent m",
            [round(float(np.ptp(v) + 1) * RES, 1) for v in np.where(a[1])],
            "wall",
            a[0].sum(),
            "region",
            a[1].sum(),
        )

    def pic(t):
        a = np.full((N, N, 3), 255, "uint8")
        a[t[1]] = (225, 235, 215)
        a[t[2]] = (250, 215, 160)
        a[t[0]] = 0
        return Image.fromarray(a).resize((190, 190), 0)

    r = random.Random(4)
    rows = [
        [pic(a) for a in F.values()],
        [pic(a) for a in L.values()] + [pic(roman(b, r, True)) for b in te[:4]],
        [pic(a) for a in X[Y == ISL][1:9]],
        [pic(a) for a in X[Y == ROM][:8]],
        [pic(a) for a in X[Y == BYZ][:8]],
    ]
    Z = Image.new("RGB", (1600, 1000), "white")
    [Z.paste(im, (x * 200, y * 200)) for y, q in enumerate(rows) for x, im in enumerate(q)]
    Z.save(EXT / "period_check/multi.png")

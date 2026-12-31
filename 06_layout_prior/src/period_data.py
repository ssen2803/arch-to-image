"""נתוני ניסוי התקופה: אריחים של 32x32 מ' (128x128), מסכות, מחולל ביקורת, וסטי המבחן האמיתיים.

ערוצים: 0 קיר, 1 בתוך הבית, 2 חצר. תנאי: קיר גלוי, חלון ידוע.
"""

import json, math, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from byz_house import HOLD, PX, RES, SIZE, calibrate, house
from house_stats import D, compartments

ROOT = Path(__file__).resolve().parents[2]
N = 128


def court_mask(wall, region, c):
    L, ids, _ = compartments(wall, region)
    m = np.zeros_like(wall)
    v = L[min(N - 1, int(c[0] / RES)), min(N - 1, int(c[1] / RES))] if ids else 0
    return (L == v) if v in ids else m


def generic(seed):
    """ביקורת: אותו רסטר, אותה מעטפת גדלים רחבה, חלוקה בינארית אקראית. בלי חצר, בלי מידות של תקופה."""
    rng = random.Random(seed + 500_000_000)
    W, H, t = rng.uniform(8, 29), rng.uniform(8, 29), rng.uniform(0.5, 0.9)
    rects = []
    lo = t + 1.6  # גם בביקורת חדר הוא חדר: לפחות 1.6 מ' פנוי

    def cut(a, b, c, d, dep):
        w, h = c - a, d - b
        vert = (w > h) == (rng.random() < 0.8)
        L = w if vert else h
        if L < 2 * lo:
            vert, L = not vert, h if vert else w
        if L < 2 * lo or dep > 6 or (dep > 1 and rng.random() < 0.25):
            rects.append((a, b, c, d))
            return
        x = rng.uniform(lo, L - lo)
        if vert:
            cut(a, b, a + x, d, dep + 1)
            cut(a + x, b, c, d, dep + 1)
        else:
            cut(a, b, c, b + x, dep + 1)
            cut(a, b + x, c, d, dep + 1)

    cut(0, 0, W, H, 0)
    if rng.random() < 0.35 and len(rects) > 4:
        rects.pop(rng.randrange(len(rects)))
    th = rng.uniform(0, 2 * math.pi)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    j = min(0.11 * min(W, H), 2) / 2
    Q = np.array([[0, 0], [W, 0], [W, H], [0, H]]) + np.array([[rng.gauss(0, j) for _ in "xy"] for _ in range(4)])
    wp = lambda x, y: (
        (
            (1 - x / W) * (1 - y / H) * Q[0]
            + x / W * (1 - y / H) * Q[1]
            + x / W * y / H * Q[2]
            + (1 - x / W) * y / H * Q[3]
        )
        @ R.T
    )
    B = np.array([wp(x, y) for x, y in ((0, 0), (W, 0), (W, H), (0, H))])
    e = np.ptp(B, axis=0)
    if e.max() > SIZE - 1.2:
        return None
    off = -B.min(0) + np.array([rng.uniform(0.6, SIZE - e[0] - 0.6), rng.uniform(0.6, SIZE - e[1] - 0.6)])
    P = lambda x, y: tuple((wp(x, y) + off) * PX)
    n = int(SIZE * PX)
    wi, ri = Image.new("L", (n, n)), Image.new("L", (n, n))
    dw, dr = ImageDraw.Draw(wi), ImageDraw.Draw(ri)
    doors = rng.random() < 0.6
    for a, b, c, d in rects:
        q = [P(a, b), P(c, b), P(c, d), P(a, d)]
        dr.polygon(q, fill=1)
        dw.line(q + q[:2], fill=1, width=round(t * PX), joint="curve")
    if doors:
        for a, b, c, d in rects:
            g = rng.uniform(0.8, 1.1)
            hz = rng.random() < 0.5
            L = c - a if hz else d - b
            if L < g + 1.4:
                continue
            m = rng.uniform(0.7 + g / 2, L - 0.7 - g / 2)
            y = (b if hz else a) if rng.random() < 0.5 else (d if hz else c)
            p, q = ((a + m - g / 2, y), (a + m + g / 2, y)) if hz else ((y, b + m - g / 2), (y, b + m + g / 2))
            dw.line([P(*p), P(*q)], fill=0, width=round(t * PX) + 4)
    f = lambda im: np.asarray(im, float).reshape(N, 3, N, 3).mean((1, 3)) >= 0.4
    w = f(wi)
    return dict(wall=w, region=f(ri) | w, court=None)


def tiles(arm, n, seed=0):
    """(n,3,128,128) בוליאני. לביקורת אין חצר: 'החצר' היא החלל הגדול, כדי ששני המודלים יקבלו אותה מטלה."""
    C = calibrate() if arm == "period" else None
    out = np.zeros((n, 3, N, N), bool)
    i, s = 0, seed * 10_000_000
    while i < n:
        h = house(s, C) if arm == "period" else generic(s)
        s += 1
        if h is None:
            continue
        out[i, 0], out[i, 1] = h["wall"], h["region"]
        if h["court"]:
            out[i, 2] = court_mask(h["wall"], h["region"], h["court"])
        else:
            L, ids, a = compartments(h["wall"], h["region"])
            if ids:
                out[i, 2] = L == max(ids, key=lambda k: a[k])
        i += 1
    return out


def mask(t, mode, rng):
    """-> (קיר גלוי, חלון ידוע). window: רואים הכול בתוך מלבן מסובב שמכסה 30-60% מהקיר. dropout: כתמי שוד
    מוחקים 30-60% מהקיר."""
    w = t[0]
    yy, xx = np.mgrid[:N, :N]
    ys, xs = np.where(t[1])
    f = rng.uniform(0.3, 0.6)
    if mode == "window":
        th = rng.uniform(0, np.pi)
        u = xx * np.cos(th) + yy * np.sin(th)
        v = -xx * np.sin(th) + yy * np.cos(th)
        k = rng.integers(len(ys))
        u0, v0 = u[ys[k], xs[k]], v[ys[k], xs[k]]
        r = rng.uniform(0.6, 1.6)
        d = np.maximum(np.abs(u - u0) * r, np.abs(v - v0))
        q = np.quantile(d[w], f)
        return w & (d <= q), d <= q
    z = ni.gaussian_filter(rng.standard_normal((N, N)), rng.uniform(2.5, 7))
    return w & (z <= np.quantile(z[w], 1 - f)), np.zeros((N, N), bool)


def place(wall, region, court=None):
    H, W = wall.shape
    if max(H, W) > N:
        ys, xs = np.where(region | wall)
        wall, region, court = (
            None if a is None else a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1] for a in (wall, region, court)
        )
        H, W = wall.shape
    if max(H, W) > N:
        return None
    o = np.zeros((3, N, N), bool)
    y, x = (N - H) // 2, (N - W) // 2
    o[0, y : y + H, x : x + W] = wall
    o[1, y : y + H, x : x + W] = region | wall
    if court is not None:
        o[2, y : y + H, x : x + W] = court
    return o


def shivta(hold):
    """בתי מגורים ודאיים עם חצר אחת לכל היותר, שנכנסים באריח. hold=True: רק הגושים השמורים."""
    out, ids = [], []
    for r in json.loads((D / "link.json").read_text(encoding="utf-8")):
        if (
            r["plan_id"] is None
            or not r["function_sure"]
            or r["function"] != "domestic"
            or r["n_courts"] > 1
            or (r["block"] in HOLD) != hold
        ):
            continue
        z = np.load(D / f"{r['plan_id']:03d}.npz")
        w, g = z["wall"], z["region"] | z["wall"]
        c = None
        if r["courts_m"]:
            L, i, _ = compartments(w, g)
            x, y = r["courts_m"][0]
            v = L[int(y / RES), int(x / RES)]
            c = (L == v) if v in i else None
        t = place(w, g, c)
        if t is not None:
            out.append(t)
            ids.append(f"b{r['block']}_{r['plan_id']}")
    return np.array(out), ids


UEJ = {
    "III": ("house3", None),
    "XIX": ("house19", None),
    "XII": ("house12_13", (0.62, 0.37)),
    "XIII": ("house12_13", (0.83, 0.80)),
    "XVII": ("house17_18", (0.21, 0.78)),
    "XVIII": ("house17_18", (0.62, 0.37)),
}  # מרכז החיתוך (x, y) יחסית ללוח


def jimal():
    """אתר המבחן השני. 4 מהבתים הם חיתוך של 32 מ' סביב החצר, ולכן כוללים גם קטעים של השכנים."""
    out = []
    for k, (f, c) in UEJ.items():
        z = np.load(ROOT / f"data/external/butler_ummeljimal/geometry/{f}.npz")
        w = z["standing"] | z["restored"]
        if c:
            P = np.pad(w, N)
            y, x = int(c[1] * w.shape[0]) + N, int(c[0] * w.shape[1]) + N
            w = P[y - N // 2 : y + N // 2, x - N // 2 : x + N // 2]
        out.append(place(w, ni.binary_fill_holes(ni.binary_closing(np.pad(w, 9), iterations=7))[9:-9, 9:-9]))
    return np.array(out), list(UEJ)


def fixed_masks(T, per, seed):
    r = []
    for i, t in enumerate(T):
        for mode in ("window", "dropout"):
            for j in range(per):
                v, k = mask(t, mode, np.random.default_rng([seed, i, mode == "window", j]))
                r.append((i, mode, v, k))
    return r


if __name__ == "__main__":
    import time

    t0 = time.time()
    G = {a: tiles(a, 40) for a in ("period", "generic")}
    print("40+40 tiles", round(time.time() - t0, 1), "s")
    S, si = shivta(True)
    J, ji = jimal()
    print(len(S), si, len(J), ji)

    def pic(t, m=None):
        a = np.full((N, N, 3), 255, "uint8")
        a[t[1]] = (225, 235, 215)
        a[t[2]] = (250, 215, 160)
        a[t[0]] = 0
        if m is not None:
            a[t[0] & ~m[0]] = (235, 130, 130)
            a[m[1] & ~t[0]] = a[m[1] & ~t[0]] // 2 + np.array([90, 110, 128], "uint8")
        return Image.fromarray(a).resize((190, 190), 0)

    rng = np.random.default_rng(3)
    rows = [
        [pic(t) for t in G["period"][:8]],
        [pic(t) for t in G["generic"][:8]],
        [pic(t, mask(t, "window", rng)) for t in S[:8]],
        [pic(t, mask(t, "dropout", rng)) for t in S[7:15]],
        [pic(t) for t in J],
    ]
    Z = Image.new("RGB", (8 * 200, 5 * 200), "white")
    for y, r in enumerate(rows):
        for x, im in enumerate(r):
            Z.paste(im, (x * 200, y * 200))
    o = ROOT / "data/external/period_check"
    o.mkdir(exist_ok=True)
    Z.save(o / "tiles.png")

"""מחולל בתי מגורים ביזנטיים (32x32 מ', 0.25 מ' לתא), מכויל לפי מדידות של שבטה בלבד.

הכיול: גדלים, עומק חדר, אורך חדר, חלק החצר ומספר הצדדים נדגמים מהבתים שנמדדו (house_stats.real),
בלי הגושים שב-HOLD, שנשמרים להשוואה. אום אל-ג'ימאל לא משתתף בשום כיול: הוא אתר המבחן.
הבית נבנה סביב חצר: רצועות חדרים בצדדים, רצועה שנייה כשנשאר מקום, עיוות של המרובע וסיבוב חופשי.
"""

import math, random, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
HOLD = {5, 9, 10, 18, 25, 27}
SIZE, RES, PX = 32.0, 0.25, 12  # PX: פיקסלים למטר ברסטר הביניים (3 לתא)


def calibrate():
    from house_stats import real

    R = [r for r in real() if r["block"] not in HOLD and r["n_courts"] <= 1 and r["long"] <= 31]
    return dict(
        size=[(r["long"], r["short"]) for r in R],
        frac=[r["court_frac"] for r in R],
        sides=[max(1, r["sides"]) for r in R],
        depth=[v for r in R for v in r["room_short"]],
        length=[v for r in R for v in r["room_long"]],
        n=len(R),
    )


def split(a, b, C, rng, t, lo=2.8):
    """חלוקת רצועה באורך b-a לחדרים."""
    cuts = [a]
    while b - cuts[-1] > 0:
        L = rng.choice(C["length"] + C["length"] + C["depth"]) * rng.uniform(0.9, 1.1) + t
        L = max(lo, min(10.5, L))
        if b - cuts[-1] - L < lo:
            break
        cuts.append(cuts[-1] + L)
    return cuts + [b]


def layout(rng, C, t):
    """התכנון בלבד, במטרים ובלי עיוות -> רוחב, גובה, חדרים [(מלבן, צד, רצועה)], חצר."""
    W, H = rng.choice(C["size"])
    W *= rng.uniform(0.92, 1.08)
    H *= rng.uniform(0.92, 1.08)
    if rng.random() < 0.5:
        W, H = H, W
    W, H = min(W, 29.5), min(H, 29.5)
    target = max(0.09, min(0.5, rng.choice(C["frac"]) * rng.uniform(0.85, 1.15))) * W * H
    target = max(target, 32.0)
    ns = rng.choice(C["sides"])
    order = ["S", "N", "W", "E"]
    rng.shuffle(order)
    if ns == 2 and rng.random() < 0.7:
        order = rng.choice([["S", "W", "N", "E"], ["N", "E", "S", "W"], ["S", "E", "N", "W"], ["N", "W", "S", "E"]])
    x0, y0, x1, y1 = 0.0, 0.0, W, H
    rooms = []
    k = 0
    dep = lambda: max(2.9, min(6.8, rng.choice(C["depth"]) * rng.uniform(0.92, 1.08) + t))
    while k < 9:  # מקלפים רצועות עד שהחצר מגיעה לשטח היעד
        s = order[k % ns]
        A = (x1 - x0) * (y1 - y0)
        if k >= ns and A <= target * 1.25:
            break
        d = dep()
        span = (y1 - y0) if s in "SN" else (x1 - x0)
        other = (x1 - x0) if s in "SN" else (y1 - y0)
        k += 1
        if span - d < 3.2:
            continue
        need = (A - target) / other
        if k >= ns and need < d and need > 2.9:
            d = need
        c = split(x0, x1, C, rng, t) if s in "SN" else split(y0, y1, C, rng, t)
        for a, b in zip(c, c[1:]):
            r = {"S": (a, y0, b, y0 + d), "N": (a, y1 - d, b, y1), "W": (x0, a, x0 + d, b), "E": (x1 - d, a, x1, b)}[s]
            rooms.append((r, s, k))
        if s == "S":
            y0 += d
        elif s == "N":
            y1 -= d
        elif s == "W":
            x0 += d
        else:
            x1 -= d
    court = (x0, y0, x1, y1)
    out = []
    corner = [
        i for i, (r, s, kk) in enumerate(rooms) if (r[0] < 0.1 or r[2] > W - 0.1) and (r[1] < 0.1 or r[3] > H - 0.1)
    ]
    drop = {rng.choice(corner)} if corner and len(rooms) > 5 and rng.random() < 0.35 else set()
    for i, (r, s, kk) in enumerate(rooms):
        if i in drop:
            continue
        w, h = r[2] - r[0], r[3] - r[1]
        if max(w, h) > 5.2 and rng.random() < 0.12:  # מחיצה פנימית
            f = rng.uniform(0.35, 0.65)
            out += (
                [((r[0], r[1], r[0] + f * w, r[3]), s, kk), ((r[0] + f * w, r[1], r[2], r[3]), s, kk)]
                if w > h
                else [((r[0], r[1], r[2], r[1] + f * h), s, kk), ((r[0], r[1] + f * h, r[2], r[3]), s, kk)]
            )
        else:
            out.append((r, s, kk))
    return W, H, out, court


def house(seed, C):
    rng = random.Random(seed)
    t = rng.uniform(0.55, 0.75)
    W, H, out, court = layout(rng, C, t)
    j = min(0.11 * min(W, H), 2.0)
    Q = np.array([[0, 0], [W, 0], [W, H], [0, H]]) + np.array([[rng.gauss(0, j / 2) for _ in "xy"] for _ in range(4)])
    th = rng.uniform(0, 2 * math.pi)
    Rm = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])

    def warp(x, y):
        u, v = x / W, y / H
        return ((1 - u) * (1 - v) * Q[0] + u * (1 - v) * Q[1] + u * v * Q[2] + (1 - u) * v * Q[3]) @ Rm.T

    B = np.array([warp(x, y) for x, y in ((0, 0), (W, 0), (W, H), (0, H))])
    e = np.ptp(B, axis=0)
    if e.max() > SIZE - 1.2:
        return None  # לא נכנס: דוגמים זרע אחר (השיעור מדווח ב-main)
    off = -B.min(0) + np.array([rng.uniform(0.6, SIZE - e[0] - 0.6), rng.uniform(0.6, SIZE - e[1] - 0.6)])
    P = lambda x, y: tuple((warp(x, y) + off) * PX)
    N = int(SIZE * PX)
    wi, ri = Image.new("L", (N, N)), Image.new("L", (N, N))
    dw, dr = ImageDraw.Draw(wi), ImageDraw.Draw(ri)
    rects = [r for r, *_ in out] + [court]
    for a, b, c, d in rects:
        poly = [P(a, b), P(c, b), P(c, d), P(a, d)]
        dr.polygon(poly, fill=1)
    for a, b, c, d in rects:
        poly = [P(a, b), P(c, b), P(c, d), P(a, d)]
        dw.line(poly + poly[:2], fill=1, width=round(t * PX), joint="curve")
        for p in poly:
            q = t * PX / 2
            dw.ellipse([p[0] - q, p[1] - q, p[0] + q, p[1] + q], fill=1)
    doors = rng.random() < 0.6  # בחלק מהתוכניות האמיתיות לא צוירו פתחים
    if doors:
        for (a, b, c, d), s, kk in out:
            if rng.random() < 0.15:
                continue
            g = rng.uniform(0.8, 1.1)
            horiz = s in "SN"
            L = (c - a) if horiz else (d - b)
            if L < g + 1.4:
                continue
            m = rng.uniform(0.7 + g / 2, L - 0.7 - g / 2)
            y = {"S": d, "N": b, "W": c, "E": a}[s]
            p, q = ((a + m - g / 2, y), (a + m + g / 2, y)) if horiz else ((y, b + m - g / 2), (y, b + m + g / 2))
            dw.line([P(*p), P(*q)], fill=0, width=round(t * PX) + 4)
    f = lambda im: np.asarray(im, float).reshape(128, 3, 128, 3).mean((1, 3)) >= 0.4
    wall = f(wi)
    region = f(ri) | wall
    cc = warp((court[0] + court[2]) / 2, (court[1] + court[3]) / 2) + off
    return dict(wall=wall, region=region, court=(float(cc[1]), float(cc[0])), doors=doors)


def make(n, C, seed=0):
    out, tried = [], 0
    while len(out) < n:
        h = house(seed * 10_000_000 + tried, C)
        tried += 1
        if h:
            out.append(h)
    return out, tried


if __name__ == "__main__":
    from house_stats import real, stats, table

    C = calibrate()
    G, tried = make(300, C)
    R = [r for r in real() if r["n_courts"] == 1 and r["long"] <= 31]
    hold = [r for r in R if r["block"] in HOLD]
    cal = [r for r in R if r["block"] not in HOLD]
    g = [s for s in (stats(h["wall"], h["region"], h["court"]) for h in G) if s]
    print("calibration houses", C["n"], "| made", len(G), "of", tried, "tries | measured", len(g))
    print(f"{'':17s} {'generated':22s} {'calibration':22s} held-out blocks ({len(hold)})")
    table(g, cal, hold)
    print(
        "sides: gen",
        np.bincount([s["sides"] for s in g], minlength=5) / len(g),
        "real",
        np.bincount([r["sides"] for r in R], minlength=5) / len(R),
    )
    Z = Image.new("RGB", (8 * 200, 4 * 200), "white")
    for i, h in enumerate(G[:32]):
        a = np.full((128, 128, 3), 255, "uint8")
        a[h["region"]] = (225, 235, 215)
        a[h["wall"]] = 0
        y, x = (int(v / RES) for v in h["court"])
        a[y - 1 : y + 2, x - 1 : x + 2] = (230, 0, 0)
        Z.paste(Image.fromarray(a).resize((192, 192), 0), (i % 8 * 200, i // 8 * 200))
    o = Path(__file__).resolve().parents[1] / "results/byz_house"
    o.mkdir(exist_ok=True)
    Z.save(o / "samples.png")

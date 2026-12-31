"""ציור מלאכותי של תוכנית חפירה מתוך בית שהאמת שלו ידועה: אבן אחר אבן, סרגל, חץ צפון, תוויות, גבהים וגבול חפירה.

משמש רק לבדיקה: כך יודעים בדיוק איפה הקירות באמת, ואפשר למדוד מה הקריאה הפסידה. תוכניות אמיתיות לא משתתפות.
"""

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ni
from scipy.spatial import cKDTree

RES = 0.25


def font(k):
    for n in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(n, k)
        except OSError:
            pass
    return ImageFont.load_default()


def outline(m, s, smooth=0.09):
    """מסכה ברשת 0.25 מ' -> מסכה בפיקסלים עם קצוות חלקים. smooth: כמה מטרים מחליקים."""
    k = s * RES
    z = ni.zoom(np.pad(m, 2).astype(np.float32), k, order=1)
    z = ni.gaussian_filter(z, smooth * s) > 0.5
    c = int(round(2 * k))
    return z[c:-c, c:-c]


def stones(m, s, r, size=0.42):
    """מחלק את הקיר לאבנים: כל פיקסל שייך לאבן הקרובה. מחזיר תמונה לבנה עם קווי המתאר."""
    ys, xs = np.where(m)
    g = size * s
    gy, gx = np.mgrid[0 : m.shape[0] : g * 0.8, 0 : m.shape[1] : g]
    P = np.stack([gy.ravel(), gx.ravel()], 1) + r.uniform(-0.38, 0.38, (gy.size, 2)) * g
    _, i = cKDTree(P).query(np.stack([ys, xs], 1))
    L = np.zeros(m.shape, int)
    L[ys, xs] = i + 1
    e = np.zeros(m.shape, bool)
    e[1:] |= L[1:] != L[:-1]
    e[:, 1:] |= L[:, 1:] != L[:, :-1]
    line = ni.binary_dilation(e, iterations=max(1, int(round(s / 45))))
    fill = {k: v for k, v in zip(range(1, len(P) + 1), r.choice([255, 255, 255, 236], len(P)))}
    o = np.full(m.shape, 255, np.uint8)
    o[m] = np.vectorize(fill.get)(L[m])
    o[line & ni.binary_dilation(m, iterations=1)] = 0
    return o


def draw(wall, rooms, limit=None, s=40.0, seed=0, bar=None, solid=False, read=0.8, smooth=0.09):
    """wall: קירות שנחפרו (רשת 0.25 מ'). rooms: מסכות של רצפות שנחפרו. limit: מצולע גבול החפירה במטרים.
    מחזיר (תמונה, dict): bar_m, px_per_m, origin (פיקסל של פינת הרשת), labels, text_boxes. read: חלק התוויות
    ש"נקראו", כמו בקריאה האמיתית."""
    r = np.random.default_rng(seed)
    ys, xs = np.where(wall | np.any(rooms, 0) if len(rooms) else wall)
    y0, y1, x0, x1 = max(0, ys.min() - 6), ys.max() + 7, max(0, xs.min() - 6), xs.max() + 7
    w = wall[y0:y1, x0:x1]
    m = outline(w, s, smooth)
    M = int(1.6 * s)
    foot = int(2.6 * s)
    H, W = m.shape[0] + 2 * M + foot, m.shape[1] + 2 * M
    a = np.full((H, W), 255, np.uint8)
    a[M : M + m.shape[0], M : M + m.shape[1]] = np.where(m, 60, 255) if solid else stones(m, s, r)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    f = font(max(11, int(s * 0.3)))
    at = lambda y, x: ((x - x0) * RES * s + M, (y - y0) * RES * s + M)
    T, B = [], []

    def text(t, x, y, kind=None, ok=True):
        b = d.textbbox((x, y), t, font=f, anchor="mm")
        d.rectangle((b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2), fill=255)
        d.text((x, y), t, fill=0, font=f, anchor="mm")
        if ok:
            B.append([int(v) for v in b])
            T.append(dict(kind=kind, num=t.lstrip("WL"), box=[int(v) for v in b])) if kind else None

    if limit is not None:
        P = [at(y / RES, x / RES) for x, y in limit]
        for (ax, ay), (bx, by) in zip(P, P[1:] + P[:1]):
            n = max(1, int(math.hypot(bx - ax, by - ay) / 9))
            for k in range(0, n, 2):
                d.line(
                    [
                        (ax + (bx - ax) * k / n, ay + (by - ay) * k / n),
                        (ax + (bx - ax) * min(n, k + 1) / n, ay + (by - ay) * min(n, k + 1) / n),
                    ],
                    fill=0,
                    width=1,
                )
    for q in rooms:
        if q.sum() < 12:
            continue
        yy, xx = np.unravel_index(ni.distance_transform_edt(q).argmax(), q.shape)
        x, y = at(yy + 0.5, xx + 0.5)
        text(f"L{r.integers(100, 400)}", x, y, "L", r.random() < read)
        if r.random() < 0.6:
            text(f"{311 + (r.uniform(300, 340) - 300) / 80:.2f}", x, y + 0.55 * s, None, r.random() < read)
    if smooth > 0.1:  # קירות באלכסון: תווית כל כמה מטרים לאורך הקיר, בצד שבו יש מקום
        yy, xx = np.where(wall)
        P = [int(r.integers(len(yy)))]
        far = np.hypot(yy - yy[P[0]], xx - xx[P[0]])
        D_ = ni.distance_transform_edt(~wall)
        for _ in range(5):
            P.append(int(far.argmax()))
            far = np.minimum(far, np.hypot(yy - yy[P[-1]], xx - xx[P[-1]]))
        for j in P:
            c = [
                (D_[a, b], a, b)
                for a in range(max(0, yy[j] - 5), min(wall.shape[0], yy[j] + 6))
                for b in range(max(0, xx[j] - 5), min(wall.shape[1], xx[j] + 6))
                if 3 <= D_[a, b] <= 4.5
            ]
            if c:
                _, a, b = c[int(r.integers(len(c)))]
                text(f"W{r.integers(10, 99)}", *at(a, b), "W", r.random() < read)
    L, n = (
        ni.label(np.zeros_like(wall))
        if smooth > 0.1
        else ni.label(ni.binary_opening(wall, np.ones((1, 7))) | ni.binary_opening(wall, np.ones((7, 1))))
    )
    for i, o in enumerate(ni.find_objects(L), 1):
        q = L[o] == i
        if q.sum() < 24:
            continue
        yy, xx = np.where(q)
        j = int(r.integers(len(yy)))
        side = 4.5 if r.random() < 0.5 else -4.5
        hor = np.ptp(xx) > np.ptp(yy)
        y, x = yy[j] + o[0].start + (side if hor else 0), xx[j] + o[1].start + (0 if hor else side)
        if 0 <= int(y) < wall.shape[0] and 0 <= int(x) < wall.shape[1] and not wall[int(y), int(x)]:
            text(f"W{r.integers(10, 99)}", *at(y, x), "W", r.random() < read)
    bar = bar or next(v for v in (2, 5, 10) if v * s > 0.22 * W or v == 10)
    bx, by, c = M, H - int(1.1 * s), 4 if bar == 2 else 5
    for k in range(c):
        d.rectangle(
            (bx + k * bar * s / c, by, bx + (k + 1) * bar * s / c, by + max(5, int(0.14 * s))),
            fill=0 if k % 2 == 0 else 255,
            outline=0,
        )
    for v, x in ((0, bx), (bar, bx + bar * s)):
        d.text((x, by - 0.3 * s), str(v), fill=0, font=f, anchor="mm")
    d.text((bx + bar * s + 0.55 * s, by + 3), "m", fill=0, font=f, anchor="mm")
    nx, ny = W - M, H - int(0.7 * s)
    d.line((nx, ny, nx, ny - 1.5 * s), fill=0, width=2)
    d.polygon([(nx, ny - 1.9 * s), (nx - 0.22 * s, ny - 1.3 * s), (nx + 0.22 * s, ny - 1.3 * s)], fill=0)
    d.text((nx + 0.5 * s, ny - 1.5 * s), "N", fill=0, font=f, anchor="mm")
    return im, dict(
        bar_m=float(bar),
        px_per_m=float(s),
        origin=[float(v) for v in at(0, 0)],
        labels=T,
        text_boxes=B,
        north="up",
        style="solid_fill" if solid else "stone_by_stone_outline",
    )

"""ארבע קבוצות של תקופה וסוג מבנה: בית רומי, בית ביזנטי, כנסייה ביזנטית, בית אסלאמי קדום.

כל הקבוצות מצוירות באותו צייר, עם אותו טווח של עובי קיר, עיוות, סיבוב ופתחים. ההבדל היחיד הוא סימני ההיכר (SIGNS).
האימון על המחולל בלבד. תוכניות אמיתיות משמשות למבחן, ולכן אף אתר מבחן לא נראה באימון.
"""

import json, math, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from byz_house import PX, SIZE, calibrate, layout
from period_data import N, generic, jimal, place, shivta

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT.parent / "data/external"
NAMES = ["unknown", "roman_house", "byzantine_house", "byzantine_church", "islamic_house"]
UNK, ROM, BYZ, CHU, ISL = range(5)
SIGNS = {  # סימן -> מקור. sure=False: סימן מוכר שעוד אין לו אצלנו עמוד מצוטט, ומסומן ככזה גם למשתמש
    "roman_house": [
        ("חצר עם שורת עמודים בשלושה או בארבעה צדדים", "Sepphoris domus; Khirbet el-Muraq (catalog.csv)", True),
        ("אולם אירוח רחב שנפתח לחצר", "Sepphoris domus: triclinium (catalog.csv)", True),
        ("ציר: כניסה, חלל מרכזי, אולם", "פומפיי, היכרות כללית", False),
    ],
    "byzantine_house": [
        ("חדרים ברצועות סביב חצר פתוחה, בלי עמודים", "Röhl 2010; type_card_byz_house.json", True),
        ("מידות חדרים וחצר", "25 בתים משבטה (house_stats)", True),
        ("לחלופין: שורת חדרים וחצר מוקפת קיר", "Butler 1920, צפון סוריה", True),
    ],
    "byzantine_church": [
        ("אולם תווך ושתי סיטראות, 0.41 עד 0.54 מהרוחב לתווך", "Shivta, Avdat, Nessana, Dor (catalog.csv)", True),
        ("אפסיס אחד או שלושה, קוטר 4 עד 5.2 מ'", "Avdat, Shivta, Rehovot (catalog.csv)", True),
        ("שתי שורות של 3 עד 7 עמודים", "Horvat Hesheq, Avdat, Rehovot (catalog.csv)", True),
    ],
    "islamic_house": [
        ("אולם בין שני חדרים צדדיים, מאחורי אכסדרה", "Gabriel 1921, 6 בתי פוסטאט", True),
        ("איוואנים: גומחות שנפתחות לחצר", "Gabriel 1921", True),
        (
            "לחלופין: אולם עם פתח רחב לחצר ודלת לכל חדר צדדי",
            "Amman Citadel, תיאור מילולי (catalog.csv). אתר המבחן, אבל רק הטקסט ולא התוכנית",
            True,
        ),
    ],
}


class Plan:
    """rects: חללים (רצפה וקירות מסביב). lines: קירות נוספים. gaps: פתחים. dots: עמודים (x, y, צלע). apses:
    חצאי עיגול (מרכז, רדיוס)."""

    def __init__(self):
        self.rects, self.floors, self.lines, self.gaps, self.dots, self.apses, self.court = [], [], [], [], [], [], None

    def door(self, a, b, y, vert, g, rng, at=None):  # פתח ברוחב g בקיר מ-a עד b, על הקו y
        if b - a < g + 1.2:
            return
        m = rng.uniform(a + 0.6 + g / 2, b - 0.6 - g / 2) if at is None else at
        self.gaps.append(((y, m - g / 2), (y, m + g / 2)) if vert else ((m - g / 2, y), (m + g / 2, y)))


def colonnade(p, a, b, y, vert, rng, step=None):
    n = max(1, round((b - a) / (step or rng.uniform(2.1, 3.1))))
    s = rng.uniform(0.5, 0.8)
    for i in range(1, n):
        v = a + (b - a) * i / n
        p.dots.append((y, v, s) if vert else (v, y, s))


def strip(p, a, b, y0, y1, vert, face, rng, lo=2.6, hi=5.6, wide=0.0):
    """רצועת חדרים. face: הקו שפונה לחצר. wide: הסיכוי לחדר שפתוח לחצר כמעט לכל רוחבו."""
    c = [a]
    while b - c[-1] > hi or (b - c[-1] > 2 * lo and rng.random() < 0.6):
        c.append(c[-1] + rng.uniform(lo, max(lo + 0.1, min(hi, b - c[-1] - lo))))
    for u, v in zip(c, c[1:] + [b]):
        p.rects.append((y0, u, y1, v) if vert else (u, y0, v, y1))
        p.door(u, v, face, vert, (v - u - 1.25) if rng.random() < wide and v - u > 2.4 else rng.uniform(0.8, 1.2), rng)


def roman_house(rng, C=None):
    p, u = Plan(), rng.uniform
    if rng.random() < 0.3:  # ציר: כניסה, אטריום, אולם
        W, a = u(9, 15), u(4.2, 6.5)
        a = min(a, W - 5.4)
        d0, d1, d2 = u(3, 5), u(6, 10), u(3.5, 5.5)
        m = W / 2 + u(-0.8, 0.8)
        l, r = m - a / 2, m + a / 2
        f = u(0.9, 1.4)
        y1, y2 = d0 + d1, d0 + d1 + d2
        p.rects += [
            (0, 0, m - f, d0),
            (m - f, 0, m + f, d0),
            (m + f, 0, W, d0),
            (l, d0, r, y1),
            (l, y1, r, y2),
            (0, y1, l, y2),
            (r, y1, W, y2),
        ]
        p.court = (l, d0, r, y1)
        p.door(m - f, m + f, d0, False, 1.2, rng, m)
        p.door(m - f, m + f, 0, False, 1.2, rng, m)
        p.door(l, r, y1, False, a * 0.6, rng, m)
        strip(p, d0, y1, 0, l, True, l, rng, 2.3, 4.2, 0.4)
        strip(p, d0, y1, r, W, True, r, rng, 2.3, 4.2, 0.4)
        if rng.random() < 0.5:
            g = u(4.5, 9)
            p.rects.append((0, y2, W, y2 + g))
            colonnade(p, 0, W, y2 + u(1.8, 2.6), False, rng)
            p.door(l, r, y2, False, 1.6, rng, m)
        return p
    cw, cd, amb = u(4.5, 11), u(5, 13), u(1.9, 3)
    s4 = rng.random() < 0.6
    x0, x1, y0, y1 = 0, cw + 2 * amb, 0, cd + amb * (2 if s4 else 1)
    p.rects.append((x0, y0, x1, y1))
    p.court = (amb, amb if s4 else 0, amb + cw, y1 - amb)
    st = u(2.1, 3.1)
    a, b, c, d = p.court
    colonnade(p, y0, y1, a, True, rng, st)
    colonnade(p, y0, y1, c, True, rng, st)
    colonnade(p, a, c, d, False, rng, st)
    p.dots += [(a, d, 0.7), (c, d, 0.7)]
    if s4:
        colonnade(p, a, c, b, False, rng, st)
        p.dots += [(a, b, 0.7), (c, b, 0.7)]
    hd, hw = u(5, 8.5), min(u(5, 8), x1 - 0.5)
    m = x1 / 2
    l, r = m - hw / 2, m + hw / 2
    p.rects.append((l, y1, r, y1 + hd))
    p.door(l, r, y1, False, hw * u(0.4, 0.7), rng, m)  # אולם האירוח
    if l > 2.4:
        p.rects += [(0, y1, l, y1 + hd), (r, y1, x1, y1 + hd)]
        p.door(0, l, y1, False, 1.0, rng)
        p.door(r, x1, y1, False, 1.0, rng)
    for side in "wes":
        q = u(3, 5.2)
        if rng.random() > (0.8 if side != "s" else 0.65):
            continue
        if side == "w":
            strip(p, y0, y1, -q, 0, True, 0, rng, 2.4, 4.8, 0.4)
        elif side == "e":
            strip(p, y0, y1, x1, x1 + q, True, x1, rng, 2.4, 4.8, 0.4)
        else:  # החזית: מסדרון כניסה צר בין חדרים, לפעמים לבדו
            f = u(1.7, 2.4)
            v = u(0.25, 0.75) * (x1 - f)
            p.rects.append((v, -q, v + f, 0))
            p.door(v, v + f, 0, False, f - 1.25 if f > 2.1 else 0.5, rng, v + f / 2)
            p.door(v, v + f, -q, False, 0.5, rng, v + f / 2)
            if rng.random() < 0.7:
                strip(p, 0, v, -q, 0, False, 0, rng, 2.4, 4.8, 0.3)
                strip(p, v + f, x1, -q, 0, False, 0, rng, 2.4, 4.8, 0.3)
    return p


def byzantine_house(rng, C):
    if rng.random() < 0.3:  # שורת חדרים וחצר מוקפת קיר, כמו בסרג'ילה ובדלוזה
        p, u = Plan(), rng.uniform
        W, D, q = u(9, 22), u(6, 16), u(3.6, 6.2)
        strip(p, 0, W, 0, q, False, q, rng, 3.2, 6.4)
        p.court = (0, q, W, q + D)
        p.rects.append(p.court)
        if rng.random() < 0.45:
            v = u(3.2, 5.5)
            l = rng.random() < 0.5
            strip(p, q, q + D * u(0.4, 1), 0 if l else W - v, v if l else W, True, v if l else W - v, rng, 3, 5.5)
            p.court = (v, q, W, q + D) if l else (0, q, W - v, q + D)
        p.door(0, W, q + D, False, 1.4, rng)
        return p
    p = Plan()
    W, H, rooms, court = layout(rng, C, 0.7)
    p.court = court
    p.rects = [r for r, *_ in rooms] + [court]
    for (a, b, c, d), s, _ in rooms:
        if rng.random() < 0.85:
            h = s in "SN"
            p.door(a if h else b, c if h else d, {"S": d, "N": b, "W": c, "E": a}[s], not h, rng.uniform(0.8, 1.1), rng)
    return p


def byzantine_church(rng, C=None):
    p, u = Plan(), rng.uniform
    L, W = u(10.5, 21), 0
    W = min(max(8.2, L * u(0.58, 0.82)), 16)
    nv = W * u(0.41, 0.54)
    a, b = (W - nv) / 2, (W + nv) / 2
    tri = rng.random() < 0.4
    R = min(u(2, 2.6), nv / 2 - 0.3)
    dep = R + u(0.3, 1.2)
    ext = not tri and rng.random() < 0.35
    p.rects.append((0, 0, L, W))
    n = min(7, max(3, round(L / u(2.3, 3.2))))
    s = u(0.5, 0.85)
    for y in (a, b):
        p.dots += [(L * i / (n + 1), y, s) for i in range(1, n + 1)]
    p.apses.append((L, W / 2, R))
    p.gaps.append(((L, W / 2 - R), (L, W / 2 + R)))
    if tri:
        for y in (a / 2, W - a / 2):
            r = min(a / 2 - 0.35, u(1.0, 1.6))
            p.apses.append((L, y, r))
            p.gaps.append(((L, y - r), (L, y + r)))
    if not ext:  # אפסיס פנימי: קיר ישר מאחור וחדרים בצדדים
        p.rects.append((L, 0, L + dep, W))
        if not tri:
            p.lines += [
                [(L, W / 2 - R - 0.1), (L + dep, W / 2 - R - 0.1)],
                [(L, W / 2 + R + 0.1), (L + dep, W / 2 + R + 0.1)],
            ]
            [p.door(*q, L, True, 1.0, rng) for q in ((0, W / 2 - R), (W / 2 + R, W))]
    p.door(a, b, 0, True, u(1.2, 2.2), rng, W / 2)
    if rng.random() < 0.75:
        p.door(0, a, 0, True, 1.0, rng)
        p.door(b, W, 0, True, 1.0, rng)
    if rng.random() < 0.5:
        q = u(2.2, 4)
        p.rects.append((-q, 0, 0, W))
        p.door(a, b, -q, True, 1.6, rng, W / 2)
    if rng.random() < 0.3:
        q = u(3.2, 5.5)
        l = u(0.4, 0.9) * L
        p.rects.append((0, W, l, W + q))
        p.door(0, l, W, False, 1.1, rng)
    return p


def islamic_house(rng, C=None):
    p, u = Plan(), rng.uniform
    if rng.random() < 0.5:
        cw, cd, hd, hall = u(6, 11), u(6, 11), u(4, 6.2), u(4.4, 6.4)
        a, b = u(2.6, 4.6), u(2.6, 4.6)
        W = max(cw, a + hall + b)
        a += (W - a - hall - b) / 2
        m = a + hall / 2
        p.court = (0, 0, W, cd)
        p.rects += [p.court, (0, cd, a, cd + hd), (a, cd, a + hall, cd + hd), (a + hall, cd, W, cd + hd)]
        p.door(a, a + hall, cd, False, u(1.8, 2.6), rng, m)
        p.door(cd, cd + hd, a, True, 1.0, rng)
        p.door(cd, cd + hd, a + hall, True, 1.0, rng)
        for side in rng.sample("wes", rng.choice([1, 2, 2, 3])):
            q = u(3, 5.4)
            if side == "w":
                strip(p, 0, cd, -q, 0, True, 0, rng, 2.8, 5.6)
            elif side == "e":
                strip(p, 0, cd, W, W + q, True, W, rng, 2.8, 5.6)
            else:
                strip(p, 0, W, -q, 0, False, 0, rng, 2.8, 5.6)
        return p
    cw, cd, pd, hd = u(4.6, 9.2), u(4.8, 9.4), u(2, 3), u(3, 6.2)
    hall, m = cw * u(0.42, 0.56), cw / 2
    l, r = m - hall / 2, m + hall / 2
    sw = [u(1.6, 3.4), u(1.6, 3.4)]
    X0, X1 = min(0, l - sw[0]), max(cw, r + sw[1])
    y1, y2 = cd + pd, cd + pd + hd
    p.court = (0, 0, cw, cd)
    p.rects += [(0, 0, cw, y1), (X0, y1, l, y2), (l, y1, r, y2), (r, y1, X1, y2)]
    p.gaps.append(((l + 0.2, y1), (r - 0.2, y1)))
    p.door(X0, l, y1, False, 0.9, rng, (max(X0, 0) + l) / 2)
    p.door(r, X1, y1, False, 0.9, rng, (r + min(X1, cw)) / 2)
    p.dots += [(l, cd, u(0.7, 1.1)), (r, cd, u(0.7, 1.1))]
    for side in "lrb":
        if rng.random() > 0.72:
            continue
        E = cw if side == "b" else cd
        q = min(u(1.8, 3.6), E - 1.6)
        a = E / 2 - q / 2 + u(-0.6, 0.6)
        c, d = a + q, u(1, 4.2)
        p.rects.append({"l": (-d, a, 0, c), "r": (cw, a, cw + d, c), "b": (a, -d, c, 0)}[side])
        p.gaps.append(
            {
                "l": ((0, a + 0.15), (0, c - 0.15)),
                "r": ((cw, a + 0.15), (cw, c - 0.15)),
                "b": ((a + 0.15, 0), (c - 0.15, 0)),
            }[side]
        )
    if rng.random() < 0.55:  # אגף חדרים נוסף בצד אחד, מעבר לחצר
        q = u(2.6, 4.5)
        x = max([cw, X1] + [r[2] for r in p.rects]) if rng.random() < 0.5 else None
        if x is not None:
            strip(p, 0, y2, x, x + q, True, x, rng)
            p.floors.append((cw, 0, x, y1))
        else:
            x = min([0, X0] + [r[0] for r in p.rects])
            strip(p, 0, y2, x - q, x, True, x, rng)
            p.floors.append((x, 0, 0, y1))
    return p


MAKE = [None, roman_house, byzantine_house, byzantine_church, islamic_house]


def draw(p, rng, info=None):
    """הצייר המשותף. לא יודע לאיזו קבוצה התוכנית שייכת. info: רשימה שמקבלת את קשתות האפסיסים בתאים (למודל העובדות)."""
    t = rng.uniform(0.42, 0.95)
    A = np.array(p.rects)
    x0, y0 = A[:, :2].min(0)
    x1, y1 = A[:, 2:].max(0)
    for cx, cy, r in p.apses:
        x1 = max(x1, cx + r)
    W, H = x1 - x0, y1 - y0
    k = rng.uniform(0.94, 1.06)
    j = min(0.07 * min(W, H), 1.4) / 2
    Q = np.array([[0, 0], [W, 0], [W, H], [0, H]]) + np.array([[rng.gauss(0, j) for _ in "xy"] for _ in range(4)])
    th = rng.uniform(0, 2 * math.pi)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * k
    fl = rng.random() < 0.5

    def warp(x, y):
        u, v = (x - x0) / W, (y - y0) / H
        u = 1 - u if fl else u
        return ((1 - u) * (1 - v) * Q[0] + u * (1 - v) * Q[1] + u * v * Q[2] + (1 - u) * v * Q[3]) @ R.T

    B = np.array([warp(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
    e = np.ptp(B, axis=0)
    if e.max() > SIZE - 1.2:
        return None
    off = -B.min(0) + np.array([rng.uniform(0.6, SIZE - v - 0.6) for v in e])
    P = lambda x, y: tuple((warp(x, y) + off) * PX)
    box = lambda r: [P(r[0], r[1]), P(r[2], r[1]), P(r[2], r[3]), P(r[0], r[3])]
    n = int(SIZE * PX)
    wi, ri, ci = (Image.new("L", (n, n)) for _ in "abc")
    dw, dr = ImageDraw.Draw(wi), ImageDraw.Draw(ri)
    w = round(t * PX)

    def wall(q):
        dw.line(q, fill=1, width=w, joint="curve")
        for a in q:
            dw.ellipse([a[0] - w / 2, a[1] - w / 2, a[0] + w / 2, a[1] + w / 2], fill=1)

    arc = lambda cx, cy, r: [P(cx + r * math.sin(a), cy - r * math.cos(a)) for a in np.linspace(0, math.pi, 17)]
    for r in p.rects + p.floors:
        dr.polygon(box(r), fill=1)
    for a in p.apses:
        dr.polygon(arc(*a), fill=1)
    if info is not None:
        info += [np.array(arc(*a)) / 3 for a in p.apses]
    for r in p.rects:
        wall(box(r) + box(r)[:1])
    for l in p.lines:
        wall([P(*q) for q in l])
    for a in p.apses:
        wall(arc(*a))
    if rng.random() < 0.8:  # בחלק מהתוכניות האמיתיות לא צוירו פתחים
        for a, b in p.gaps:
            dw.line([P(*a), P(*b)], fill=0, width=w + 5)
    for x, y, s in p.dots if rng.random() < 0.65 else []:
        dw.polygon(box((x - s / 2, y - s / 2, x + s / 2, y + s / 2)), fill=1)
    if p.court:
        ImageDraw.Draw(ci).polygon(box(p.court), fill=1)
    g = lambda im: np.asarray(im, float).reshape(N, 3, N, 3).mean((1, 3)) >= 0.4
    m = g(wi)
    return np.stack([m, g(ri) | m, g(ci) & ~m])


def _chunk(a):
    g, n, seed = a
    C = calibrate()
    out = []
    s = seed
    while len(out) < n:
        s += 1
        if g == UNK:
            h = generic(s)
            z = None if h is None else np.stack([h["wall"], h["region"], np.zeros_like(h["wall"])])
        else:
            rng = random.Random(s * 5 + g)
            z = draw(MAKE[g](rng, C), rng)
        if z is not None:
            out.append(z)
    return np.packbits(np.array(out), axis=-1)


def make(g, n, seed=0, workers=8):
    if n < 200:
        return np.unpackbits(_chunk((g, n, seed * 10_000_000)), axis=-1).astype(bool)
    q = [n // 16 + (i < n % 16) for i in range(16)]
    with ProcessPoolExecutor(workers) as ex:
        return np.unpackbits(
            np.concatenate(list(ex.map(_chunk, [(g, v, seed * 10_000_000 + i * 200_000) for i, v in enumerate(q)]))),
            axis=-1,
        ).astype(bool)


def mask(t, mode, rng, vis=None):
    """כמו period_data.mask, אבל בחצי מהמקרים רואים רק 5% עד 30% מהקיר. vis: שיעור קבוע, למבחן."""
    f = vis if vis is not None else rng.uniform(0.05, 0.3) if rng.random() < 0.5 else rng.uniform(0.3, 0.65)
    w = t[0]
    yy, xx = np.mgrid[:N, :N]
    if mode == "window":
        ys, xs = np.where(t[1])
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
    return w & (z <= np.quantile(z[w], f)), np.zeros((N, N), bool)


def crop(w, r):
    """מבנה שלא נכנס ב-32 מ' נחתך סביב מרכז הקירות."""
    t = place(w, r)
    if t is not None:
        return t
    y, x = (int(v.mean()) for v in np.where(w))
    c = [np.pad(q, N)[y + N // 2 : y + N // 2 + N, x + N // 2 : x + N // 2 + N] for q in (w, r | w)]
    return np.stack(c + [np.zeros_like(c[0])])


def closed(t):
    """חלק מהיקף המבנה שיש לאורכו קיר. במפת פומפיי חסרים קירות רבים."""
    r = np.pad(t[1], 1)
    e = (r & ~ni.binary_erosion(r))[1:-1, 1:-1]
    return float((ni.distance_transform_edt(~t[0]) <= 6)[e].mean())


def side():
    """מבנים שאינם במבחן, לכוונון המחולל."""
    from multi_data import fustat, roman, split_pompeii

    P = [roman(b, random.Random(0), True) for b in split_pompeii()[0]]
    P = [t for t in P if closed(t) >= 0.8]
    F = fustat()
    S, si = shivta(False)
    return dict(
        pompeii_side=(ROM, P, [str(i) for i in range(len(P))]),
        fustat=(ISL, list(F.values()), list(F)),
        shivta_side=(BYZ, list(S), si),
    )


def real():
    """{אתר: (קבוצה, תוכניות, שמות)}. אף אחת מאלה לא באימון. syria_houses שימש לעיצוב הווריאנט של שורת חדרים,
    ולכן מדווח בנפרד ולא נכנס לפסיקה."""
    from multi_data import levant_islamic, roman, split_pompeii
    from train_multi2 import uej_churches

    G = EXT / "period_sources/geometry"
    o = {}
    S, si = shivta(True)
    J, ji = jimal()
    U = uej_churches()
    I = levant_islamic()
    te = split_pompeii()[1]
    o["shivta"] = (BYZ, list(S), si)
    o["umm_el_jimal"] = (BYZ, list(J), ji)
    o["uej_churches"] = (CHU, list(U.values()), list(U))
    o["jordan"] = (ISL, list(I.values()), list(I))
    P = [(roman(b, random.Random(0), True), str(b[2])) for b in te]
    P = [q for q in P if closed(q[0]) >= 0.8]
    o["pompeii"] = (ROM, [q[0] for q in P], [q[1] for q in P])
    for site, f, keep, g in (
        (
            "syria_houses",
            "syria",
            lambda m: m["kind"] == "house" and m["period"] == "byzantine" and "town plan" not in m["source"],
            BYZ,
        ),
        ("constantinople", "constantinople", lambda m: m["kind"] == "church" and m["phase"] == "original", CHU),
    ):
        z = np.load(G / f"{f}.npz")
        M = json.loads((G / f"{f}.json").read_text(encoding="utf-8"))
        k = [n for n in z.files if keep(M[n])]
        o[site] = (g, [crop(*z[n]) for n in k], k)
    return o


def pic(t, s=190):
    a = np.full((N, N, 3), 255, "uint8")
    a[t[1]] = (225, 235, 215)
    a[t[2]] = (250, 215, 160)
    a[t[0]] = 0
    return Image.fromarray(a).resize((s, s), 0)


if __name__ == "__main__":
    Z = Image.new("RGB", (1600, 1600), "white")
    rows = []
    for g in (ROM, BYZ, CHU, ISL):
        X = make(g, 16, 7)
        rows += [X[:8], X[8:]]
    [Z.paste(pic(t), (x * 200, y * 200)) for y, r in enumerate(rows) for x, t in enumerate(r)]
    o = ROOT / "results/groups_v1"
    o.mkdir(parents=True, exist_ok=True)
    Z.save(o / "samples.png")
    T = real()
    print({k: (NAMES[g], len(x)) for k, (g, x, _) in T.items()})
    Z = Image.new("RGB", (1600, 1400), "white")
    [Z.paste(pic(t), (x * 200, y * 200)) for y, (g, X, _) in enumerate(T.values()) for x, t in enumerate(X[:8])]
    Z.save(EXT / "period_check/groups_real.png")

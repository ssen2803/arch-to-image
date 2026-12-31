"""תוכניות באטלר (Umm idj-Djimal, 1913, רשות הציבור) -> מסכות קירות במטרים.

שתי שכבות: standing = קיר שצויר בשחור (נמדד בשטח), restored = קיר מקווקו (השלמה של באטלר).
קנה המידה נקבע ממידה כתובה אחת לפחות, ונבדק מול שנייה: המרחק הפנוי בין שני קירות סביב נקודת זרע.
הקואורדינטות נקראו בעין מגיליונות הבדיקה (crop.py). הרצה: מתיקיית הפרויקט.
"""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni

ROOT = Path(__file__).resolve().parents[2] / "data/external/butler_ummeljimal"
# name: (page, type, period/date, cell x0,y0,scale, include box, exclude boxes, [(seed x,y, axis, metres)])
P = {
    "temple": (
        12,
        "temple",
        "Nabataean",
        0,
        0,
        0.639,
        (125, 125, 380, 445),
        [],
        [(250, 280, "h", 8.0), (300, 250, "v", 6.8)],
    ),
    "praetorium": (
        21,
        "civic",
        "371 (?)",
        650,
        0,
        0.276,
        (680, 65, 1080, 620),
        [],
        [(775, 200, "h", 9.40), (775, 200, "v", 7.70)],
    ),
    "barracks": (
        28,
        "military",
        "c. 412",
        1300,
        0,
        0.156,
        (1405, 175, 1730, 512),
        [],
        [("box", 1410, 1610, "h", 33.5), ("box", 180, 508, "v", 55.0)],
    ),
    "julianos": (
        36,
        "church",
        "345",
        0,
        640,
        0.320,
        (50, 670, 500, 1240),
        [(478, 810, 600, 900)],
        [(183, 940, "h", 8.35), (370, 780, "h", 7.0), (320, 780, "v", 6.75)],
    ),
    "masechos": (
        37,
        "church",
        "",
        650,
        640,
        0.426,
        (712, 720, 922, 1225),
        [],
        [(809, 960, "h", 8.35), (809, 885, "h", 6.10, 10), (809, 770, "h", 4.23, 20)],
    ),
    "southeast": (
        40,
        "church",
        "",
        1300,
        640,
        0.541,
        (1338, 755, 1565, 1215),
        [],
        [(1459, 935, "h", 7.80), (1459, 985, "h", 4.65, 10)],
    ),
    "east": (
        41,
        "church",
        "",
        0,
        0,
        0.412,
        (55, 60, 592, 492),
        [],
        [(145, 290, "h", 8.0, 20), (295, 245, "h", 5.85, 30), (240, 250, "v", 7.40)],
    ),
    "chapel_e": (
        41,
        "church",
        "",
        650,
        0,
        0.639,
        (760, 118, 1062, 545),
        [],
        [(860, 380, "h", 6.70), (1003, 420, "h", 3.25)],
    ),
    "double": (
        42,
        "church",
        "",
        1300,
        0,
        0.502,
        (1390, 80, 1800, 565),
        [(1705, 495, 1800, 640)],
        [(1500, 260, "h", 9.12), (1690, 420, "h", 6.76), (1590, 350, "v", 15.30, 20)],
    ),
    "cathedral": (
        46,
        "church",
        "557",
        0,
        640,
        0.412,
        (55, 720, 585, 1082),
        [(55, 700, 440, 806)],
        [(300, 1040, "h", 22.70), (515, 775, "h", 7.20)],
    ),
    "southwest": (
        49,
        "church",
        "",
        650,
        640,
        0.293,
        (684, 712, 1198, 1232),
        [],
        [(760, 870, "h", 10.80), (712, 870, "v", 17.60), (720, 1030, "v", 4.20, 30)],
    ),
    "north": (
        50,
        "church",
        "",
        1300,
        640,
        0.541,
        (1412, 750, 1752, 1160),
        [],
        [(1535, 1000, "h", 10.60), (1447, 1000, "v", 13.0)],
    ),
    "northeast": (
        50,
        "church",
        "",
        0,
        0,
        0.502,
        (62, 180, 396, 608),
        [(340, 180, 400, 425)],
        [(180, 440, "h", 9.80), (100, 440, "v", 14.60)],
    ),
    "west": (
        53,
        "church",
        "",
        650,
        0,
        0.370,
        (694, 82, 926, 584),
        [],
        [("box", 765, 862, "h", 6.70), ("box", 98, 165, "v", 4.50)],
    ),
    "klaudianos": (
        54,
        "church",
        "",
        1300,
        0,
        0.320,
        (1338, 55, 1812, 590),
        [(1300, 55, 1465, 190), (1541, 155, 1553, 320), (1729, 225, 1743, 280)],
        [(1640, 250, "h", 15.85), (1640, 250, "v", 15.80), (1510, 455, "h", 11.10, 15), (1700, 400, "h", 6.28, 20)],
    ),
    "numerianos": (
        58,
        "church",
        "",
        0,
        640,
        0.412,
        (66, 732, 575, 1088),
        [],
        [(465, 905, "h", 11.80), (215, 835, "h", 9.60, 15), (330, 918, "h", 3.15, 15)],
    ),
    "house19": (
        63,
        "house",
        "",
        650,
        640,
        0.462,
        (745, 732, 1215, 960),
        [(822, 750, 868, 797), (824, 884, 912, 950)],
        [(900, 850, "h", 8.30), (785, 785, "h", 2.65)],
    ),
    "house3": (
        66,
        "house",
        "",
        1300,
        640,
        0.512,
        (1322, 670, 1885, 1070),
        [(1396, 816, 1550, 897), (1650, 816, 1730, 862)],
        [(1535, 700, "h", 6.85), (1725, 700, "h", 5.30)],
    ),
    "house17_18": (
        67,
        "house",
        "",
        0,
        0,
        0.256,
        (60, 98, 578, 490),
        [],
        [(170, 370, "h", 12.0), (345, 125, "h", 6.40)],
    ),
    "house12_13": (
        72,
        "house",
        "",
        650,
        0,
        0.299,
        (712, 70, 1160, 575),
        [(650, 185, 788, 600), (988, 408, 1001, 494)],
        [
            (970, 275, "h", 20.32),
            (1035, 520, "h", 7.10),
            (1035, 520, "v", 15.40),
            (900, 155, "h", 8.60, 10),
            (1040, 205, "h", 9.50, 10),
            (1125, 270, "h", 3.56, 30),
        ],
    ),
}
# חציון המידות על פני כל הלוחות (מודפס בסוף ההרצה); מכריע רק כשאין הסכמה בתוך הלוח; n_ok=1 פירושו קנה מידה לא
# מאומת
PPM = 39.1
disk = lambda r: (lambda a: (a[0] ** 2 + a[1] ** 2) <= r * r)(np.mgrid[-int(r) : int(r) + 1, -int(r) : int(r) + 1])


def span(m, x, y, ax):
    line = m[y] if ax == "h" else m[:, x]
    c = x if ax == "h" else y
    a, b = np.where(line[:c])[0], np.where(line[c:])[0]
    return (c + b[0]) - (a[-1] + 1) if len(a) and len(b) else np.nan


def rspan(m, x, y, ax, half=60, step=4):
    """חציון על פני שורות סמוכות, בלי זרעים שנפלו על דיו: עמיד לספרות, לקווי מידה ולעמודים."""
    v = []
    for o in range(-half, half + 1, step):
        a, b = (x, y + o) if ax == "h" else (x + o, y)
        if 0 <= b < m.shape[0] and 0 <= a < m.shape[1] and not m[b, a]:
            v.append(span(m, a, b, ax))
    v = [q for q in v if np.isfinite(q)]
    return float(np.median(v)) if len(v) >= 5 else np.nan


def extract(k):
    pg, typ, date, cx, cy, s, box, ex, dims = P[k]
    g = np.array(Image.open(ROOT / f"crops/{k}.png"))
    ink = g < 128
    X = lambda v: int(round((v - cx) / s))
    Y = lambda v: int(round((v - cy - 18) / s))
    keep = np.zeros_like(ink)
    keep[max(0, Y(box[1])) : Y(box[3]), max(0, X(box[0])) : X(box[2])] = 1
    for e in ex:
        keep[max(0, Y(e[1])) : max(0, Y(e[3])), max(0, X(e[0])) : max(0, X(e[2]))] = 0
    ink = ink & keep
    lab, n = ni.label(ink, np.ones((3, 3)))
    a = np.bincount(lab.ravel())
    a[0] = 0
    big = a[lab] > 2500  # בלי ספרות ואותיות
    solid = ni.binary_opening(ink & big, disk(6))
    sc = []
    hatch0 = ni.binary_opening(ni.binary_closing(ink, disk(4)), disk(7))
    for d in dims:
        px = (d[2] - d[1]) / s if d[0] == "box" else rspan(solid | hatch0, X(d[0]), Y(d[1]), d[2], *(d[4:] or (60,)))
        sc.append(px / (d[4] if d[0] == "box" else d[3]))
    # הסכמה בתוך הלוח: הקבוצה הגדולה ביותר של מידות בטווח 6%; PPM מכריע רק בשוויון
    fin = [v for v in sc if np.isfinite(v)]
    ok = max(
        ([v for v in fin if abs(v / c - 1) <= 0.06] for c in fin), key=lambda q: (len(q), -abs(np.median(q) / PPM - 1))
    )
    ppm = float(np.median(ok))
    return dict(
        name=k,
        page=pg,
        type=typ,
        date=date,
        ppm=ppm,
        scales=[round(float(v), 1) for v in sc],
        n_ok=len(ok),
        ink=ink,
        g=g,
    )


def layers(e):
    s, ink = e["ppm"], e["ink"]
    solid = ni.binary_opening(ink, disk(max(3, 0.13 * s)))
    solid = ni.binary_dilation(solid, disk(2)) & ink
    clo = ni.binary_closing(ink, disk(max(3, 0.10 * s)))
    band = ni.binary_opening(clo, disk(0.22 * s)) & ~ni.binary_dilation(solid, disk(0.12 * s))
    lab, n = ni.label(ni.binary_opening(band, disk(0.12 * s)))
    if n:
        a = np.bincount(lab.ravel()) / s**2
        band = np.isin(lab, [i for i in range(1, n + 1) if a[i] >= 0.35])
    lab, n = ni.label(solid)
    a = np.bincount(lab.ravel()) / s**2
    solid = np.isin(lab, [i for i in range(1, n + 1) if a[i] >= 0.12])
    return solid, band


def rooms(u, s, res=0.05):
    """חדרים סגורים: פתחים עד ~1.4 מ' נסתמים; מה שמחובר לחוץ נזרק. מחזיר (צד קצר, צד ארוך, שטח) במטרים."""
    w = np.pad(grid(u, s, res), 40)
    f = ~w
    d = ni.distance_transform_edt(f) * res
    core, n = ni.label(d > 0.7)
    bg = core[0, 0]
    out = []
    near = ni.distance_transform_edt(core == 0, return_distances=False, return_indices=True)
    full = np.where(f & (d > 0), core[tuple(near)], 0)
    for i in range(1, n + 1):
        if i == bg:
            continue
        ys, xs = np.where(full == i)
        a = len(ys) * res**2
        if a < 3:
            continue
        P_ = np.c_[xs, ys] * res
        best = None
        for t in np.radians(np.arange(0, 90, 3)):
            q = P_ @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            e = np.ptp(np.percentile(q, [1, 99], axis=0), axis=0)
            if best is None or e.prod() < best.prod():
                best = e
        out.append((round(float(best.min()), 2), round(float(best.max()), 2), round(a, 1)))
    return sorted(out, key=lambda r: -r[2])


def grid(m, s, res=0.25):
    ys, xs = (np.arange(m.shape[i]) / (s * res) for i in (0, 1))
    H, W = int(ys[-1]) + 1, int(xs[-1]) + 1
    c = np.zeros((H, W))
    t = c.copy()
    yy = np.repeat(ys.astype(int), m.shape[1])
    xx = np.tile(xs.astype(int), m.shape[0])
    np.add.at(c, (yy, xx), m.ravel())
    np.add.at(t, (yy, xx), 1)
    return c / t >= 0.4


if __name__ == "__main__":
    out = ROOT / "geometry"
    out.mkdir(exist_ok=True)
    meta = []
    for k in P:
        e = extract(k)
        so, re_ = layers(e)
        u = so | re_
        ys, xs = np.where(u)
        sl = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        s = e["ppm"]
        np.savez_compressed(out / f"{k}.npz", standing=grid(so[sl], s), restored=grid(re_[sl], s), res=0.25)
        dt = ni.distance_transform_edt(so[sl])
        th = 2 * np.median(dt[(dt == ni.maximum_filter(dt, 5)) & (dt > 0.1 * s)]) / s
        meta.append(
            dict(
                name=k,
                page=e["page"],
                type=e["type"],
                date=e["date"],
                ppm=round(s, 1),
                scales=e["scales"],
                n_ok=e["n_ok"],
                rooms=rooms(u[sl], s),
                w_m=round(so[sl].shape[1] / s, 1),
                h_m=round(so[sl].shape[0] / s, 1),
                wall_thick_m=round(float(th), 2),
                standing_m2=round(float(so.sum()) / s**2, 1),
                restored_m2=round(float(re_.sum()) / s**2, 1),
            )
        )
        v = np.stack([e["g"]] * 3, -1).astype(float)
        v = 160 + v * 0.37
        v[so] = (200, 30, 30)
        v[re_] = (30, 90, 220)
        Image.fromarray(v.clip(0, 255).astype("uint8")[sl]).save(out / f"{k}_overlay.png")
        print({a: b for a, b in meta[-1].items() if a in ("name", "ppm", "n_ok", "w_m", "h_m", "rooms")})
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    al = [(m["name"], v / m["ppm"] - 1) for m in meta for v in m["scales"] if np.isfinite(v)]
    print(
        "dims:",
        len(al),
        "| within 6% of own plate:",
        sum(abs(e) <= 0.06 for _, e in al),
        "| unverified plates:",
        [m["name"] for m in meta if m["n_ok"] < 2],
        "| ppm range",
        min(m["ppm"] for m in meta),
        max(m["ppm"] for m in meta),
    )

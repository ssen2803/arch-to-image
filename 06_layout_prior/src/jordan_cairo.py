"""ירדן (Brünnow-Domaszewski 1905) וקהיר (Briggs 1924) -> תאים של 0.25 מ' (קיר, פנים). מקומי בלבד.

קיר מקווקו = אזור שצפיפות הדיו בו גבוהה, אחרי טשטוש ברוחב הקווקוו. קיר שחור (Briggs) = כמו Butler.
הגזרות נוצרו מהסריקות בקנה מידה קבוע (Brünnow: 3 פיקסלים לנקודה; Briggs: גובה עמוד 2400). ppm = פיקסלים למטר
בגזרה, ממידות מודפסות.
period לפי הספר, או לפי זיהוי מודרני; מה ששנוי במחלוקת הוא unknown.
"""

import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from syria_geometry import OUT, RES, tile

E = OUT.parent
S = np.ones((3, 3))
# שם: (ppm, תקופה, סוג, האם מבחן)
B = {
    "mutrab": (28.0, "roman", "fort", 0),
    "daganiya": (14.5, "roman", "fort", 0),
    "fityan": (18.6, "roman", "fort", 0),
    "bint": (47.7, "roman", "tower", 0),
    "rukbe": (76.5, "roman", "tower", 0),
    "rishan": (68.0, "roman", "tower", 0),
    "t352": (67.3, "roman", "tower", 0),
    "sahl": (169.0, "roman", "tomb", 0),
    "mighaz": (55.7, "roman", "tower", 1),
    "bshir": (25.4, "roman", "fort", 1),
    "al": (23.1, "roman", "tower", 1),
    "weli": (85.0, "unknown", "tower", 0),
    "rasas_room": (75.8, "byzantine", "house", 0),
    "zebib": (24.0, "unknown", "caravanserai", 0),
    "zebib3": (56.6, "unknown", "other", 0),
    "qastal": (19.4, "early_islamic", "palace", 0),
    "mshatta_main": (28.6, "early_islamic", "palace", 0),
    "mshatta_gate": (28.1, "early_islamic", "palace", 0),
    "walid": (25.9, "early_islamic", "caravanserai", 1),
    "musherife": (30.3, "unknown", "tower", 1),
    "ramadan": (28.1, "unknown", "tower", 1),
    "manahir": (36.9, "unknown", "caravanserai", 0),
    "manahir_mosque": (36.7, "unknown", "mosque", 0),
}
G = {
    "p134": (5.31, "mamluk", "mosque", 0),
    "p138": (14.6, "mamluk", "madrasa", 0),
    "p153": (5.4, "mamluk", "madrasa", 0),
    "p183": (10.9, "mamluk", "madrasa", 1),
    "p184": (23.5, "mamluk", "madrasa", 1),
    "p109": (16.3, "fatimid", "mosque", 0),
    "p105": (16.25, "fatimid", "mosque", 1),
    "p121": (11.8, "crusader", "church", 1),
}


def hatched(a, ppm):
    a = a.astype(float)
    q = ni.zoom(a, 0.125, order=1)
    bg = ni.gaussian_filter(ni.percentile_filter(q, 85, size=25), 6)
    bg = ni.zoom(bg, np.array(a.shape) / bg.shape, order=1)
    ink = np.clip((bg - a) / bg, 0, 0.6)
    sg = float(np.clip(0.13 * ppm, 2.2, 5.5))
    d = ni.gaussian_filter(ink, sg)
    hi = np.percentile(d[d > 0.08], 60)
    k = d > 0.5 * hi
    r = min(max(2, round(0.3 * ppm)), 12)
    disk = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r
    k = ni.binary_opening(k, disk)
    return drop(ni.binary_closing(np.pad(k, r + 1), disk)[r + 1 : -r - 1, r + 1 : -r - 1], ppm, 1.0)


def black(a, ppm):
    a = a.astype(float)
    a = a + (225 - np.percentile(a, 80))
    return drop(ni.binary_opening(a < 105, S), ppm)


# בלי כיתוב ובניינים שכנים
CROP = {"p134": np.s_[:650], "p153": np.s_[:870, :530], "p121": np.s_[150:735, 140:600]}
CLOSE = {"p138": 30, "p121": 22, "mshatta_main": 26, "ramadan": 26, "qastal": 30, "manahir": 26}


def drop(k, ppm, m2=0.5):
    L, n = ni.label(k, S)
    c = np.bincount(L.ravel())
    c[0] = 0
    return k & (c[L] > m2 * ppm**2)


def one(n):
    if n in B:
        p, per, kind, t = B[n]
        a = np.asarray(Image.open(E / f"brunnow2/crops/{n}.png"))
        w = hatched(a, p)
        src = "Bruennow-Domaszewski II"
    else:
        p, per, kind, t = G[n]
        a = np.asarray(Image.open(E / f"briggs1924/crops/{n}.png"))[CROP.get(n, np.s_[:])]
        w = black(a, p)
        src = "Briggs 1924"
    o = tile(w, p, CLOSE.get(n, 12))
    ys, xs = np.where(o[0])
    s = np.s_[:, ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    o = o[s]
    return (
        n,
        o,
        dict(
            kind=kind,
            period=per,
            test=t,
            region="Jordan" if n in B else "Gaza" if n == "p121" else "Cairo",
            source=src,
            ppm=p,
            size_m=[round(float(v) * RES, 1) for v in o.shape[1:]],
        ),
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        R = list(ex.map(one, [*B, *G]))
    np.savez_compressed(OUT / "jordan_cairo.npz", **{n: o for n, o, _ in R})
    (OUT / "jordan_cairo.json").write_text(json.dumps({n: m for n, _, m in R}, indent=1), encoding="utf-8")
    W = 8
    Z = Image.new("RGB", (W * 236, -(-len(R) // W) * 250), "white")
    for j, (n, o, m) in enumerate(R):
        im = Image.fromarray(np.where(o[0], 0, np.where(o[1], 205, 255)).astype("uint8"))
        f = 230 / max(im.size)
        im = im.resize((int(im.width * f), int(im.height * f)), 0)
        Z.paste(im, (j % W * 236, j // W * 250 + 13))
        ImageDraw.Draw(Z).text(
            (j % W * 236, j // W * 250),
            f"{n} {m['size_m']} {m['period'][:8]}{' TEST' if m['test'] else ''}",
            fill="red",
        )
    Z.save(E.parent / "period_check/jordan_cairo.png")
    print(len(R))

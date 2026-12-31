"""Butler 1903 (צפון סוריה): תוכניות שלמות -> קירות ופנים במטרים. מקומי בלבד.

קיר = שחור מלא (עומד) או מוצלל (משוחזר). עמודים בודדים אינם קיר. קנה המידה: ראו PPM ו-check().
"""

import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
B = Path(__file__).resolve().parents[2] / "data/external/period_sources/butler1903"
S8 = np.ones((3, 3))


def whole():
    """מאחד קטעים של אותה תוכנית: רכיב קווי אחד שנוגע בגוש קיר. -> [(עמוד, תיבה, מסכת רכיב)]"""
    K = {}
    out = []
    for i, *b in json.loads((B / "plans.json").read_text()):
        K.setdefault(i, []).append(b)
    for i, bs in K.items():
        a = np.asarray(Image.open(B / f"pages/p{i}.png")).astype(float)
        pap = np.percentile(a[60:-60, 60:-60], 80)
        L, _ = ni.label(ni.binary_dilation(a < pap - 42, S8), S8)
        solid = ni.binary_opening(a < 105, S8)
        ids = {}
        for x0, y0, x1, y1 in bs:
            c = np.bincount(L[y0:y1, x0:x1][solid[y0:y1, x0:x1]])
            ids[int(c.argmax())] = 1
        for k in ids:
            ys, xs = np.where(L == k)
            out.append((i, [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], L == k))
    return out


def walls(a, comp):
    """(עומד, כולל משוחזר) ברזולוציית הסריקה"""
    pap = np.percentile(a, 80)
    a = np.where(comp, a, 255)
    s = ni.binary_opening(a < 105, S8)
    g = ni.gaussian_filter((a < pap - 22).astype(float), 1.8) > 0.6
    r = ni.binary_opening(g, np.ones((6, 6)))
    r = s | r
    L, n = ni.label(r, S8)
    c = np.bincount(L.ravel())
    c[0] = 0
    return s, c[L] >= 70


def inside(a, comp):
    """פנים המבנה: כל מה שסגור בקו המתאר המצויר (כולל דלתות וחלונות שמצוירים בקו דק)."""
    d = (a < np.percentile(a, 80) - 30) & comp
    return ni.binary_opening(
        ni.binary_fill_holes(ni.binary_closing(np.pad(d, 6), S8, iterations=2))[6:-6, 6:-6], np.ones((5, 5))
    )


if __name__ == "__main__":
    T = json.loads((B / "text.json").read_text(encoding="utf-8"))
    import re

    P = whole()
    print(len(P), "whole plans")
    W = 13
    Z = Image.new("RGB", (W * 148, -(-len(P) // W) * 176), "white")
    M = []
    for k, (i, b, comp) in enumerate(P):
        a = np.asarray(Image.open(B / f"pages/p{i}.png")).astype(float)
        s, w = walls(a, comp)
        x0, y0, x1, y1 = b
        c = np.full((y1 - y0, x1 - x0, 3), 255, "uint8")
        g = a[y0:y1, x0:x1]
        c[..., 0] = c[..., 1] = c[..., 2] = np.where(comp[y0:y1, x0:x1], g, 255)
        c[w[y0:y1, x0:x1]] = (230, 120, 40)
        c[s[y0:y1, x0:x1]] = (0, 0, 0)
        im = Image.fromarray(c)
        im.thumbnail((144, 160))
        q = (k % W * 148, k // W * 176)
        Z.paste(im, (q[0], q[1] + 13))
        ImageDraw.Draw(Z).text(q, f"{k}:p{i} {x1 - x0}x{y1 - y0}", fill="red")
        M.append([i, *b])
        d = re.findall(r"\d{1,2}[.,]\d\d ?m|\d\d? (?:by|x) \d\d? cubits|\d{1,2} m\.", T[str(i)])
        print(k, i, x1 - x0, y1 - y0, d[:7])
    Z.save(sys.argv[1])
    print(Z.size)

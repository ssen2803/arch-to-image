"""סוריה הביזנטית -> תאים של 0.25 מ' (קיר, פנים). כנסיות ובתים מ-Butler 1903, סרג'ילה ודלוזה מ-Butler 1920. מקומי בלבד.

קנה מידה: 1903 = 10.1 פיקסלים למטר (11 מידות מ-8 מבנים, 9.9-10.5). 1920 מפורט = 11.5 (check20). מפת סרג'ילה:
נמדד מול התוכניות המפורטות (map_scale).
"""

import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import butler_syria as BS
from multi_data import clean, filled, rastr

E = BS.B.parent
OUT = E / "geometry"
P3, P20 = 10.1, 11.5
RES = 0.25
CH = [
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    25,
    26,
    27,
    28,
    29,
    32,
    35,
    40,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    52,
    53,
    54,
    55,
    63,
]  # 24 = כנסיית סרג'ילה, כפולה; 49 = קירות משוחזרים שלא נקראו; 4 = גל אבנים שנקרא כקיר
HO = [13, 14, 15, 16, 33, 62]
ROM_HO = [2]
D20 = {
    "serjilla_church": (20, 350, 498, 870, 765),
    "serjilla_VII": (20, 295, 725, 395, 1060),
    "serjilla_II": (32, 248, 405, 530, 815),
    "serjilla_IX": (35, 185, 505, 705, 945),
    "serjilla_X": (37, 398, 572, 660, 830),
    "dalloza_church": (42, 305, 545, 458, 800),
    "dalloza_I": (43, 220, 455, 388, 820),
    "dalloza_II": (44, 98, 680, 372, 1008),
    "dalloza_III": (45, 212, 656, 466, 868),
    "kokaba": (48, 590, 590, 806, 716),
    "serjilla_bath": (25, 418, 500, 742, 785),
}
POLY = {
    "I": [(1550, 842), (1592, 878), (1515, 967), (1470, 928)],
    "IV": [(1280, 984), (1417, 993), (1410, 1092), (1273, 1081)],
    "V": [(1186, 1033), (1236, 1008), (1262, 1077), (1209, 1099)],
    "VI": [(750, 1187), (829, 1157), (863, 1241), (794, 1277)],
    "VIII": [(551, 429), (697, 402), (708, 463), (566, 500)],
    "XI": [(290, 194), (364, 209), (348, 306), (252, 290), (258, 280), (276, 283)],
    "XII": [(572, 234), (606, 227), (614, 290), (581, 297)],
    "XIII": [(640, 187), (740, 176), (754, 311), (690, 320), (691, 361), (666, 367)],
    "XIV": [(766, 139), (846, 121), (882, 150), (889, 196), (850, 206), (848, 236), (763, 250), (760, 216), (776, 212)],
    "XV": [(856, 61), (967, 38), (981, 107), (958, 113), (966, 166), (926, 176), (912, 126), (867, 132)],
    "XVI": [(941, 287), (1031, 332), (972, 417), (896, 355)],
    "XVII": [(973, 195), (1012, 171), (1060, 231), (1120, 126), (1185, 240), (1047, 322)],
    "II": [
        (1363, 1189),
        (1425, 1163),
        (1492, 1271),
        (1437, 1308),
        (1410, 1272),
        (1387, 1290),
        (1348, 1235),
        (1373, 1222),
    ],
    "IX": [(353, 309), (471, 304), (502, 380), (478, 489), (320, 460)],
    "VII": [(683, 614), (771, 596), (787, 713), (711, 727)],
    "X": [(262, 283), (350, 303), (330, 374), (246, 362)],
}


def wall20(k):
    return part20(k)[0]


def part20(k):
    i, x0, y0, x1, y1 = D20[k]
    a = np.asarray(Image.open(E / f"butler1920_northsyria/pages/p{i}.png").convert("L")).astype(float)[y0:y1, x0:x1]
    a = a + (225 - np.percentile(a, 80))
    o = np.ones(a.shape, bool)
    w = BS.walls(a, o)[1]
    return w, BS.inside(a, ni.binary_dilation(w, iterations=9) | (a < 105))


def map_wall(k, solid=False):
    im = np.asarray(Image.open(E / "butler1920_northsyria/pages/p18.png").convert("L")).astype(float)
    q = [(x * 1.0175, y * 1.0175) for x, y in POLY[k]]
    m = Image.new("L", im.shape[::-1])
    ImageDraw.Draw(m).polygon(q, fill=1)
    m = ni.binary_dilation(np.asarray(m) > 0, iterations=1)
    d = (im < 135) & m
    s = ni.binary_opening(im < 112, np.ones((2, 2))) & m
    if not solid:
        s = ni.binary_closing(np.pad(d, 6), np.ones((3, 3)), iterations=2)[6:-6, 6:-6] & m
    L, n = ni.label(s, np.ones((3, 3)))
    c = np.bincount(L.ravel())
    c[0] = 0
    s = c[L] >= max(25, 0.12 * c.max())
    ys, xs = np.where(m)
    sl = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return s[sl], m[sl]


def map_scale():
    """פיקסלים למטר במפה: התאמה של II, VII, IX, X מהתוכנית המפורטת (סיבוב וקנה מידה)."""
    import cv2

    r = {}
    for k in ("II", "VII", "IX", "X"):
        t = map_wall(k, True)[0].astype(np.float32)
        t = cv2.GaussianBlur(np.pad(t, 45), (0, 0), 1.2)
        w = wall20("serjilla_" + k).astype(np.float32)
        best = (-1,)
        for s in np.arange(3.8, 5.6, 0.1):
            f = s / P20
            h, l = w.shape
            R = int(np.hypot(h, l) * f) + 6
            for a in range(0, 360, 4):
                M = cv2.getRotationMatrix2D((l / 2, h / 2), a, f)
                M[:, 2] += R / 2 - np.array([l / 2, h / 2])
                q = cv2.GaussianBlur(cv2.warpAffine(w, M, (R, R), flags=cv2.INTER_AREA), (0, 0), 1.2)
                if R < min(t.shape):
                    v = float(cv2.matchTemplate(t, q, cv2.TM_CCOEFF_NORMED).max())
                    best = max(best, (v, round(float(s), 1), a))
        r[k] = best
    return r


def tile(w, ppm, r=12, mask=None):
    n = int(max(w.shape) / ppm / RES) + 2
    c = clean(rastr(w, ppm, n), 6)
    f = filled(c, r)
    if r > 12:
        q = np.pad(c, r + 2)
        q = (ni.distance_transform_edt(ni.distance_transform_edt(~q) <= r) > r) | q
        f = ni.binary_fill_holes(q)[r + 2 : -r - 2, r + 2 : -r - 2] | c
    if mask is not None:
        f = rastr(mask, ppm, n) | (f if r < 12 else c)
    return np.stack([c, f])


def build(ppm_map):
    out, meta = {}, {}
    W = BS.whole()
    for kind, L, per in (("church", CH, "byzantine"), ("house", HO, "byzantine"), ("house", ROM_HO, "roman")):
        for k in L:
            i, (x0, y0, x1, y1), c = W[k]
            a = np.asarray(Image.open(BS.B / f"pages/p{i}.png")).astype(float)
            w = BS.walls(a, c)[1][y0:y1, x0:x1]
            ins = BS.inside(a, c)[y0:y1, x0:x1]
            n = f"b1903_p{i}_{k}"
            out[n] = tile(w, P3, 9, ins)
            meta[n] = dict(kind=kind, period=per, region="Northern Syria", source=f"Butler 1903, scan page {i}")
    for k in D20:
        out["b1920_" + k] = tile(part20(k)[0], P20, 20)
        meta["b1920_" + k] = dict(
            kind="church" if "church" in k else "bath" if "bath" in k else "house",
            period="byzantine",
            region="Northern Syria",
            source="Butler 1920, II.B.3",
        )
    for k in POLY:
        if k in ("II", "IX", "VII", "X"):
            continue
        s, m = map_wall(k)
        out["map_serjilla_" + k] = tile(s, ppm_map, mask=m)
        meta["map_serjilla_" + k] = dict(
            kind="house", period="byzantine", region="Northern Syria", source="Butler 1920, town plan 1:1000"
        )
    for n, a in out.items():
        ys, xs = np.where(a[1])
        out[n] = a[:, ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        meta[n]["size_m"] = [round(float(v) * RES, 1) for v in out[n].shape[1:]]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "syria.npz", **out)
    (OUT / "syria.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return out, meta


if __name__ == "__main__":
    s = map_scale()
    print("map scale", s)
    p = float(np.median([v[1] for v in s.values()]))
    print("ppm map", p)
    out, meta = build(p)
    from collections import Counter

    print(
        Counter((m["period"], m["kind"]) for m in meta.values()),
        "fit 32m:",
        sum(max(m["size_m"]) <= 31.5 for m in meta.values()),
        "of",
        len(meta),
    )
    Wd = 13
    Z = Image.new("RGB", (Wd * 148, -(-len(out) // Wd) * 160), "white")
    for j, (n, a) in enumerate(out.items()):
        g = np.where(a[0], 0, np.where(a[1], 205, 255)).astype("uint8")
        im = Image.fromarray(g)
        im = im.resize((im.width * 145 // max(im.size), im.height * 145 // max(im.size)), 0)
        Z.paste(im, (j % Wd * 148, j // Wd * 160 + 12))
        ImageDraw.Draw(Z).text(
            (j % Wd * 148, j // Wd * 160),
            f"{n.replace('b1903_', '').replace('map_', 'm_')[:15]} {max(meta[n]['size_m'])}",
            fill="red",
        )
    Z.save(sys.argv[1])

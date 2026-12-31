"""חתך: שרטוט של המבנה כשהוא חתוך לאורכו, כמו בדו"ח חפירה. מה שנחתך מקווקו, ומאחוריו רואים את החדרים.

python src/section.py NAME --period byzantine_hauran [--axis x] [--at 0.4] [--back] [--sources]
"""

import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2] / "06_layout_prior/src")]
import scene as sc

SOLID = (sc.WALL, sc.ROOF, sc.WOOD, sc.LINTEL, sc.TILE, sc.EARTH, sc.RUBBLE)
DZ = 0.05
PX = 40  # PX: פיקסלים למטר


def cut(S, ax, at, look=1, far=14.0):
    """מישור אנכי במקום at (מטרים): ax='x' נמתח מצפון לדרום ומביט מזרחה, ax='y' נמתח ממערב למזרח ומביט צפונה.
    look=-1: לכיוון ההפוך.
    מחזיר (מרחק עד מה שרואים בכל נקודה, 0 = נחתך ואינסוף = שמיים; המקור שלו; תחילת הציר במטרים). שורה 0 היא הקרקע."""
    f = S.foot["foot"] | S.foot["yard"] & ~S.foot.get("road", np.zeros(S.n, bool))
    y, x = np.where(f)
    u, v = (y, x) if ax == "x" else (x, y)
    a, b = max(0, u.min() - 8), min(S.n[0 if ax == "x" else 1], u.max() + 9)
    s = look if ax == "x" else -look
    j = int(at / S.res) + s * np.arange(int(far / S.res))
    j = j[(j >= 0) & (j < S.n[1 if ax == "x" else 0])]
    g = lambda q: q[:, a:b][:, :, j] if ax == "x" else q[:, :, a:b][:, j].transpose(0, 2, 1)
    lo, hi, mat, src = map(g, (S.lo, S.hi, S.mat, S.src))
    ok = np.isin(mat, SOLID) & (src != sc.MOOD)
    top = float(hi[ok].max()) if ok.any() else 3.0
    z = (np.arange(int((top + 1) / DZ)) + 0.5) * DZ
    D, A = np.full((len(z), b - a), np.inf), np.zeros((len(z), b - a), np.uint8)
    for i, h in enumerate(z):
        q = ok & (lo <= h) & (hi > h)
        m = q.any(0)
        k = m.argmax(1)
        w = m.any(1)
        r = np.arange(b - a)
        D[i, w] = k[w] * S.res
        A[i, w] = src[q.argmax(0)[r, k], r, k][w]
    return D, A, a * S.res


def best(S, arches=()):
    """איפה לחתוך: (ציר, מקום במטרים, כיוון המבט). נבחר החתך שעובר דרך הכי הרבה מטרים של חדרים מקורים, בכל
    הקומות, ומבין השווים זה שעובר בפחות קיר. arches: [(ציר, מקום, תחילת החדר, סופו)]; כשיש קשת, החתך עובר בחדר
    שלה, מקביל לה ומביט אליה."""
    y, x = np.where(S.foot["foot"])
    o = []
    for ax, v in (("x", x), ("y", y)):
        a, b = v.min() * S.res, v.max() * S.res
        far = [q[1:] for q in arches if q[0] == ax]
        if arches and not far:
            continue
        for at in np.arange(a + 0.8, b - 0.8, 0.25):
            if far and not any(lo + 0.4 < at < hi - 0.4 and abs(p - at) > 0.6 for p, lo, hi in far):
                continue
            s = cut(S, ax, at, 1, 1.01 * S.res)[0] == 0
            air = ~s & (np.cumsum(s[::-1], 0)[::-1] > 0)
            n = air[0] + (air[1:] & ~air[:-1]).sum(0)
            p = (
                min((q[0] for q in far), key=lambda p: abs(p - at)) if far else (a + b) / 2
            )  # n: כמה חללים מתחת לגג יש זה מעל זה
            o.append(
                (
                    round(float(n.sum() * S.res)),
                    -round(float(s.sum() * S.res * DZ), 1),
                    ax,
                    float(at),
                    1 if p >= at else -1,
                )
            )
    return max(o)[2:] if o else ("x", float(x.mean() * S.res), 1)


def sheet(S, arches=()):
    """החתך של best, צבוע לפי מקור."""
    ax, at, look = best(S, arches)
    return draw(*cut(S, ax, at, look if ax == "x" else -look)[:2])


def draw(D, A=None, scale=5):
    """שרטוט של מה ש-cut החזיר. A: אם ניתן, מה שנחתך נצבע לפי המקור שלו (כחול = נחפר, ירוק = כתוב, חול = כלל).
    scale: מטרים בקנה המידה."""
    k = PX * DZ, PX * 0.125
    big = lambda q: np.repeat(np.repeat(q[::-1], int(k[0]), 0), int(k[1]), 1)
    d = big(D)
    H, W = d.shape
    im = np.full((H, W, 3), 255.0)
    see = np.isfinite(d)
    y, x = np.mgrid[:H, :W]
    solid = d == 0
    t = np.clip(d[see] / 12, 0, 1)
    im[see] = 250 - 62 * t[:, None]
    course = see & ~solid & ((H - y) % int(0.42 * PX) == 0)
    im[course] -= 22
    if A is not None:
        from render3d import SRC

        im[solid] = np.asarray(SRC, float)[big(A)[solid]] * 0.55 + 110
    im[solid & ((x + y) % 9 < 2)] = 60
    e = np.zeros((H, W), bool)
    q = np.where(see, d, 99.0)
    for s in (0, 1):
        j = np.abs(np.diff(q, axis=s)) > 0.2
        e[(slice(1, None), slice(None)) if s == 0 else (slice(None), slice(1, None))] |= j
    im[e | ni.binary_dilation(e) & (solid | ni.binary_dilation(solid))] = 25
    o = Image.new("RGB", (W + 40, H + 76), "white")
    o.paste(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)), (20, 16))
    p = ImageDraw.Draw(o)
    p.line((0, H + 16, W + 40, H + 16), fill=(25, 25, 25), width=3)
    for i in range(scale):
        p.rectangle(
            (20 + i * PX, H + 40, 20 + (i + 1) * PX, H + 50),
            fill=(25, 25, 25) if i % 2 == 0 else "white",
            outline=(25, 25, 25),
        )
    return o


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--period")
    a.add_argument("--axis", default="x", choices="xy")
    a.add_argument("--at", type=float, default=0.5)
    a.add_argument("--back", action="store_true")
    a.add_argument("--sources", action="store_true")
    a.add_argument("--out", type=Path)
    a = a.parse_args()
    from paint_period import shot
    from from_report import SITES

    S = shot(a.name, "house", a.period, (96, 64), 1).S
    y, x = np.where(S.foot["foot"])
    v = (x if a.axis == "x" else y) * S.res
    D, A, _ = cut(S, a.axis, v.min() + a.at * np.ptp(v), -1 if a.back else 1)
    o = a.out or SITES / a.name / "section.png"
    draw(D, A if a.sources else None).save(o)
    print("height", round(float((np.isfinite(D).any(1).nonzero()[0].max() + 1) * DZ), 2), "m", o)


if __name__ == "__main__":
    main()

"""התוכנית הכללית של שבטה (Roehl 2010, Beilage) -> בתים נפרדים במטרים.

כל יחידת מבנה צבועה בצבע אחיד; קירות בשחור. קנה מידה: רשת 50 מ' (קווים אפורים), ונבדק מול סרגל 50 מ'.
החומר מוגן בזכויות יוצרים: הפלט נשמר רק ב-data/external (מחוץ ל-git).
"""

import json, sys
from pathlib import Path
import numpy as np
import pypdfium2 as pdfium
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from butler_plans import grid, rooms

D = Path(__file__).resolve().parents[2] / "data/external/shivta_roehl2010"
SC = 9.0  # פיקסלים לנקודת PDF


def load():
    pg = pdfium.PdfDocument(D / "Band_2_Tafeln.pdf")[128]
    return np.array(pg.render(scale=SC).to_pil().convert("RGB"))


def scale(im):
    """סרגל: הקו השחור האופקי ליד 0..50m; רשת: קווים אנכיים לכל הגובה."""
    H, W = im.shape[:2]
    g = im.min(2)
    # הסרגל: שורה שבה מקטעים שחורים ארוכים (10 מ' כל אחד, לסירוגין); האורך מתחילת הראשון עד סוף האחרון
    best = 0
    for r in g[int(0.945 * H) : int(0.968 * H), int(0.75 * W) : int(0.90 * W)] < 90:
        e = np.diff(np.r_[0, r.astype(int), 0])
        a, b = np.where(e == 1)[0], np.where(e == -1)[0]
        k = b - a > 80
        if k.sum() >= 3:
            best = max(best, b[k][-1] - a[k][0])
    col = (im.max(2) < 200)[int(0.93 * H) : int(0.975 * H)].mean(0)
    x = np.where(col > 0.9)[0]
    gx = [float(np.mean(c)) for c in np.split(x, np.where(np.diff(x) > 5)[0] + 1)] if len(x) else []
    return best / 50, gx


def units(im, s):
    """אזור לכל בית: צבע אחיד, סגירה מעל קירות ומדרגות, רכיב קשיר מעל 40 מ"ר."""
    q = im[::2, ::2].astype(int)
    s2 = s / 2
    wall = ni.binary_opening(q.max(2) < 90, np.ones((3, 3)))  # רק קווים עבים; קווקוו ומדרגות דקים יותר
    chroma = q.max(2) - q.min(2)
    key = (q[..., 0] << 16) + (q[..., 1] << 8) + q[..., 2]
    grey = (chroma < 8) & (q.max(2) > 95) & (q.max(2) < 135)
    ks, cn = np.unique(key[(chroma > 25) | grey], return_counts=True)
    order = np.argsort(-cn)
    reps = []
    out = []
    q8 = im[::2, ::2]

    def near(c):
        lo, hi = np.clip(c - 6, 0, 255), np.clip(c + 6, 0, 255)
        m = (q8[..., 0] >= lo[0]) & (q8[..., 0] <= hi[0])
        for j in (1, 2):
            m &= (q8[..., j] >= lo[j]) & (q8[..., j] <= hi[j])
        return m

    for k in order[:400]:
        c = np.array([ks[k] >> 16, (ks[k] >> 8) & 255, ks[k] & 255])
        if cn[k] < 20 * s2**2 or any(np.abs(c - r).max() <= 6 for r in reps):
            continue
        reps.append(c)
        m = near(c)
        P = int(2 * s2)  # בלי פתיחה: היא מחקה חדרים מקווקווים
        ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
        if not len(ys):
            continue
        oy, ox = max(0, ys[0] - P), max(0, xs[0] - P)
        m = m[oy : ys[-1] + P, ox : xs[-1] + P]
        # סגירה מהירה דרך מפת מרחק
        m = ni.distance_transform_edt(m | (ni.distance_transform_edt(~m) <= 0.55 * s2)) > 0.55 * s2
        lab, n = ni.label(m)
        for i, sl in enumerate(ni.find_objects(lab), 1):
            r = lab[sl] == i
            a = r.sum() / s2**2
            if a < 40:
                continue
            pad = int(1.2 * s2)
            y0, x0 = max(0, sl[0].start - pad), max(0, sl[1].start - pad)
            y1, x1 = sl[0].stop + pad, sl[1].stop + pad
            R = ni.binary_fill_holes(lab[y0:y1, x0:x1] == i)
            Y0, X0 = y0 + oy, x0 + ox
            w = wall[Y0 : Y0 + R.shape[0], X0 : X0 + R.shape[1]] & (ni.distance_transform_edt(~R) <= 0.75 * s2)
            out.append(
                dict(
                    color=c.tolist(),
                    box=[int(X0), int(Y0), int(X0 + R.shape[1]), int(Y0 + R.shape[0])],
                    region=R,
                    wall=w,
                )
            )
    # גוון ביניים של קווקוו יוצר אזור כפול בתוך בית קיים; קו רשת יוצר אזור דק. שניהם נזרקים.
    taken = np.zeros(wall.shape, bool)
    keep = []
    for u in sorted(out, key=lambda u: -u["region"].sum()):
        x0, y0, x1, y1 = u["box"]
        R = u["region"]
        thick = ni.distance_transform_edt(R).max() / s2
        if thick < 1.2 or (taken[y0:y1, x0:x1] & R).sum() > 0.3 * R.sum():
            continue
        taken[y0:y1, x0:x1] |= R
        keep.append(u)
    return keep, s2


if __name__ == "__main__":
    f = D / "plan_rgb.npy"
    if not f.exists():
        np.save(f, load())
    im = np.load(f)
    bar, gx = scale(im)
    d = np.diff(gx) / 50
    s = float(np.median(d))
    print("bar px/m", round(bar, 2), "| grid px/m", round(s, 2))
    U, s2 = units(im, s)
    out = D / "units"
    out.mkdir(exist_ok=True)
    meta = []
    ov = np.full(im[::2, ::2].shape, 255, "uint8")
    rng = np.random.default_rng(0)
    for k, u in enumerate(U):
        dt = ni.distance_transform_edt(u["wall"])
        rd = (dt == ni.maximum_filter(dt, 3)) & (dt >= 1.5)
        best = min(
            (
                np.ptp(
                    np.argwhere(u["region"])[::7] @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), axis=0
                )
                / s2
                for t in np.radians(range(0, 90, 3))
            ),
            key=np.prod,
        )
        meta.append(
            dict(
                id=k,
                color=u["color"],
                box=u["box"],
                area_m2=round(float(u["region"].sum() / s2**2), 1),
                short_m=round(float(best.min()), 1),
                long_m=round(float(best.max()), 1),
                wall_m=round(float(2 * np.median(dt[rd]) / s2), 2) if rd.any() else None,
                rooms=rooms(u["wall"], s2),
            )
        )
        np.savez_compressed(out / f"{k:03d}.npz", wall=grid(u["wall"], s2), region=grid(u["region"], s2), res=0.25)
        x0, y0 = u["box"][:2]
        o = ov[y0 : y0 + u["region"].shape[0], x0 : x0 + u["region"].shape[1]]
        o[u["region"]] = rng.integers(120, 245, 3)
        o[u["wall"]] = 0
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    from PIL import Image

    Image.fromarray(ov).resize((1400, int(1400 * ov.shape[0] / ov.shape[1])), Image.LANCZOS).save(out / "overlay.png")
    A = [m["area_m2"] for m in meta]
    n = [len(m["rooms"]) for m in meta]
    print(
        len(U),
        "units | area m2 median",
        np.median(A),
        "p10/p90",
        np.percentile(A, [10, 90]).round(),
        "| rooms median",
        np.median(n),
        "total",
        sum(n),
        "| wall m",
        np.median([m["wall_m"] for m in meta if m["wall_m"]]),
    )

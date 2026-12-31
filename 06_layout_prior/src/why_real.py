"""ניתוח שגיאות: למה היתרון של הרשתות נעלם בחפירות אמיתיות. לתיאור בלבד, אחרי הפסיקה של real_dig.py. ->
results/dig_v3/why_real.json

ארבע השערות, וכל אחת נבדקת לבד:
  tilt    המבנים האמיתיים עומדים באלכסון, והרשת למדה מבנים ישרים?      size    החפירות האמיתיות קטנות מדי?
  worn    הקירות שנמדדו מתוכנית אמיתית עבים ושבורים?                    shape   התוכניות עצמן נראות אחרת?
ובנוסף pr: האם הרשתות מציעות יותר מדי קירות, או מוצאות פחות מדי. ceiling: כמה מקבל מי שיודע את התשובה.
מהתוכניות האמיתיות יוצאים ממוצעים בלבד.   python src/why_real.py
"""

import json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import dev_dig as DV, eval_dig as E, lines, real_dig as RD

D8, N = np.ones((3, 3), bool), 128
TH = 0.2  # הסף של הרשת הרגילה, כמו במבחן


def middle(q):
    y, x = np.where(q)
    q = q[y.min() : y.max() + 1, x.min() : x.max() + 1]
    t = np.zeros((N, N), bool)
    a, b = (N - q.shape[0]) // 2, (N - q.shape[1]) // 2
    t[a : a + q.shape[0], b : b + q.shape[1]] = q
    return t


def crop(w, side, r):
    """חלק של המבנה בצלע side מטרים, במקום עם הרבה קיר, באמצע הרשת. 0: המבנה כולו."""
    if not side:
        return middle(w)
    n = side * 4
    w = np.pad(w, 64)
    c = ni.uniform_filter(w.astype(np.float32), n)
    y, x = np.unravel_index(np.argmax(c + r.uniform(0, 0.02, c.shape)), c.shape)
    return middle(w[y - n // 2 : y + n // 2, x - n // 2 : x + n // 2])


def rough(v, r, thick=2, every=0.8):
    """קיר עבה יותר ב-thick רבעי מטר, ושבור: כל every מטרים בערך חסר חתך של תא או שניים לכל הרוחב."""
    w = v.copy()
    for _ in range(thick):
        s = np.zeros((3, 3), bool)
        s[1, 1] = True
        a, b = r.integers(0, 2, 2) * 2
        s[1, a] = s[b, 1] = True
        w = ni.binary_dilation(w, s)
    y, x = np.where(lines.thin(v))
    yy, xx = np.ogrid[:N, :N]
    for i in r.integers(0, max(1, len(y)), int(len(y) / 4 / every)):
        q = r.integers(1, 3) / 2 - 0.1
        t = r.integers(2)
        w &= ~((abs(yy - y[i]) <= (3 if t else q)) & (abs(xx - x[i]) <= (q if t else 3)))
    return w


def straight(L):
    """איזה חלק מהקו שייך לקטע ישר של 2 מ' לפחות, באחד מ-12 כיוונים."""
    y, x = np.where(L)
    P = np.pad(ni.binary_dilation(L, D8), 12)
    on = np.zeros(len(y), bool)
    at = lambda k, a: P[np.round(y + 12 + k * np.sin(a)).astype(int), np.round(x + 12 + k * np.cos(a)).astype(int)]
    for a in np.arange(12) * np.pi / 12:
        on |= np.any([np.all([at(k, a) for k in range(k0, k0 + 8)], 0) for k0 in (-7, -4, 0)], 0)
    return float(on.mean()) if len(y) else np.nan


def shape(W):
    """ממוצע על תוכניות: הטיה מצירי הרשת במעלות, עובי, קצוות של קיר לכל מטר, חתיכות לכל 100 מ', והחלק הישר."""
    o = []
    for w in W:
        L = lines.thin(w)
        m = max(1, L.sum()) / 4
        a = RD.axis(w) % 90
        o.append(
            (
                min(a, 90 - a),
                w.sum() / 16 / m,
                ((ni.convolve(L.astype(int), np.ones((3, 3), int), mode="constant") == 2) & L).sum() / m,
                ni.label(w, D8)[1] / m * 100,
                straight(L),
            )
        )
    return dict(
        zip(("tilt", "thick_m", "ends_per_m", "pieces_per_100m", "straight"), np.nanmean(o, 0).round(2).tolist()),
        plans=len(W),
    )


def score(P, Q, by):
    """(F1, דיוק, כיסוי) באזור המוסתר. כל תוכנית (by) נחשבת אותו דבר."""
    e = np.array([lines.f1(p | q[0], q[2], q[1]) or (np.nan,) * 3 for p, q in zip(P, Q)], float)
    return np.nanmean([np.nanmean(e[by == i], 0) for i in np.unique(by)], 0).round(3).tolist()


def main():
    import mean_start as H

    m = H.load("regress_s0")
    one = json.loads((RD.O / "dev_hole.json").read_text())["choice"]
    plain = lambda C: E.prob(m, C, np.zeros((len(C), 22, 8), np.float32), 32)[:, 0] > TH
    r = np.random.default_rng(4)
    X = {}
    O = {}
    for q in DV.cases({k: v for k, v in DV.sets().items() if k != "synthetic"}):
        X.setdefault((q[0], q[3][0].tobytes()), q[3][0])
    X = list(X.values())
    R = RD.cases()
    pid, ok = np.array([q[0] for q in R]), np.array([q[1] for q in R])
    O["shape"] = dict(development=shape(X), real=shape([q[4] for q in R[:: RD.WIN]]))
    O["size"] = {}
    for side in (0, 16, 12, 9):
        T = [(i, t) for i, w in enumerate(X) for t in [crop(w, side, r)] if t.sum() > 100]
        q = [(i, *RD.hide(t, [7, i, k, side]), t) for i, t in T for k in range(2)]
        C = np.stack([a[1] for a in q])
        Q = [(a[1][0], a[2], a[3]) for a in q]
        by = np.array([a[0] for a in q])
        O["size"][str(side or "whole")] = dict(
            cases=len(q),
            visible_m=round(float(np.median([lines.thin(a[0]).sum() / 4 for a in Q])), 1),
            rule=score([RD.extend(c, 24, one) for c in C], Q, by)[0],
            plain=score(plain(C), Q, by)[0],
        )
        print(side, O["size"][str(side or "whole")], flush=True)
        if side == 16:
            B = np.stack([(lambda w: np.stack([w, c[1] | w]))(rough(c[0], r)) for c in C])
            O["worn"] = dict(
                clean=O["size"]["16"]["plain"], worn=score(plain(B), Q, by)[0], shape=shape([b[0] for b in B])
            )
    Q = [(q[2][0], q[3], q[4]) for q in R]
    shut = lambda w: ni.binary_closing(np.pad(w, 8), ni.iterate_structure(ni.generate_binary_structure(2, 1), 3))[
        8:-8, 8:-8
    ]
    pick = lambda W: W[int(np.argmax(RD.alike(W)))] if len(W) > 1 else W[0]
    S = lambda P, s: score([p for p, k in zip(P, s) if k], [q for q, k in zip(Q, s) if k], pid[s])
    O["ceiling"] = S([shut(q[2]) for q in Q], ok)[0]
    O["pr"] = {}
    for a in ("extend", "nearest", "regress", "diffusion", "joint"):
        f = RD.P / f"{a}.npz"
        if f.exists():
            P = [pick(w) for w in np.unpackbits(np.load(f)["W"], axis=-1).astype(bool)]
            O["pr"][a] = dict(passed_qa=S(P, ok), all=S(P, np.ones(len(Q), bool)))
    (RD.O / "why_real.json").write_text(json.dumps(O, indent=1), encoding="utf-8")
    print(json.dumps(O))


if __name__ == "__main__":
    import speed

    speed.fast()
    main()

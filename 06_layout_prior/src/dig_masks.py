"""איך חפירה נראית למודל: מה נחפר, מה נמצא, ומה לא ידוע. לאימון facts_v3 ולבדיקות.

ערוץ 0: קירות שנמצאו. ערוץ 1: השטח שידוע מה יש בו (כולל הקירות). מחוץ לו הכול לא ידוע.
  window   נחפר מלבן אחד                    hole     נחפר הכול חוץ ממלבן אחד
  squares  ריבועי חפירה של 5 מ', חלקם נחפרו   old      המסכות של facts_v2 (חלון או שוד)
"""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

N = 128
YY, XX = np.mgrid[:N, :N]


def hull(m):
    """המצולע הקמור. לא scipy: הוא פותח קובץ זמני בכל קריאה, וזה חסם את התהליכים שמכינים אצוות."""
    if m.sum() < 9:
        return m.copy()
    y = np.where(m.any(1))[0]
    a = m[y].argmax(1)
    b = N - 1 - m[y, ::-1].argmax(1)
    P = sorted({*zip(a.tolist(), y.tolist()), *zip(b.tolist(), y.tolist())})

    def half(P):
        h = []
        for p in P:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) <= (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]):
                h.pop()
            h.append(p)
        return h[:-1]

    P = half(P) + half(P[::-1])
    if len(P) < 3:
        return m.copy()
    im = Image.new("L", (N, N))
    ImageDraw.Draw(im).polygon(P, fill=1)
    return np.asarray(im) > 0


def box(t, r, f):
    """מלבן מסובב שמכיל חלק f מהקירות."""
    ys, xs = np.where(t[1])
    th = r.uniform(0, np.pi)
    k = r.integers(len(ys))
    u = (XX - xs[k]) * np.cos(th) + (YY - ys[k]) * np.sin(th)
    v = -(XX - xs[k]) * np.sin(th) + (YY - ys[k]) * np.cos(th)
    d = np.maximum(np.abs(u) * r.uniform(0.6, 1.6), np.abs(v))
    return d <= np.quantile(d[t[0]], f)


def squares(t, r, f):
    """רשת של 5 מ' (לפעמים עם מחיצות של מטר שלא נחפרו), ומתוכה נחפרים ריבועים סמוכים עד שנחשף חלק f מהקירות."""
    a, b = r.integers(20, size=2)
    w, L = t[0], ((YY + a) // 20) * 9 + (XX + b) // 20
    ids = [i for i in np.unique(L[t[1]])]
    baulk = 4 if r.random() < 0.5 else 0
    keep = np.ones((N, N), bool) if not baulk else ((YY + a) % 20 >= baulk) & ((XX + b) % 20 >= baulk)
    size = np.array([(w & keep & (L == i)).sum() for i in ids])
    o = [int(r.integers(len(ids)))]
    Q = np.array([(i // 9, i % 9) for i in ids])
    while size[o].sum() < f * w.sum() and len(o) < len(ids):
        c = [j for j in range(len(ids)) if j not in o]
        d = np.abs(Q[c][:, None] - Q[o][None]).sum(-1).min(1)
        p = np.exp(-1.5 * d)
        o.append(int(r.choice(c, p=p / p.sum())))
    return np.isin(L, [ids[i] for i in o]) & keep


def worn(v, r):
    """מה שהקריאה של תוכנית עושה לקיר: קצוות לא ישרים, אבנים חסרות, ולפעמים כתם שאינו קיר."""
    z = ni.gaussian_filter(r.standard_normal((N, N)), r.uniform(0.8, 2))
    z /= z.std()
    o = ni.gaussian_filter(v.astype(float), 0.7) + r.uniform(0.03, 0.13) * z > 0.5
    g = ni.gaussian_filter(r.standard_normal((N, N)), r.uniform(1.5, 3))
    q = r.uniform(0, 0.12)
    o &= g > np.quantile(g, q)
    if r.random() < 0.25:
        for _ in range(r.integers(1, 4)):
            y, x = r.integers(4, N - 6, 2)
            o[y : y + r.integers(2, 5), x : x + r.integers(2, 5)] = True
    return o


KINDS = ("window", "hole", "squares")


def dig(t, kind, r, f=None, noise=False):
    """t: (קיר, פנים, חצר). f: כמה מהקירות נחשפו. מחזיר (קירות שנמצאו, השטח הידוע)."""
    f = r.uniform(0.2, 0.75) if f is None else f
    o = box(t, r, f) if kind == "window" else ~box(t, r, 1 - f) if kind == "hole" else squares(t, r, f)
    v = t[0] & o
    k = {
        "window": lambda: hull(v | t[1] & o),
        "hole": lambda: hull(v) & o,
        "squares": lambda: o & ni.binary_dilation(t[1], iterations=6),
    }[kind]()
    v = worn(v, r) & (ni.binary_dilation(v, iterations=2) | k) if noise else v
    return v, k | v


def train_mask(t, r):
    """לאימון: רבע מהדוגמאות במסכות הישנות, כדי לא לשכוח מצב של כמעט בלי קירות; השאר חפירות."""
    from groups_data import mask

    if r.random() < 0.25:
        return np.stack(mask(t, "window" if r.random() < 0.5 else "dropout", r))
    c = np.stack(dig(t, KINDS[int(r.integers(3))], r, noise=r.random() < 0.5))
    return c if c[0].sum() > 20 else np.stack(mask(t, "window", r))

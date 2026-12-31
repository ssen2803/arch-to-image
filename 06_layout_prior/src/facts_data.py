"""עובדות כמו שדו"ח מוסר אותן, מחושבות מתוך תוכנית. כל עובדה היא שורה: סוג, שני ערכים, כיוון.

סוגים: SIZE מידות חוץ (ארוך, קצר); ROOMS מספר חדרים בלי החצר; COURT חצר (מידות, כיוון); ROOM חדר (מידות, כיוון).
כיוון = אחד משמונה כיווני רוחב או מרכז, יחסית למרכז המבנה. צפון הוא למעלה. שורה: [סוג, v1, v2, dx, dy, יש
ערכים, יש כיוון, חלק הקיר הגלוי].
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from house_stats import compartments, rect

NONE, SIZE, ROOMS, COURT, ROOM = range(5)
M, W = 18, 8


def facts(t, vis=None):
    """t: (3,N,N) קיר/פנים/חצר -> (M, W). מיקומים רציפים ב-[-1,1]; החלוקה לכיוונים נעשית ב-quant. vis: קיר
    גלוי, לחישוב כמה מקירות החדר נחשפו."""
    w, r, c = t
    r = r | w
    F = np.zeros((M, W), np.float32)
    ys, xs = np.where(r)
    if len(ys) < 60:
        return F
    L, ids, a = compartments(w, r)
    e = rect(ys, xs)[0]
    mid = np.array([xs.max() + xs.min(), ys.max() + ys.min()]) / 2
    half = np.array([np.ptp(xs), np.ptp(ys)]) / 2 + 1e-6
    ci = None
    if c.any() and ids:
        v = np.bincount(L[c], minlength=len(a))
        v[0] = 0
        ci = int(v.argmax()) if v.max() > 0.5 * c.sum() and v.argmax() in ids else None

    def row(kind, m):
        y, x = np.where(m)
        d = rect(y, x)[0]
        p = (np.array([x.mean(), y.mean()]) - mid) / half
        f = 0.0
        if vis is not None:
            ring = ni.binary_dilation(m, iterations=4) & w
            f = (ring & vis).sum() / max(1, ring.sum())
        return [kind, d.max(), d.min(), p[0], p[1], 1, 1, f]

    F[0] = [SIZE, e.max(), e.min(), 0, 0, 1, 0, 0]
    F[1] = [ROOMS, len([i for i in ids if i != ci]), 0, 0, 0, 1, 0, 0]
    if ci is not None:
        F[2] = row(COURT, L == ci)
    for j, i in enumerate(sorted((i for i in ids if i != ci), key=lambda i: -a[i])[: M - 3]):
        F[3 + j] = row(ROOM, L == i)
    return F


def _chunk(X):
    return np.stack([facts(t) for t in X])


def facts_all(X, workers=8):
    if len(X) < 200:
        return _chunk(X)
    with ProcessPoolExecutor(workers) as ex:
        return np.concatenate(list(ex.map(_chunk, np.array_split(X, workers * 4))))


def turn(F, k):
    """אותו סיבוב ושיקוף כמו d4: rot90 (נגד כיוון השעון), ואז היפוך שמאל-ימין."""
    F = F.copy()
    x, y = F[..., 3].copy(), F[..., 4].copy()
    for _ in range(k % 4):
        x, y = y, -x
    F[..., 3], F[..., 4] = (-x if k >= 4 else x), y
    return F


def quant(F):
    """מיקום רציף -> כיוון, ומידה -> חצי מטר, כי כך כותבים בדו"ח."""
    F = F.copy()
    F[..., 3:5] = np.where(np.abs(F[..., 3:5]) < 0.33, 0, np.sign(F[..., 3:5]))
    m = np.isin(F[..., 0], (SIZE, COURT, ROOM))
    F[..., 1:3] = np.where(m[..., None], np.maximum(0.5, np.round(F[..., 1:3] * 2) / 2), F[..., 1:3])
    return F


def drop(F, r):
    """הסתרת עובדות באימון. F: (M, W) של דוגמה אחת."""
    F = F.copy()
    if r.random() < 0.15:
        F[:] = 0
        return F
    keep = np.zeros(M, bool)
    keep[0], keep[1], keep[2] = r.random() < 0.6, r.random() < 0.6, r.random() < 0.6
    if r.random() < 0.6:
        keep[3:] = r.random(M - 3) < r.random()
    m = np.isin(F[:, 0], (SIZE, COURT, ROOM))
    F[m, 1:3] *= r.uniform(0.94, 1.06, (m.sum(), 2))
    F = quant(F)
    nv = r.random(M) < 0.25
    nv &= np.isin(F[:, 0], (COURT, ROOM))
    F[nv, 1:3] = 0
    F[nv, 5] = 0  # "בצפון המבנה חצר", בלי מידות
    nd = r.random(M) < 0.25
    F[nd, 3:5] = 0
    F[nd, 6] = 0
    F[~keep] = 0
    F[:, 7] = 0
    return F


def level(F, name):
    """רמות העובדות שנבדקות. excavated: רק חדרים ש-70% מקירותיהם גלויים, כמו דו"ח שמתאר את מה שנחפר."""
    o = quant(F)
    k = F[:, 0]
    keep = dict(none=k < 0, basic=k <= COURT, full=k >= 0, excavated=np.isin(k, (COURT, ROOM)) & (F[:, 7] >= 0.7))[name]
    o[~keep] = 0
    o[:, 7] = 0
    if name == "basic":
        o[2, 3:5] = 0
        o[2, 6] = 0
    return o


def book(rooms, courts):
    """מה שהספר על שבטה באמת כותב: מספר חדרים ואם יש חצר."""
    F = np.zeros((M, W), np.float32)
    F[1] = [ROOMS, rooms, 0, 0, 0, 1, 0, 0]
    if courts:
        F[2, 0] = COURT
    return F

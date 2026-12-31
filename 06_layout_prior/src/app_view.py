"""מה שהיישום רואה באמת: הקירות שנמדדו על התוכנית. מה בדיוק נחפר, ואיפה המבנה יושב, לא ידוע.

ערוץ "ידוע" של הקלט מסמן כאן רק מה שבטוח: הקירות עצמם, חדרים שכל הקירות שלהם נמצאו, רצפה שיש עליה תווית, ומה
שהמשתמש סימן. החלק שנחפר תמיד באמצע רשת של 40 מ', כדי שלמבנה יהיה מקום לכל הכיוונים. באימון הקודם
(dig_masks.py) המודל קיבל את השטח שנחפר בדיוק, וביישום אין מי שייתן לו אותו.
"""

import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

sys.path.append(str(Path(__file__).resolve().parents[2] / "08_reconstruction/src"))
import dig_masks as M, facts2_data as D
from groups_data import mask
from from_plan import closed
from train_facts import d4np

N, S = 160, 8  # צלע הרשת, וקפיצות ההזזה באימון (תאים), כדי שמפות המקום של העובדות יזוזו בדיוק איתה


def labels(v, k, r):
    """רצפות שיש עליהן תווית L: חדר סגור כולו, ובמקום פתוח רק 0.75 מ' סביב התווית. כמו from_plan.floors."""
    f = k & ~v
    o = np.zeros_like(v)
    L, n = ni.label(~v)
    if n > 1:
        edge = set(np.unique(np.r_[L[0], L[-1], L[:, 0], L[:, -1]]).tolist())
        for i in range(1, n + 1):
            m = L == i
            if i not in edge and m.sum() >= 12 and (m & f).sum() > 0.9 * m.sum() and r.random() < 0.7:
                o |= m
    y, x = np.where(f & ~o)
    if len(y):
        yy, xx = np.mgrid[: v.shape[0], : v.shape[1]]
        for i in r.integers(len(y), size=r.integers(0, 7)):
            o |= (yy - y[i]) ** 2 + (xx - x[i]) ** 2 <= 9
    return o & f


def shut(v, x):
    """החדרים הסגורים, כמו שהיישום מסמן אותם. חדר שמסתיר קיר לא מסומן, כי אין טעם ללמד מסימון שגוי (4 מ-149
    בתוכניות האימון)."""
    c = closed(v)
    L, _ = ni.label(c)
    return c & ~np.isin(L, np.setdiff1d(L[x[0] & ~v], 0))


def middle(v, n=N, step=1):
    """ההזזה שמביאה את החלק שנחפר לאמצע רשת בצלע n."""
    y, x = np.where(v)
    return [int(round((n / 2 - (q.min() + q.max() + 1) / 2) / step)) * step for q in (y, x)]


def move(a, d, n):
    """(..., H, W) -> (..., n, n) כשהפינה של a ב-d. מה שחורג נחתך."""
    o = np.zeros((*a.shape[:-2], n, n), a.dtype)
    h, w = a.shape[-2:]
    y0, x0, y1, x1 = max(0, d[0]), max(0, d[1]), min(n, d[0] + h), min(n, d[1] + w)
    if y1 > y0 and x1 > x0:
        o[..., y0:y1, x0:x1] = a[..., y0 - d[0] : y1 - d[0], x0 - d[1] : x1 - d[1]]
    return o


def see(x, r):
    """תוכנית -> (קירות שנמצאו, מה שבטוח). רבע מהדוגמאות במסכות הישנות, כדי לא לשכוח את המצבים של טקסט בלי תוכנית."""
    if r.random() < 0.25:
        return np.stack(mask(x, "window" if r.random() < 0.5 else "dropout", r))
    v, k = M.dig(x, M.KINDS[int(r.integers(3))], r, noise=r.random() < 0.5)
    if v.sum() <= 20:
        return np.stack(mask(x, "window", r))
    u = r.random()
    return np.stack([v, v if u < 0.25 else k if u > 0.75 else v | shut(v, x) | (labels(v, k, r) if u > 0.5 else False)])


def example(x, f, z, r):
    k = int(r.integers(8))
    x = d4np(x, k)
    f = D.drop(D.turn(f, k), r)
    z = d4np(z, k)
    c = see(x, r)
    v = c[0] if c[0].any() else x[1]
    d = middle(v, N, S)
    if r.random() < 0.3:  # לפעמים לא בדיוק באמצע
        y, w = np.where(v)
        d = [
            int(np.clip(a + S * r.integers(-3, 4), -(S * (int(q.min()) // S)), S * ((N - 1 - int(q.max())) // S)))
            for a, q in zip(d, (y, w))
        ]
    return move(x, d, N), move(c, d, N), f, move(z, [a // S for a in d], N // S)

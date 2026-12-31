"""מה שהיישום רואה כשהתוכנית היא של חפירה אמיתית: קירות עבים, שבורים לחתיכות, לא לגמרי ישרים, ולפעמים גם קיר משלב אחר.

על מבני הפיתוח, קלט שבור ועבה הוריד את הציון של הרשת הרגילה ב-0.11 (why_real.py). כאן היא לומדת עליו. המטרה
נשארת המבנה השלם והנקי.
המידות נבחרו כך שהקלט ידמה לתוכניות האמיתיות בממוצעים של why_real.json: עובי, קצוות של קיר לכל מטר, חתיכות לכל
100 מ' והחלק הישר.
"""

import numpy as np
from scipy import ndimage as ni
import app_view as A
from train_facts import d4np

SHARE = 0.6  # איזה חלק מהדוגמאות נראה כמו חפירה אמיתית. השאר כמו ב-app_view.py


def bend(x, r):
    """כל המבנה מתעקם קצת, עד 0.75 מ': קיר אמיתי אינו קו ישר."""
    n = x.shape[-1]
    m = 32
    f = [ni.zoom(ni.gaussian_filter(r.standard_normal((m, m)), r.uniform(1.5, 4)), n / m, order=1) for _ in "yx"]
    a = r.uniform(0.5, 3.0)
    yy, xx = np.mgrid[:n, :n]
    y, w = (
        np.clip(np.round(g + a * d / max(1e-6, np.abs(d).max())), 0, n - 1).astype(int) for g, d in zip((yy, xx), f)
    )
    return x[..., y, w]


def wide(v, k, r):
    """קיר עבה יותר ב-k תאים, בכל פעם לצד אקראי: תמיד לאותו צד היה מלמד את הרשת להזיז קירות."""
    for i in range(k):
        u = np.pad(v, 1)
        a, b = (0 if r.random() < 0.5 else 2 for _ in "yx")
        n = len(v)
        v = v | u[a : a + n, 1:-1]
        u = np.pad(v, 1)
        v = v | u[1:-1, b : b + n]
    return v


def broken(v, r, every):
    """כל every מטרים בערך חסר חתך: תא עד שלושה, לרוחב הקיר או לאורכו. ולפעמים קטע של מטר עד שלושה שנשדד."""
    v = v.copy()
    y, x = np.where(v)
    n = len(y)
    for i in r.integers(n, size=min(400, int(n / 12 / every))):
        h, w = (3, int(r.integers(0, 2))) if r.random() < 0.5 else (int(r.integers(0, 2)), 3)
        v[max(0, y[i] - h) : y[i] + h + 1, max(0, x[i] - w) : x[i] + w + 1] = False
    for i in r.integers(n, size=int(r.integers(0, 4))):
        h = int(r.integers(2, 7))
        v[max(0, y[i] - h) : y[i] + h + 1, max(0, x[i] - h) : x[i] + h + 1] = False
    return v


def other(v, r):
    """קיר או שניים משלב אחר, בכיוון שלו, ליד הקירות שנמצאו."""
    n = len(v)
    y, x = np.where(v)
    o = np.zeros_like(v)
    a = r.uniform(0, np.pi)
    for k in range(int(r.integers(1, 4))):
        i = r.integers(len(y))
        b = a + (np.pi / 2 if r.random() < 0.5 else 0)
        t = np.arange(0, r.uniform(8, 32), 0.5)
        p, q = np.round(y[i] + t * np.sin(b)).astype(int), np.round(x[i] + t * np.cos(b)).astype(int)
        s = (p >= 0) & (p < n - 2) & (q >= 0) & (q < n - 2)
        o[p[s], q[s]] = True
    return wide(o, 2, r)


def spoil(c, r):
    """(קירות שנמצאו, מה שידוע) -> אותו דבר, כמו שהוא נראה בתוכנית אמיתית. מקום של קיר שנעלם נהיה לא ידוע, ולא
    'אין כאן קיר'."""
    v = broken(wide(c[0], int(r.integers(1, 4)), r), r, r.uniform(0.5, 3.5))
    return v if v.sum() > 20 else c[0]


def example(x, f, z, r):
    """כמו app_view.example. ההבדל: ב-SHARE מהדוגמאות המבנה מתעקם, והקירות שנמצאו עבים ושבורים."""
    if r.random() >= SHARE:
        return A.example(x, f, z, r)
    k = int(r.integers(8))
    x = d4np(x, k)
    f = A.D.drop(A.D.turn(f, k), r)
    z = d4np(z, k)
    x = bend(x, r) if r.random() < 0.7 else x
    c = A.see(x, r)
    if c[0].sum() > 20:
        p = other(c[0], r) & ~c[1] if r.random() < 0.25 else np.zeros_like(c[0])
        v = spoil(np.stack([c[0] | p, c[1]]), r)
        c = np.stack([v, c[1] & ~c[0] | v])
        x = x.copy()
        x[0] |= p
        x[1] |= p
    v = c[0] if c[0].any() else x[1]
    d = A.middle(v, A.N, A.S)
    return A.move(x, d, A.N), A.move(c, d, A.N), f, A.move(z, [a // A.S for a in d], A.N // A.S)

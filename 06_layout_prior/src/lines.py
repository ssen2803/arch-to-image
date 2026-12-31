"""F1 של קווי הקיר: כמה מאורך הקירות במקום הנכון. לא מתגמל עיבוי או מילוי, בניגוד ל-F1 של תאים, שבו "הכול קיר"
מקבל 0.62."""

import numpy as np
from scipy import ndimage as ni


def thin(w):
    """דילול של Zhang ו-Suen (1984) לקו ברוחב תא אחד."""
    a = np.pad(w.astype(np.uint8), 1)
    go = True
    while go:
        go = False
        for s in (0, 1):
            p = [np.roll(a, d, (0, 1)) for d in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            b = sum(p)
            t = sum((p[i] == 0) & (p[(i + 1) % 8] == 1) for i in range(8))
            n, e, u, l = p[0], p[2], p[4], p[6]
            k = (
                (a == 1)
                & (b >= 2)
                & (b <= 6)
                & (t == 1)
                & ((n * e * u == 0) & (e * u * l == 0) if s == 0 else (n * e * l == 0) & (n * u * l == 0))
            )
            if k.any():
                a[k] = 0
                go = True
    return a[1:-1, 1:-1] > 0


def tidy(w):
    return (
        ni.binary_fill_holes(
            ni.binary_closing(np.pad(w, 2))[2:-2, 2:-2] & ~(~w & (ni.uniform_filter((~w).astype(float), 5) > 0.5))
        )
        if w.any()
        else w
    )


def f1(p, t, m, tol=2):
    """p, t: קירות. m: האזור שנמדד. tol בתאים של 0.25 מ'. None אם אין שם קיר אמיתי. מחזיר (F1, דיוק, כיסוי)."""
    a, b = thin(p), thin(t)
    x, y = a & m, b & m
    if not y.any():
        return None
    P = (x & (ni.distance_transform_edt(~b) <= tol)).sum() / x.sum() if x.any() else 0.0
    R = (y & (ni.distance_transform_edt(~a) <= tol)).sum() / y.sum() if a.any() else 0.0
    return 2 * P * R / max(P + R, 1e-9), float(P), float(R)

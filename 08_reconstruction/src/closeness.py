"""כמה התוכנית קרובה לבית האמיתי: F1 של קירות (סובלנות 0.5 מ') אחרי יישור זווית והזזה. בסיס: אותו חישוב מול
בית אמיתי אחר."""

import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
from period_data import shivta
from refine import clean


def f1(p, t):
    a, b = (ni.distance_transform_edt(~q) <= 2 for q in (t, p))
    x, y = (p & a).sum() / max(1, p.sum()), (t & b).sum() / t.sum()
    return 2 * x * y / max(1e-9, x + y)


def mid(w):
    y, x = np.where(w)
    return np.roll(w, (int(round(63.5 - (y.min() + y.max()) / 2)), int(round(63.5 - (x.min() + x.max()) / 2))), (0, 1))


def best(p, t):
    p = mid(p)
    o = []
    for a in range(-45, 46, 3):
        q = mid(ni.rotate(t.astype(float), a, reshape=False, order=1) > 0.4)
        o.append(f1(p, q))
    return max(o)


def aligned(p, t, step=3, tol=2):
    """כמו best, אבל מחפש באמת את ההזזה: F1 לכל ההזזות יחד (FFT), לכל זווית. best רק ממרכז לפי המסגרת, ולכן
    הצעה עם חדר מיותר בצד זזה כולה וניקודה קורס.
    מובטח: הציון לא נמוך מ-F1 במקום, בלי להזיז."""
    return (
        max(
            [
                float(shifts(p, q, tol).max())
                for a in range(-45, 46, step)
                for q in [t if a == 0 else ni.rotate(t.astype(float), a, reshape=False, order=1) > 0.4]
                if q.any()
            ],
            default=0.0,
        )
        if p.any()
        else 0.0
    )


def shifts(p, t, tol=2):
    """מפה: F1 כש-p מוזז ב-[i, j] תאים (אינדקס שלילי = הזזה שלילית). ריפוד כפול, ולכן שום דבר לא נכנס מהצד השני."""
    n = p.shape[0]
    P, T = (np.pad(w, ((0, n), (0, n))).astype(float) for w in (p, t))
    r = np.fft.rfft2
    near = lambda w: (ni.distance_transform_edt(w == 0) <= tol).astype(float)
    c = lambda a, b: np.fft.irfft2(r(a) * np.conj(r(b)), P.shape)
    x, y = c(near(T), P) / P.sum(), np.fft.irfft2(np.conj(r(near(P))) * r(T), P.shape) / T.sum()
    return 2 * x * y / np.maximum(1e-9, x + y)


if __name__ == "__main__":
    X, _ = shivta(True)
    n = len(X)
    for k in ("refined_facts_v2_s0", "refined_text_v1_s0", "sketch_held"):
        P = [clean(p)[0] for p in np.load(R / f"out/{k}.npy")]
        own = [best(P[i], X[i][0]) for i in range(n)]
        oth = [np.mean([best(P[i], X[(i + j) % n][0]) for j in (1, 5, 9)]) for i in range(n)]
        print(
            k,
            "own",
            np.mean(own).round(3),
            "other",
            np.mean(oth).round(3),
            "wins",
            sum(a > b for a, b in zip(own, oth)),
            "wall ratio",
            np.median([P[i].sum() / X[i][0].sum() for i in range(n)]).round(2),
            flush=True,
        )

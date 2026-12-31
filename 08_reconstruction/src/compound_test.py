"""בדיקת אתרים עם כמה מבנים, על מבני הפיתוח האמיתיים. הקריטריונים: results/compound/criteria.md.

python src/compound_test.py split            בחירת המרווח ומדידת החלוקה, בלי מודל
python src/compound_test.py complete [N]     השלמה עם שכנים מול אותו מבנה לבד, ב-N אתרים
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import compound as cp, from_plan as fp

O = R / "results/compound"
N = 420


def pool():
    """מבני הפיתוח האמיתיים, כל אחד בשלוש חפירות: (שם הסט, קלט, אמת)."""
    import dev_dig as V

    S = {k: v for k, v in V.sets().items() if k != "synthetic"}
    return [(s, c, t) for s, _, c, t, _ in V.cases(S) if c[0].sum() * fp.RES**2 >= cp.SMALL]


def place(Q, r):
    """שלושה מבנים שונים במרחק של 2.5 עד 8 מטרים. מחזיר [(קלט, אמת, מקום)], או None כשלא נמצא סידור."""
    pick = [Q[i] for i in r.permutation(len(Q))[:3]]
    o = []
    full = np.zeros((N, N), bool)
    move = lambda a, s: fp.put(a, *s, N)
    for k, (_, c, t) in enumerate(pick):
        body = t[0] | t[1]
        for _ in range(400):
            s = ((N - 128) // 2, (N - 128) // 2) if k == 0 else tuple(int(v) for v in r.integers(4, N - 132, 2))
            b = move(body, s)
            if k == 0 or b.sum() == body.sum() and 2.5 <= ni.distance_transform_edt(~full)[b].min() * fp.RES <= 8:
                break
        else:
            return None
        full |= b
        o.append((c, t, s))
    return o


def sites(a, b):
    Q = pool()
    o = []
    for i in range(a, b):
        r = np.random.default_rng([83, i])
        q = None
        while q is None:
            q = place(Q, r)
        o.append(q)
    return o


def found(q):
    return [fp.put(c[0], *s, N) for c, _, s in q]


def right(L, W):
    """חלק הקירות ששויכו נכון: הקבוצה שבה רוב המבנה, בתנאי שהמבנה הוא גם הרוב באותה קבוצה."""
    M = np.array([[(L[w] == i).sum() for i in range(1, max(1, L.max()) + 1)] for w in W])
    return sum(M[b, j] for b, j in enumerate(M.argmax(1)) if M[:, j].argmax() == b) / sum(w.sum() for w in W)


BEFORE = 2.0  # מטרים: המרווח שהיה ביישום לפני המבחן. מאז הוא 4, כמו שנבחר כאן


def split():
    A, B = sites(0, 20), sites(20, 40)
    G = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    f = lambda S, g: float(np.mean([right(cp.split(np.any(found(q), 0), g), found(q)) for q in S]))
    dev = {g: round(f(A, g), 3) for g in G}
    best = max(dev, key=dev.get)
    o = dict(choose=dev, gap=best, test=round(f(B, best), 3), default=round(f(B, BEFORE), 3))
    O.mkdir(parents=True, exist_ok=True)
    (O / "split.json").write_text(json.dumps(o, indent=1))
    print(o)


def complete(n, seed=3):
    import lines
    from from_report import completer

    m = completer()
    D = []
    kept = touch = 0
    F = np.zeros((22, 8), np.float32)
    for j, q in enumerate(sites(20, 20 + n)):
        t0 = time.time()
        W = found(q)
        order = sorted(range(3), key=lambda i: -W[i].sum())
        g = np.any(W, 0)
        L = np.zeros((N, N), np.int16)
        for k, i in enumerate(order, 1):
            L[W[i]] = k
        Z = cp.complete(m, g, np.zeros_like(g), L, seed, n=8, k=1)
        d, c = (len(Z["seen"]) - N) // 2, None
        cut = lambda a: a[d : d + N, d : d + N]
        kept += int((~cut(Z["plan"][0]) & g).sum())
        P = Z["part"]
        touch += sum(int((ni.binary_dilation(P == a) & (P == b)).sum()) for a in (1, 2, 3) for b in (1, 2, 3) if a < b)
        for k, i in enumerate(order, 1):
            c, t, s = q[i]
            T = fp.put(t[0], *s, N)
            M = ~fp.put(c[1], *s, N)
            y, x = np.where(fp.hull_of(W[i]))
            b = np.s_[y.min() : y.max() + 1, x.min() : x.max() + 1]
            w = W[i][b]
            A = fp.complete(m, w, fp.hull_of(w) & ~w, F, 8, 1, seed + k)
            near = lambda V: [(lines.f1(v, T, M) or [np.nan])[0] for v in V]
            own = ni.distance_transform_edt(P != k) < 1
            D.append(
                (
                    np.mean(near([cut(v[0] & own) | W[i] for v in Z["shows"]])),
                    np.mean(near([fp.put(v[0], y.min() - at[0], x.min() - at[1], N) for _, v, _, at in A])),
                )
            )
        print(
            j,
            np.round(np.nanmean(D, 0), 3).tolist(),
            "moved",
            kept,
            "touch",
            touch,
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        d_ = np.array(D)
        d_ = d_[~np.isnan(d_).any(1)]
        b_ = np.random.default_rng(0).choice(d_[:, 0] - d_[:, 1], (4000, len(d_))).mean(1)
        (O / "complete.json").write_text(
            json.dumps(
                dict(
                    sites=j + 1,
                    buildings=len(d_),
                    together=round(float(d_[:, 0].mean()), 4),
                    alone=round(float(d_[:, 1].mean()), 4),
                    diff=round(float((d_[:, 0] - d_[:, 1]).mean()), 4),
                    low=round(float(np.quantile(b_, 0.025)), 4),
                    high=round(float(np.quantile(b_, 0.975)), 4),
                    moved=kept,
                    touch=touch,
                ),
                indent=1,
            )
        )


if __name__ == "__main__":
    split() if sys.argv[1] == "split" else complete(int((sys.argv[2:] or [20])[0]))

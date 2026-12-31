"""כמה מההשלמה נשענת על כך שהבית תמיד במרכז הרשת? הסבר: results/position/notes.md."""

import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]


def shift(a, dy, dx):
    """הזזה בלי גלגול: מה שיוצא מהרשת נעלם, ומה שנכנס ריק."""
    o = np.zeros_like(a)
    H, W = a.shape[-2:]
    o[..., max(0, dy) : H + min(0, dy), max(0, dx) : W + min(0, dx)] = a[
        ..., max(0, -dy) : H - max(0, dy), max(0, -dx) : W - max(0, dx)
    ]
    return o


def middle(v):
    y, x = np.where(v)
    return (y.min() + y.max()) / 2, (x.min() + x.max()) / 2


def offsets(vis, size, n, r):
    """n הזזות שונות של החלק הגלוי. size: הערכת המידות בתאים (ארוך, קצר) בלי לדעת איזה ציר ארוך. הבית נשאר
    סביב מרכז הרשת, והחלק הגלוי במקום אחר בתוכו."""
    y, x = np.where(vis)
    h, w = np.ptp(y) + 1, np.ptp(x) + 1
    my, mx = middle(vis)
    o = []
    for k in range(n):
        H, W = size[::-1] if (k % 2 == 0) == (w >= h) else size
        a, b = max(0, H - h) / 2, max(0, W - w) / 2
        o.append((int(round(63.5 - my + r.uniform(-a, a))), int(round(63.5 - mx + r.uniform(-b, b)))))
    return o


def main(k=8, seed=5):
    import torch, facts2_data as F, train_period as tp
    from facts2_model import net
    from facts_model import Bound
    from facts_sparse import bare, estimate
    from period_data import mask, shivta
    from from_report import clean, misfit

    X, names = shivta(True)
    m = net(False)
    m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
    m.eval()
    J = []
    t0 = time.time()
    for i in range(len(X)):
        r = np.random.default_rng([seed, i])
        vis, known = mask(X[i], "window", r)
        f, _ = F.facts(X[i], None, vis)
        q = F.quant(f)
        o = np.zeros_like(q)
        o[1] = q[1]
        if q[2, 0]:
            o[2] = q[2]
            bare(o, 2)
        for j in sorted((j for j in range(F.RO, F.M) if q[j, 0]), key=lambda j: -f[j, 7])[:1]:
            o[j] = q[j]
        o[0] = estimate(f, r)[0]
        o[:, 7] = 0
        my, mx = middle(vis)
        size = o[0, 1:3] * 4 if o[0, 0] else np.array([72, 56])
        c = (int(round(63.5 - my)), int(round(63.5 - mx)))
        for arm, S in dict(true=[(0, 0)] * k, centred=[c] * k, search=offsets(vis, size, k, r)).items():
            J += [(i, arm, s, np.stack([shift(vis, *s), shift(known, *s)]), o, vis | known) for s in S]
    B = 32
    D = []
    for b in range(0, len(J), B):
        q = J[b : b + B]
        D.append(
            tp.sample(Bound(m, np.stack([v[4] for v in q]), 1, bs=B), np.stack([v[3] for v in q]), 1, 77 + b, bs=B)[
                :, 0
            ]
        )
        print(b, f"{time.time() - t0:.0f}s", flush=True)
    D = np.concatenate(D)
    out = {}
    for (i, arm, s, c, o, seen), d in zip(J, D):
        back = shift(d, -s[0], -s[1])
        v = tp.f1(back[0], X[i][0], ~seen)
        z = clean(d, c[0] > 0)
        e = misfit(z, o, F) if z is not None else 9.0
        out.setdefault(arm, {}).setdefault(names[i], []).append((round(float(v[0]), 4) if v else None, round(e, 4)))
    S = {}
    for arm, H in out.items():
        M = [np.mean([f for f, _ in v]) for v in H.values() if v[0][0] is not None]
        P = [min(v, key=lambda q: q[1])[0] for v in H.values() if v[0][0] is not None]
        B_ = [max(f for f, _ in v) for v in H.values() if v[0][0] is not None]
        S[arm] = dict(
            mean=round(float(np.mean(M)), 3),
            picked=round(float(np.mean(P)), 3),
            best=round(float(np.mean(B_)), 3),
            n=len(M),
        )
        print(arm, S[arm], flush=True)
    (R / "results/position/results.json").write_text(json.dumps(dict(summary=S, rows=out), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

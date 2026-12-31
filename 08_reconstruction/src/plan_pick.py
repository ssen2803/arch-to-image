"""איזו הצעה להציג? כללי בחירה בין 32 דגימות, על 20 בתי שבטה של הפיתוח (לא בתי המבחן), שתי חפירות לכל בית. נקטע וממשיך.

python src/plan_pick.py run     דגימות: עם העובדות הדלות ובלי עובדות. קירות אמיתיים, hull
python src/plan_pick.py score   F1 באזור הנסתר לכל כלל
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import from_plan as fp
from plan_dev import box, dug, facts_poor, model, tags

O = R / "out/plan_pick"
SEEDS = (21, 22)


def case(X, i, s):
    r = np.random.default_rng([s, i])
    v, k, rooms = dug(X[i], r)
    F = facts_poor(X[i], v, r)
    fl = fp.floors(v, tags(rooms, r), 1 / fp.RES)
    return v, k, fp.hull_of(v | fl) & ~v, F


def run():
    from period_data import shivta

    X, N = shivta(False)
    m = model()
    O.mkdir(exist_ok=True)
    t = time.time()
    for s in SEEDS:
        for i, n in enumerate(N):
            f = O / f"{n}_{s}.npz"
            if f.exists():
                continue
            v, k, H, F = case(X, i, s)
            b = box(v | H)
            c = np.s_[b[0] : b[1], b[2] : b[3]]
            o = {}
            for a, G in (("facts", F), ("bare", np.zeros_like(F))):
                q = fp.complete(m, v[c], H[c], G, 16, 2, seed=i)
                o[a] = np.stack([np.stack([fp.put(x, b[0] - z[0], b[2] - z[1]) for x in p]) for _, p, _, z in q])
                o[a + "_e"] = np.array([e for e, *_ in q])
            np.savez_compressed(f, **o)
            print(n, s, f"{time.time() - t:.0f}s", flush=True)


def alike(W):
    """לכל דגימה: F1 ממוצע מול שאר הדגימות, בסובלנות של 0.5 מ'. זה מה שהמערכת יודעת בלי האמת."""
    d = np.stack([ni.distance_transform_edt(~w) <= 2 for w in W]).reshape(len(W), -1).astype(np.float32)
    w = W.reshape(len(W), -1).astype(np.float32)
    p = w @ d.T / np.maximum(1, w.sum(1))[:, None]
    f = 2 * p * p.T / np.maximum(1e-9, p + p.T)
    np.fill_diagonal(f, 0)
    return f.sum(1) / (len(W) - 1)


RULES = {
    "facts only": lambda e, a: e,
    "alike only": lambda e, a: -a,
    "alike in best half": lambda e, a: np.where(e <= np.sort(e)[len(e) // 2 - 1], -a, 9),
    "alike in best quarter": lambda e, a: np.where(e <= np.sort(e)[len(e) // 4 - 1], -a, 9),
    "ranks": lambda e, a: e.argsort().argsort() + (-a).argsort().argsort(),
    "e - a": lambda e, a: e - a,
    "e - 2a": lambda e, a: e - 2 * a,
}


def score():
    import train_period as tp
    from period_data import shivta

    X, N = shivta(False)
    T = {}
    C = []
    for s in SEEDS:
        for i, n in enumerate(N):
            f = O / f"{n}_{s}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            v, k, H, F = case(X, i, s)
            free = ~(v | k)
            q = {}
            for a in ("facts", "bare"):
                W = z[a][:, 0]
                h = np.array([tp.f1(w, X[i][0], free)[0] for w in W])
                al = alike(W)
                e = z[a + "_e"]
                q[a + " mean"] = h.mean()
                q[a + " best of 32"] = h.max()
                C.append((a, np.corrcoef(al, h)[0, 1], np.corrcoef(-e, h)[0, 1]))
                for r, g in RULES.items():
                    if a == "facts" or r == "alike only":
                        q[f"{a} | {r}"] = h[int(np.argmin(g(e, al)))]
            T.setdefault(i, []).append(q)
    K = list(next(iter(T.values()))[0])
    V = np.array([[np.mean([q[k] for q in v]) for k in K] for v in T.values()])
    r = np.random.default_rng(0)
    B = r.integers(len(V), size=(5000, len(V)))
    j0 = K.index("facts | facts only")
    S = {}
    for j, k in enumerate(K):
        d = V[:, j] - V[:, j0]
        S[k] = dict(
            f1=round(float(V[:, j].mean()), 3),
            vs_now=round(float(d.mean()), 3),
            ci=np.percentile(d[B].mean(1), [2.5, 97.5]).round(3).tolist(),
        )
        print(f"{k:32s}", S[k])
    for a in ("facts", "bare"):
        print(
            a,
            "correlation with the hidden F1, inside a house: alike",
            np.nanmean([c[1] for c in C if c[0] == a]).round(2),
            "facts",
            np.nanmean([c[2] for c in C if c[0] == a]).round(2),
        )
    (R / "results/plan_input/dev_pick.json").write_text(
        json.dumps(dict(cases=sum(map(len, T.values())), rules=S), indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    dict(run=run, score=score)[sys.argv[1]]()

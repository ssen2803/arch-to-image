"""בדיקה מהירה לפני בניית מודל: האם עובדות מהסוג שטקסט מוסר (מספר חדרים, מידות חוץ, חצר) מכילות מידע שעוזר לשחזור?
16 דגימות לכל מסכה מהמודל הביזנטי, ובחירה של הדגימה שמתאימה ביותר לעובדות האמיתיות. בלי אימון. העובדות נלקחות
מהתוכנית, ולכן זה גבול עליון לטקסט מושלם.
פלט: results/facts_probe/result.json"""

import json, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import train_period as tp
from house_stats import compartments
from period_data import fixed_masks, shivta
from train_multi import boot


def facts(w, r):
    r = r | w
    ys, xs = np.where(r)
    if len(ys) < 20:
        return None
    p = np.stack([xs, ys], 1) - [xs.mean(), ys.mean()]
    e = min(
        (
            (np.ptp(p @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), axis=0))
            for t in np.linspace(0, np.pi / 2, 18, endpoint=False)
        ),
        key=lambda v: v[0] * v[1],
    )
    L, ids, a = compartments(w, r)
    A = sorted((a[i] for i in ids), reverse=True)
    return dict(rooms=len(ids), long=max(e) / 4, short=min(e) / 4, big=A[0] if A else 0)


def dist(f, g, keys):
    if f is None:
        return 1e9
    return sum(abs(np.log((f[k] + 1) / (g[k] + 1))) for k in keys)


S, ids = shivta(True)
M = fixed_masks(S, 2, 5)
C = np.array([np.stack([v, k]) for _, _, v, k in M])
m = tp.net()
m.load_state_dict(torch.load(tp.ROOT / "runs/period_v1_period.pt", map_location=tp.dev, weights_only=True))
D = tp.sample(m.eval(), C, 16, 77)
K = {"rooms": ["rooms"], "size": ["long", "short"], "rooms+size+court": ["rooms", "long", "short", "big"]}
R = {}
for (i, mode, v, kn), d in zip(M, D):
    free = ~(v | kn)
    t = S[i]
    s = np.array([tp.f1(x[0], t[0], free)[0] for x in d])
    g = facts(t[0], t[1])
    f = [facts(x[0], x[1]) for x in d]
    R.setdefault("mean", {}).setdefault(ids[i], []).append(s.mean())
    R.setdefault("best_possible", {}).setdefault(ids[i], []).append(s.max())
    for n, k in K.items():
        R.setdefault(n, {}).setdefault(ids[i], []).append(s[int(np.argmin([dist(x, g, k) for x in f]))])
h = lambda n: np.array([np.mean(R[n][i]) for i in R["mean"]])
o = {n: dict(f1=float(h(n).mean()), **({} if n == "mean" else boot(h(n) - h("mean")))) for n in R}
O = tp.ROOT / "results/facts_probe"
O.mkdir(exist_ok=True)
(O / "result.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
for n, v in o.items():
    print(n, {k: round(x, 3) for k, x in v.items()})

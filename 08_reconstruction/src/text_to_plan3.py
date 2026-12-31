"""סיבוב שלישי: תיקון בסבבים. קריטריונים: results/text_to_plan/criteria_3.md."""

import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import torch, facts2_data as D, train_period as tp
from facts2_model import net
from facts_model import Bound
from period_data import shivta
from refine import clean, first, fit, refine

O = R / "results/text_to_plan"
fact = lambda X: np.stack([D.level(D.facts(x)[0], "report") for x in X])
t = time.time()
log = lambda *a: print(*a, round(time.time() - t), "s", flush=True)
m = net(False)
m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
m.eval()
A, _ = shivta(False)
A = A[np.random.default_rng(0).permutation(len(A))[:12]]
QA = fact(A)
a, b = first(m, QA[:1], 2, 1.0)[0], tp.sample(Bound(m, QA[:1], 2), np.zeros((1, 2, 128, 128), bool), 2, 77)[0]
same = float((a == b).mean())
log("sampler agrees", same)
assert same > 0.995
tune = {s: refine(m, QA, s=s)[2] for s in (0.4, 0.6)}
[log("tune", s, [round(float(np.mean(h)), 3) for h in v]) for s, v in tune.items()]
s = min(tune, key=lambda s: np.mean(tune[s][-1]))
X, ids = shivta(True)
Q = fact(X)
n = len(X)
P, E, H = refine(m, Q, s=s)
own = [e[0] for e in E]
oth = [fit([P[(i + 1) % n][0]], Q[i])[0] for i in range(n)]
log("held", [round(float(np.mean(h)), 3) for h in H])
B = first(m, Q, 64, 1.0)
more = [min(fit(B[i], Q[i])) for i in range(n)]
share = lambda T: float(np.mean([c[0].sum() / c[1].sum() for c in T if c is not None]))
w0 = share([clean(p) for q in B for p in q[:16]])
C = [clean(p[0]) for p in P]
w1 = share(C)
valid = float(np.mean([c is not None for c in C]))
u, v = float(np.mean(own)), float(np.mean(oth))
win = float(np.mean(np.array(own) < np.array(oth)))
r = dict(
    s=s,
    tune={str(k): np.mean(h, 1).tolist() for k, h in tune.items()},
    rounds=np.mean(H, 1).tolist(),
    own=u,
    other=v,
    ratio=u / v,
    win=win,
    more=float(np.mean(more)),
    walls_model=w0,
    walls_picked=w1,
    valid=valid,
    TA3=u <= 0.2,
    TB3=u <= 0.6 * v and win >= 0.75,
    TC3=w1 <= 1.1 * w0 and valid >= 0.9,
    ids=ids,
    each=dict(own=own, other=oth, more=more),
)
(O / "results_3.json").write_text(json.dumps(r, indent=1))
np.save(R / "out/refined_held.npy", np.array([p[0] for p in P]))
log({k: x for k, x in r.items() if k not in ("ids", "each")})

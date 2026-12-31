"""סיבוב שני: הגברת העובדות בזמן היצירה. קריטריונים: results/text_to_plan/criteria_2.md."""

import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
from from_report import clean, misfit
import torch, facts2_data as D, train_period as tp
from facts2_model import net
from facts_model import Guided
from period_data import shivta

O = R / "results/text_to_plan"
WS = (1.0, 1.5, 2.0, 3.0, 4.0)
fact = lambda X: np.stack([D.level(D.facts(x)[0], "report") for x in X])
m = net(False)
m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
m.eval()


def draw(Q, k, w):
    return tp.sample(Guided(m, Q, k, 50, 16, w), np.zeros((len(Q), 2, 128, 128), bool), k, 77, 50, 16)


def fits(P, F):
    return [misfit(c, F, D) if c is not None else 1.0 for c in map(clean, P)]


def thick(T):
    v = [t[0].sum() / t[1].sum() for t in T if t is not None]
    return float(np.mean(v)) if v else 0.0


def health(S, X):
    T = [clean(p) for q in S for p in q]
    ok = float(np.mean([t is not None for t in T]))
    r = thick(T) / thick([clean(x) for x in X])
    return dict(valid=ok, walls=r, passed=ok >= 0.9 and abs(r - 1) <= 0.25)


t = time.time()
A, ia = shivta(False)
j = np.random.default_rng(0).permutation(len(A))[:12]
A = A[j]
QA = fact(A)
tune = {}
for w in WS:
    S = draw(QA, 8, w)
    v = [fits(S[i], QA[i]) for i in range(len(A))]
    tune[w] = dict(best=float(np.mean([min(x) for x in v])), mean=float(np.mean(v)), **health(S, A))
    print(w, {a: round(float(b), 3) for a, b in tune[w].items()}, round(time.time() - t), "s", flush=True)
W = min((w for w in WS if tune[w]["passed"]), key=lambda w: tune[w]["best"], default=1.0)
X, ids = shivta(True)
Q = fact(X)
S = draw(Q, 16, W)
n = len(X)
own = [min(fits(S[i], Q[i])) for i in range(n)]
oth = [min(fits(S[(i + 1) % n], Q[i])) for i in range(n)]
h = health(S, X)
a, b = float(np.mean(own)), float(np.mean(oth))
win = float(np.mean(np.array(own) < np.array(oth)))
r = dict(
    tune={str(k): v for k, v in tune.items()},
    w=W,
    own=a,
    other=b,
    ratio=a / b,
    win=win,
    health=h,
    TA2=a <= 0.2,
    TB2=a <= 0.6 * b and win >= 0.75,
    TC2=h["passed"],
    ids=ids,
    each=dict(own=own, other=oth),
)
(O / "results_2.json").write_text(json.dumps(r, indent=1))
print({k: v for k, v in r.items() if k not in ("each", "ids", "tune")}, round(time.time() - t), "s")

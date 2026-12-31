"""האם הבית שנבנה מהטקסט מתאים לטקסט. קריטריונים: results/text_to_plan/criteria.md."""

import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
from from_report import clean, misfit
import torch, facts2_data as D, train_period as tp
from facts2_model import net
from facts_model import Bound
from period_data import shivta

O = R / "results/text_to_plan"
K = 16
X, ids = shivta(True)
Q = np.stack([D.level(D.facts(x)[0], "report") for x in X])
n = len(X)
C = np.zeros((n, 2, 128, 128), bool)
t = time.time()
m = net(False)
m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
m.eval()
S = {a: tp.sample(Bound(m, q, K, 50, 16), C, K, 77, 50, 16) for a, q in (("own", Q), ("none", np.zeros_like(Q)))}
S["other"] = np.roll(S["own"], -1, 0)


def best(P, F):
    v = [misfit(c, F, D) for c in map(clean, P) if c is not None]
    return min(v) if v else 1.0


B = {a: [best(S[a][i], Q[i]) for i in range(n)] for a in ("own", "other", "none")}
M = {a: float(np.mean(v)) for a, v in B.items()}
win = float(np.mean(np.array(B["own"]) < np.array(B["other"])))
r = dict(
    houses=n, k=K, mean=M, win=win, TA=M["own"] <= 0.2, TB=M["own"] <= 0.6 * M["other"] and win >= 0.75, ids=ids, each=B
)
(O / "results.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print({k: v for k, v in r.items() if k not in ("each", "ids")}, round(time.time() - t), "s")

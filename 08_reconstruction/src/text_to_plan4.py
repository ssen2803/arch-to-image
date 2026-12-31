"""סיבוב רביעי: ציון שכולל את כיוון החצר. קריטריונים: results/text_to_plan/criteria_4.md."""

import json, sys, time, collections
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import torch, facts2_data as D, train_period as tp
from facts2_model import net
from period_data import shivta
from refine import clean, refine
from from_report import check

t = time.time()
m = net(False)
m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
m.eval()
X, ids = shivta(True)
Q = np.stack([D.level(D.facts(x)[0], "report") for x in X])
P, E, H = refine(m, Q)
C = collections.defaultdict(list)
for p, F in zip(P, Q):
    c = clean(p[0])
    [C[k["what"]].append(k["ok"]) for k in check(c, F, D)]
    if F[2, 0]:
        q = D.quant(D.facts(np.stack(c))[0])
        C["dir"].append(bool(q[2, 0]) and tuple(q[2, 3:5]) == tuple(F[2, 3:5]))
d = C.pop("dir")
ok, n = sum(map(sum, C.values())), sum(map(len, C.values()))
r = dict(
    direction=[sum(d), len(d)],
    facts=[ok, n],
    share=ok / n,
    each={k: [sum(v), len(v)] for k, v in C.items()},
    misfit=float(np.mean([e[0] for e in E])),
    TD1=sum(d) >= 12,
    TD2=ok / n >= 0.44,
    TD3=ok / n >= 0.6,
)
np.save(R / "out/refined_held4.npy", np.array([p[0] for p in P]))
(R / "results/text_to_plan/results_4.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
print("RESULT", r, round(time.time() - t), "s")

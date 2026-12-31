"""סיבוב חמישי: קריטריונים ב-results/text_to_plan/criteria_5.md."""

import json, sys, time, collections
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import facts2_data as D
from eval_text_model import load
from period_data import shivta
from sketch import propose, raster
from refine import clean
from from_report import check
from PIL import Image

t = time.time()
X, ids = shivta(True)
m = load("facts_v2_s0")
C = collections.defaultdict(list)
K = collections.defaultdict(list)
v, wall, best, tiles, e = [], [], [], [], []
for x in X:
    F = D.level(D.facts(x)[0], "report")
    P, E, S = propose(m, F, 16, 2, 1.0)
    v += [clean(p) is not None for p in P]
    c = clean(P[0])
    w, court = raster(*S[0][:2])
    full = ni.binary_fill_holes(w[0])
    s = (w[0], full, court)
    [C[k["what"]].append(k["ok"]) for k in check(c, F, D)]
    [K[k["what"]].append(k["ok"]) for k in check(s, F, D)]
    wall.append(c[0].sum() / x[0].sum())
    best.append(P[0])
    e.append(E[0])
    tiles.append(np.hstack([x[0], w[0], c[0]]))
    print(len(best), round(time.time() - t), flush=True)
A = sum(map(sum, C.values())), sum(map(len, C.values()))
B = sum(map(sum, K.values())), sum(map(len, K.values()))
n = lambda q: {k: [sum(z), len(z)] for k, z in q.items()}
r = dict(
    facts=A,
    share=A[0] / A[1],
    each=n(C),
    sketch_only=B,
    sketch_each=n(K),
    valid=float(np.mean(v)),
    wall_ratio=float(np.median(wall)),
    misfit=float(np.mean(e)),
)
r.update(
    TS1=r["share"] >= 0.6,
    TS2=r["valid"] >= 0.9 and 0.8 <= r["wall_ratio"] <= 1.2,
    TS3=sum(C["מספר חדרים"]) > sum(K["מספר חדרים"]),
)
np.save(R / "out/sketch_held.npy", np.array(best))
(R / "results/text_to_plan/results_5.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
Image.fromarray((~np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, 16, 4)])).astype(np.uint8) * 255).save(
    R / "out/sketch_held.png"
)
print("RESULT", r)

"""פיתוח על בתי שבטה שאינם במבחן."""

import sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import facts2_data as D
from eval_text_model import count, load
from period_data import shivta
from sketch import propose, raster
from refine import clean
from from_report import check
from PIL import Image

X, _ = shivta(False)
X = X[:: max(1, len(X) // 8)][:8]
Q = np.stack([D.level(D.facts(x)[0], "report") for x in X])
m = load("facts_v2_s0")
print(len(X), flush=True)
for w in (1.0,):
    t = time.time()
    B = []
    e = []
    sk = []
    rows = []
    for x, F in zip(X, Q):
        P, E, S = propose(m, F, 16, 2, w)
        B.append(count(P[0], F))
        e.append(E[0])
        sk.append((S[0][2], S[0][3]))
        c = clean(P[0])
        rows.append(np.hstack([x[0] | False, raster(*S[0][:2])[0][0], c[0], c[2]]))
    print(
        "w",
        w,
        "facts",
        sum(b[0] for b in B),
        sum(b[1] for b in B),
        "misfit",
        np.mean(e).round(3),
        "miss,sliver",
        sk,
        round(time.time() - t),
        "s",
        flush=True,
    )
    Image.fromarray((~np.vstack([np.hstack(rows[:4]), np.hstack(rows[4:])])).astype(np.uint8) * 255).save(
        R / f"out/sketch_dev_{w:g}.png"
    )
for x, F in zip(X, Q):
    print(
        [
            (k["what"], k["asked"], k["built"], k["ok"])
            for k in check(clean(propose(m, F, 16, 2, 1.0)[0][0]), F, D)
            if not k["ok"]
        ][:5]
    )

"""אילו עובדות המודל מפספס, על 12 בתי הכיול בלבד (לא על הבתים השמורים)."""

import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
from from_report import clean
import torch, facts2_data as D, train_period as tp
from facts2_model import net
from facts_model import Guided
from period_data import shivta

A, _ = shivta(False)
A = A[np.random.default_rng(0).permutation(len(A))[:12]]
Q = np.stack([D.level(D.facts(x)[0], "report") for x in A])
m = net(False)
m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
m.eval()
rel = lambda a, b: float(np.mean(np.minimum(1, np.abs(a - b) / b)))
width = lambda w: 2 * 0.25 * w.sum() / max(1, (w & ~ni.binary_erosion(w)).sum())


def row(t, F):
    q = D.quant(D.facts(np.stack(t))[0])
    o = dict(rooms=q[1, 1], area=t[1].sum() / 16, wall=t[0].sum() / t[1].sum(), width=width(t[0]))
    if F[0, 0] and q[0, 0]:
        o["size"] = rel(q[0, 1:3], F[0, 1:3])
    if F[1, 0]:
        o["rooms_err"] = min(1, abs(q[1, 1] - F[1, 1]) / F[1, 1])
        o["rooms_bias"] = q[1, 1] - F[1, 1]
    if F[2, 0]:
        o["court_missing"] = float(not q[2, 0])
        o["court_dir"] = float(bool(q[2, 0]) and tuple(q[2, 3:5]) == tuple(F[2, 3:5]))
    if F[2, 0] and q[2, 0]:
        o["court"] = rel(q[2, 1:3], F[2, 1:3])
    e = [min([rel(g[1:3], f[1:3]) for g in q[D.RO :] if g[0]] or [1]) for f in F[D.RO :] if f[0]]
    o["room_size"] = np.mean(e) if e else np.nan
    e = [
        min([rel(g[1:3], f[1:3]) for g in q[D.RO :] if g[0] and tuple(g[3:5]) == tuple(f[3:5])] or [1])
        for f in F[D.RO :]
        if f[0]
    ]
    o["room_size_in_place"] = np.mean(e) if e else np.nan
    return o


def table(n, L):
    k = sorted({a for r in L for a in r})
    print(n, {a: round(float(np.nanmean([r[a] for r in L if a in r])), 3) for a in k}, flush=True)


table("real", [row(clean(x), F) for x, F in zip(A, Q)])
for w in (1.0, 3.0):
    S = tp.sample(Guided(m, Q, 8, 50, 16, w), np.zeros((12, 2, 128, 128), bool), 8, 77, 50, 16)
    np.save(R / f"out/diag_w{w:g}.npy", S)
    C = [[clean(p) for p in s] for s in S]
    table(f"own w={w:g}", [row(t, F) for s, F in zip(C, Q) for t in s if t is not None])
    table(f"other w={w:g}", [row(t, F) for s, F in zip(C[1:] + C[:1], Q) for t in s if t is not None])

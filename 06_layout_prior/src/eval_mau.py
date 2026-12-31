"""מבחן נוסף ל-groups_v1 על 12 הבתים מהספר של Mau. קריטריונים: results/groups_v1/criteria_mau.md"""

import json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import train_groups as G, train_multi as T, train_period as tp
from groups_data import EXT, NAMES, ROM, UNK
from period_data import N, place


def crops(a, k=4, at_=False):
    """חיתוכים של 32 מ' על רשת, עם לפחות שליש מהקיר של החיתוך המלא ביותר. מבנה שנכנס באריח: חיתוך אחד."""
    t = place(*a)
    if t is not None:
        y, x = np.where(t[1])
        return [(t, (-int(y.min()), -int(x.min())))] if at_ else [t]
    H, W = a.shape[1:]
    at = lambda L: [0] if L <= N else [round(v) for v in np.linspace(0, L - N, 2 + (L > 2 * N))]
    o = []
    for y in at(H):
        for x in at(W):
            c = np.zeros((3, N, N), bool)
            q = a[:2, y : y + N, x : x + N]
            c[:2, : q.shape[1], : q.shape[2]] = q
            o.append((c, (y, x)))
    s = np.array([c[0].sum() for c, _ in o])
    i = [j for j in np.argsort(-s)[:k] if s[j] >= s.max() / 3]
    return [o[j] if at_ else o[j][0] for j in sorted(i)]


def load():
    z = np.load(EXT / "period_sources/geometry/pompeii_mau.npz")
    q = [(n, c) for n in z.files for c in crops(z[n])]
    return [n for n, _ in q], np.stack([c for _, c in q])


def main(sample=tp.sample, ck=None, out=G.O / "results_mau.json", k=8):
    ids, X = load()
    w = json.loads((G.O / "results.json").read_text(encoding="utf-8"))["guidance"] if ck is None else 1.5
    m = G.net(ck is not None)
    if ck is None:
        m.load_state_dict(torch.load(G.ROOT / f"runs/multi_v1_s{G.SEED}.pt", map_location=G.dev, weights_only=True))
    m.eval()
    M = G.cases(X, ROM, (0.05, 0.3))
    F = {}
    for l in (UNK, *G.HOUSES):
        f, _, _ = G.grade(sample(G.Guide(m, l, w), np.array([c for _, c in M]), k, 77), M, X)
        F[NAMES[l]] = {n: float(np.mean([v for i, v in zip(ids, f) if i == n])) for n in dict.fromkeys(ids)}
        print(time.strftime("%H:%M:%S"), NAMES[l], round(np.mean(list(F[NAMES[l]].values())), 4), flush=True)
    r = F["roman_house"]
    o = [NAMES[l] for l in G.HOUSES if l != ROM]
    v = dict(
        H1=T.boot([r[n] - np.mean([F[q][n] for q in o]) for n in r]), H2=T.boot([r[n] - F["unknown"][n] for n in r])
    )
    for x in v.values():
        x["ok"] = x["lo"] > 0
    Path(out).write_text(
        json.dumps(dict(guidance=w, verdict=v, f1=F, crops={n: ids.count(n) for n in r}), indent=1), encoding="utf-8"
    )
    print(json.dumps(v), flush=True)


if __name__ == "__main__":
    T.keep_awake(True)
    main()
    T.keep_awake(False)

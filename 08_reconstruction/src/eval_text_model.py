"""המודל שאומן לטקסט מול facts_v2, 16 בתי שבטה. קריטריונים: 06_layout_prior/results/text_v1/criteria.md."""

import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
L = R.parent / "06_layout_prior"
sys.path[:0] = [str(R / "src"), str(L / "src")]
import torch, facts2_data as D, train_period as tp
from facts2_model import net
from period_data import shivta
from refine import clean, first, refine
from from_report import check


def load(n):
    m = net(False)
    m.load_state_dict(torch.load(L / f"runs/{n}.pt", map_location=tp.dev, weights_only=True))
    return m.eval()


def count(p, F):
    c = clean(p)
    return (
        (0, len(check((np.zeros((128, 128), bool),) * 3, F, D)), None)
        if c is None
        else (lambda k: (sum(v["ok"] for v in k), len(k), float(c[0].sum())))(check(c, F, D))
    )


def main(smoke=False):
    t = time.time()
    X, _ = shivta(True)
    X = X[:2] if smoke else X
    Q = np.stack([D.level(D.facts(x)[0], "report") for x in X])
    r = {}
    for n in ("facts_v2_s0", "text_v1_smoke" if smoke else "text_v1_s0"):
        m = load(n)
        k = 4 if smoke else 16
        A = [[count(p, F) for p in P] for P, F in zip(first(m, Q, k, 1.0), Q)]
        z = [v for a in A for v in a]
        P, E, H = refine(m, Q, k=k, rounds=1 if smoke else 3)
        B = [count(p[0], F) for p, F in zip(P, Q)]
        if not smoke:
            np.save(R / f"out/refined_{n}.npy", np.array([p[0] for p in P]))
        r[n] = dict(
            raw=sum(v[0] for v in z) / sum(v[1] for v in z),
            valid=float(np.mean([v[2] is not None for v in z])),
            walls=float(np.mean([v[2] for v in z if v[2]] or [0])),
            best=[sum(v[0] for v in B), sum(v[1] for v in B)],
            best_misfit=float(np.mean([e[0] for e in E])),
        )
        print(n, r[n], flush=True)
        del m
        torch.cuda.empty_cache()
    a, b = r.values()
    r["pass"] = dict(
        TE1=b["raw"] - a["raw"] >= 0.15,
        TE2=b["best"][0] / b["best"][1] >= 0.6,
        TE3=b["valid"] >= 0.9 and b["walls"] <= 1.1 * a["walls"],
    )
    if not smoke:
        (L / "results/text_v1/results.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print("RESULT", r["pass"], round(time.time() - t), "s")


if __name__ == "__main__":
    main("--smoke" in sys.argv)

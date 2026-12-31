"""סיבוב שישי: מבנים שלא נבדקו. קריטריונים: results/text_to_plan/criteria_6.md."""

import collections, json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import facts2_data as D
from groups_data import real
from eval_text_model import load
from sketch import propose
from refine import clean, refine
from from_report import check

MAIN = ("umm_el_jimal", "jordan", "pompeii")
SETS = (*MAIN, "syria_houses", "shivta")
t = time.time()
A = real()
m = load("facts_v2_s0")
r, keep = {}, {}
for s in SETS:
    _, X, ids = A[s]
    X = [np.asarray(x) for x in X]
    Q = np.stack([D.level(D.facts(x)[0], "report") for x in X])
    P = dict(new=[propose(m, F, 16, 2, 1.0)[0][0] for F in Q])
    P["old"] = [p[0] for p in refine(m, Q)[0]]
    r[s] = {}
    for k, V in P.items():
        C = collections.defaultdict(list)
        w = []
        for x, p, F in zip(X, V, Q):
            c = clean(p)
            [C[q["what"]].append(bool(q["ok"])) for q in check(c, F, D)]
            w.append(float(c[0].sum() / x[0].sum()))
        r[s][k] = dict(
            facts=[sum(map(sum, C.values())), sum(map(len, C.values()))],
            each={q: [sum(v), len(v)] for q, v in C.items()},
            walls=float(np.median(w)),
        )
        keep[f"{s}_{k}"] = np.array(V)
    keep[f"{s}_true"] = np.array(X)
    print(
        s,
        len(X),
        {k: (v["facts"], round(v["walls"], 2)) for k, v in r[s].items()},
        round(time.time() - t),
        "s",
        flush=True,
    )
S = lambda k: [sum(r[s][k]["facts"][i] for s in MAIN) for i in (0, 1)]
n, o = S("new"), S("old")
r["main"] = dict(new=n, old=o)
a, b = n[0] / n[1], o[0] / o[1]
r["pass"] = dict(TN1=a >= 0.6, TN2=a - b >= 0.1, TN3=0.8 <= r["shivta"]["new"]["walls"] <= 1.2)
np.savez_compressed(R / "out/text_to_plan6.npz", **keep)
(R / "results/text_to_plan/results_6.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
print("RESULT", r["main"], r["pass"], round(time.time() - t), "s")

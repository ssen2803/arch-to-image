"""כמה המודל משתפר כשהעובדות דלות כמו בדו"חות אמיתיים? בלי אימון. תוכנית: results/facts_sparse/criteria.md. נקטע וממשיך.

לכל מסכה מוגרל פרופיל של דו"ח אחד מתוך 44 (רק ספירות, מ-count_facts), והמבנה מקבל רק את סוגי העובדות שיש בפרופיל.
"""

import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import facts2_data as D, facts_kinds as K, train_facts2 as T, train_groups as G, train_period as tp
from facts2_model import net
from facts_model import Bound

O = tp.ROOT / "results/facts_sparse"
PROF = tp.ROOT.parent / "data/restricted/approved/fact_counts/rows.json"
DRAWS = 3
ERR = 0.2
ARMS = ["none", "report", "size_est", *(f"{a}{d}" for d in range(DRAWS) for a in ("sparse", "anyroom", "plus"))]


def bare(o, i, dims=False, where=False):
    """מוחק מעובדה את מה שהדו"ח לא אומר: מידות או מיקום."""
    if not dims:
        o[i, 1:3] = 0
        o[i, 5] = 0
    if not where:
        o[i, 3:5] = 0
        o[i, 6] = 0


def sparse(F, p, r, rooms="visible"):
    """F: עובדות מלאות, עם חלק גלוי בעמודה 7. p: פרופיל של דו"ח. rooms: visible = הדו"ח מתאר את החדרים שהכי
    נחשפו; any = חדרים מוגרלים."""
    q = D.quant(F)
    o = np.zeros_like(q)
    k = q[:, 0]
    if p["outer_full"]:
        o[0] = q[0]
    if p["room_count"]:
        o[1] = q[1]
    if p["court"] and k[2]:
        o[2] = q[2]
        bare(o, 2, p["court_two"])
    for i, on in ((D.AP, p["apse"]), (D.CO, p["columns"])):
        if on and k[i]:
            o[i] = q[i]
            bare(o, i)
    I = np.array([i for i in range(D.RO, D.M) if k[i]], int)
    I = I[np.argsort(-F[I, 7] + 1e-6 * r.random(len(I)), kind="stable")] if rooms == "visible" else r.permutation(I)
    n = p["rooms_two"] or int(p["room_named"])
    for j, i in enumerate(I[:n]):
        o[i] = q[i]
        bare(o, i, p["rooms_two"] > 0, bool(p["room_two_loc"]) and j == 0)
    o[:, 7] = 0
    return o


def estimate(F, r):
    """הערכה של ארכאולוג לגודל המבנה השלם: כל ממד בטעות של עד 20%."""
    o = np.zeros_like(F)
    if F[0, 0]:
        o[0] = F[0]
        o[0, 1:3] = np.sort(F[0, 1:3] * r.uniform(1 - ERR, 1 + ERR, 2))[::-1]
        o = D.quant(o)
    return o


def arm(F, name, P, key):
    """key: זרע לפי אתר, מבנה ומסכה. אותו פרופיל לכל שלוש הזרועות של אותה הגרלה."""
    if name in ("none", "report"):
        return D.level(F, name)
    e = estimate(F, np.random.default_rng([*key, 99]))
    if name == "size_est":
        return e
    a, d = name[:-1], int(name[-1])
    r = np.random.default_rng([*key, d])
    o = sparse(F, P[int(r.integers(len(P)))], r, "any" if a == "anyroom" else "visible")
    if a == "plus" and not o[0, 0]:
        o[0] = e[0]
    return o


def summary(R):
    f = lambda s, a: (
        np.mean([R[s]["f1"][f"{a}{d}"] for d in range(DRAWS)], 0)
        if a in ("sparse", "anyroom", "plus")
        else np.array(R[s]["f1"][a])
    )

    def c(a, b):
        return G.strat([[x for s in G.SITES if R[s]["group"] == g for x in f(s, a) - f(s, b)] for g in range(1, 5)])

    v = dict(R1=c("sparse", "none"), R2=c("plus", "sparse"))
    [x.update(ok=bool(x["lo"] > 0 and x["diff"] >= 0.01), positive=bool(x["lo"] > 0)) for x in v.values()]
    return dict(
        v,
        extra={
            "report-none": c("report", "none"),
            "anyroom-none": c("anyroom", "none"),
            "plus-none": c("plus", "none"),
            "size_est-none": c("size_est", "none"),
        },
        share=v["R1"]["diff"] / c("report", "none")["diff"],
        facts={
            a: float(np.mean([R[s]["count"][n] for s in G.SITES for n in ARMS if n.rstrip("012") == a]))
            for a in ("report", "sparse", "plus")
        },
        empty=float(np.mean([R[s]["empty"][f"sparse{d}"] for s in G.SITES for d in range(DRAWS)])),
    )


def main(a, log):
    P = list(json.loads(PROF.read_text(encoding="utf-8")).values())
    m = net(False)
    m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
    m.eval()
    p = O / "rows.json"
    R = json.loads(p.read_text(encoding="utf-8")) if p.exists() and not a.smoke else {}
    steps, k = (4, 2) if a.smoke else (50, 8)
    for z, (s, (g, X, ids)) in enumerate(q for q in K.data().items() if q[0] in G.SITES):
        if a.smoke:
            X, ids = X[:3], ids[:3]
        M = G.cases(X, g, (0.05, 0.3))
        C = np.array([c for _, c in M])
        FF = [D.facts(X[i], D.arcs_of(ids[i]) if s == "uej_churches" else None, c[0])[0] for i, c in M]
        r = R.setdefault(s, dict(group=g, f1={}, count={}, empty={}))
        for q in ARMS:
            if q in r["f1"]:
                continue
            B = np.stack([arm(f, q, P, (z, i, j)) for j, ((i, _), f) in enumerate(zip(M, FF))])
            r["f1"][q] = G.grade(tp.sample(Bound(m, B, k, steps), C, k, 77, steps), M, X)[0]
            on = (B[:, :, 0] > 0).sum(1)
            r["count"][q] = float(on.mean())
            r["empty"][q] = float((on == 0).mean())
            log(f"{s} {q} {np.mean(r['f1'][q]):.4f} facts {on.mean():.1f}")
            if not a.smoke:
                p.write_text(json.dumps(R), encoding="utf-8")
    S = summary(R)
    log("summary " + json.dumps(S))
    if not a.smoke:
        (O / "results.json").write_text(json.dumps(S, indent=1), encoding="utf-8")


if __name__ == "__main__":
    A = argparse.ArgumentParser()
    A.add_argument("--smoke", action="store_true")
    a = A.parse_args()
    lf = None if a.smoke else open(O / "run.log", "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        if lf:
            lf.write(s + "\n")
            lf.flush()

    T.keep_awake(True)
    main(a, log)
    T.keep_awake(False)

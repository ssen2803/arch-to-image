"""קרבה לבית האמיתי לפי כמות המידע בטקסט. קריטריונים: results/info_curve/criteria.md. נקטע וממשיך."""

import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import facts2_data as D
from groups_data import real
from closeness import aligned as best
from sketch import propose
from refine import clean, refine

O = R / "results/info_curve"
LEVELS = ("none", "size", "1", "2", "3", "5", "all")


def cut(F, lv):
    """העובדות שנשארות ברמה: החצר נספרת ראשונה, ואחריה החדרים מהגדול לקטן."""
    q = D.quant(F)
    q[:, 7] = 0
    o = np.zeros_like(q)
    if lv == "none":
        return o
    o[:2] = q[:2]
    k = 0 if lv == "size" else 99 if lv == "all" else int(lv)
    s = [i for i in [2, *range(D.RO, D.M)] if q[i, 0]][:k]
    o[s] = q[s]
    return o


def main():
    from eval_text_model import load
    import from_report

    print("weights", from_report.SKETCHER)
    f = O / "rows.json"
    rows = json.loads(f.read_text()) if f.exists() else []
    done = {(q["site"], q["id"], q["level"]) for q in rows}
    m = load(from_report.SKETCHER[:-3])
    t = time.time()
    A = real()
    for s in ("shivta", "umm_el_jimal", "jordan", "pompeii", "syria_houses"):
        _, X, ids = A[s]
        X = [np.asarray(x) for x in X]
        G = [D.facts(x)[0] for x in X]
        K = [i for i in range(len(X)) if G[i][0, 0]]
        for i in K:
            for lv in LEVELS:
                if (s, str(ids[i]), lv) in done:
                    continue
                F = cut(G[i], lv)
                sp = int((F[2:, 5] > 0).sum())
                p = (
                    propose(m, F, 16, 2, 1.0)[0][0]
                    if sp
                    else refine(m, F[None])[0][0][0]
                    if lv != "none"
                    else refine(m, F[None], k=16, rounds=0)[0][0][0]
                )
                c = clean(p)
                j = [K[(K.index(i) + d) % len(K)] for d in (1, 2, 3)]
                j = [v for v in dict.fromkeys(j) if v != i]
                rows.append(
                    dict(
                        site=s,
                        id=str(ids[i]),
                        level=lv,
                        spaces=sp,
                        own=float(best(c[0], X[i][0])),
                        other=float(np.mean([best(c[0], X[v][0]) for v in j])) if j else None,
                    )
                )
                f.write_text(json.dumps(rows))
        print(s, len(K), round(time.time() - t), "s", flush=True)
    g = lambda lv, k: [q[k] for q in rows if q["level"] == lv and q[k] is not None]
    r = {
        lv: dict(
            n=len(g(lv, "own")),
            own=float(np.mean(g(lv, "own"))),
            other=float(np.mean(g(lv, "other"))),
            win=float(np.mean([q["own"] > q["other"] for q in rows if q["level"] == lv and q["other"] is not None])),
        )
        for lv in LEVELS
    }
    v = [r[lv]["own"] for lv in LEVELS]
    r["pass"] = dict(I1=r["all"]["own"] - r["size"]["own"] >= 0.1, I2=r["3"]["win"] >= 0.8, I3=min(np.diff(v)) >= -0.02)
    r["pass"] = {k: bool(x) for k, x in r["pass"].items()}
    (O / "results.json").write_text(json.dumps(r, indent=1))
    print("RESULT", r)


if __name__ == "__main__":
    main() if "--go" in sys.argv else print("נדחה: ירוץ עם --go אחרי שהמודל הסופי ייבחר")

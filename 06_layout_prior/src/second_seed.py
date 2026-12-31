"""האם המסקנות של המבחן הראשי נשארות כשמאמנים שוב את השלב האחרון של שתי הרשתות, בזרע אחר?
קריטריונים: results/dig_v3/criteria_seed.md. נקטע וממשיך.

  python src/train_facts3.py --seed 1 --minutes 240             # הדיפוזיה
  python src/train_facts3.py --seed 1 --minutes 240 --regress   # הרשת הרגילה
  python src/second_seed.py run       -> runs/seed_1
  python src/second_seed.py score     -> results/dig_v3/second_seed.json. פעם אחת
"""

import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev_dig as V, eval_dig as E, mean_start as H, no_facts as N, train_groups as G, train_period as tp

SEED = 1
W = E.ROOT / f"runs/seed_{SEED}"
ARMS = ("regress", "diffusion", "joint")
NAME = dict(regress=f"regress_s{SEED}", diffusion=f"facts_v3_s{SEED}")
NAME["joint"] = f"{NAME['regress']}+{NAME['diffusion']}@800"


def run(bs=64):
    from facts_model import Bound

    assert E.joint() == "regress_s0+facts_v3_s0@800" and E.best() == "facts_v3_s0.pt", "המבחן הראשי השתנה"
    W.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for a in ARMS:
        m = None
        for s, _, _, _, M, F in E.sites():
            f = W / f"{a}_{s}.npz"
            if f.exists():
                continue
            C = np.array([c for _, c in M])
            if a == "regress":
                m = m or V.load(NAME[a])
                t = W / "threshold.json"
                if not t.exists():
                    t.write_text(json.dumps(E.cut(m)))
                P = np.stack([E.binary(q, json.loads(t.read_text()), c)[None] for q, c in zip(E.prob(m, C, F, bs), C)])
            elif a == "diffusion":
                m = m or V.load(NAME[a])
                P = tp.sample(Bound(m, F, E.K, 50, bs), C, E.K, 77, 50, bs)
            else:
                m = m or H.load(NAME[a])
                P = H.sample(m, C, F, E.K, 77, 50, bs)
            k = np.array([E.pick(p, f) if len(p) > 1 else 0 for p, f in zip(P, F)])
            np.savez_compressed(f, P=np.packbits(P, axis=-1), pick=k)
            print(a, s, P.shape, f"{time.time() - t0:.0f}s", flush=True)


def verdict(R):
    """R[(שיטה, זרע)][קבוצה] = ציון לכל מבנה. הכלל: ("extend", 0)."""
    mean = lambda k: float(np.mean([np.mean([v for v in R[k][g] if v is not None]) for g in R[k]]))

    def gap(x, y):
        q = G.strat([[a - b for a, b in zip(R[x][g], R[y][g]) if None not in (a, b)] for g in R[x]])
        return {k: round(q[k], 3) for k in ("diff", "lo", "hi")}

    n = SEED
    d = {
        "Z-1": gap(("diffusion", n), ("regress", n)),
        "Z-2": gap(("joint", n), ("diffusion", n)),
        "Z-3": gap(("joint", n), ("regress", n)),
        "Z-4": gap(("joint", n), ("extend", 0)),
    }
    move = {a: round(mean((a, n)) - mean((a, 0)), 3) for a in ARMS}
    big = lambda q: q["diff"] >= 0.05 and q["lo"] > 0
    ok = {
        "Z-1": d["Z-1"]["hi"] < 0,
        "Z-2": big(d["Z-2"]),
        "Z-3": d["Z-3"]["lo"] > -0.02,
        "Z-4": big(d["Z-4"]),
        "Z-5": max(map(abs, move.values())) <= 0.03,
    }
    f1 = {a: [round(mean((a, s)), 3) for s in (0, n)] for a in ARMS}
    return dict(f1=f1, rule=round(mean(("extend", 0)), 3), move=move, gaps=d, **{"pass": ok})


def score():
    out = E.O / "second_seed.json"
    assert not out.exists(), "כבר נמדד. פעם אחת"
    R = {}
    for s, g, X, _, M, _ in E.sites():
        T = [E.compartments(x[0], x[1] | x[0]) for x in X]
        at = np.array([i for i, _ in M])
        for a, n in [("extend", 0)] + [(a, n) for a in ARMS for n in (0, SEED)]:
            z = np.load((W if n else E.W) / f"{a}_{s}.npz")
            P = np.unpackbits(z["P"], axis=-1).astype(bool)
            k = z["pick"] if "pick" in z else np.zeros(len(P), int)
            v = np.array([N.marks(P[j, k[j]], None, c, X[i], T[i])[0] for j, (i, c) in enumerate(M)], float)
            o = [float(np.nanmean(v[at == i])) if np.isfinite(v[at == i]).any() else None for i in range(len(X))]
            R.setdefault((a, n), {}).setdefault(g, []).extend(o)
        print(s, flush=True)
    q = verdict(R)
    out.write_text(json.dumps(q, indent=1), encoding="utf-8")
    print("RESULT", json.dumps(q))


if __name__ == "__main__":
    import speed

    speed.fast()
    run() if sys.argv[1] == "run" else score()

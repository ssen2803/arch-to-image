"""multi_v3: multi_v2 ועוד ירדן (רומית, אסלאמית קדומה) וקהיר (ממלוכית). קריטריונים: results/multi_v3/criteria.md

תווית = תקופה + 5*סוג. תקופה: 0 לא ידוע, 1 רומית, 2 ביזנטית, 3 אסלאמית קדומה, 4 ממלוכית. סוג: 0 לא ידוע, 1
בית, 2 כנסייה, 3 ציבורי.
כל הרבעים נשארים שווים. מבנה שתקופתו שנויה במחלוקת, פאטמי או צלבני = תקופה "לא ידוע". זרע 20 = הריצה של v3.
"""

import argparse, json, random, time
import numpy as np, torch
import train_multi as T, train_multi2 as Q, train_period as tp, multi_data as M
from period_data import N, shivta

PER = {"roman": 1, "byzantine": 2, "early_islamic": 3, "mamluk": 4}
KIND = {"house": 1, "church": 2}
lab = lambda p, k: p + 5 * k
NAMES = [f"{p}/{k}" for k in ("any", "house", "church", "public") for p in ("unknown", *PER)]
V1, V2, O3 = Q.V1, Q.NAMES, T.ROOT / "results/multi_v3"


def new(test):
    """[(שם, אריח, תווית)]"""
    z = np.load(Q.G / "jordan_cairo.npz")
    m = json.loads((Q.G / "jordan_cairo.json").read_text(encoding="utf-8"))
    return [
        (n, z[n], lab(PER.get(m[n]["period"], 0), KIND.get(m[n]["kind"], 3))) for n in z.files if m[n]["test"] == test
    ]


def drop(y, rng):
    d = rng.random(len(y))
    return np.where(d < 0.25, y % 5, np.where(d < 0.4, y // 5 * 5, y))  # רק תקופה / רק סוג / שניהם


def pool3(n, seed=0):
    X, Y, C = Q.pool2(n, seed)
    Y = Y % 4 + 5 * (Y // 4)
    rng = np.random.default_rng(seed + 177)
    S = new(0)
    t = n // 3
    src = lambda *p: [s for s in S if s[2] % 5 in p]

    def put(I, s):
        y = np.zeros(len(I), int)
        for j, i in enumerate(I):
            while True:
                _, a, l = s[int(rng.integers(len(s)))]
                z = Q.aug(a, rng)
                if z[0].sum() > 120:
                    break
            X[i], y[j], C[i] = z, l, False
        Y[I] = drop(y, rng)

    f = [s for s in S if s[0] == "p109"]
    put(np.arange(0, n, 4), src(1))
    put(np.arange(2 * n + t, 2 * n + 2 * t), src(3))
    put(np.arange(2 * n + 2 * t, 3 * n), src(4) * 3 + f)
    put(np.arange(3 * n, 3 * n + 3 * n // 10), [s for s in src(0) if s[0] != "p109"])
    put(np.arange(n + 2 * t, 2 * n, 20), src(2))
    return X, Y, C


def holdout():
    """מבנה גדול מ-32 מ' -> עד 4 חיתוכים קבועים; הממוצע הוא לפי מבנה."""
    X, ids, L = [], [], {}
    for n, a, l in new(1):
        H, W = a.shape[1:]
        p = np.pad(a, ((0, 0), (N, N), (N, N)))
        c = lambda s: [s // 2] if s <= N else [N // 2, s - N // 2]
        for y in c(H):
            for x in c(W):
                q = p[:, y + N // 2 : y + N // 2 + N, x + N // 2 : x + N // 2 + N]
                if q[0].sum() > 150:
                    X.append(np.stack([q[0], q[1] | q[0], np.zeros_like(q[0])]))
                    ids.append(n)
                    L[n] = l
    return np.stack(X), ids, L


def load(names, seed):
    T.NAMES = names
    m = T.net()
    m.load_state_dict(torch.load(T.ROOT / f"runs/multi_v1_s{seed}.pt", map_location=T.dev, weights_only=True))
    return m.eval()


def evaluate(seed, log):
    v2, v3 = load(V2, 10), load(NAMES, seed)
    S, si = shivta(True)
    I = M.levant_islamic()
    _, te = M.split_pompeii()
    U = Q.uej_churches()
    R = np.stack([M.roman(b, random.Random(0), True) for b in te])
    H, hi, hl = holdout()
    F = {}
    A = {
        "new_holdout": (H, hi),
        "uej_churches": (np.stack(list(U.values())), list(U)),
        "shivta_hold": (S, si),
        "levant_islamic": (np.stack(list(I.values())), list(I)),
        "pompeii_hold": (R, [str(b[2]) for b in te]),
    }

    def run(t, n, m, X, ids):
        r = tp.evaluate(m, X, ids, 4, 8, court=False)
        F.setdefault(t, {}).setdefault(n, {}).update(
            {i: float(np.mean([q["f1"] for q in r if q["id"] == i])) for i in dict.fromkeys(ids)}
        )

    for t, (X, ids) in A.items():
        for n, m in (("v2_unknown", v2), ("v3_unknown", v3)):
            run(t, n, T.Fixed(m, 0), X, ids)
            log(f"{t} {n} F1 {np.mean(list(F[t][n].values())):.4f}")
    for i, l in hl.items():
        if l % 5:
            k = [j for j, q in enumerate(hi) if q == i]
            run("new_holdout", "v3_declared", T.Fixed(v3, l), H[k], [i] * len(k))
            run("new_holdout", "v3_unknown_alone", T.Fixed(v3, 0), H[k], [i] * len(k))
    d = lambda t, a, b: [F[t][a][i] - F[t][b][i] for i in F[t][a]]
    v = dict(
        R1=T.boot(d("new_holdout", "v3_unknown", "v2_unknown")),
        R2=T.boot(sum((d(t, "v3_unknown", "v2_unknown") for t in A if t != "new_holdout"), [])),
        R3=T.boot(d("new_holdout", "v3_declared", "v3_unknown_alone")),
    )
    v["R1"]["ok"] = v["R1"]["diff"] > 0 and v["R1"]["lo"] > 0
    v["R2"]["ok"] = v["R2"]["diff"] >= -0.03
    v["R3"]["ok"] = v["R3"]["diff"] >= 0
    v["VERDICT"] = v["R1"]["ok"] and v["R2"]["ok"]
    (O3 / "results.json").write_text(json.dumps(dict(f1=F, verdict=v), indent=1), encoding="utf-8")
    log("verdict " + json.dumps(v))


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    A = P.add_argument
    A("--minutes", type=float, default=150)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=5001)
    A("--seed", type=int, default=20)
    A("--p-unk", type=float, default=0.5)
    A("--smoke", action="store_true")
    a = P.parse_args()
    O3.mkdir(parents=True, exist_ok=True)
    lf = open(O3 / ("smoke.log" if a.smoke else "train.log"), "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    T.O, T.pool, T.NAMES = O3, pool3, NAMES
    T.keep_awake(True)
    T.train(a, log)
    if not a.smoke:
        evaluate(a.seed, log)
    T.keep_awake(False)

"""multi_v2: multi_v1 ועוד בתים וכנסיות אמיתיים מצפון סוריה, ותווית שנייה לסוג המבנה. קריטריונים:
results/multi_v2/criteria.md

תווית = תקופה + 4*סוג (סוג: 0 לא ידוע, 1 בית, 2 כנסייה). כל אחד מהשניים יכול להיות לא ידוע בנפרד.
החלק הביזנטי נשאר רבע מהאימון, כדי ש"לא ידוע" לא יטה לביזנטי. משתמש בקוד האימון של train_multi כמו שהוא; זרע
10 = הריצה של v2.
"""

import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import multi_data as M, train_multi as T, train_period as tp
from period_data import N, place, shivta

G = M.EXT / "period_sources/geometry"
HOUSE, CHURCH = 1, 2
lab = lambda p, k: p + 4 * k
NAMES = [f"{p}/{k}" for k in ("any", "house", "church") for p in M.NAMES]
V1 = T.NAMES
O2 = T.ROOT / "results/multi_v2"


def syria():
    z = np.load(G / "syria.npz")
    m = json.loads((G / "syria.json").read_text(encoding="utf-8"))
    return [(z[n], m[n]) for n in z.files if m[n]["kind"] in ("house", "church")]


def aug(a, rng):
    """סיבוב, שיקוף, 5% בגודל. מבנה גדול מ-32 מ' נחתך סביב נקודה בתוכו."""
    th, s = rng.uniform(0, 2 * np.pi), rng.uniform(0.95, 1.05)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) / s
    if rng.random() < 0.5:
        R[:, 0] *= -1
    ys, xs = np.where(a[1])
    P = np.stack([ys, xs]).astype(float)
    Q = np.linalg.inv(R) @ P
    lo, hi = Q.min(1), Q.max(1)
    c = []
    for l, h in zip(lo, hi):
        d = h - l
        c.append(
            (l + h) / 2 + (rng.uniform(-1, 1) * (N - 3 - d) / 2 if d < N - 3 else rng.uniform(-1, 1) * (d - N + 3) / 2)
        )
    off = R @ (np.array(c) - N / 2)
    o = [ni.affine_transform(ch.astype(float), R, off, (N, N), order=1) > 0.5 for ch in a[:2]]
    o[1] |= o[0]
    return np.stack(o + [np.zeros_like(o[0])])


def pool2(n, seed=0):
    X, Y, C = M.pool(n, seed)
    rng = np.random.default_rng(seed + 77)
    S = syria()
    H = [a for a, m in S if m["kind"] == "house" and m["period"] == "byzantine"]
    K = [a for a, m in S if m["kind"] == "church"]
    R = [a for a, m in S if m["period"] == "roman"]
    t = n // 3

    def put(i, src, y):
        while True:
            z = aug(src[int(rng.integers(len(src)))], rng)
            if z[0].sum() > 120:
                break
        X[i], Y[i], C[i] = z, y, False

    Y[:n], Y[n : 2 * n], Y[2 * n : 3 * n] = lab(M.ROM, HOUSE), lab(M.BYZ, HOUSE), lab(M.ISL, HOUSE)
    for i in range(0, n, 20):
        put(i, R, lab(M.ROM, HOUSE))
    for i in range(n, n + t):
        put(i, H, lab(M.BYZ, HOUSE))
    for i in range(n + t, n + 2 * t):
        put(i, K, lab(M.BYZ, CHURCH))
    d = rng.random(3 * n)
    Y[: 3 * n] = np.where(d < 0.25, Y[: 3 * n] % 4, np.where(d < 0.4, Y[: 3 * n] // 4 * 4, Y[: 3 * n]))
    return X, Y, C  # רק תקופה / רק סוג / שניהם


def uej_churches():
    D = M.EXT / "butler_ummeljimal/geometry"
    out = {}
    for f in sorted(D.glob("*.npz")):
        if f.stem.startswith("house") or f.stem in ("temple", "praetorium", "barracks"):
            continue
        z = np.load(f)
        w = z["standing"] | z["restored"]
        r = M.filled(w, 12)
        t = place(w, r)
        if t is None:  # גדול מ-32 מ': חיתוך סביב מרכז הקירות
            y, x = (int(v.mean()) for v in np.where(w))
            c = [np.pad(q, N)[y + N // 2 : y + N // 2 + N, x + N // 2 : x + N // 2 + N] for q in (w, r)]
            t = np.stack(c + [np.zeros_like(c[0])])
        out[f.stem] = t
    return out


def evaluate(seed, log):
    T.NAMES = V1
    v1 = T.net()
    v1.load_state_dict(torch.load(T.ROOT / "runs/multi_v1_s0.pt", map_location=T.dev, weights_only=True))
    T.NAMES = NAMES
    v2 = T.net()
    v2.load_state_dict(torch.load(T.ROOT / f"runs/multi_v1_s{seed}.pt", map_location=T.dev, weights_only=True))
    v1.eval()
    v2.eval()
    S, si = shivta(True)
    I = M.levant_islamic()
    _, te = M.split_pompeii()
    U = uej_churches()
    R = np.stack([M.roman(b, random.Random(0), True) for b in te])
    A = {
        "uej_churches": (np.stack(list(U.values())), list(U), lab(M.BYZ, CHURCH)),
        "shivta_hold": (S, si, lab(M.BYZ, HOUSE)),
        "levant_islamic": (np.stack(list(I.values())), list(I), lab(M.ISL, HOUSE)),
        "pompeii_hold": (R, [str(b[2]) for b in te], lab(M.ROM, HOUSE)),
    }
    F = {}
    for t, (X, ids, y) in A.items():
        for n, m in (("v1_unknown", T.Fixed(v1, 0)), ("v2_unknown", T.Fixed(v2, 0)), ("v2_declared", T.Fixed(v2, y))):
            r = tp.evaluate(m, X, ids, 4, 8, court=False)
            F.setdefault(t, {})[n] = {i: float(np.mean([q["f1"] for q in r if q["id"] == i])) for i in ids}
            log(f"{t} {n} F1 {np.mean(list(F[t][n].values())):.4f}")
    d = lambda t, a, b: [F[t][a][i] - F[t][b][i] for i in F[t][a]]
    v = dict(
        N1=T.boot(d("uej_churches", "v2_unknown", "v1_unknown")),
        N2=T.boot(
            sum((d(t, "v2_unknown", "v1_unknown") for t in ("shivta_hold", "levant_islamic", "pompeii_hold")), [])
        ),
        N3=T.boot(d("uej_churches", "v2_declared", "v2_unknown")),
    )
    v["N1"]["ok"] = v["N1"]["diff"] > 0 and v["N1"]["lo"] > 0
    v["N2"]["ok"] = v["N2"]["diff"] >= -0.03
    v["N3"]["ok"] = v["N3"]["diff"] >= 0
    v["VERDICT"] = v["N1"]["ok"] and v["N2"]["ok"]
    (O2 / "results.json").write_text(json.dumps(dict(f1=F, verdict=v), indent=1), encoding="utf-8")
    log("verdict " + json.dumps(v))


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    A = P.add_argument
    A("--minutes", type=float, default=150)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=5001)
    A("--seed", type=int, default=10)
    A("--p-unk", type=float, default=0.5)
    A("--smoke", action="store_true")
    a = P.parse_args()
    O2.mkdir(parents=True, exist_ok=True)
    lf = open(O2 / ("smoke.log" if a.smoke else "train.log"), "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    T.O, T.pool, T.NAMES = O2, pool2, NAMES
    T.keep_awake(True)
    T.train(a, log)
    if not a.smoke:
        evaluate(a.seed, log)
    T.keep_awake(False)

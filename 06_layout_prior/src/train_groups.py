"""groups_v1: מודל שלומד את הייחודיות של ארבע קבוצות (תקופה + סוג מבנה). קריטריונים: results/groups_v1/criteria.md

משתמש בלולאת האימון של train_multi כמו שהיא. מתחיל ממשקולות multi_v1_s2 (הריצה הארוכה), עם טבלת תוויות חדשה.
שלושה הבדלים: מחולל אחד לכל הקבוצות, חצי מהדוגמאות עם 5%-30% קיר גלוי, והדגשת תווית בדגימה (guidance).
"""

import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import train_multi as T, train_period as tp
from groups_data import BYZ, CHU, ISL, NAMES, ROM, ROOT, UNK, make, mask, real

O = ROOT / "results/groups_v1"
dev = T.dev
OLD = T.NAMES
SEED = 20
HOUSES = (ROM, BYZ, ISL)
SITES = ("shivta", "umm_el_jimal", "uej_churches", "jordan", "pompeii")  # הפסיקה; השאר מדווחים בנפרד


def pool(n, seed):
    """ארבעה רבעים, אחד לכל קבוצה. שמינית מכל רבע: פריסות כלליות בלי תקופה, תמיד 'לא ידוע'."""
    p = ROOT / f"runs/groups_pool_{n}_{seed}.npz"
    if p.exists():
        z = np.load(p)
        return np.unpackbits(z["X"], axis=-1).astype(bool), z["Y"], z["C"]
    X = np.concatenate([make(g, n, seed + 1) for g in (ROM, BYZ, CHU, ISL)])
    Y = np.repeat([ROM, BYZ, CHU, ISL], n)
    C = np.ones(4 * n, bool)
    k = n // 8
    G = make(UNK, 4 * k, seed + 1)
    for q in range(4):
        X[q * n : q * n + k] = G[q * k : (q + 1) * k]
        Y[q * n : q * n + k] = UNK
        C[q * n : q * n + k] = False
    np.savez(p, X=np.packbits(X, axis=-1), Y=Y, C=C)
    return X, Y, C


def net(warm=True):
    T.NAMES = NAMES
    m = T.LabelUNet()
    if warm:
        s = torch.load(ROOT / "runs/multi_v1_s2.pt", map_location="cpu", weights_only=True)
        u = s.pop("lab.weight")[0]
        miss, extra = m.load_state_dict(s, strict=False)
        assert miss == ["lab.weight"] and not extra
        m.lab.weight.data = m.lab.weight.data + u
    return m.to(dev).to(memory_format=torch.channels_last)


class Guide:
    """הדגשת התווית: ההפרש בין 'קבוצה' ל'לא ידוע' מוכפל ב-w. w=1 הוא המודל כמו שהוא."""

    def __init__(self, m, lab, w=1.0):
        self.m, self.lab, self.w = m, lab, w

    def __call__(self, x, t, c):
        f = lambda l: self.m(x, t, c, torch.full((len(x),), l, device=x.device))
        if self.w == 1 or self.lab == UNK:
            return f(self.lab)
        u = f(UNK).float()
        return u + self.w * (f(self.lab).float() - u)


def cases(X, g, vis, per=2):
    """לכל מבנה: per מסכות חלון ו-per מסכות שוד. זרע קבוע לפי מבנה, ולכן זהה לכל התוויות."""
    M = []
    for i, t in enumerate(X):
        for mode in ("window", "dropout"):
            for j in range(per):
                r = np.random.default_rng([31, g, i, mode == "window", j])
                v = vis if np.isscalar(vis) else r.uniform(*vis)
                M.append((i, np.stack(mask(t, mode, r, v))))
    return M


def grade(D, M, X):
    """F1 לכל מבנה, ותאי ודאות: לכל תא נבא (הסכמה בין הדגימות, נכון בסובלנות של 0.5 מ'), בלי תאים שצמודים לקיר גלוי."""
    F, cal, cov = {}, [], []
    for (i, c), d in zip(M, D):
        free = ~(c[0] | c[1])
        t = X[i][0]
        F.setdefault(i, []).append(np.mean([(tp.f1(x[0], t, free) or [0])[0] for x in d]))
        far = free & (ni.distance_transform_edt(~c[0]) > 3)
        q = d[:, 0].mean(0)
        near = ni.distance_transform_edt(~t) <= 2
        cal.append(
            np.array(
                [
                    [((q == k / len(d)) & far).sum(), ((q == k / len(d)) & far & near).sum()]
                    for k in range(1, len(d) + 1)
                ]
            )
        )
        sure = ni.binary_dilation((q >= 0.875) & far, iterations=2)
        cov.append([(t & far & sure).sum(), (t & far).sum()])
    return [float(np.mean(F[i])) for i in range(len(X))], cal, cov


def strat(G, n=10000):
    """ממוצע שווה בין קבוצות, bootstrap על מבנים בתוך כל קבוצה. G: רשימת מערכי הפרשים."""
    r = np.random.default_rng(0)
    b = np.mean([np.array(g)[r.integers(len(g), size=(n, len(g)))].mean(1) for g in G], 0)
    return dict(
        diff=float(np.mean([np.mean(g) for g in G])),
        lo=float(np.quantile(b, 0.05)),
        hi=float(np.quantile(b, 0.95)),
        groups=[round(float(np.mean(g)), 4) for g in G],
        n=[len(g) for g in G],
    )


def evaluate(a, log, k=8):
    m = net(False)
    m.load_state_dict(
        torch.load(ROOT / f"runs/multi_v1_{'smoke' if a.smoke else f's{SEED}'}.pt", map_location=dev, weights_only=True)
    )
    m.eval()
    if a.smoke:
        k = 2
    run = lambda f, M: tp.sample(f, np.array([c for _, c in M]), k, 77)
    W, V = {}, {g: make(g, 2 if a.smoke else 10, 9_00 + g) for g in range(1, 5)}
    for w in (1.0, 1.5, 2.0, 3.0):
        W[w] = float(
            np.mean(
                [
                    np.mean(grade(run(Guide(m, g, w), M), M, x)[0])
                    for g, x in V.items()
                    for M in [cases(x, g, (0.05, 0.3), 1)]
                ]
            )
        )
        log(f"val guidance {w} F1 {W[w]:.4f}")  # w נבחר על המחולל בלבד
    w = max(W, key=W.get)
    if a.smoke:
        log("smoke eval ok")
        return
    T.NAMES = OLD
    o = T.LabelUNet().to(dev)
    o.load_state_dict(torch.load(ROOT / "runs/multi_v1_s2.pt", map_location=dev, weights_only=True))
    o.eval()
    T.NAMES = NAMES
    R = {}
    cal = {}
    cov = {}
    for s, (g, X, ids) in real().items():
        X = np.stack(X)
        L, H = cases(X, g, (0.05, 0.3)), cases(X, g, (0.3, 0.6))
        r = R[s] = dict(group=g, ids=ids, low={}, high={})
        for l in range(5):
            r["low"][NAMES[l]], c, v = grade(run(Guide(m, l, w), L), L, X)
            if l == g:
                cal[s], cov[s] = c, v
        r["low"]["old_unknown"] = grade(run(T.Fixed(o, 0), L), L, X)[0]
        r["high"]["unknown"] = grade(run(Guide(m, UNK), H), H, X)[0]
        r["high"]["declared"] = grade(run(Guide(m, g, w), H), H, X)[0]
        r["high"]["old_unknown"] = grade(run(T.Fixed(o, 0), H), H, X)[0]
        log(
            f"{s} low "
            + " ".join(f"{n} {np.mean(v):.3f}" for n, v in r["low"].items())
            + " | high "
            + " ".join(f"{n} {np.mean(v):.3f}" for n, v in r["high"].items())
        )

    def by(f):
        return [[x for s in SITES if R[s]["group"] == g for x in f(R[s], g)] for g in range(1, 5)]

    A = lambda r, n, z="low": np.array(r[z][n])
    wrong = lambda r, g, S: np.mean([A(r, NAMES[l]) for l in S if l != g], 0)
    v = dict(
        G1=strat(by(lambda r, g: A(r, NAMES[g]) - wrong(r, g, range(1, 5)))),
        G2=strat(
            [
                q
                for i, q in enumerate(
                    by(lambda r, g: A(r, NAMES[g]) - wrong(r, g, HOUSES if g in HOUSES else range(1, 5)))
                )
                if i + 1 in HOUSES
            ]
        ),
        G3=strat(by(lambda r, g: A(r, NAMES[g]) - A(r, "unknown"))),
        G4=strat(by(lambda r, g: A(r, "unknown", "high") - A(r, "old_unknown", "high"))),
    )
    S = {s: np.sum(cal[s], 0) for s in cal}
    tot = sum(S[s] for s in SITES)
    sure = tot[-2:].sum(0)
    cv = np.sum([np.sum(cov[s], 0) for s in SITES], 0)
    v["G5"] = dict(
        precision=float(sure[1] / max(1, sure[0])),
        coverage=float(cv[0] / max(1, cv[1])),
        by_agreement=[round(float(b / max(1, a)), 3) for a, b in tot],
        by_site={s: round(float(c[-2:, 1].sum() / max(1, c[-2:, 0].sum())), 3) for s, c in S.items()},
    )
    v["G1"]["ok"] = v["G1"]["lo"] > 0
    v["G2"]["ok"] = v["G2"]["lo"] > 0
    v["G3"]["ok"] = v["G3"]["lo"] > 0
    v["G4"]["ok"] = v["G4"]["diff"] >= -0.03
    v["G5"]["ok"] = v["G5"]["precision"] >= 0.8
    v["VERDICT"] = all(v[f"G{i}"]["ok"] for i in range(1, 6))
    (O / "results.json").write_text(json.dumps(dict(guidance=w, val=W, verdict=v, rows=R), indent=1), encoding="utf-8")
    log("verdict " + json.dumps(v))


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    A = P.add_argument
    A("--minutes", type=float, default=300)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=8000)
    A("--p-unk", type=float, default=0.25)
    A("--smoke", action="store_true")
    A("--prepare", action="store_true")
    a = P.parse_args()
    a.seed = SEED
    O.mkdir(parents=True, exist_ok=True)
    lf = open(O / ("smoke.log" if a.smoke else "train.log"), "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    if a.prepare:
        t = time.time()
        X, Y, C = pool(a.n, SEED)
        log(f"pool {X.shape} {np.bincount(Y)} {time.time() - t:.0f}s")
        sys.exit()
    T.O, T.pool, T.mask, T.net, T.NAMES = O, pool, mask, net, NAMES
    T.keep_awake(True)
    T.train(a, log)
    evaluate(a, log)
    T.keep_awake(False)

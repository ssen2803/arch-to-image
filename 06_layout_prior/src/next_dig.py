"""איפה כדאי לחפור עוד: הריבוע שילמד הכי הרבה על שאר המבנה. קריטריונים: results/next_dig/criteria.md

מה שנבחר הוא unsure: המקום שבו הרשת הרגילה הכי פחות בטוחה. הרעיון הראשון, samples, הפסיד לו על מבני הפיתוח.
הוא נשאר כאן כדי שאפשר יהיה לחזור על ההשוואה:
המודל נותן כמה מבנים שלמים לאותה חפירה. ריבוע שכולם מסכימים עליו לא מלמד דבר. ריבוע שהם חלוקים בו, והמחלוקת בו
קשורה למחלוקת בשאר המבנה, מלמד גם על מה שמחוצה לו.
ממפת סיכויים אחת אפשר לדעת רק איפה לא בטוחים. כדי לדעת מה הריבוע ילמד על השאר צריך לדעת אילו קירות באים יחד,
וזה מה שדגימות של מודל יוצר נותנות.
הרעיון ידוע: ב-Guided Pluralistic Building Contour Completion (Zhang et al. 2022) המערכת מבקשת את הנקודה הבאה
בקו המתאר של מבנה. כאן זה ריבוע חפירה בתוכנית עם חדרים, על מבנים אמיתיים.

  python src/next_dig.py draw dev NAME:SIDE       # מציירים 12 מבנים לכל חפירה -> runs/next_dig/dev_SIDE.npz
  python src/next_dig.py score dev SIDE
      # "חופרים" את הריבוע שכל שיטה בוחרת, ומודדים את שאר המבנה -> results/next_dig/dev_SIDE.json
  python src/next_dig.py draw test NAME:SIDE && python src/next_dig.py score test SIDE
      # המבחן, פעם אחת, עם הסף ממבני הפיתוח -> results/next_dig/test_SIDE.json
NAME: שתי הרשתות, כמו ב-mean_start. SIDE: צלע הרשת בתאים. ב-128 התוכנית נשארת במקומה, וברשת גדולה יותר החלק
שנחפר באמצע, כמו ביישום.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import app_test as T
import eval_dig as E
import lines
import mean_start as H
from app_view import move
from squares import CELLS, SIDE, allowed, best, box, coarse, square, unsure

OUT, RUNS = E.ROOT / "results/next_dig", E.ROOT / "runs/next_dig"
K = 12  # מבנים לכל חפירה
DRAWS = 3  # כמה ריבועים אקראיים לכל חפירה
TAUS = (0.5, 1, 2, 4, 8)
ARMS = ("samples", "votes", "unsure", "walls")
CHOSEN, RATIO = "unsure", 1.2  # מה שנבחר על מבני הפיתוח, והתנאי של G-3


def inside(P):
    """בכמה מההצעות כל תא נמצא בתוך המבנה. P: (הצעות, 3, צלע, צלע)."""
    return (P[:, 0] | P[:, 1]).mean(0)


def lesson(B, new, tau):
    """כמה כל ריבוע מלמד על שאר המבנה. B: (n, h, h) כמה קיר יש בכל מטר בכל מבנה מוצע. new: מה שעוד לא נחפר.

    כל מבנה מוצע משמש בתורו "האמת". אחרי שרואים מה יש בו בתוך הריבוע, המבנים האחרים שדומים לו שם מקבלים משקל גדול יותר,
    ובודקים בכמה קטנה השגיאה מחוץ לריבוע. המבנה עצמו לא משתתף בניחוש, ולכן המספר לא מנופח."""
    n, h = len(B), B.shape[-1]
    d = box(np.abs(B[:, None] - B[None]) * new).reshape(n, n, -1).transpose(2, 0, 1)
    d[:, range(n), range(n)] = np.inf
    w = np.exp(-(d - d.min(-1, keepdims=True)) / tau)
    w /= w.sum(-1, keepdims=True)
    flat, rest = B.reshape(n, -1), new.ravel()
    before = (((flat.sum(0) - flat) / (n - 1) - flat) ** 2) * rest
    after = ((w @ flat - flat) ** 2) * rest
    m = h - SIDE + 1
    out = np.stack([1 - coarse(square((y, x), h * CELLS).astype(float)).ravel() for y in range(m) for x in range(m)])
    return ((before - after).mean(1) * out).sum(-1).reshape(m, m)


def maps(P, u, c, tau):
    """הציון של כל ריבוע לפי כל שיטה. P: ההצעות, u: הסיכוי לקיר לפי הרשת הרגילה, c: (הקירות שנמצאו, מה שנחפר)."""
    new = ~c[1]
    v = P[:, 0].mean(0)
    f = lambda a: box(coarse(a * new))
    return dict(
        samples=lesson(coarse(P[:, 0].astype(float)), coarse(new.astype(float)), tau),
        votes=f(v * (1 - v)),
        unsure=unsure(u, c[1]),
        walls=f(u),
    )


def dug(c, t, s):
    """החפירה אחרי שנחפר גם הריבוע s: רואים את הקירות שיש בו באמת, וידוע שבשאר הריבוע אין קיר."""
    w = c[0] | t[0] & s
    return np.stack([w, c[1] | s | w])


def cases(which, side, every=1):
    """(המבנה של כל חפירה, החפירות, המבנים באמת, העובדות, הקבוצה). החפירה: (הקירות שנמצאו, מה שנחפר)."""
    if which == "dev":
        q, F = T.buildings()
        Q = [(i // 3, a[2], a[3], 0) for i, a in enumerate(q)]
    else:
        Q, F, n = [], [], 0
        for _, g, X, _, M, f in E.sites():
            Q += [(n + i, c, X[i], g) for i, c in M]
            F.append(f)
            n += len(X)
        F = np.concatenate(F)
    Q, F = Q[::every], F[::every]
    C, X = [np.asarray(c, bool) for _, c, *_ in Q], [np.asarray(t, bool) for _, _, t, _ in Q]
    if side != 128:
        D = [T.middle(c, side) for c in C]
        C, X = [c for c, _ in D], [move(t, d, side) for t, (_, d) in zip(X, D)]
    return np.array([i for i, *_ in Q]), np.stack(C), np.stack(X), F, np.array([q[3] for q in Q])


def draw(which, model, every=1):
    name, side = model.split(":")
    _, C, _, F, _ = cases(which, int(side), int(every))
    t0 = time.time()
    P = H.sample(H.load(name, int(side)), C, F, K, 78, 50, 64 if side == "128" else 40)
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / f"{which}_{side}.npz", P=np.packbits(P, axis=-1), every=int(every), name=name)
    print("DRAWN", name, P.shape, f"{time.time() - t0:.0f}s")


def spread(d, b, g):
    """הממוצע לפי מבנים ורווח 90%, עם משקל שווה לכל קבוצה של מבנים. d: מספר לכל חפירה, b: המבנה, g: הקבוצה."""
    m = {}
    for i in np.unique(b):
        if np.isfinite(d[b == i]).any():
            m.setdefault(int(g[b == i][0]), []).append(np.nanmean(d[b == i]))
    q = T.G.strat([np.array(v) for v in m.values()])
    return dict({k: round(float(q[k]), 4) for k in ("diff", "lo", "hi")}, n=sum(map(len, m.values())))


def score(which, side, tau=None, th=None):
    out = OUT / f"{which}_{side}.json"
    if which == "test":  # המבחן: פעם אחת, והסף ממבני הפיתוח
        assert not out.exists(), f"tested already. To run it again, first move {out} to another folder"
        dev = json.loads((OUT / f"dev_{side}.json").read_text(encoding="utf-8"))
        tau, th = dev["tau"], dev["threshold"]
    z = np.load(RUNS / f"{which}_{side}.npz")
    P = np.unpackbits(z["P"], axis=-1)[..., : int(side)].astype(bool)
    b, C, X, F, g_ = cases(which, int(side), int(z["every"]))
    name, views = H.split(str(z["name"]))
    m = H.load(H.nets(name)[0][0] + (f"x{views}" if views > 1 else ""), int(side))
    u = H.prob(m, C, F)[:, 0]
    ok = [allowed(inside(p), c[1]) for p, c in zip(P, C)]
    if tau is None:  # כמה חזק מסתמכים על הדמיון בתוך הריבוע. נבחר לפי ההצעות עצמן, בלי התשובות
        L = {
            t: float(
                np.mean(
                    [
                        np.where(o, maps(p, a, c, t)["samples"], np.nan)[o].mean()
                        for p, a, c, o in zip(P, u, C, ok)
                        if o.any()
                    ]
                )
            )
            for t in TAUS
        }
        tau = max(L, key=L.get)
        print("tau", tau, {k: round(v, 3) for k, v in L.items()})
    S = {a: [] for a in (*ARMS, *(f"random{j}" for j in range(DRAWS)))}
    for i, (p, a, c, o) in enumerate(zip(P, u, C, ok)):
        g, r = maps(p, a, c, tau), np.random.default_rng([31, i])
        y = np.argwhere(o)
        for n in S:
            at = None if not len(y) else best(g[n], o) if n in g else y[r.integers(len(y))]
            S[n].append(np.zeros(c[0].shape, bool) if at is None else square(at, c.shape[-1]))
    W = {n: H.prob(m, np.stack([dug(c, t, s) for c, t, s in zip(C, X, S[n])]), F) for n in S}
    th = th or threshold(H.prob(m, C, F), C, X)
    walls = {n: [E.binary(p, th, dug(c, t, s))[0] for p, c, t, s in zip(W[n], C, X, S[n])] for n in S}
    walls["none"], S["none"] = (
        [E.binary(p, th, c)[0] for p, c in zip(H.prob(m, C, F), C)],
        [np.zeros(c[0].shape, bool) for c in C],
    )
    f = lambda n, i, on: (lines.f1(walls[n][i], X[i][0], on) or [np.nan])[0]

    def versus(n, k, rest=True):
        """n פחות k, בכל חפירה. rest: רק על מה שאף אחד משניהם לא חפר. אחרת: על כל מה שלא נחפר בהתחלה, וגם
        הקירות שנחשפו בריבוע נספרים."""
        o = []
        for i, c in enumerate(C):
            on = ~(c[1] | S[n][i] | S[k][i]) if rest else ~c[1]
            o.append(f(n, i, on) - f(k, i, on))
        return np.array(o)

    rnd = [f"random{j}" for j in range(DRAWS)]
    R = dict(name=str(z["name"]), tau=tau, threshold=th, cases=len(C), with_square=int(sum(o.any() for o in ok)))
    for name, rest in (("rest", True), ("whole", False)):
        R[name] = {
            "against none": {n: spread(versus(n, "none", rest), b, g_) for n in ARMS}
            | {"random": spread(np.nanmean([versus(n, "none", rest) for n in rnd], 0), b, g_)},
            "against random": {n: spread(np.nanmean([versus(n, k, rest) for k in rnd], 0), b, g_) for n in ARMS},
            "samples against": {n: spread(versus("samples", n, rest), b, g_) for n in ARMS[1:]},
        }
    rest, whole = R["rest"]["against random"][CHOSEN], R["whole"]["against random"][CHOSEN]
    gain = R["whole"]["against none"]
    R["ratio"] = round(gain[CHOSEN]["diff"] / max(gain["random"]["diff"], 1e-9), 3)
    R["pass"] = {"G-1": rest["lo"] > 0, "G-2": whole["lo"] > 0, "G-3": R["ratio"] >= RATIO}
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(json.dumps(R, indent=1))


def threshold(p, C, X):
    """הסף של הרשת הרגילה, לפי החפירה המקורית."""
    q = {
        t: np.nanmean([(lines.f1(E.binary(a, t, c)[0], x[0], ~c[1]) or [np.nan])[0] for a, c, x in zip(p, C, X)])
        for t in T.TH
    }
    return max(q, key=q.get)


if __name__ == "__main__":
    a, which, *r = sys.argv[1:]
    dict(draw=draw, score=score)[a](which, *r)

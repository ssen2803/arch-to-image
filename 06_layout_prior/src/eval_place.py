"""מבחן משלים: אותן 150 חפירות, כשלא יודעים איפה המבנה יושב. קריטריונים: results/dig_v3/criteria_place.md

  python src/eval_place.py choose
      גודל הרשת והמקום, לפי הציון על מבני הפיתוח (place_test.py canvas) -> results/dig_v3/place_choice.json
  python src/eval_place.py diffusion regress      כל זרוע נשמרת לקובץ משלה
  python src/eval_place.py score
בקלט אין שום רמז על המקום: החלק שנחפר באמצע הרשת, או (spots) במקום מקרי אחר בכל הצעה, כמו ביישום. הציון נמדד
סביב החפירה, גם מחוץ ל-32 המטרים של מבחן א.
"""

import json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import eval_dig as E, lines, real_dig as RD, train_groups as G, train_period as tp
from from_plan import put, spots, window

O, W, K, B = E.O, E.W, E.K, 320


def chosen():
    q = json.loads((O / "place_choice.json").read_text())
    return int(q["side"]), bool(q.get("spots"))


def choose():
    """הציון הגבוה ביותר על מבני הפיתוח מבין ארבע האפשרויות שבקריטריונים."""
    n = E.best()[:-3]
    T = json.loads((HERE.parents[1] / f"08_reconstruction/results/place/canvas_{n}.json").read_text())
    s = {k: T[k]["all"] for k in ("spots", "128", "160", "192")}
    b = max(s, key=s.get)
    q = dict(side=128 if b == "spots" else int(b), spots=b == "spots", weights=n, dev=s)
    (O / "place_choice.json").write_text(json.dumps(q, indent=1))
    print("PLACE CHOICE", q)


def middle(c, N):
    """(2, 128, 128) -> (2, N, N) כשהחלק שנחפר באמצע, וההזזה."""
    y, x = np.where(c.any(0))
    d = tuple(N // 2 - (int(q.min()) + int(q.max()) + 1) // 2 for q in (y, x))
    return np.stack([put(a, *d, N) for a in c]), d


def back(a, d):
    o = (B - 128) // 2
    return put(a, o - d[0], o - d[1], B)


def places(c, F, N, many, r):
    """הקלט של K ההצעות לחפירה אחת, וההזזה של כל אחת: החלק שנחפר באמצע הרשת, או K מקומות מקריים שבהם המבנה
    נכנס (from_plan.spots)."""
    if not many:
        q, d = middle(c, N)
        return np.stack([q] * K), np.array([d] * K)
    y, x = np.where(c.any(0))
    D = [
        (a - int(y.min()), b - int(x.min()))
        for a, b in spots((np.ptp(y) + 1, np.ptp(x) + 1), F[0, 1:3] * 4 if F[0, 0] else None, K, r)
    ]
    return np.stack([np.stack([put(a, *d, N) for a in c]) for d in D]), np.array(D)


def pick(P, c, F, D=None):
    """כמו ביישום (from_plan.complete): דירוג ההתאמה לעובדות ועוד דירוג הדמיון לשאר ההצעות. בלי עובדות, הדמיון
    לבדו. העובדות נבדקות אחרי שהמבנה חזר לרשת של 32 מ'. D: ההזזה של כל הצעה, כשכל אחת יושבת במקום אחר, ואז c
    הוא (הצעות, 2, N, N)."""
    c = c if D is not None else [c] * len(P)
    W = P[:, 0] if D is None else np.stack([back(p[0], d) for p, d in zip(P, D)])
    a = (-RD.alike(W)).argsort(kind="stable").argsort()
    if not F[:, 0].any():
        return int(np.argmin(a))
    e = np.array([E.misfit(window(tuple(p), v[0], (0, 0))[0], F, E.D) for p, v in zip(P, c)])
    return int(np.argmin(e.argsort(kind="stable").argsort() + a))


def arm(name):
    from facts2_model import net
    from facts_model import Bound
    from wide import widen

    t0 = time.time()
    N, many = chosen()
    m = net(False)
    m.load_state_dict(
        torch.load(
            E.ROOT / "runs" / dict(regress="regress_s0.pt", diffusion=E.best())[name],
            map_location=tp.dev,
            weights_only=True,
        )
    )
    m.eval()
    th = E.cut(m) if name == "regress" else None
    widen(m, N)
    tp.N = N
    for s, g, X, ids, M, F in E.sites():
        if (W / f"place_{name}_{s}.npz").exists():
            print(name, s, "exists")
            continue
        Q = [places(c, f, N, many, np.random.default_rng([78, i])) for i, ((_, c), f) in enumerate(zip(M, F))]
        C = np.stack([c for c, _ in Q])
        D = np.stack([d for _, d in Q])  # (מקרים, הצעות, 2, N, N), (מקרים, הצעות, 2)
        if name == "regress":
            C = C[:, 0]
            P = np.concatenate(
                [
                    np.stack(
                        [
                            E.binary(q, th, c)[None]
                            for q, c in zip(E.prob(m, C[a : a + 32], F[a : a + 32], 32), C[a : a + 32])
                        ]
                    )
                    for a in range(0, len(C), 32)
                ]
            )
            extra = {}
        else:
            b = 64 if N <= 160 else 32
            P = tp.sample(Bound(m, np.repeat(F, K, 0), 1, 50, b), C.reshape(-1, 2, N, N), 1, 78, 50, b).reshape(
                len(M), K, 3, N, N
            )
            extra = dict(pick=np.array([pick(p, c, f, d) for p, c, f, d in zip(P, C, F, D)]))
        E.save(f"place_{name}", s, P, shift=D, **extra)
        print(name, s, P.shape, f"{time.time() - t0:.0f}s", flush=True)


def score():
    R = {}
    big = lambda a: put(a, (B - 128) // 2, (B - 128) // 2, B)
    for s, g, X, ids, M, F in E.sites():
        r = R[s] = dict(group=g)
        A = {a: E.load(f"place_{a}" if a != "extend" else a, s) for a in ("extend", "regress", "diffusion")}
        for a, (P, z) in A.items():
            q = {}
            for j, (i, c) in enumerate(M):
                k = int(z["pick"][j]) if "pick" in z else 0
                d = z["shift"][j][k] if "shift" in z else (0, 0)
                w = back(P[j, k, 0], d) if a != "extend" else big(P[j, k, 0])
                f = lines.f1((w & ~big(c[1])) | big(c[0]), big(X[i][0]), ~big(c[1]))
                q.setdefault(i, []).append(f[0] if f else np.nan)
            r[a] = [float(np.nanmean(q[i])) if np.isfinite(q[i]).any() else None for i in range(len(X))]
        print(s, {a: round(float(np.mean([v for v in r[a] if v is not None])), 3) for a in A}, flush=True)
    T = json.loads((O / "results.json").read_text(encoding="utf-8"))["rows"]
    by = lambda f: [[x for s in G.SITES if R[s]["group"] == g for x in f(s)] for g in range(1, 5)]
    d = lambda p, q: G.strat(by(lambda s: [x - y for x, y in zip(p(s), q(s)) if x is not None and y is not None]))
    m = lambda p: round(float(np.mean([np.mean([x for x in v if x is not None]) for v in by(p)])), 3)
    here = lambda a: lambda s: R[s][a]
    there = lambda s: T[s]["diffusion"]["pick"]
    V = {
        "U-1": d(here("diffusion"), here("extend")),
        "U-2": d(here("diffusion"), here("regress")),
        "U-3": d(here("diffusion"), there),
    }
    V["U-1"]["ok"] = bool(V["U-1"]["diff"] >= 0.05 and V["U-1"]["lo"] > 0)
    V["U-2"]["ok"] = bool(V["U-2"]["lo"] > -0.02)
    S = dict(
        zip(("side", "spots"), chosen()),
        means={a: m(here(a)) for a in ("extend", "regress", "diffusion")},
        main_test=m(there),
    )
    print(json.dumps(S), "VERDICT", json.dumps(V))
    (O / "results_place.json").write_text(json.dumps(dict(S, verdict=V, rows=R), indent=1), encoding="utf-8")


if __name__ == "__main__":
    import speed

    speed.fast()
    dict(score=score, choose=choose)[sys.argv[1]]() if sys.argv[1] in ("score", "choose") else [
        arm(a) for a in sys.argv[1:]
    ]

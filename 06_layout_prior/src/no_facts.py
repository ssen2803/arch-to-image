"""כמה העובדות מהדו"ח תורמות בשני המבחנים על 50 המבנים.

במבחנים האלה העובדות (מידות חוץ, מספר החללים, חצר, אפסיסים, עמודים ושלושת החדרים הגדולים) חושבו מהמבנה השלם.
לכן הציונים הם גבול עליון למה שדו"ח אמיתי יכול לתת. כאן אותן רשתות, עם אותם ספים ואותו רעש, משלימות אותן 150
חפירות בלי שום עובדה. המדידה נעשתה ב-31.12.2026, אחרי המבחנים. היא תיאור ולא מבחן, ואין לה סף.
כשאין עובדות, ההצעה המוצגת היא זו שהכי דומה לשאר: אין התאמה לעובדות שאפשר לדרג.

  python src/no_facts.py run       -> runs/no_facts (ממשיך מאיפה שנעצר)
  python src/no_facts.py score     -> results/dig_v3/no_facts.json
"""

import json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_test as A, eval_dig as E, lines, mean_start as H, real_dig as RD, train_groups as G, train_period as tp
from eval_place import B, pick
from from_plan import put

W = E.ROOT / "runs/no_facts"
MAIN, APP = ("nearest", "regress", "diffusion", "joint"), ("single", "app")
RULE = "extend"  # לא מקבל עובדות באף אחד מהמבחנים


def main_test(a, s, C, F, m, bs):
    """הצעות של שיטה מהמבחן הראשי: (הצעות, איזו מהן מוצגת), והמודל לפעם הבאה."""
    if a == "nearest":
        m = m or E.Nearest()
        return m(C, F)[:, None], np.zeros(len(C), int), m
    if a == "joint":
        m = m or H.load(E.joint())
        P = H.sample(m, C, F, E.K, 77, 50, bs)
    else:
        from facts2_model import net
        from facts_model import Bound

        if m is None:
            m = net(False)
            f = E.ROOT / "runs" / ("regress_s0.pt" if a == "regress" else E.best())
            m.load_state_dict(torch.load(f, map_location=E.dev, weights_only=True))
            m.eval()
        if a == "regress":  # הסף של המבחן עצמו
            th = float(np.load(E.W / f"regress_{s}.npz")["th"])
            P = np.stack([E.binary(q, th, c)[None] for q, c in zip(E.prob(m, C, F, bs), C)])
            return P, np.zeros(len(C), int), m
        P = tp.sample(Bound(m, F, E.K, 50, bs), C, E.K, 77, 50, bs)
    return P, np.array([int(np.argmax(RD.alike(p[:, 0]))) for p in P]), m


def app_test(a, C, F, m, bs):
    """אותו דבר במצב של היישום: ידועים רק הקירות שנמצאו."""
    o = A.read("choice_2.json")
    n, rule, N = A.parts(o[a])
    m = m or H.load(n, N)
    V = [A.given(c[0], rule, N) for c in C]
    if a == "single":
        tp.N = N
        P = np.concatenate([A.guess(m, V[b : b + bs], F[b : b + bs], o["threshold"]) for b in range(0, len(V), bs)])
        k = np.zeros(len(C), int)
    else:
        tp.N = N
        X = np.stack([c for c, _ in V])
        P = H.sample(m, X, F, A.K, 78, 50, bs)
        k = np.array([pick(p, c, f) for p, (c, _), f in zip(P, V, F)])
    return P, k, m, np.array([d for _, d in V])


def run(bs=12):
    if E.dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.27)  # הציור של היישום יכול לרוץ באותו זמן
    W.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for a in (*MAIN, *APP):
        m = None
        tp.N = 128
        for s, g, X, ids, M, F in E.sites():
            f = W / f"{a}_{s}.npz"
            if f.exists():
                continue
            C, Z = np.array([c for _, c in M]), np.zeros_like(F)
            if a in MAIN:
                P, k, m = main_test(a, s, C, Z, m, bs)
                D = np.zeros((len(C), 2), int)
            else:
                P, k, m, D = app_test(a, C, Z, m, bs)
            np.savez_compressed(f, P=np.packbits(P, axis=-1), pick=k, shift=D, side=P.shape[-1])
            print(a, s, P.shape, f"{time.time() - t0:.0f}s", flush=True)


def stored(a, s, facts):
    """(ההצעות, איזו מוצגת, ההזזה). facts: מהמבחן עצמו, או מהמדידה הזאת."""
    z = np.load((W if not facts and a != RULE else E.W if a in (*MAIN, RULE) else A.W) / f"{a}_{s}.npz")
    P = np.unpackbits(z["P"], axis=-1).astype(bool)
    n = int(z["side"]) if "side" in z else P.shape[-1]
    k = z["pick"] if "pick" in z else np.zeros(len(P), int)
    return P[..., :n], k, z["shift"] if "shift" in z else None


def marks(p, d, c, x, T):
    """(ציון קווי הקיר, חלק החדרים הנסתרים שנמצאו), כמו בכל אחד מהמבחנים."""
    L, ids, _ = T
    if d is None:
        free = ~c[1]
        q = E.join(p, c)
        return (lines.f1(q[0], x[0], free) or [np.nan])[0], E.found(q, L, ids, free)
    e = (B - 128) // 2
    return A.line(p[0], d, c[0], x[0]), E.found(A.whole(p, d, c[0]), put(L, e, e, B, np.int32), ids, ~A.big(c[1]))


def score():
    R = {}
    for s, g, X, ids, M, F in E.sites():
        T = [E.compartments(x[0], x[1] | x[0]) for x in X]
        for a, facts in [(a, f) for a in (*MAIN, *APP) for f in (True, False)] + [(RULE, True), ("rule_app", True)]:
            if a == "rule_app":
                z = np.load(A.W / f"extend_{s}.npz")
                n = int(z["side"])
                P, k, D = np.unpackbits(z["P"], axis=-1)[..., :n].astype(bool), np.zeros(len(M), int), z["shift"]
            else:
                P, k, D = stored(a, s, facts)
            D = D if a in APP or a == "rule_app" else None
            q = [marks(P[j, k[j]], None if D is None else D[j], c, X[i], T[i]) for j, (i, c) in enumerate(M)]
            at = np.array([i for i, _ in M])
            for u in (0, 1):
                v = np.array([np.nan if e[u] is None else e[u] for e in q], float)
                o = [np.nanmean(v[at == i]) if np.isfinite(v[at == i]).any() else None for i in range(len(X))]
                R.setdefault((a, facts, u), {}).setdefault(g, []).extend(o)
        print(s, flush=True)
    mean = lambda k: round(float(np.mean([np.mean([v for v in R[k][g] if v is not None]) for g in range(1, 5)])), 3)

    def gap(x, y):
        both = lambda g: [a - b for a, b in zip(R[x][g], R[y][g]) if a is not None and b is not None]
        q = G.strat([both(g) for g in range(1, 5)])
        return {k: round(q[k], 3) for k in ("diff", "lo", "hi")}

    O = {}
    for name, arms, rule in (("main", MAIN, RULE), ("app", APP, "rule_app")):
        O[name] = {"extend": dict(f1=mean((rule, True, 0)), rooms=mean((rule, True, 1)))}
        for a in arms:
            O[name][a] = dict(
                f1_with=mean((a, True, 0)),
                f1=mean((a, False, 0)),
                rooms_with=mean((a, True, 1)),
                rooms=mean((a, False, 1)),
                facts_give=gap((a, True, 0), (a, False, 0)),
                over_rule=gap((a, False, 0), (rule, True, 0)),
            )
        two, one = (arms[-1], False, 0), ("regress" if name == "main" else "single", False, 0)
        O[name][arms[-1]]["over_plain"] = gap(two, one)  # שתי הרשתות יחד פחות הרשת הרגילה לבדה, שתיהן בלי עובדות
    (E.O / "no_facts.json").write_text(json.dumps(O, indent=1), encoding="utf-8")
    for n, q in O.items():
        for a, v in q.items():
            print(n, a, json.dumps(v))


if __name__ == "__main__":
    import speed

    speed.fast()
    run() if sys.argv[1] == "run" else score()

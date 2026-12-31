"""סגירת פתחים בקירות מוצעים (straight.joined): כמה חדרים נכונים היא מוסיפה, ומה קורה למקום הקירות.
קריטריונים: results/straight/criteria.md.

python src/join_test.py dev NAME:RULE:SIDE
    126 חפירות של 42 מבני הפיתוח, 4 הצעות לכל אחת -> results/straight/join_dev.json
python src/join_test.py test
    ההצעות של היישום על 150 חפירות המבחן, כמו ש-app_test.py שמר אותן -> results/straight/join_test.json
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import app_test as T, lines, straight as st

E, G, O, WAYS = T.E, T.G, R / "results/straight", ("raw", "straight", "joined")
NAMES, PAIRS = ("f1", "found", "rooms", "ends"), ((1, 0), (2, 1), (2, 0))


def loose(w, m):
    """קצוות חופשיים של קירות באזור m, ל-100 מ' קיר."""
    L = lines.thin(w)
    return float(
        ((ni.convolve(L.astype(int), np.ones((3, 3), int), mode="constant") == 2) & L & m).sum()
        / max(1.0, (L & m).sum() / 4)
        * 100
    )


def look(p, c, d, v, dug, x, rooms):
    """p: הצעה, c: מה שהרשת ראתה (קירות, ידוע), d: ההזזה, v: הקירות שנמצאו, dug: השטח שנחפר, x: האמת, rooms:
    החדרים האמיתיים (מפה, מספרים). מחזיר לכל דרך: F1, חלק החדרים המוסתרים שנמצאו, קרבת מספר החדרים, קצוות
    חופשיים."""
    t = tuple(a | c[0] for a in p[:2]) + (p[2] & ~c[0],)
    B = T.B
    L, ids = rooms
    far = ni.distance_transform_edt(~T.big(v)) > 3
    o = []
    for q in (t, st.straight(t, c[0]), st.straight(t, c[0], free=c[1] & ~c[0])):
        w = T.whole(q, d, v)
        h = E.found(w, T.put(L, (B - 128) // 2, (B - 128) // 2, B, np.int32), ids, ~T.big(dug))
        o.append((T.line(q[0], d, v, x), np.nan if h is None else h, E.closed(w, len(ids)), loose(w[0], far)))
    return o


def tell(q):
    return {w: dict(zip(NAMES, np.nanmean(q[:, i], 0).round(4).tolist())) for i, w in enumerate(WAYS)}


def dev(a, k=4):
    t0 = time.time()
    Q, F = T.buildings()
    n, rule, N = T.parts(a)
    m = T.H.load(n, N)
    I = [T.given(q[2][0], rule, N) for q in Q]
    P = T.draw(m, I, F, k, N)
    print("drawn", f"{time.time() - t0:.0f}s", flush=True)
    A = []
    for (c, d), p, q in zip(I, P, Q):
        x = np.asarray(q[3], bool)
        r = E.compartments(x[0], x[1] | x[0])[:2]
        A.append(np.nanmean([look(y, c, d, *q[2], x[0], r) for y in p], 0))
    A = np.nanmean(np.array(A).reshape(len(Q) // 3, 3, 3, 4), 1)
    r = np.random.default_rng(0)

    def gap(e):
        b = [np.nanmean(e[r.integers(len(e), size=len(e))]) for _ in range(4000)]
        return [round(float(v), 4) for v in (np.nanmean(e), *np.nanquantile(b, [0.05, 0.95]))]

    D = {f"{NAMES[j]}, {WAYS[u]} - {WAYS[v]}": gap(A[:, u, j] - A[:, v, j]) for u, v in PAIRS for j in range(4)}
    real = np.mean([loose(T.big(q[3][0]) | T.big(q[2][0]), ni.distance_transform_edt(~T.big(q[2][0])) > 3) for q in Q])
    save(
        "join_dev.json",
        dict(name=a, buildings=len(A), cases=len(Q), means=tell(A), difference=D, real_ends=round(float(real), 2)),
    )


def save(n, q):
    O.mkdir(parents=True, exist_ok=True)
    (O / n).write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(q, ensure_ascii=False))


def test():
    W = {}
    rule = T.parts(T.read("choice_2.json")["app"])[1]
    for s, g, X, ids, M, F in E.sites():
        z = np.load(T.W / f"app_{s}.npz")
        N = int(z["side"])
        P = np.unpackbits(z["P"], axis=-1)[..., :N].astype(bool)
        C = [E.compartments(x[0], x[1] | x[0])[:2] for x in X]
        A = {}
        for j, (i, c) in enumerate(M):
            v, d = T.given(c[0], rule, N)
            assert np.array_equal(d, z["shift"][j])
            A.setdefault(i, []).append(look(P[j, int(z["pick"][j])], v, d, *c, X[i][0], C[i]))
        W[s] = g, np.array([np.nanmean(A[i], 0) for i in range(len(X))])
        print(s, tell(W[s][1]), flush=True)
    by = lambda f: [np.concatenate([f(a) for h, a in W.values() if h == g]) for g in range(1, 5)]
    ok = lambda v: v[np.isfinite(v)]
    D = {
        f"{NAMES[j]}, {WAYS[u]} - {WAYS[v]}": G.strat([ok(e) for e in by(lambda a: a[:, u, j] - a[:, v, j])])
        for u, v in PAIRS
        for j in range(4)
    }
    c1, c2 = D["found, joined - straight"], D["f1, joined - straight"]
    V = {"C-1": dict(c1, ok=bool(c1["lo"] > 0)), "C-2": dict(c2, ok=bool(c2["lo"] > -0.01))}
    print("VERDICT", json.dumps(V))
    save(
        "join_test.json",
        dict(
            means={
                w: {
                    n: round(float(np.mean([np.nanmean(e) for e in by(lambda a: a[:, i, j])])), 4)
                    for j, n in enumerate(NAMES)
                }
                for i, w in enumerate(WAYS)
            },
            verdict=V,
            difference=D,
        ),
    )


if __name__ == "__main__":
    dev(sys.argv[2], *map(int, sys.argv[3:])) if sys.argv[1] == "dev" else test()

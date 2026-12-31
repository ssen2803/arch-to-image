"""מה נותן הכלי שמקיף את השטח שנחפר ("השטח שנחפר" ביישום). קריטריונים: results/app_v4/criteria_5.md

python src/outline_test.py dev       איך מעבירים את הקו לרשת, לפי מבני הפיתוח -> outline_dev.json
python src/outline_test.py test      150 החפירות של המבחן, לעומת הזרוע app של app_test.py, שרצה לפני כן
python src/outline_test.py real      תוכניות של חפירות אמיתיות. יוצאים ממוצעים בלבד
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_test as T, dig_masks as M, eval_dig as E, lines, mean_start as H, real_dig as RD, train_groups as G
from eval_place import back, middle, pick
from from_plan import beside, closed

HAND = 1.2  # תאים (30 ס"מ): בכמה הקו שמסומן ביד סוטה מהגבול האמיתי, סטיית תקן


def trench(t, kind, seed):
    """השטח שנחפר בחפירה מדומה, עם שוליים של עד 3 מ' סביב המבנה. אותם מספרים אקראיים כמו ב-dig_masks.dig, ולכן
    זו אותה חפירה."""
    r = np.random.default_rng(seed)
    f = float(r.uniform(0.3, 0.65))
    o = M.box(t, r, f) if kind == "window" else ~M.box(t, r, 1 - f) if kind == "hole" else M.squares(t, r, f)
    return o & (ni.distance_transform_edt(~(t[0] | t[1])) <= np.random.default_rng([*seed, 5]).uniform(0, 12))


def by_hand(z, seed):
    """אותו שטח, כשהקו שמקיף אותו צויר ביד."""
    n = ni.gaussian_filter(np.random.default_rng([*seed, 6]).standard_normal(z.shape), 4)
    return ni.distance_transform_edt(z) - ni.distance_transform_edt(~z) + HAND * n / n.std() > 0


# כל השטח; עד 3 מ' מהתיבה של הקירות; רק בין הקירות
WAYS = dict(full=lambda z, w: z, near=lambda z, w: beside(z, w, 12), inside=lambda z, w: z & M.hull(w))


def given(w, z, way, N):
    return middle(np.stack([w, w | closed(w) | WAYS[way](z, w)]), N)


def networks():
    c2, c3 = T.read("choice_2.json"), T.read("choice_3.json")
    n, _, N = T.parts(c2["app"])
    return n, N, c3["net"], c3


def dev():
    """הציון של ההצעה המוצגת, ממוצע של בלי עובדות ועם עובדות, על קירות נקיים ועל קירות שבורים."""
    import dev_dig as V

    S = {k: v for k, v in V.sets().items() if k != "synthetic"}
    Q = V.cases(S)
    Z = [
        by_hand(trench(t, k, [61, i, j]), [61, i, j])
        for X in S.values()
        for i, t in enumerate(X)
        for j, k in enumerate(M.KINDS)
    ]
    F = np.stack([q[4] for q in Q])
    n, N, net, c3 = networks()
    R = {}
    for a, m in ((net, H.load(net, N)), (n, H.load(n, N))):
        for way in ("walls", *WAYS):
            e = {}
            for worn in (False, True):
                W = [T.rough(q[2][0], np.random.default_rng([9, i])) if worn else q[2][0] for i, q in enumerate(Q)]
                I = [T.given(w, "closed", N) if way == "walls" else given(w, z, way, N) for w, z in zip(W, Z)]
                for u, f in (("bare", np.zeros_like(F)), ("facts", F)):
                    P = T.guess(m, I, f, c3["threshold_both"][net]) if T.kind(a) == "plain" else T.draw(m, I, f, 4, N)
                    e[f"{'worn' if worn else 'clean'} {u}"] = round(
                        float(
                            np.nanmean(
                                [
                                    T.line(p[pick(p, c, g) if len(p) > 1 else 0][0], d, w, q[3][0])
                                    for p, (c, d), g, w, q in zip(P, I, f, W, Q)
                                ]
                            )
                        ),
                        4,
                    )
            R.setdefault(a, {})[way] = dict(e, mean=round(float(np.mean(list(e.values()))), 4))
            print(a, way, R[a][way], flush=True)
    T.write("outline_dev.json", dict(choice=max(WAYS, key=lambda w: R[n][w]["mean"]), all=R))


def test():
    n, N, _, _ = networks()
    way = T.read("outline_dev.json")["choice"]
    m = None
    t0 = time.time()
    for s, g, X, ids, C, F in E.sites():
        f = T.W / f"outline_{s}.npz"
        if f.exists():
            continue
        m = m or H.load(n, N)
        S = [[71, G.SITES.index(s), i, j] for i in range(len(X)) for j in range(len(M.KINDS))]
        I = [given(c[0], by_hand(trench(X[i], M.KINDS[q[3]], q), q), way, N) for (i, c), q in zip(C, S)]
        P = T.draw(m, I, F, T.K, N)
        np.savez_compressed(
            f,
            P=np.packbits(P, axis=-1),
            shift=np.array([d for _, d in I]),
            side=N,
            pick=np.array([pick(p, c, q) for p, (c, _), q in zip(P, I, F)]),
        )
        print(s, P.shape, f"{time.time() - t0:.0f}s", flush=True)
    by = {k: [[] for _ in range(4)] for k in ("app", "outline")}
    for s, g, X, ids, C, F in E.sites():
        for a in by:
            z = np.load(T.W / f"{a}_{s}.npz")
            P = np.unpackbits(z["P"], axis=-1)[..., : int(z["side"])].astype(bool)
            e = np.array([T.line(P[j, z["pick"][j]][0], z["shift"][j], c[0], X[i][0]) for j, (i, c) in enumerate(C)])
            u = np.array([i for i, _ in C])
            by[a][g - 1] += [float(np.nanmean(e[u == i])) for i in range(len(X))]
    q = G.strat([[y - x for x, y in zip(a, b)] for a, b in zip(by["app"], by["outline"])])
    r = T.read("outline.json")
    r["test"] = dict(
        way=way,
        f1={a: round(float(np.mean([np.nanmean(v) for v in b])), 3) for a, b in by.items()},
        **{"O-1": dict(q, ok=bool(q["lo"] > 0))},
    )
    T.write("outline.json", r)
    print(json.dumps(r["test"]))


def real():
    """באזור שהוסתר בתוכנית. מה שמחוץ לו ובין הקירות נחשב שטח שהמשתמש הקיף."""
    R = RD.cases()
    pid, ok, rep = np.array([q[0] for q in R]), np.array([q[1] for q in R]), RD.reports()
    F = np.zeros((len(R), 22, 8), np.float32)
    n, N, net, c3 = networks()
    way, one, Y = T.read("outline_dev.json")["choice"], int(T.read("dev_hide.json")["choice"]), {}
    I = dict(
        walls=[T.given(q[2][0], "closed", N) for q in R],
        outline=[given(q[2][0], by_hand(q[2][1], [80, i]), way, N) for i, q in enumerate(R)],
    )
    for a in ("rule", net, n):
        m = None if a == "rule" else H.load(a, N)
        for k, J in I.items():
            P = (
                [np.stack([RD.extend(c, 24, one)] * 3)[None] for c, _ in J]
                if a == "rule"
                else T.guess(m, J, F, c3["threshold_both"][net])
                if T.kind(a) == "plain"
                else T.draw(m, J, F, T.K, N)
            )
            e = np.array(
                [
                    (
                        lines.f1(
                            back(p[pick(p, c, f) if len(p) > 1 else 0][0], d) | T.big(q[2][0]), T.big(q[4]), T.big(q[3])
                        )
                        or [np.nan]
                    )[0]
                    for p, (c, d), f, q in zip(P, J, F, R)
                ]
            )
            Y[a, k] = np.array([np.nanmean(e[pid == i]) for i in np.unique(pid)])
            print(a, k, "done", flush=True)
    u = np.unique(pid)
    s = np.array([ok[pid == i][0] for i in u])
    gap = lambda a: RD.gap(Y[a, "outline"], Y[a, "walls"], rep[u])
    q = gap(n)
    r = T.read("outline.json")
    r["real"] = dict(
        way=way,
        f1={f"{a} {k}": [round(float(np.nanmean(v)), 3), round(float(np.nanmean(v[s])), 3)] for (a, k), v in Y.items()},
        gain={"rule": gap("rule"), "plain": gap(net)},
        **{"O-2": dict(q, ok=bool(q["lo"] > 0))},
    )
    T.write("outline.json", r)
    print(json.dumps(r["real"]))


if __name__ == "__main__":
    import speed

    speed.fast()
    dict(dev=dev, test=test, real=real)[sys.argv[1]]()

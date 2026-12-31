"""המבחן של results/plan_input/criteria.md: ציור של חפירה חלקית -> קירות -> השלמה, מול טקסט בלבד. python
src/plan_input.py read|run|score"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import draw_plan as dp, from_plan as fp
from plan_dev import box, dug, facts_poor, model

O = R / "out/plan_input"
RES = R / "results/plan_input"
SEED = 31


def f1(p, t, tol=2):
    a, b = (ni.distance_transform_edt(~q) <= tol for q in (t, p))
    x, y = (p & a).sum() / max(1, p.sum()), (t & b).sum() / max(1, t.sum())
    return float(2 * x * y / max(1e-9, x + y))


def houses():
    from period_data import shivta

    return shivta(True)


def case(X, i):
    r = np.random.default_rng([SEED, i])
    v, k, rooms = dug(X[i], r)
    return v, k, rooms, facts_poor(X[i], v, r), float(r.uniform(30, 60))


def limit(k, x):
    """גבול החפירה: המצולע הקמור של החלון בתוך הבית וחצי מטר סביבו."""
    from scipy.spatial import ConvexHull

    y, a = np.where(k & ni.binary_dilation(x[1], iterations=2))
    P = np.stack([a, y], 1)
    return [tuple(p * 0.25) for p in P[ConvexHull(P).vertices]]


def read():
    """שלב בלי כרטיס מסך: מצייר, קורא, ומניח את הקריאה ברשת של הבית לפי מקום הפינה הידוע."""
    X, N = houses()
    O.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(N):
        v, k, rooms, _, s = case(X, i)
        im, q = dp.draw(v, rooms, limit(k, X[i]), s, seed=i)
        im.save(O / f"{n}.png")
        w = fp.walls(O / f"{n}.png", q)
        if w is None:
            print(n, "no scale")
            np.savez_compressed(O / f"{n}_read.npz", wall=np.zeros((128, 128), bool), free=np.zeros((128, 128), bool))
            continue
        sc = w["px_per_m"]
        ox, oy = q["origin"]
        m = w["mask"]
        ax, ay = int(round(-ox)), int(round(-oy))
        m = np.pad(m, ((max(0, ay), 0), (max(0, ax), 0)))[
            max(0, -ay) :, max(0, -ax) :
        ]  # פינת המסכה = פינת הרשת של הבית
        g = fp.put(fp.grid(m, sc), 0, 0)
        L = [dict(l, box=[l["box"][0] - ox, l["box"][1] - oy, l["box"][2] - ox, l["box"][3] - oy]) for l in q["labels"]]
        fl = fp.floors(g, L, sc)
        np.savez_compressed(O / f"{n}_read.npz", wall=g, free=fl)
        print(
            n,
            f"px/m {s:.0f} read {sc:.1f}",
            "thickness",
            w["thickness"],
            "F1 .5m",
            round(f1(g, v), 3),
            ".25m",
            round(f1(g, v, 1), 3),
            flush=True,
        )


def run(how="floors"):
    X, N = houses()
    m = model()
    from sketch import propose
    from from_report import clean

    t0 = time.time()
    for i, n in enumerate(N):
        v, k, rooms, F, _ = case(X, i)
        z = np.load(O / f"{n}_read.npz")
        free = dict(
            floors=lambda w, f: f, none=lambda w, f: np.zeros_like(f), hull=lambda w, f: fp.hull_of(w | f) & ~w
        )[how]
        o = {}
        from plan_dev import tags

        T = fp.floors(v, tags(rooms, np.random.default_rng([SEED, i, 1])), 1 / fp.RES)
        for arm, w, f, G in (
            ("plan", z["wall"], z["free"], np.zeros_like(F)),
            ("both", z["wall"], z["free"], F),
            ("both_true", v, T, F),
        ):
            e = free(w, f)
            b = box(w | e)
            c = np.s_[b[0] : b[1], b[2] : b[3]]
            q = fp.complete(m, w[c], e[c], G, 16, 2, seed=i)
            at = [(b[0] - s[0], b[2] - s[1]) for _, _, _, s in q]
            o[arm] = np.stack([np.stack([fp.put(a, *d) for a in t]) for (_, t, _, _), d in zip(q, at)])
            o[arm + "_e"] = np.array([e_ for e_, *_ in q])
        P, E, _ = propose(m, F, 16, 2, 1.0, i)
        P = [clean(p) for p in P]
        P = [p for p in P if p is not None]
        o["text"] = np.stack([np.stack(p) for p in P[:8]])
        np.savez_compressed(O / f"{n}.npz", **o)
        print(n, f"{time.time() - t0:.0f}s", flush=True)


def score():
    from closeness import aligned, best
    import train_period as tp

    X, N = houses()
    Q = []
    cal = np.zeros((2, 2))
    for i, n in enumerate(N):
        v, k, *_ = case(X, i)
        z = np.load(O / f"{n}.npz")
        w = np.load(O / f"{n}_read.npz")["wall"]
        free = ~(v | k)
        q = dict(name=n, read=f1(w, v), hidden_share=round(float((X[i][0] & free).sum() / X[i][0].sum()), 2))
        for a in ("text", "plan", "both", "both_true"):
            q[a] = float(best(z[a][0][0], X[i][0]))
            q[a + "_al"] = aligned(
                z[a][0][0], X[i][0]
            )  # best: כפי שנרשם מראש. aligned: עם חיפוש הזזה אמיתי, נוסף אחרי שהתגלה הבאג
        for a in ("plan", "both", "both_true"):
            q[a + "_place"] = f1(z[a][0][0], X[i][0])
        for a in ("plan", "both", "both_true"):
            q[a + "_hidden"] = tp.f1(z[a][0][0], X[i][0], free)[0]
            q[a + "_hidden_mean"] = float(np.mean([tp.f1(p[0], X[i][0], free)[0] for p in z[a]]))
        q["kept"] = bool((z["both"][0][0] | ~w).all())
        A = z["both"][:, 0].mean(0)
        near = ni.distance_transform_edt(~X[i][0]) <= 2
        for j, (lo, hi) in enumerate(((0.5, 0.9), (0.9, 2))):
            c = (A >= lo) & (A < hi) & free
            cal[j] += c.sum(), (c & near).sum()
        Q.append(q)
        print({a: round(b, 3) if isinstance(b, float) else b for a, b in q.items()}, flush=True)
    M = lambda a: float(np.mean([q[a] for q in Q]))
    rd = [q["read"] for q in Q]
    d = np.array([q["both"] - q["text"] for q in Q])
    h = np.array([q["both_hidden"] - q["plan_hidden"] for q in Q])
    r = np.random.default_rng(0)
    ci = lambda x: np.percentile([r.choice(x, len(x)).mean() for _ in range(5000)], [2.5, 97.5]).round(3).tolist()
    S = dict(
        read_median=float(np.median(rd)),
        read_min=float(min(rd)),
        text=M("text"),
        plan=M("plan"),
        both=M("both"),
        both_true=M("both_true"),
        hidden=dict(plan=M("plan_hidden"), both=M("both_hidden"), both_true=M("both_true_hidden")),
        gain=dict(mean=float(d.mean()), ci=ci(d), wins=int((d > 0).sum())),
        facts_help=dict(mean=float(h.mean()), ci=ci(h), wins=int((h > 0).sum())),
        agree=dict(
            half=(cal[0] / 1).tolist(),
            ninety=(cal[1] / 1).tolist(),
            p_half=float(cal[0, 1] / max(1, cal[0, 0])),
            p_ninety=float(cal[1, 1] / max(1, cal[1, 0])),
        ),
    )
    g = np.array([q["both_al"] - q["text_al"] for q in Q])
    S["corrected"] = dict(
        {a: M(a + "_al") for a in ("text", "plan", "both", "both_true")},
        place={a: M(a + "_place") for a in ("plan", "both", "both_true")},
        gain=dict(mean=float(g.mean()), ci=ci(g), wins=int((g > 0).sum())),
        P2=bool((g > 0).sum() >= 13 and g.mean() >= 0.1),
    )
    S["pass"] = dict(
        P1=S["read_median"] >= 0.9 and S["read_min"] >= 0.75,
        P2=S["gain"]["wins"] >= 13 and S["gain"]["mean"] >= 0.1,
        P3=S["hidden"]["both"] >= 0.9 * S["hidden"]["both_true"],
        P4_plan=all(q["kept"] for q in Q),
    )
    print("RESULT", json.dumps(S))
    (RES / "results.json").write_text(json.dumps(dict(summary=S, rows=Q), indent=1), encoding="utf-8")


def solid():
    """P-4 בתלת-ממד, בלי כרטיס מסך: לכל תא של 0.25 מ', האם רוב העמודות שבו הן קיר שמסומן "נחפר" בבסיס."""
    import from_report as fr, scene as sc

    X, N = houses()
    Q = []
    for i, n in enumerate(N):
        z = np.load(O / f"{n}.npz")
        t = tuple(z["both"][0])
        w = np.load(O / f"{n}_read.npz")["wall"]
        S, _ = fr.build(t, [], C=np.stack([w] * 2))
        o = int(round(fr.origin(t) / S.res))
        f = int(round(0.25 / S.res))
        base = ((S.src == sc.EXC) & (S.mat > 0) & (S.lo < 0.01)).any(0)[o : o + 128 * f, o : o + 128 * f]
        far = ni.distance_transform_edt(~np.kron(w, np.ones((f, f), bool))) * S.res
        m = base.reshape(128, f, 128, f).mean((1, 3)) >= 0.5
        any_ = ((S.mat == sc.WALL) & (S.lo < 0.01)).any(0)[o : o + 128 * f, o : o + 128 * f].reshape(
            128, f, 128, f
        ).mean((1, 3)) >= 0.5
        q = dict(
            name=n,
            dug=int(w.sum()),
            kept2d=bool((t[0] | ~w).all()),
            marked=int((m & w).sum()),
            wrong=int((m & ~w).sum()),
            beyond=int((base & (far > S.res * 1.01)).sum()),
            wall3d=int(any_.sum()),
            plan=int(t[0].sum()),
        )
        Q.append(q)
        print(q, flush=True)
    ok = all(q["kept2d"] and q["marked"] == q["dug"] and q["wrong"] == 0 for q in Q)
    print(
        "P-4",
        ok,
        "cells",
        sum(q["dug"] for q in Q),
        "marked",
        sum(q["marked"] for q in Q),
        "wrong",
        sum(q["wrong"] for q in Q),
    )
    exact = all(q["marked"] == q["dug"] and q["beyond"] == 0 for q in Q)
    print("every dug cell marked, nothing marked further than", S.res, "m:", exact)
    (RES / "solid.json").write_text(json.dumps(dict(ok=ok, within_one_step=exact, rows=Q), indent=1), encoding="utf-8")


if __name__ == "__main__":
    dict(read=read, run=run, score=score, solid=solid)[sys.argv[1]](*sys.argv[2:])

"""30 ממבני המבחן שמותר לפרסם, כדי לבדוק שיטה בלי להוריד דבר: 19 מאום אל-ג'ימאל (Butler 1913) ו-11 מפומפיי
(OpenStreetMap).

python src/samples.py score [NAME]
    ההמשכה הפשוטה על 90 החפירות, ומודל אם נתנו שם של משקולות. אותו ניקוד ואותם זרעים כמו במבחן המלא. שתי
    הרשתות: regress_s0+facts_v3_s0@800
python src/samples.py export                  בונה מחדש את data/samples/real_plans. צריך את data/external
"""

import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "08_reconstruction/src")]
ROOT = HERE.parent
S = ROOT.parent / "data/samples/real_plans"
SITES = dict(umm_el_jimal="umm_el_jimal_houses", uej_churches="umm_el_jimal_churches", pompeii="pompeii_houses")
bits = lambda a: np.packbits(np.asarray(a, bool), axis=-1)
mask = lambda a: np.unpackbits(a, axis=-1).astype(bool)


def export():
    import eval_dig as V

    S.mkdir(parents=True, exist_ok=True)
    rows = []
    for s, g, X, ids, M, F in V.sites(list(SITES)):
        X = X.astype(bool)
        names = [str(i).split(":")[-1] for i in ids]
        np.savez_compressed(
            S / f"{SITES[s]}.npz",
            plans=bits(X),
            digs=bits(np.stack([c for _, c in M])),
            of=np.array([i for i, _ in M]),
            facts=F.astype(np.float32),
            names=np.array(names),
        )
        print(s, X.shape, len(M), names)
        for i, t in enumerate(X):
            a = np.full((128, 128, 3), 255, np.uint8)
            a[t[1]] = (240, 238, 230)
            a[t[2]] = (206, 226, 206)
            a[t[0]] = (45, 45, 45)
            c = M[3 * i + i % 3][1]
            b = np.full((128, 128, 3), 205, np.uint8)
            b[c[1]] = 255
            b[c[0]] = (40, 90, 170)
            rows.append(np.concatenate([a, b], 0))
    h = [np.concatenate(rows[i : i + 10], 1) for i in range(0, len(rows), 10)]
    Image.fromarray(np.concatenate(h, 0)).save(S / "plans.png", optimize=True)


def load():
    for f in SITES.values():
        z = np.load(S / f"{f}.npz")
        yield f, mask(z["plans"]), mask(z["digs"]), z["of"], z["facts"]


def score(name=None):
    import eval_dig as V, lines, real_dig as RD, train_period as tp

    m = None
    one = json.loads((ROOT / "results/dig_v3/dev.json").read_text())["extend"]["choice"]
    if name:
        import mean_start as H
        from facts_model import Bound

        m = H.load(name)
    for f, X, C, of, F in load():
        t0 = time.time()
        r = {"extend": [np.stack(V.full(RD.extend(c, 24, one)))[None] for c in C]}
        if m is not None:
            r[name] = (
                H.sample(m, C, F, V.K, 77) if isinstance(m, H.Pair) else tp.sample(Bound(m, F, V.K, 50), C, V.K, 77, 50)
            )
        for a, P in r.items():
            q = [[(lines.f1(V.join(p, c)[0], X[i][0], ~c[1]) or [np.nan])[0] for p in ps] for ps, c, i in zip(P, C, of)]
            k = [0 if len(ps) == 1 else V.pick(ps, w) for ps, w in zip(P, F)]
            print(
                f"{f:22s} {a:12s} buildings {len(X):2d}, digs {len(C):2d}, F1 of hidden wall lines {np.nanmean([np.nanmean([q[j][k[j]] for j in np.flatnonzero(of == i)]) for i in range(len(X))]):.3f}  ({time.time() - t0:.0f}s)",
                flush=True,
            )


if __name__ == "__main__":
    import speed

    speed.fast()
    export() if sys.argv[1:] == ["export"] else score(*sys.argv[2:3])

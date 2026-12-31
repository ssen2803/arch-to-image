"""סבב 2 של plan_input: כל 50 מבני המבחן, חפירות חדשות, הקוד של היישום. קריטריונים: results/plan_input/criteria_2.md

python src/plan_input2.py read            # ציור וקריאה, בלי כרטיס מסך
python src/plan_input2.py run [dev N]     # השלמה. dev: בדיקת צינור על בתים שאינם במבחן
python src/plan_input2.py score
python src/plan_input2.py nothing         # בסיס להשוואה: בלי תוכנית ובלי שום עובדה -> results/plan_input/nothing.json
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import draw_plan as dp, from_plan as fp, from_report as fr
from plan_dev import box, dug, facts_poor
from plan_input import f1, limit

O = R / "out/plan_input2"
RES = R / "results/plan_input"
SEED = 47
ARMS = ("text", "plan", "both")


def houses(dev=0):
    """[(שם, קבוצה, מבנה)]"""
    if dev:
        from period_data import shivta

        X, N = shivta(False)
        return [(f"dev_{n}", 2, x) for n, x in zip(N[:dev], X)]
    from groups_data import real
    import train_groups as G

    return [
        (f"{s}_{i}".replace(":", "_"), g, x)
        for s, (g, X, ids) in real().items()
        if s in G.SITES
        for i, x in zip(ids, X)
    ]


def case(x, i):
    r = np.random.default_rng([SEED, i])
    v, k, rooms = dug(x, r)
    return v, k, rooms, facts_poor(x, v, r), float(r.uniform(30, 60))


def read(H):
    O.mkdir(parents=True, exist_ok=True)
    for i, (n, g, x) in enumerate(H):
        v, k, rooms, _, s = case(x, i)
        im, q = dp.draw(v, rooms, limit(k, x), s, seed=1000 + i)
        im.save(O / f"{n}.png")
        w = fp.walls(O / f"{n}.png", q)
        e = np.zeros((128, 128), bool)
        if w is None:
            print(n, "NO SCALE", flush=True)
            np.savez_compressed(O / f"{n}_read.npz", wall=e, free=e)
            continue
        sc = w["px_per_m"]
        ox, oy = q["origin"]
        m = w["mask"]
        ax, ay = int(round(-ox)), int(round(-oy))
        m = np.pad(m, ((max(0, ay), 0), (max(0, ax), 0)))[max(0, -ay) :, max(0, -ax) :]
        g_ = fp.put(fp.grid(m, sc), 0, 0)
        L = [dict(l, box=[l["box"][0] - ox, l["box"][1] - oy, l["box"][2] - ox, l["box"][3] - oy]) for l in q["labels"]]
        np.savez_compressed(O / f"{n}_read.npz", wall=g_, free=fp.floors(g_, L, sc))
        print(n, "F1", round(f1(g_, v), 3), flush=True)


def run(H):
    from sketch import propose

    m, text = fr.completer(), fr.completer(fr.SKETCHER)
    print("weights", fr.WEIGHTS, "text only", fr.SKETCHER, flush=True)
    t0 = time.time()  # שני המסלולים של היישום, כל אחד עם המודל שלו
    for i, (n, g, x) in enumerate(H):
        if (O / f"{n}.npz").exists():
            continue
        F = case(x, i)[3]
        z = np.load(O / f"{n}_read.npz")
        w = z["wall"]
        e = fp.dug(w, z["free"]) & ~w
        b = box(w | e)
        c = np.s_[b[0] : b[1], b[2] : b[3]]
        o = {}
        for a, G in (("plan", np.zeros_like(F)), ("both", F)):
            q = fp.complete(m, w[c], e[c], G, 16, 2, seed=i)
            o[a] = np.stack([np.stack([fp.put(p, b[0] - s[0], b[2] - s[1]) for p in t]) for _, t, _, s in q])
        P = [p for p in map(fr.clean, propose(text, F, 16, 2, 1.0, i)[0]) if p is not None]
        o["text"] = np.stack([np.stack(p) for p in P[:8]])
        np.savez_compressed(O / f"{n}.npz", weights=f"{fr.WEIGHTS} {fr.SKETCHER}", **o)
        print(n, f"{time.time() - t0:.0f}s", flush=True)


def score(H, out="results_2.json"):
    import lines
    from closeness import aligned
    from train_groups import strat

    Q = []
    cal = np.zeros(2)
    for i, (n, g, x) in enumerate(H):
        v, k, *_ = case(x, i)
        z = np.load(O / f"{n}.npz")
        w = np.load(O / f"{n}_read.npz")["wall"]
        free = ~(v | k)
        q = dict(name=n, group=g, read=f1(w, v), kept=bool((z["both"][0][0] | ~w).all()), weights=str(z["weights"]))
        for a in ARMS:
            q[a] = aligned(z[a][0][0], x[0])
        for a in ("plan", "both"):
            h = [(lines.f1(p[0], x[0], free) or [None])[0] for p in z[a]]
            q[a + "_hidden"] = h[0]
            q[a + "_hidden_mean"] = None if h[0] is None else float(np.mean(h))
        far = free & (ni.distance_transform_edt(~v) > 3)
        c = (z["both"][:, 0].mean(0) >= 0.9) & far
        cal += c.sum(), (c & (ni.distance_transform_edt(~x[0]) <= 2)).sum()
        Q.append(q)
        print({a: round(b, 3) if isinstance(b, float) else b for a, b in q.items()}, flush=True)
    gs = sorted({q["group"] for q in Q})
    by = lambda f: [[y for q in Q if q["group"] == g for y in [f(q)] if y is not None] for g in gs]
    m = lambda a: float(np.mean([np.mean(v) for v in by(lambda q: q[a])]))
    gain = strat(by(lambda q: q["both"] - q["text"]))
    help_ = strat(by(lambda q: None if q["both_hidden"] is None else q["both_hidden"] - q["plan_hidden"]))
    rd = [q["read"] for q in Q]
    wins = float(np.mean([q["both"] > q["text"] for q in Q]))
    S = dict(
        n=len(Q),
        weights=sorted({q["weights"] for q in Q}),
        read_median=float(np.median(rd)),
        read_min=float(min(rd)),
        **{a: m(a) for a in ARMS},
        hidden=dict(plan=m("plan_hidden"), both=m("both_hidden")),
        gain=gain,
        wins=wins,
        facts_help=help_,
        ninety=dict(n=int(cal[0]), right=float(cal[1] / max(1, cal[0]))),
    )
    S["pass"] = {
        "Q-1": S["read_median"] >= 0.9 and S["read_min"] >= 0.75,
        "Q-2": gain["diff"] >= 0.1 and gain["lo"] > 0 and wins >= 0.8,
        "Q-3": help_["lo"] > -0.02,
        "Q-4": all(q["kept"] for q in Q),
        "Q-5": S["ninety"]["right"] >= 0.85,
    }
    print("RESULT", json.dumps(S))
    (RES / out).write_text(json.dumps(dict(summary=S, rows=Q), indent=1), encoding="utf-8")


def nothing(H, k=4):
    """הקרבה למבנה האמיתי כשהרשת לא יודעת כלום: בלי תוכנית ובלי עובדות. אותה רשת, אותם מבנים, אותו מדד ואותו
    משקל לכל קבוצה כמו ב-score, וממוצע על k ציורים. נמדד ב-31.12.2026, אחרי המבחן: תיאור, בלי סף."""
    from closeness import aligned
    from refine import clean, refine

    P = refine(fr.completer(fr.SKETCHER), np.zeros((len(H), 22, 8), np.float32), k=k, rounds=0, seed=SEED)[0]
    Q = {}
    for (_, g, x), T in zip(H, P):
        Q.setdefault(g, []).append(np.mean([aligned(clean(t)[0], x[0]) for t in T]))
    o = dict(n=len(H), drawings=k, weights=fr.SKETCHER, closeness=float(np.mean([np.mean(v) for v in Q.values()])))
    (RES / "nothing.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
    print(o)


if __name__ == "__main__":
    import speed

    dev = int(sys.argv[3]) if sys.argv[2:3] == ["dev"] else 0
    H = houses(dev)
    if sys.argv[1] == "run" and not dev:
        speed.fast()
    if sys.argv[1] == "score" and dev:
        score(H, "../../out/plan_input2/dev.json")
    else:
        dict(read=read, run=run, score=score, nothing=nothing)[sys.argv[1]](H)

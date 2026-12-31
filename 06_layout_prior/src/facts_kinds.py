"""איזה סוג עובדה תורם לשחזור? בדיקה על המודל המאומן של facts_v2, בלי אימון. תוכנית הבדיקה:
results/facts_kinds/criteria.md. נקטע וממשיך."""

import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import facts2_data as D, train_facts2 as T, train_groups as G, train_period as tp
from eval_mau import crops
from facts2_model import net
from facts_model import Bound
from groups_data import EXT, ROM, real

O = tp.ROOT / "results/facts_kinds"
KINDS = dict(size=D.SIZE, rooms=D.ROOMS, court=D.COURT, room=D.ROOM, apse=D.APSE, columns=D.COLS)
ARMS = [
    "none",
    "report",
    *(f"only_{k}" for k in KINDS),
    *(f"no_{k}" for k in KINDS),
    "no_dims",
    "no_dir",
    "bare",
    "rooms1",
    "rooms6",
    "rooms12",
]


def arm(F, name):
    """F: עובדות מלאות של מבנה אחד. מחזיר את מה שהמודל יקבל בזרוע הזו."""
    n = {"rooms1": 1, "rooms6": 6, "rooms12": 12}.get(name, 3)
    o = D.quant(F)
    o[:, 7] = 0
    o[D.RO + n :] = 0
    k = o[:, 0].copy()
    ob = np.isin(k, D.OBJ)
    if name == "none":
        o[:] = 0
    elif name.startswith("only_"):
        o[k != KINDS[name[5:]]] = 0
    elif name[:3] == "no_" and name[3:] in KINDS:
        o[k == KINDS[name[3:]]] = 0
    if name in ("no_dims", "bare"):
        o[ob, 1:3] = 0
        o[ob, 5] = 0
        o[k == D.SIZE] = 0
    if name in ("no_dir", "bare"):
        o[ob, 3:5] = 0
        o[ob, 6] = 0
    return o


def data():
    """אתר -> (קבוצה, תוכניות, שמות). ב-Mau כל שם חוזר לפי מספר החיתוכים שלו."""
    S = {s: (g, np.stack(X), [str(i) for i in ids]) for s, (g, X, ids) in real().items() if s in G.SITES}
    z = np.load(EXT / "period_sources/geometry/pompeii_mau.npz")
    q = [(h, c) for h in z.files for c in crops(z[h])]
    S["mau"] = (ROM, np.stack([c for _, c in q]), [h for h, _ in q])
    return S


def strat(d, a, n=20000):
    """d: רשימת מערכי הפרשים, אחד לקבוצה. a: הזנב בכל צד."""
    r = np.random.default_rng(0)
    b = np.mean([g[r.integers(len(g), size=(n, len(g)))].mean(1) for g in d], 0)
    return float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def compare(R, a, b, sites):
    """זרוע a פחות זרוע b, רק במבנים שבהם העובדות של שתי הזרועות שונות. קבוצה נספרת אם יש בה 3 מבנים כאלה."""
    by = {}
    for s in sites:
        r = R[s]
        ids = np.array(r["ids"])
        d = np.array(r["f1"][a]) - np.array(r["f1"][b])
        on = np.array([x != y for x, y in zip(r["facts"][a], r["facts"][b])])
        for h in dict.fromkeys(ids[on]):
            by.setdefault(r["group"], []).append(float(d[ids == h].mean()))
    q = {g: np.array(v) for g, v in sorted(by.items()) if len(v) >= 3}
    if not q:
        return None
    v = list(q.values())
    lo, hi = strat(v, 0.05)
    lo99, hi99 = strat(v, 0.005)
    return dict(
        diff=float(np.mean([x.mean() for x in v])),
        lo=lo,
        hi=hi,
        lo99=lo99,
        hi99=hi99,
        groups={g: round(float(x.mean()), 4) for g, x in q.items()},
        n={g: len(x) for g, x in q.items()},
    )


def summary(R):
    o = {}
    for name, sites in (("main", G.SITES), ("mau", ("mau",))):
        c = lambda a, b: compare(R, a, b, sites)
        o[name] = dict(
            report=c("report", "none"),
            alone={k: c(f"only_{k}", "none") for k in KINDS},
            missing={k: c("report", f"no_{k}") for k in KINDS},
            precision={k: c("report", k) for k in ("no_dims", "no_dir", "bare")},
            bare_vs_none=c("bare", "none"),
            rooms={"3-1": c("report", "rooms1"), "6-3": c("rooms6", "report"), "12-6": c("rooms12", "rooms6")},
        )
    return o


def main(a, log):
    m = net(False)
    m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
    m.eval()
    p = O / ("smoke.json" if a.smoke else "rows.json")
    R = json.loads(p.read_text(encoding="utf-8")) if p.exists() and not a.smoke else {}
    steps, k = (4, 2) if a.smoke else (50, 8)
    old = json.loads((T.O / "results.json").read_text(encoding="utf-8"))
    for s, (g, X, ids) in data().items():
        if a.smoke:
            X, ids = X[:3], ids[:3]
        M = G.cases(X, g, (0.05, 0.3))
        C = np.array([c for _, c in M])
        FF = [D.facts(X[i], D.arcs_of(ids[i]) if s == "uej_churches" else None)[0] for i in range(len(X))]
        r = R.setdefault(s, dict(group=g, ids=ids, f1={}, facts={}))
        for q in ARMS:
            if q in r["f1"]:
                continue
            B = np.stack([arm(f, q) for f in FF])
            key = [x.tobytes().hex() for x in B]
            same = [u for u in r["f1"] if r["facts"][u] == key]
            r["f1"][q] = (
                r["f1"][same[0]]
                if same
                else G.grade(tp.sample(Bound(m, B[[i for i, _ in M]], k, steps), C, k, 77, steps), M, X)[0]
            )
            r["facts"][q] = key
            log(f"{s} {q} {np.mean(r['f1'][q]):.4f}" + (f" (= {same[0]})" if same else ""))
            p.write_text(json.dumps(R), encoding="utf-8")
        if not a.smoke and s != "mau":  # אותם מבנים, מסכות ורעש כמו בפסיקה: חייב לצאת אותו מספר
            for q in ("none", "report"):
                e = float(np.abs(np.array(r["f1"][q]) - old["rows"][s]["low"][q]).max())
                log(f"{s} {q} max difference from facts_v2 {e:.4f}")
    S = summary(R)
    (O / ("smoke_summary.json" if a.smoke else "results.json")).write_text(json.dumps(S, indent=1), encoding="utf-8")
    log("summary " + json.dumps(S))


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    P.add_argument("--smoke", action="store_true")
    a = P.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    lf = open(O / ("smoke.log" if a.smoke else "run.log"), "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    T.keep_awake(True)
    main(a, log)
    T.keep_awake(False)

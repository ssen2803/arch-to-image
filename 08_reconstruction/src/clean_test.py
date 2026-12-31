"""מה הדיפוזיה מוסיפה אחרי אותו ניקוי שהיישום עושה לכל הצעה (straight.py). קריטריונים: results/straight/criteria_2.md

  python src/clean_test.py test
      מבחן היישום: הרשת הרגילה לבדה (single) מול שתי הרשתות (app), ופסיקה -> results/straight/clean_test.json
  python src/clean_test.py main
      לתיאור בלבד: אותן מדידות על שש השיטות של המבחן הראשי (dig_v3) -> results/straight/clean_main.json
  python src/clean_test.py bare
      לתיאור בלבד: שני המבחנים כשהרשתות לא קיבלו שום עובדה (06_layout_prior/src/no_facts.py), ואותו ניקוי
      -> results/straight/clean_bare.json

כל המדידות על הצעות שכבר נשמרו במבחנים האלה. שום דבר לא מצויר מחדש.
"""

import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "06_layout_prior/src")]
import app_test as T
import eval_dig as E
import join_test as J
import straight as st

CUTS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)  # שמונה ספים של הרשת הרגילה, מול שמונה הצעות של שתי הרשתות
WAYS = ("raw", "cleaned")
PLAIN = ("single", "regress")  # הזרועות של הרשת הרגילה לבדה


def shown(p, c, d, dig, t, rooms, plain):
    """ההצעה שמוצגת, לפני הניקוי ואחריו: (2, 4) לפי WAYS ו-J.NAMES. לרשת הרגילה (plain) הניקוי כולל גם את
    straight.lean."""
    raw, _, cleaned = J.look(p, c, d, *dig, t[0], rooms)
    if plain:
        cleaned = J.look(st.lean((p[0] | c[0], p[1] | c[0], p[2] & ~c[0]), c[0]), c, d, *dig, t[0], rooms)[2]
    return np.array([raw, cleaned], float)


def app_arms(s, M, F):
    """{זרוע: [(הקלט, ההזזה, ההצעה שמוצגת, כל שמונה האפשרויות)]} של מבחן היישום."""
    o = T.read("choice_2.json")
    n, rule, N = T.parts(o["single"])
    I = [T.given(c[0], rule, N) for _, c in M]
    p = T.H.prob(T.H.load(n, N), np.stack([c for c, _ in I]), F)
    eight = [[E.binary(a, t, c) for t in CUTS] for a, (c, _) in zip(p, I)]
    out = {}
    for arm in ("single", "app"):
        z = np.load(T.W / f"{arm}_{s}.npz")
        P = np.unpackbits(z["P"], axis=-1)[..., : int(z["side"])].astype(bool)
        assert all(np.array_equal(d, e) for (_, d), e in zip(I, z["shift"])), "the stored proposals sit elsewhere"
        k = z["pick"] if "pick" in z else np.zeros(len(M), int)
        out[arm] = [(c, d, P[j, int(k[j])], eight[j] if arm == "single" else P[j]) for j, (c, d) in enumerate(I)]
    return out


def main_arms(s, M, F):
    """אותו דבר לשש הזרועות של המבחן הראשי. שם ידוע מה נחפר, והתוכנית נשארת במקומה ברשת של 32 מ'. None: חפירה
    שהזרוע לא נבחנה עליה."""
    out = {}
    zero = np.zeros((2, 128, 128))
    for arm in E.ARMS:
        if arm == "before":
            continue
        P, z = E.load(arm, s)
        k = z["pick"] if "pick" in z else np.zeros(len(M), int)
        used = set(z["used"].tolist()) if "used" in z else set(range(len(M)))
        eight = lambda j: (
            [E.binary(np.stack([z["prob"][j] / 255.0, *zero]), t, M[j][1]) for t in CUTS] if arm == "regress" else P[j]
        )
        out[arm] = [(c, (0, 0), P[j, int(k[j])], eight(j)) if j in used else None for j, (_, c) in enumerate(M)]
    return out


def bare_arms(s, M, F):
    """הרשת הרגילה לבדה ושתי הרשתות יחד, בכל אחד משני המבחנים, כשהן לא קיבלו שום עובדה."""
    import no_facts as B

    _, rule, N = T.parts(T.read("choice_2.json")["single"])
    seen = [T.given(c[0], rule, N) for _, c in M]
    out = {}
    for arm in ("regress", "joint", "single", "app"):
        P, k, shift = B.stored(arm, s, False)
        own = seen if arm in B.APP else [(c, (0, 0)) for _, c in M]
        if arm in B.APP:
            assert all(np.array_equal(d, e) for (_, d), e in zip(own, shift)), "the stored proposals sit elsewhere"
        out[arm] = [(c, d, P[j, int(k[j])], P[j]) for j, (c, d) in enumerate(own)]
    return out


def one_site(job):
    """כל המדידות של אתר אחד: {זרוע: (קבוצה, (מבנים, 2, 4), F1 של הטובה מבין שמונה לכל מבנה)}."""
    s, arms = job
    torch.set_num_threads(2)
    (_, g, X, _, M, F), out = next(E.sites([s])), {}
    rooms = [E.compartments(x[0], x[1] | x[0])[:2] for x in X]
    for arm, Q in arms(s, M, F).items():
        q, top = [[] for _ in X], [[] for _ in X]
        for (i, c), a in zip(M, Q):
            if a is None:
                continue
            seen, d, p, eight = a
            q[i].append(shown(p, seen, d, c, X[i], rooms[i], arm in PLAIN))
            top[i].append(np.nanmax([T.line(e[0], d, c[0], X[i][0]) for e in eight]))
        out[arm] = g, np.array([np.nanmean(v, 0) for v in q]), np.array([np.mean(v) for v in top])
        print(s, arm, flush=True)
    return out


def measure(arms):
    """{זרוע: [(קבוצה, (מבנים, 2, 4))]}, {זרוע: [(קבוצה, F1 של הטובה מבין שמונה לכל מבנה)]}. האתרים רצים במקביל."""
    with mp.Pool(len(T.G.SITES)) as pool:
        R = pool.map(one_site, [(s, arms) for s in T.G.SITES], chunksize=1)
    A = {a: [(r[a][0], r[a][1]) for r in R] for a in R[0]}
    return A, {a: [(r[a][0], r[a][2]) for r in R] for a in R[0]}


def groups(Q, f):
    """הערכים של כל אחת מארבע קבוצות המבנים."""
    return [np.concatenate([f(a) for h, a in Q if h == g]) for g in range(1, 5)]


def gap(Q, a, b, f):
    """זרוע a פחות זרוע b, במשקל שווה לכל קבוצה, עם רווח של 90% לפי מבנים."""
    e = [x - y for x, y in zip(groups(Q[a], f), groups(Q[b], f))]
    return T.G.strat([v[np.isfinite(v)] for v in e])


def report(arms):
    A, best = measure(arms)
    mean = lambda Q, f: round(float(np.mean([np.nanmean(v) for v in groups(Q, f)])), 4)
    at = lambda w, n: lambda a: a[:, WAYS.index(w), J.NAMES.index(n)]
    M = {
        a: {w: {n: mean(A[a], at(w, n)) for n in J.NAMES} for w in WAYS} | {"best of eight": mean(best[a], lambda v: v)}
        for a in A
    }
    return A, best, at, M


def test():
    A, best, at, M = report(app_arms)
    V = {
        "C-3": gap(A, "app", "single", at("cleaned", "found")),
        "C-4": gap(A, "single", "app", at("cleaned", "f1")),
        "C-5": gap(best, "app", "single", lambda v: v),
    }
    V = {k: dict(q, ok=bool(q["lo"] > 0)) for k, q in V.items()}
    more = {f"{n}, {w}, app - single": gap(A, "app", "single", at(w, n)) for w in WAYS for n in J.NAMES}
    print("VERDICT", json.dumps(V))
    J.save("clean_test.json", dict(cuts=CUTS, means=M, verdict=V, difference=more))


def main():
    A, best, at, M = report(main_arms)
    more = {f"{n}, {w}, joint - regress": gap(A, "joint", "regress", at(w, n)) for w in WAYS for n in J.NAMES}
    more |= {f"{n}, cleaned, joint - diffusion": gap(A, "joint", "diffusion", at("cleaned", n)) for n in J.NAMES}
    more["best of eight, joint - regress"] = gap(best, "joint", "regress", lambda v: v)
    J.save("clean_main.json", dict(cuts=CUTS, means=M, difference=more))


def bare():
    A, _, at, M = report(bare_arms)
    pairs = dict(main=("joint", "regress"), app=("app", "single"))
    more = {
        f"{t}: {n}, {w}, both - plain": gap(A, a, b, at(w, n))
        for t, (a, b) in pairs.items()
        for w in WAYS
        for n in J.NAMES
    }
    J.save("clean_bare.json", dict(means={a: {w: q[w] for w in WAYS} for a, q in M.items()}, difference=more))


if __name__ == "__main__":
    dict(test=test, main=main, bare=bare)[sys.argv[1]]()

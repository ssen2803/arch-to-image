"""האם מספרים שהדו"ח מזכיר באותו משפט גם קרובים זה לזה על התוכנית. הקריטריונים: results/loci/criteria_near.md.

הדו"חות המאושרים. מודפסים ונשמרים רק ממוצעים.
    python src/near_test.py
"""

import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import apart_test as at, loci

R = Path(__file__).resolve().parents[1]
LEAST = 3  # תוכנית נכנסת למבחן כשיש בה לפחות 3 זוגות של אותו משפט ולפחות 3 זוגות אחרים


def sited(L, text):
    """{(האות, המספר): (שורה, עמודה)}: המספרים שכתובים גם בדו"ח וגם על התוכנית, ועל התוכנית במקום אחד בלבד."""
    T, o = loci.told([text]), {}
    for l in L:
        K = loci.meant(l, T)
        if len(K) == 1:
            o.setdefault(K[0], []).append((l["row"], l["col"]))
    return {k: v[0] for k, v in o.items() if len(v) == 1}


def pairs(L, text):
    """על כל זוג מספרים: D המרחק על התוכנית במטרים, S כמה משפטים מפרידים בין שני האזכורים הקרובים ביותר (0: אותו
    משפט), ו-N האם אלה מספרים עוקבים עם אותה אות. שלוש מטריצות, או None כשאין שני מספרים."""
    at_, said = sited(L, text), {}
    for i, s in enumerate(loci.sentences(text)):
        for k in loci.said(s):
            said.setdefault(k, []).append(i)
    K = sorted(k for k in at_ if k in said)
    if len(K) < 2:
        return None
    P = np.array([at_[k] for k in K], float) / 4
    D = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1))
    S = np.array([[min(abs(i - j) for i in said[a] for j in said[b]) for b in K] for a in K])
    N = np.array([[a[0] == b[0] and abs(int(a[1]) - int(b[1])) == 1 for b in K] for a in K])
    return D, S, N


half = lambda M: M[np.triu_indices(len(M), 1)]


def ratio(d, together):
    """המרחק הממוצע של זוגות מאותו משפט חלקי זה של שאר הזוגות."""
    return d[together].mean() / d[~together].mean()


def order(d, s):
    """מתאם Spearman בין המרחק על התוכנית לבין מספר המשפטים שמפרידים."""
    a, b = rankdata(d) - (len(d) + 1) / 2, rankdata(s) - (len(s) + 1) / 2
    n = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / n) if n else 0.0


def measure(Q, n=10000, seed=0):
    """Q: pairs של כל תוכנית במבחן. chance: בכמה מהערבובים יצא יחס נמוך כמו זה שנמדד, או מתאם גבוה כמוהו."""
    r = np.random.default_rng(seed)
    H = [(D, half(S) == 0, half(S)) for D, S, _ in Q]
    mean = lambda F: float(np.exp(np.mean(np.log(F))))
    each = [ratio(half(D), t) for D, t, _ in H]
    rho = [order(half(D), s) for D, _, s in H]
    a, b = np.empty(n), np.empty(n)
    for i in range(n):
        d = [half(D[np.ix_(p, p)]) for D, *_ in H for p in [r.permutation(len(D))]]
        a[i] = mean([ratio(v, t) for v, (_, t, _) in zip(d, H)])
        b[i] = np.mean([order(v, s) for v, (*_, s) in zip(d, H)])
    chance = lambda v: round(float((1 + v.sum()) / (1 + n)), 4)
    far = [(half(D)[~half(N)], (half(S) == 0)[~half(N)]) for D, S, N in Q]
    far = [ratio(d, t) for d, t in far if t.any() and not t.all()]
    q = dict(
        ratio=round(mean(each), 3),
        ratio_chance=chance(a <= mean(each) + 1e-12),
        each=sorted(round(float(v), 2) for v in each),
        metres=[
            round(float(np.mean([half(D)[k].mean() for D, t, _ in H for k in [t if w else ~t]])), 1) for w in (1, 0)
        ],
        order=round(float(np.mean(rho)), 3),
        order_chance=chance(b >= np.mean(rho) - 1e-12),
        not_consecutive=dict(ratio=round(mean(far), 3), plans=len(far)) if far else None,
    )
    q["criteria"] = {
        "Y-1": bool(q["ratio"] <= 0.8 and q["ratio_chance"] <= 0.05),
        "Y-2": bool(sum(v < 1 for v in each) >= 0.8 * len(each)),
        "Y-3": bool(np.mean(rho) > 0 and q["order_chance"] <= 0.05),
    }
    return q


def enough(q):
    t = q is not None and half(q[1]) == 0
    return q is not None and t.sum() >= LEAST and (~t).sum() >= LEAST


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", default=str(R / "results/loci/near.json"))
    a = a.parse_args()
    P, T = at.approved()
    Q = [(r, q) for r, L in P for q in [pairs(L, T[r])] if enough(q)]
    s = dict(
        what='מספרים שהדו"ח מזכיר באותו משפט, והמרחק ביניהם על התוכנית. הדו"חות המאושרים, ממוצעים בלבד',
        plans=len(Q),
        reports=len({r for r, _ in Q}),
        numbers=sum(len(q[0]) for _, q in Q),
        pairs=sum(len(half(q[0])) for _, q in Q),
        together=int(sum((half(q[1]) == 0).sum() for _, q in Q)),
        **measure([q for _, q in Q]),
    )
    Path(a.out).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()

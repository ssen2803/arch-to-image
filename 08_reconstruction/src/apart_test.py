"""מה לא מסכים בין הדו"ח לתוכנית. הקריטריונים: results/loci/criteria_apart.md.

חלק 1: כמה טעויות בספרה, שנשתלו בדו"חות של תוכניות מלאכותיות, היישום מוצא (loci.apart), וכמה זוגות הוא מראה סתם.
חלק 2: האם רואים שתוכנית שייכת לחפירה אחרת. הדו"חות המאושרים, ונשמרות רק ספירות.
    python src/apart_test.py --go      דורש את מודל השפה המקומי
    python src/apart_test.py --real
"""

import argparse, json, os, random, time
from pathlib import Path
import numpy as np
import loci, loci_test as lt

R = Path(__file__).resolve().parents[1]
N, SEED, SLIPS = 24, 9300, 4


def slipped(n, r):
    """המספר n עם טעות אחת: ספרה אחרת במקום אחד, או שתי ספרות סמוכות שונות שהתחלפו. לא מתחיל ב-0."""
    k = len(n)
    swaps = [n[:i] + n[i + 1] + n[i] + n[i + 2 :] for i in range(k - 1) if n[i] != n[i + 1]]
    other = [n[:i] + d + n[i + 1 :] for i in range(k) for d in "0123456789" if d != n[i]]
    ok = lambda V: [v for v in V if v[0] != "0"]
    return r.choice(ok(swaps) if ok(swaps) and r.random() < 0.5 else ok(other))


def report(names, seed, lang):
    """(הדו"ח, {המספר שעל התוכנית: המספר השגוי שבדו"ח}). הדו"ח מזכיר 60% מהמספרים שעל התוכנית, ועוד רבע מהכמות
    הזאת במספרים שאינם עליה."""
    r = random.Random(seed)
    names = sorted(set(names))
    on = r.sample(names, round(0.6 * len(names)))
    off = set()
    while len(off) < round(len(on) / 4):
        n = r.choice(names)
        q = n[0] + str(r.randrange(10 ** (len(n) - 2), 10 ** (len(n) - 1)))
        off |= {q} - set(names)
    bad = {n: n[0] + slipped(n[1:], r) for n in r.sample(on, min(SLIPS, len(on)))}
    return lt.write([bad.get(n, n) for n in on] + sorted(off), r, lang), bad


def judge(q, bad):
    """כמה מהטעויות מופיעות כזוג הנכון, וכמה זוגות מיותרים. q: loci.apart."""
    P = {(p["report"], p["plan"]) for p in q["pairs"]}
    right = sum((b, n) in P or (b, n[1:]) in P for n, b in bad.items())
    return dict(slips=len(bad), found=right, extra=len(P) - right)


def case(i):
    style, truth, _, L = lt.read(SEED, i)
    t, bad = report([q["text"] for q in truth], SEED + i, "he" if i % 2 else "en")
    q = loci.apart(L, [t])
    return dict(
        style=style,
        labels=len(truth),
        read=len(L),
        both=q["both"],
        report_only=len(q["report"]),
        plan_only=len(q["plan"]),
        **judge(q, bad),
    )


def summary(C, n=4000):
    """השיעורים, ורווח של 90% בדגימה חוזרת של תוכניות שלמות."""
    a = np.array([[c[k] for k in ("found", "slips", "extra")] for c in C], float)
    s = a[np.random.default_rng(0).integers(len(a), size=(n, len(a)))].sum(1)
    ends = lambda v: [round(float(x), 4) for x in np.quantile(v, [0.05, 0.95])]
    share, extra = a[:, 0].sum() / a[:, 1].sum(), a[:, 2].mean()
    return dict(
        found=dict(share=round(float(share), 4), range=ends(s[:, 0] / s[:, 1]), of=int(a[:, 1].sum())),
        extra=dict(mean=round(float(extra), 4), range=ends(s[:, 2] / len(a)), most=int(a[:, 2].max())),
        criteria={"X-1": bool(share >= 0.65), "X-2": bool(extra <= 2)},
    )


def crossed(P, T):
    """כל תוכנית מול הדו"ח שלה, ואז מול כל דו"ח אחר. P: [(הדו"ח, loci)]. T: {הדו"ח: הטקסט}. רק ספירות."""
    own = [loci.apart(L, [T[r]]) for r, L in P]
    rest = [loci.apart(L, [t]) for r, L in P for k, t in T.items() if k != r]
    asked = lambda Q: [q["other"] for q in Q if q["other"] is not None]
    A, B = asked(own), asked(rest)
    known = [q for q in own if q["other"] is not None]
    mean = lambda k: round(float(np.mean([q["both"] / max(1, q["both"] + len(q[k])) for q in known])), 4)
    return dict(
        plans=len(P),
        reports=len(T),
        own=dict(asked=len(A), warned=sum(A)),
        other=dict(asked=len(B), warned=sum(B)),
        criteria={"X-3": sum(A) <= 0.1 * len(A), "X-4": sum(B) >= 0.8 * len(B)},
        of_report_on_plan=mean("report"),
        of_plan_in_report=mean("plan"),
        pairs=dict(plans=sum(bool(q["pairs"]) for q in own), total=sum(len(q["pairs"]) for q in own)),
    )


def real():
    O = Path(os.environ.get("RECON_SITES") or R.parent / "data/restricted/app_sites")
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    P, T = [], {}
    for D in sorted(O.glob("iaa_*")):
        r = load(D / "about.json")["title"].split("_fig")[0]
        P.append((r, load(D / "plan.json").get("loci") or [] if (D / "plan.json").exists() else []))
        T[r] = (D / "report_1.txt").read_text(encoding="utf-8")
    return dict(what='מספרים משותפים לתוכנית ולדו"ח, הדו"חות המאושרים, ספירות בלבד', **crossed(P, T))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--go", action="store_true")
    a.add_argument("--real", action="store_true")
    a.add_argument("--n", type=int, default=N)
    a.add_argument("--out", default=str(R / "results/loci"))
    a = a.parse_args()
    O = Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    save = lambda n, s: (O / n).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.real:
        s = real()
        save("apart_real.json", s)
        print(json.dumps(s, ensure_ascii=False))
    if a.go:
        C, t = [], time.time()
        for i in range(a.n):
            C.append(case(i))
            print(i + 1, C[-1], f"{time.time() - t:.0f}s", flush=True)
        s = dict(
            what='טעויות בספרה שנשתלו בדו"חות של תוכניות מלאכותיות',
            plans=len(C),
            first_seed=SEED,
            **summary(C),
            seconds=round(time.time() - t),
            cases=C,
        )
        save("apart.json", s)
        print({k: v for k, v in s.items() if k != "cases"})
    if not (a.go or a.real):
        print('--go: חלק 1, דורש את מודל השפה המקומי. --real: חלק 2, הדו"חות המאושרים.')


if __name__ == "__main__":
    main()

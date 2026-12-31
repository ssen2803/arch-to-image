"""הקריאה השנייה של המספרים שעל התוכנית, מול הראשונה: results/loci/criteria_read_2.md.

שני החלקים דורשים את מודל השפה המקומי.
    python src/read2_test.py --go      24 תוכניות מלאכותיות
    python src/read2_test.py --real    הדו"חות המאושרים. מודפסות ונשמרות רק ספירות
"""

import argparse, json, os, time
from pathlib import Path
import numpy as np
import apart_test as at, from_plan as fp, loci, loci_test as lt

R = Path(__file__).resolve().parents[1]
N, SEED = 24, 9500
KINDS = ("first", "second", "turned")
KEEP = R.parent / "data/restricted/numbers_2"  # מה שנקרא מהתוכניות האמיתיות. לא ב-git
load = lambda p: json.loads(p.read_text(encoding="utf-8"))


def readings(g, first, boxes):
    """המספרים בשלוש הקריאות: first, מה שהחיפוש הרגיל מצא. second, גם החיפוש השני. turned, גם כיתוב לאורך קיר."""
    import plan_text as pt

    second = pt.numbers(g, first, boxes)
    return dict(first=first, second=second, turned=pt.single(second + pt.aside(g, second)))


def case(i):
    import plan_text as pt

    style, truth, g, bar = lt.drawn(SEED, i)
    B = pt.find_text_boxes(g)
    t, on = lt.report([q["text"] for q in truth], SEED + i, "he" if i % 2 else "en")
    judge = lambda L: dict(read=len(L), **lt.judge(loci.joined(lt.put(L, bar, g), [t]), truth, on, g.shape[::-1]))
    first = pt.found(B, pt.read_boxes(g, B) if B else [])
    return dict(style=style, labels=len(truth), **{k: judge(L) for k, L in readings(g, first, B).items()})


def summary(C, n=4000):
    """לכל קריאה: השיעורים של lt.summary. more: כמה מקומות נוספו לשיעור, ורווח של 90% בדגימה של תוכניות שלמות."""
    o = {k: {q: v for q, v in lt.summary([c[k] for c in C]).items() if q != "criteria"} for k in C[0] if k in KINDS}
    pick = np.random.default_rng(0).integers(len(C), size=(n, len(C)))
    a = {k: np.array([[c[k]["found"], c[k]["possible"]] for c in C], float) for k in o}
    gain = lambda x, y: (x[..., 0] - y[..., 0]) / np.maximum(y[..., 1], 1)
    for k, was in (("second", "first"), ("turned", "second")):
        s = gain(a[k][pick].sum(1), a[was][pick].sum(1))
        o[k]["more"] = dict(
            share=round(float(gain(a[k].sum(0), a[was].sum(0))), 4),
            range=[round(float(v), 4) for v in np.quantile(s, [0.05, 0.95])],
        )
    sure = lambda k: bool(o[k]["right"]["share"] >= 0.95 and o[k]["right"]["low"] >= 0.9)
    return dict(
        o, criteria={"M-1": sure("second"), "M-2": o["second"]["more"]["range"][0] > 0, "M-1 turned": sure("turned")}
    )


def shared(P, T):
    """כמה מספרים מהדו"ח כתובים גם על התוכנית שלו, בכל תוכנית. P: [(הדו"ח, המספרים)]. T: {הדו"ח: loci.told}."""
    return [len({k for l in L for k in loci.meant(l, T[r])}) for r, L in P]


def added(P, Q, T):
    """המספרים שיש ב-Q ואין ב-P: כמה הם, ואיזה חלק מהם מוזכר בדו"ח של אותה חפירה ובממוצע בדו"ח של חפירה אחרת."""
    name = lambda l: (l["kind"] or "", l["num"])
    own, other = [], []
    for (r, L), (_, M) in zip(P, Q):
        for k, m in sorted({name(l) for l in M} - {name(l) for l in L}):
            l = dict(kind=k, num=m)
            own.append(bool(loci.meant(l, T[r])))
            other.append(np.mean([bool(loci.meant(l, t)) for x, t in T.items() if x != r]))
    mean = lambda v: round(float(np.mean(v)), 4) if v else 0.0
    return dict(numbers=len(own), in_own_report=mean(own), in_other_reports=mean(other))


def real(sites, T):
    """sites: [(הדו"ח, {שם הקריאה: המספרים})]. רק ספירות."""
    P = {k: [(r, Q[k]) for r, Q in sites] for k in KINDS}
    n = {k: shared(P[k], T) for k in KINDS}
    A = dict(second=added(P["first"], P["second"], T), turned=added(P["second"], P["turned"], T))

    def better(k, was):
        q = A[k]
        return bool(
            sum(n[k]) >= 1.05 * sum(n[was])
            and q["in_own_report"] >= 3 * q["in_other_reports"]
            and q["in_own_report"] > 0
        )

    return dict(
        plans=len(sites),
        reports=len(T),
        read={k: sum(len(L) for _, L in P[k]) for k in KINDS},
        shared={k: sum(v) for k, v in n.items()},
        added=A,
        by_plan=sorted(zip(*(n[k] for k in KINDS)), reverse=True),
        criteria={"M-3": better("second", "first"), "M-4": better("turned", "second")},
    )


def approved():
    """[(הדו"ח, readings)] של האתרים שהיישום בנה. מה שכבר נקרא נשמר, כדי שהרצה שנעצרה תמשיך."""
    import plan_text as pt

    O = Path(os.environ.get("RECON_SITES") or R.parent / "data/restricted/app_sites")
    KEEP.mkdir(parents=True, exist_ok=True)
    o = []
    for i, D in enumerate(sorted(O.glob("iaa_*")), 1):
        f, t = KEEP / f"{D.name}.json", time.time()
        if not f.exists():
            g, first = fp.gray(D / "plan_image.png"), load(D / "plan_read.json")["labels"]
            B = pt.find_text_boxes(g)
            lost = len({tuple(l["box"]) for l in first} - {tuple(b) for b in B})
            Q = readings(g, first, B)
            f.write_text(json.dumps(Q, ensure_ascii=False), encoding="utf-8")
            print(i, "boxes that changed", lost, f"{time.time() - t:.0f}s", flush=True)
        o.append((load(D / "about.json")["title"].split("_fig")[0], load(f)))
    return o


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
        T = {r: loci.told([t]) for r, t in at.approved()[1].items()}
        s = dict(
            what='מספרים שכתובים גם בדו"ח וגם על התוכנית, בשלוש קריאות של התוכנית. הדו"חות המאושרים, ספירות בלבד',
            **real(approved(), T),
        )
        save("read_2_real.json", s)
        print(json.dumps(s, ensure_ascii=False))
    if a.go:
        C, t = [], time.time()
        for i in range(a.n):
            C.append(case(i))
            print(i + 1, C[-1], f"{time.time() - t:.0f}s", flush=True)
        s = dict(
            what="הקריאה הראשונה והשנייה של המספרים, אותן תוכניות מלאכותיות",
            plans=len(C),
            first_seed=SEED,
            **summary(C),
            seconds=round(time.time() - t),
            cases=C,
        )
        save("read_2.json", s)
        print({k: v for k, v in s.items() if k != "cases"})
    if not (a.go or a.real):
        print('--go: תוכניות מלאכותיות. --real: הדו"חות המאושרים. שניהם דורשים את מודל השפה המקומי.')


if __name__ == "__main__":
    main()

"""מה לא מסכים בין הדו"ח לתוכנית. הקריטריונים: results/loci/criteria_apart.md, והסבב השני: criteria_apart_2.md.

חלק 1: כמה טעויות בספרה, שנשתלו בדו"חות של תוכניות מלאכותיות, היישום מוצא (loci.apart), וכמה זוגות הוא מראה סתם.
חלק 2: האם רואים שתוכנית שייכת לחפירה אחרת. הדו"חות המאושרים, ונשמרות רק ספירות.
ספירה: האם יש בדו"חות מספיק מידות כדי להשוות גם אותן.
    python src/apart_test.py --go      דורש את מודל השפה המקומי
    python src/apart_test.py --real
    python src/apart_test.py --sizes
סבב שני, כל המועמדים לטעות בשורה אחת (hints):
    python src/apart_test.py --real2
    python src/apart_test.py --go2     רק אם X-5 עבר. דורש את מודל השפה המקומי
"""

import argparse, json, os, random, re, time
from pathlib import Path
import numpy as np
import loci, loci_test as lt

R = Path(__file__).resolve().parents[1]
N, SEED, SEED2, SLIPS = 24, 9300, 9400, 4
D = r"(\d+(?:\.\d+)?)"
SIZE = re.compile(rf"{D}\s*(?:m\s*)?[×xX]\s*{D}\s*m\b")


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


def hints(q, most=3):
    """הכלל של הסבב השני. {מספר שכתוב רק בדו"ח: [המספרים שכתובים רק על התוכנית ונבדלים ממנו בטעות אחת]}, כשיש
    אחד עד most כאלה. q: loci.apart."""
    split = lambda n: (n[0], n[1:]) if n[0] in "LW" else ("", n)
    P, o = [(p["name"], *split(p["name"])) for p in q["plan"]], {}
    for k, a in (split(n["name"]) for n in q["report"]):
        C = [name for name, c, b in P if c in ("", k) and loci.slip(a, b)]
        if 0 < len(C) <= most:
            o[k + a] = C
    return o


def judge_hints(H, bad):
    """כמו judge, לכלל של הסבב השני. שורה מיותרת היא שורה שהמספר הנכון לא נמצא בה."""
    right = {n for n, b in bad.items() if {n, n[1:]} & set(H.get(b, ()))}
    return dict(slips=len(bad), found=len(right), extra=len(set(H) - {bad[n] for n in right}))


def burden(P, T):
    """כמה שורות הכלל של הסבב השני מראה על הדו"חות כמו שהם, בלי שום טעות ששתלתי. P ו-T: כמו ב-crossed."""
    Q = [loci.apart(L, [T[r]]) for r, L in P]
    n = np.array([len(hints(q)) for q in Q])
    k = np.array([strange(q) is not None for q in Q])
    return dict(
        plans=len(Q),
        lines=int(n.sum()),
        per_plan=round(float(n.mean()), 2),
        most=int(n.max()),
        with_enough_numbers=dict(plans=int(k.sum()), per_plan=round(float(n[k].mean()), 2) if k.any() else None),
        report_only=sum(len(q["report"]) for q in Q),
        criteria={"X-5": bool(n.mean() <= 2)},
    )


def case(i, seed=SEED, second=False):
    style, truth, _, L = lt.read(seed, i)
    t, bad = report([q["text"] for q in truth], seed + i, "he" if i % 2 else "en")
    q = loci.apart(L, [t])
    return dict(
        style=style,
        labels=len(truth),
        read=len(L),
        both=q["both"],
        report_only=len(q["report"]),
        plan_only=len(q["plan"]),
        **(dict(judge_hints(hints(q), bad), first=judge(q, bad)["found"]) if second else judge(q, bad)),
    )


def summary(C, n=4000, names=("X-1", "X-2")):
    """השיעורים, ורווח של 90% בדגימה חוזרת של תוכניות שלמות. שני הסבבים עם אותם ספים."""
    a = np.array([[c[k] for k in ("found", "slips", "extra")] for c in C], float)
    s = a[np.random.default_rng(0).integers(len(a), size=(n, len(a)))].sum(1)
    ends = lambda v: [round(float(x), 4) for x in np.quantile(v, [0.05, 0.95])]
    share, extra = a[:, 0].sum() / a[:, 1].sum(), a[:, 2].mean()
    return dict(
        found=dict(share=round(float(share), 4), range=ends(s[:, 0] / s[:, 1]), of=int(a[:, 1].sum())),
        extra=dict(mean=round(float(extra), 4), range=ends(s[:, 2] / len(a)), most=int(a[:, 2].max())),
        criteria=dict(zip(names, (bool(share >= 0.65), bool(extra <= 2)))),
    )


def strange(q, enough=5, shared=0.25):
    """האם לפי loci.apart זו אולי תוכנית של חפירה אחרת. None: אין מספיק מספרים כדי לדעת. התנאי X-3 נכשל, ולכן
    הכלל הזה לא נמצא ביישום."""
    few = q["both"] + min(len(q["report"]), len(q["plan"]))
    return q["both"] < shared * few if few >= enough else None


def crossed(P, T):
    """כל תוכנית מול הדו"ח שלה, ואז מול כל דו"ח אחר. P: [(הדו"ח, loci)]. T: {הדו"ח: הטקסט}. רק ספירות וממוצעים."""

    def count(Q):
        Q = [q for q in Q if strange(q) is not None]
        mean = lambda k: round(float(np.mean([q["both"] / (q["both"] + len(q[k])) for q in Q])), 4) if Q else None
        return dict(
            asked=len(Q), warned=sum(map(strange, Q)), of_report_on_plan=mean("report"), of_plan_in_report=mean("plan")
        )

    own = [loci.apart(L, [T[r]]) for r, L in P]
    a, b = count(own), count([loci.apart(L, [t]) for r, L in P for k, t in T.items() if k != r])
    return dict(
        plans=len(P),
        reports=len(T),
        own=a,
        other=b,
        criteria={"X-3": a["warned"] <= 0.1 * a["asked"], "X-4": b["warned"] >= 0.8 * b["asked"]},
        pairs=dict(plans=sum(bool(q["pairs"]) for q in own), total=sum(len(q["pairs"]) for q in own)),
        without_letter=sum(n["name"].isdigit() for q in own for n in q["plan"]),
        plan_only=sum(len(q["plan"]) for q in own),
    )


def sized(text):
    """{מספר של לוקוס: (מידה, מידה)}, כשהדו"ח נותן לו שתי מידות: באותם סוגריים, או כשבמשפט יש רק לוקוס אחד ומידה
    אחת."""
    near, loose = {}, {}
    for s in loci.sentences(text):
        for o, q in [(near, p) for p in re.findall(r"\([^()]*\)", s)] + [(loose, s)]:
            N, M = [n for k, n in loci.said(q) if k == "L"], SIZE.findall(q)
            if len(N) == len(M) == 1:
                o.setdefault(N[0], tuple(map(float, M[0])))
    return {**loose, **near}


def sizes(texts, P, T, least=1.5):
    """כמה מקומות מקבלים בדו"ח גם מספר וגם מידות, וכמה מהם כתובים גם על התוכנית. rooms: שתי המידות לפחות least
    מטרים. texts: כל הדו"חות. P ו-T: כמו ב-crossed."""
    room = lambda S: {n for n, v in S.items() if min(v) >= least}
    A, on = [sized(t) for t in texts], [{l["num"] for l in L if l["kind"] in ("L", "")} for _, L in P]
    B = [sized(T[r]) for r, _ in P]
    return dict(
        reports=len(A),
        places=sum(map(len, A)),
        rooms=sum(len(room(S)) for S in A),
        reports_with_rooms=sum(bool(room(S)) for S in A),
        plans=len(P),
        on_plan=sum(len(set(S) & o) for S, o in zip(B, on)),
        rooms_on_plan=sum(len(room(S) & o) for S, o in zip(B, on)),
    )


def approved():
    """(P, T) של crossed, מהאתרים שהיישום בנה מהדו"חות המאושרים."""
    O = Path(os.environ.get("RECON_SITES") or R.parent / "data/restricted/app_sites")
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    P, T = [], {}
    for D in sorted(O.glob("iaa_*")):
        r = load(D / "about.json")["title"].split("_fig")[0]
        P.append((r, load(D / "plan.json").get("loci") or [] if (D / "plan.json").exists() else []))
        T[r] = (D / "report_1.txt").read_text(encoding="utf-8")
    return P, T


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--go", action="store_true")
    a.add_argument("--real", action="store_true")
    a.add_argument("--sizes", action="store_true")
    a.add_argument("--real2", action="store_true")
    a.add_argument("--go2", action="store_true")
    a.add_argument("--n", type=int, default=N)
    a.add_argument("--out", default=str(R / "results/loci"))
    a = a.parse_args()
    O = Path(a.out)
    O.mkdir(parents=True, exist_ok=True)
    save = lambda n, s: (O / n).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.real:
        s = dict(what='מספרים משותפים לתוכנית ולדו"ח, הדו"חות המאושרים, ספירות בלבד', **crossed(*approved()))
        save("apart_real.json", s)
        print(json.dumps(s, ensure_ascii=False))
    if a.sizes:
        texts = [p.read_text(encoding="utf-8") for p in (R.parent / "data/restricted/approved/texts").glob("*.txt")]
        s = dict(
            what='מקומות שהדו"ח נותן להם גם מספר וגם מידות, הדו"חות המאושרים, ספירות בלבד',
            **sizes(texts, *approved()),
        )
        save("sizes.json", s)
        print(json.dumps(s, ensure_ascii=False))
    if a.real2:
        s = dict(what='שורות של מועמדים לטעות, הדו"חות המאושרים כמו שהם, ספירות בלבד', **burden(*approved()))
        save("apart_real_2.json", s)
        print(json.dumps(s, ensure_ascii=False))
    for second in [False] * a.go + [True] * a.go2:
        seed, C, t = SEED2 if second else SEED, [], time.time()
        for i in range(a.n):
            C.append(case(i, seed, second))
            print(i + 1, C[-1], f"{time.time() - t:.0f}s", flush=True)
        s = dict(
            what='טעויות בספרה שנשתלו בדו"חות של תוכניות מלאכותיות',
            plans=len(C),
            first_seed=seed,
            **summary(C, names=("X-6", "X-7") if second else ("X-1", "X-2")),
            seconds=round(time.time() - t),
            cases=C,
        )
        save("apart_2.json" if second else "apart.json", s)
        print({k: v for k, v in s.items() if k != "cases"})
    if not (a.go or a.real or a.sizes or a.real2 or a.go2):
        print('--go: חלק 1, דורש את מודל השפה המקומי. --real: חלק 2, הדו"חות המאושרים. --sizes: ספירת המידות.')
        print("--real2 ואז --go2: הסבב השני.")


if __name__ == "__main__":
    main()

"""מספרים שכתובים לאורך קיר, ברבע סיבוב: results/loci/criteria_along.md ו-criteria_along_2.md. דורש את מודל השפה
המקומי.

python src/along_test.py --go      24 תוכניות מלאכותיות שבהן המספר של כל קיר שעומד כתוב לאורכו
python src/along_test.py --go2     הסבב השני: מספרים עוקבים, הדו"ח מאשר כל מספר, וכל מספר נשאר פעם אחת
python src/along_test.py --real2   הדו"חות המאושרים, ספירות בלבד
"""

import argparse, json, os, time
from pathlib import Path
import numpy as np
import apart_test as at2, loci, loci_test as lt

R = Path(__file__).resolve().parents[1]
N, SEED, SEED2 = 24, 9600, 9700
KEEP = R.parent / "data/restricted/along_2"  # מה שנקרא מהתוכניות האמיתיות. לא ב-git
SURE, LOW, WORTH, CHANCE = 0.95, 0.9, 0.5, 0.1  # criteria_along_2.md


def at(l, t, pad=3):
    """האם המספר l הוא המספר t שכתוב על התוכנית: אותו שם, והמרכז שלו בתוך התיבה של t."""
    x, y = (l["box"][0] + l["box"][2]) / 2, (l["box"][1] + l["box"][3]) / 2
    a, b, c, d = t["box"]
    return (l["kind"] or "") + l["num"] == t["text"] and a - pad <= x <= c + pad and b - pad <= y <= d + pad


def score(first, more, truth, on, bar, g, text):
    """first: מה שנקרא בקריאה הראשונה. more: מה שהקריאה לאורך קיר הוסיפה. truth: מה שכתוב, ו-turn כשהוא מסובב."""
    import plan_text as pt

    aside = [t for t in truth if "turn" in t]
    judge = lambda L: lt.judge(loci.joined(lt.put(L, bar, g), [text]), truth, on, g.shape[::-1])
    return dict(
        labels=len(truth),
        along=len(aside),
        along_found=sum(any(at(l, t) for l in more) for t in aside),
        added=len(more),
        false=sum(not any(at(l, t) for t in aside) for l in more),
        first=judge(first),
        both=judge(pt.single(first + more)),
    )


def case(i):
    import plan_text as pt

    style, truth, g, bar = lt.drawn(SEED, i, along=True)
    B = pt.find_text_boxes(g)
    text, on = lt.report([q["text"] for q in truth], SEED + i, "he" if i % 2 else "en")
    first = pt.found(B, pt.read_boxes(g, B) if B else [])
    t = time.time()
    more = pt.single(pt.aside(g, first))
    return dict(style=style, **score(first, more, truth, on, bar, g, text), seconds=round(time.time() - t))


def summary(C, n=4000):
    """השיעורים של lt.summary לפני הקריאה לאורך קיר ואחריה, וכמה מהמספרים שכתובים לאורך קיר נמצאו. רווח של 90%
    בדגימה חוזרת של תוכניות שלמות."""
    o = {k: {q: v for q, v in lt.summary([c[k] for c in C]).items() if q != "criteria"} for k in ("first", "both")}
    a = np.array([[c["along_found"], c["along"]] for c in C], float)
    s = a[np.random.default_rng(0).integers(len(a), size=(n, len(a)))].sum(1)
    q = np.quantile(s[:, 0] / np.maximum(s[:, 1], 1), [0.05, 0.95])
    found = dict(
        share=round(float(a[:, 0].sum() / max(a[:, 1].sum(), 1)), 4),
        range=[round(float(v), 4) for v in q],
        of=int(a[:, 1].sum()),
    )
    false = round(sum(c["false"] for c in C) / len(C), 3)
    r = o["both"]["right"]
    return dict(
        o,
        along=found,
        false_per_plan=false,
        criteria={
            "A-1": bool(r["share"] >= 0.95 and r["low"] >= 0.9),
            "A-2": bool(found["share"] >= 0.7),
            "A-3": bool(false <= 0.25),
        },
    )


def score2(first, C, truth, on, bar, g, text):
    """הסבב השני. C: המועמדים (plan_text.aside). מתקבל מי שהדו"ח מאשר (loci.confirmed). once: הקריאה הראשונה, כל
    מספר פעם אחת (plan_text.once). both: גם עם מי שהתקבל."""
    import plan_text as pt

    more, once = loci.confirmed(C, first, [text]), pt.once(first)
    side = [t for t in truth if "turn" in t]
    judge = lambda L: lt.judge(loci.joined(lt.put(L, bar, g), [text]), truth, on, g.shape[::-1])
    return dict(
        labels=len(truth),
        along=len(side),
        asked=sum(t["text"] in on for t in side),
        found=sum(any(at(l, t) for l in more) for t in side if t["text"] in on),
        candidates=len(C),
        added=len(more),
        right=sum(any(at(l, t) for t in side) for l in more),
        first=judge(first),
        once=judge(once),
        both=judge(once + more),
    )


def case2(i):
    """אותה תוכנית פעמיים: כשמספרי הקירות כתובים לאורכם, וכשכל המספרים כתובים ישר (straight)."""
    import plan_text as pt

    o = []
    for along in (False, True):
        style, truth, g, bar = lt.drawn(SEED2, i, along=along, serial=True)
        text, on = lt.report([q["text"] for q in truth], SEED2 + i, "he" if i % 2 else "en", serial=True)
        first, t = pt.plan_labels(g), time.time()
        o.append(score2(first, pt.aside(g, first) if along else [], truth, on, bar, g, text))
    return dict(style=style, **o[1], seconds=round(time.time() - t), straight={k: o[0][k] for k in ("first", "once")})


def summary2(C, n=4000):
    """right: כמה מהמספרים שנוספו נכונים. found: כמה ממה שכתוב לאורך קיר ומוזכר בדו"ח נמצא. first, once ו-both: כל
    החיבורים, כמו ב-score2. straight: אותן תוכניות כשכל המספרים כתובים ישר."""
    a = np.array([[c[k] for k in ("right", "added", "found", "asked")] for c in C], float)
    s = a[np.random.default_rng(0).integers(len(a), size=(n, len(a)))].sum(1)
    q = lambda i, j: dict(
        share=round(float(a[:, i].sum() / max(a[:, j].sum(), 1)), 4),
        low=round(float(np.quantile(s[:, i] / np.maximum(s[:, j], 1), 0.05)), 4),
        of=int(a[:, j].sum()),
    )
    r, f = q(0, 1), q(2, 3)
    rate = lambda D: {k: v for k, v in lt.summary(D).items() if k != "criteria"}
    sure = lambda p: bool(p["share"] >= SURE and p["low"] >= LOW)
    places = lambda k: sum(c[k]["found"] + c["straight"][k]["found"] for c in C)
    line = {k: rate([c["straight"][k] for c in C]) for k in ("first", "once")}
    return dict(
        {k: rate([c[k] for c in C]) for k in ("first", "once", "both")},
        right=r,
        found=f,
        straight=line,
        places=dict(first=places("first"), once=places("once")),
        criteria={
            "B-1": sure(r),
            "B-2": bool(f["share"] >= WORTH),
            "B-4": sure(line["once"]["right"]),
            "B-5": places("once") >= places("first"),
        },
    )


def real2(S, T):
    """כמה מספרים לאורך קיר הדו"ח של אותה חפירה מאשר, וכמה היה מאשר בממוצע דו"ח של חפירה אחרת. רק ספירות.
    S: [(הדו"ח, הקריאה הראשונה, המועמדים)]. T: {הדו"ח: הטקסט שלו}."""
    own = [len(loci.confirmed(C, L, [T[r]])) for r, L, C in S]
    far = sum(float(np.mean([len(loci.confirmed(C, L, [t])) for x, t in T.items() if x != r])) for r, L, C in S)
    return dict(
        plans=len(S),
        reports=len(T),
        candidates=sum(len(C) for _, _, C in S),
        confirmed=sum(own),
        plans_with=sum(v > 0 for v in own),
        by_another_report=round(far, 2),
        criteria={"B-3": bool(sum(own) > 0 and far <= CHANCE * sum(own))},
    )


def approved():
    """S של real2, מהאתרים שהיישום בנה. מה שכבר נקרא נשמר מחוץ ל-git, כדי שהרצה שנעצרה תמשיך."""
    import from_plan as fp, plan_text as pt

    O = Path(os.environ.get("RECON_SITES") or R.parent / "data/restricted/app_sites")
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))
    KEEP.mkdir(parents=True, exist_ok=True)
    o = []
    for i, D in enumerate(sorted(O.glob("iaa_*")), 1):
        L, f, t = load(D / "plan_read.json")["labels"], KEEP / f"{D.name}.json", time.time()
        if not f.exists():
            C = pt.aside(fp.gray(D / "plan_image.png"), L)
            f.write_text(json.dumps(C, ensure_ascii=False), encoding="utf-8")
            print(i, f"{time.time() - t:.0f}s", flush=True)
        o.append((load(D / "about.json")["title"].split("_fig")[0], L, load(f)))
    return o


def main():
    a = argparse.ArgumentParser()
    for k in ("--go", "--go2", "--real2"):
        a.add_argument(k, action="store_true")
    a.add_argument("--n", type=int, default=N)
    a.add_argument("--out", default=str(R / "results/loci"))
    a = a.parse_args()

    def save(name, what, **k):
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / name).write_text(
            json.dumps(dict(what=what, **k), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print({q: v for q, v in k.items() if q != "cases"})

    def run(one):
        C, t = [], time.time()
        for i in range(a.n):
            C.append(one(i))
            print(i + 1, C[-1], f"{time.time() - t:.0f}s", flush=True)
        return dict(plans=len(C), seconds=round(time.time() - t), cases=C)

    if a.go:
        q = run(case)
        save("along.json", "מספרים שכתובים לאורך קיר, תוכניות מלאכותיות", first_seed=SEED, **summary(q["cases"]), **q)
    if a.go2:
        q = run(case2)
        save(
            "along_2.json",
            'מספרים שכתובים לאורך קיר ושהדו"ח מאשר, תוכניות מלאכותיות עם מספרים עוקבים',
            first_seed=SEED2,
            **summary2(q["cases"]),
            **q,
        )
    if a.real2:
        save(
            "along_2_real.json",
            'מספרים שכתובים לאורך קיר ושהדו"ח מאשר. התוכניות של הדו"חות המאושרים, ספירות בלבד',
            **real2(approved(), at2.approved()[1]),
        )
    if not (a.go or a.go2 or a.real2):
        print("--go, --go2, --real2: כל אחד מהם דורש את מודל השפה המקומי.")


if __name__ == "__main__":
    main()

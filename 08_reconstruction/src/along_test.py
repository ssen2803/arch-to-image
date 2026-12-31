"""מספרים שכתובים לאורך קיר, ברבע סיבוב: results/loci/criteria_along.md. דורש את מודל השפה המקומי.

python src/along_test.py --go      24 תוכניות מלאכותיות שבהן המספר של כל קיר שעומד כתוב לאורכו
"""

import argparse, json, time
from pathlib import Path
import numpy as np
import loci, loci_test as lt

R = Path(__file__).resolve().parents[1]
N, SEED = 24, 9600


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
    more = pt.aside(g, first)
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


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--go", action="store_true")
    a.add_argument("--n", type=int, default=N)
    a.add_argument("--out", default=str(R / "results/loci/along.json"))
    a = a.parse_args()
    if not a.go:
        print("--go מריץ את המבחן. הוא דורש את מודל השפה המקומי.")
        return
    C, t = [], time.time()
    for i in range(a.n):
        C.append(case(i))
        print(i + 1, C[-1], f"{time.time() - t:.0f}s", flush=True)
    s = dict(
        what="מספרים שכתובים לאורך קיר, תוכניות מלאכותיות",
        plans=len(C),
        first_seed=SEED,
        **summary(C),
        seconds=round(time.time() - t),
        cases=C,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in s.items() if k != "cases"})


if __name__ == "__main__":
    main()

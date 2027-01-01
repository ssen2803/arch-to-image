"""כמה מהחיבורים בין מספר בדו"ח למספר על התוכנית נכונים. הקריטריונים: results/loci/criteria.md.

התוכניות מלאכותיות (המחולל של שלב 07), ולכן ידוע איפה כתוב כל מספר. הקריאה היא זו של היישום, במודל השפה המקומי.
הדו"ח של כל תוכנית מזכיר חצי מהמספרים שעליה, ועוד אותה כמות של מספרים שאינם עליה.
    python src/loci_test.py --go
"""

import argparse, json, random, tempfile, time
from pathlib import Path
import numpy as np
import from_plan as fp, loci

R = Path(__file__).resolve().parents[1]
N, SEED = 24, 9200
SAYS = dict(
    en=dict(
        L=(
            "Locus {} was a floor of beaten earth.",
            "The fill above the floor (L{}) contained pottery.",
            "An oven stood in L{}.",
            "Loci {} and {} were pits.",
        ),
        W=("W{} was built of fieldstones.", "Wall {} was preserved two courses high.", "Walls {} and {} were bonded."),
    ),
    he=dict(
        L=(
            "לוקוס {} היה רצפה של עפר כבוש.",
            "במילוי שמעל הרצפה (L{}) נמצאו חרסים.",
            "תנור עמד בל' {}.",
            "לוקוסים {} ו-{} היו בורות.",
        ),
        W=("W{} נבנה מאבני גוויל.", "קיר {} נשתמר לגובה שני נדבכים.", "קירות {} ו-{} נבנו יחד."),
    ),
)


def report(names, seed, lang, serial=False):
    """(הדו"ח, המספרים שבו שנמצאים על התוכנית). names: מה שכתוב על התוכנית, כמו 'L105'. חצי מהמספרים שהדו"ח מזכיר
    לא נמצאים עליה. serial: כמו בחפירה אמיתית הם קרובים למספרים שכן נמצאים, ולא אקראיים."""
    r = random.Random(seed)
    names = sorted(set(names))
    on = r.sample(names, (len(names) + 1) // 2)
    off = set()
    for n in on:
        q = n
        while q in names or q in off:
            q = n[0] + str(
                max(10, int(n[1:]) + r.randint(-25, 25))
                if serial
                else r.randrange(10 ** (len(n) - 2), 10 ** (len(n) - 1))
            )
        off.add(q)
    return write(on + sorted(off), r, lang), on


def write(names, r, lang):
    """דו"ח קצר שמזכיר את כל המספרים ב-names. r: random.Random."""
    o = []
    for k in "LW":
        q = [n[1:] for n in names if n[0] == k]
        r.shuffle(q)
        while q:
            s = r.choice(SAYS[lang][k][:-1] if len(q) < 2 else SAYS[lang][k])
            o.append(s.format(*(q.pop() for _ in range(s.count("{}")))))
    r.shuffle(o)
    return " ".join(o)


def judge(J, truth, on, size, pad=3):
    """כמה מהמקומות שחוברו נכונים, וכמה מהמקומות שאפשר היה לחבר נמצאו. truth: [{text, box}]. size: רוחב התמונה
    וגובהה."""
    hit = lambda n, x, y: next(
        (
            i
            for i, t in enumerate(truth)
            if t["text"] == n
            and t["box"][0] - pad <= x * size[0] <= t["box"][2] + pad
            and t["box"][1] - pad <= y * size[1] <= t["box"][3] + pad
        ),
        None,
    )
    H = [hit(j["name"], *p) for j in J for p in j["at"]]
    return dict(
        joined=len(H),
        right=sum(h is not None for h in H),
        possible=sum(t["text"] in on for t in truth),
        found=len({h for h in H if h is not None and truth[h]["text"] in on}),
    )


def drawn(seed, i, along=False, serial=False):
    """תוכנית מלאכותית: (הסגנון, מה שכתוב עליה, התמונה באפור, סרגל קנה המידה). along: מספרים לאורך קירות. serial:
    מספרים עוקבים."""
    import synth_plans as sp

    style = sp.ALL_STYLES2[i % len(sp.ALL_STYLES2)]
    p = sp.make_plan(seed + i, style=style, realism=True, along=along, serial=serial)
    g = np.asarray(p.image.convert("L"))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.png"
        p.image.save(f)
        B = fp.bars(f)
    return style, p.meta["labels"], g, [B[0].x0, B[0].x1, B[0].y0, B[0].y1] if B else None


def put(L, bar, g):
    """המספרים שנקראו כמו ב-plan.json: המקום הוא חלק מרוחב התמונה ומגובהה, ובלי מה שכתוב ליד הסרגל."""
    H, W = g.shape
    return [
        dict(
            kind=l["kind"] or "",
            num=l["num"],
            x=(l["box"][0] + l["box"][2]) / 2 / W,
            y=(l["box"][1] + l["box"][3]) / 2 / H,
        )
        for l in L
        if not fp.on_scale(l, bar)
    ]


def read(seed, i):
    """תוכנית מלאכותית: (הסגנון, מה שכתוב עליה, רוחב וגובה, מה שנקרא ממנה בקריאה הראשונה)."""
    import plan_text as pt

    style, truth, g, bar = drawn(seed, i)
    return style, truth, g.shape[::-1], put(pt.plan_labels(g), bar, g)


def case(i):
    style, truth, size, L = read(SEED, i)
    t, on = report([q["text"] for q in truth], SEED + i, "he" if i % 2 else "en")
    return dict(style=style, labels=len(truth), read=len(L), **judge(loci.joined(L, [t]), truth, on, size))


def summary(C, n=4000):
    """השיעורים, ורווח של 90% בדגימה חוזרת של תוכניות שלמות."""
    a = np.array([[c[k] for k in ("right", "joined", "found", "possible")] for c in C], float)
    s = a[np.random.default_rng(0).integers(len(a), size=(n, len(a)))].sum(1)
    q = lambda i, j: dict(
        share=round(float(a[:, i].sum() / max(1, a[:, j].sum())), 4),
        low=round(float(np.quantile(s[:, i] / np.maximum(s[:, j], 1), 0.05)), 4),
        of=int(a[:, j].sum()),
    )
    p, f = q(0, 1), q(2, 3)
    return dict(
        right=p, found=f, criteria={"N-1": bool(p["share"] >= 0.95 and p["low"] >= 0.9), "N-2": bool(f["share"] >= 0.7)}
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--go", action="store_true")
    a.add_argument("--n", type=int, default=N)
    a.add_argument("--out", default=str(R / "results/loci/test.json"))
    a = a.parse_args()
    if not a.go:
        print("--go מריץ את המבחן. הוא דורש את מודל השפה המקומי.")
        return
    C, t = [], time.time()
    for i in range(a.n):
        C.append(case(i))
        print(i + 1, C[-1], f"{time.time() - t:.0f}s", flush=True)
    s = dict(
        what='חיבור מספרים בין דו"ח לתוכנית, תוכניות מלאכותיות',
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

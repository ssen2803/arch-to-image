"""מבנים אמיתיים שגדולים מהרשת של המודל (יותר מ-29.5 מ' ועד 60 מ'). הקריטריונים נרשמו מראש: results/big/criteria.md

  python src/big_test.py dev NAME          בחירת המרווח בין הריבועים, על מבני הפיתוח -> results/big/choice.json
  python src/big_test.py run NAME [...]    המבחן. NAME: שם המשקולות ב-06_layout_prior/runs
  python src/big_test.py score
הקלט כמו ביישום: ידוע רק איפה נמצאו קירות. הציון: F1 של קווי הקיר בכל מקום חוץ מהקירות שנמצאו.
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
O = R / "results/big"
X = R.parent / "data/external"
K = 8
KINDS = ("window", "hole", "squares")
LOW, HIGH = 118, 240
SETS = dict(
    dev=[("period_sources/geometry/pompeii_mau.npz", None), ("period_sources/geometry/syria.npz", None)],
    test=[
        ("butler_ummeljimal/geometry", None),
        ("period_sources/geometry/jordan_cairo.npz", ("mutrab", "fityan", "bshir", "walid", "manahir")),
    ],
)


def plans(what):
    """[(שם, קירות)] של כל המבנים בגודל המתאים. בתיקייה של באטלר: מה שעומד ומה שהמקור השלים. בקובץ אחד לכל
    המבנים: השכבה הראשונה היא הקירות, והשנייה היא השטח הבנוי ולא קיר."""
    o = []
    for p, only in SETS[what]:
        p = X / p
        A = (
            {f.stem: (lambda z: z["standing"] | z["restored"])(np.load(f)) for f in sorted(p.glob("*.npz"))}
            if p.is_dir()
            else {k: v[0] for k, v in np.load(p).items()}
        )
        for k, w in A.items():
            y, x = np.where(w)
            w = w[y.min() : y.max() + 1, x.min() : x.max() + 1]
            if (only is None or k in only) and LOW < max(w.shape) <= HIGH:
                o.append((k, w))
    return o


def shape(w):
    return ni.binary_fill_holes(ni.binary_closing(np.pad(w, 12), np.ones((9, 9))))[12:-12, 12:-12] | w


def dig(w, kind, r):
    """אותם שלושה סוגי חפירה של dig_masks.py, ברשת בכל גודל. נחשפים 30% עד 65% מהקירות. מחזיר את הקירות שנמצאו."""
    full = shape(w)
    Y, X_ = np.mgrid[: w.shape[0], : w.shape[1]]
    f = r.uniform(0.3, 0.65)

    def box(f):
        ys, xs = np.where(full)
        t = r.uniform(0, np.pi)
        k = r.integers(len(ys))
        u, v = (X_ - xs[k]) * np.cos(t) + (Y - ys[k]) * np.sin(t), -(X_ - xs[k]) * np.sin(t) + (Y - ys[k]) * np.cos(t)
        d = np.maximum(np.abs(u) * r.uniform(0.6, 1.6), np.abs(v))
        return d <= np.quantile(d[w], f)

    if kind == "window":
        return w & box(f)
    if kind == "hole":
        return w & ~box(1 - f)
    a, b = r.integers(20, size=2)
    i, j = (Y + a) // 20, (X_ + b) // 20
    keep = np.ones_like(w) if r.random() < 0.5 else ((Y + a) % 20 >= 4) & ((X_ + b) % 20 >= 4)
    Q = sorted(set(zip(i[full].tolist(), j[full].tolist())))
    size = np.array([(w & keep & (i == p) & (j == q)).sum() for p, q in Q])
    o = [int(r.integers(len(Q)))]
    Q = np.array(Q)
    while size[o].sum() < f * w.sum() and len(o) < len(Q):
        c = [n for n in range(len(Q)) if n not in o]
        d = np.abs(Q[c][:, None] - Q[o][None]).sum(-1).min(1)
        p = np.exp(-1.5 * d)
        o.append(int(r.choice(c, p=p / p.sum())))
    return w & keep & np.any([(i == p) & (j == q) for p, q in Q[o]], 0)


def cases(what):
    """[(שם, סוג, אמת, מה שנמצא)], כל אחד במרכז רשת שיש בה שמונה מטרים פנויים מכל צד."""
    o = []
    for i, (n, w) in enumerate(plans(what)):
        N = int(np.ceil((max(w.shape) + 64) / 16) * 16)
        at = [(N - s) // 2 for s in w.shape]
        g = lambda a: np.pad(a, [(p, N - p - s) for p, s in zip(at, a.shape)])
        for j, k in enumerate(KINDS):
            v = dig(w, k, np.random.default_rng([83, what == "test", i, j]))
            o.append((n, k, g(w), g(v)))
    return o


def fill(m, v, k, seed, stride=None):
    """k השלמות של המודל. stride: ריבועים חופפים; None: כל הרשת בבת אחת."""
    import sketch
    from mosaic import Mosaic

    C = np.repeat(np.stack([v, v])[None], k, 0)
    return sketch.fill(
        m if stride is None else Mosaic(m, tile=getattr(m, "side", 128), stride=stride),
        C,
        np.zeros((k, 22, 8), np.float32),
        [seed + 1000 * j for j in range(k)],
        1.0,
        8,
    )


def grade(P, w, v):
    import lines

    f = [(lines.f1(p | v, w, ~v) or [np.nan])[0] for p in P]
    return float(np.nanmean(f))


def closed(p, v):
    """האם ההצעה היא מבנה שאפשר לקרות: אזור סגור אחד גדול ובו לפחות חלל אחד."""
    from from_report import clean
    import scene

    q = clean(p, v)
    return bool(q is not None and scene.rooms(q[0] | v, q[1] | v).max() > 0 and (q[1] | v).sum() > 1.5 * v.sum())


def arm(name, Q, m=None, stride=None, k=K):
    """מחזיר לכל מקרה: ציון ממוצע, חלק ההצעות שהן מבנה סגור, ומה ההסכמה (כמה מההצעות אומרות קיר, וכמה מהתאים
    האלה נכונים)."""
    o = []
    for i, (n, kind, w, v) in enumerate(Q):
        if name == "extend":
            from real_dig import extend

            P = extend(np.stack([v, v]), 24, 8)[None]
            o.append(dict(f1=grade(P, w, v), closed=None))
            continue
        D = fill(m, v, k, 500 + i, stride)
        near = ni.binary_dilation(w, iterations=2)
        A = D[:, 0].mean(0)
        s = (A >= 7 / 8) & ~ni.binary_dilation(v, iterations=2)
        o.append(
            dict(
                f1=grade(D[:, 0], w, v),
                closed=float(np.mean([closed(d, v) for d in D])),
                sure=int(s.sum()),
                right=int((s & near).sum()),
            )
        )
    return o


def table(o, Q):
    f = np.array([q["f1"] for q in o])
    return dict(
        all=round(float(np.nanmean(f)), 3), **{k: round(float(np.nanmean(f[[q[1] == k for q in Q]])), 3) for k in KINDS}
    )


def boot(a, b, Q, n=4000):
    """הפרש ממוצע ורווח של 90%, בדגימה חוזרת של מבנים שלמים."""
    d = np.array([x["f1"] - y["f1"] for x, y in zip(a, b)])
    names = np.array([q[0] for q in Q])
    u = np.unique(names)
    g = np.array([np.nanmean(d[names == k]) for k in u])
    r = np.random.default_rng(0)
    s = [g[r.integers(len(g), size=len(g))].mean() for _ in range(n)]
    return [round(float(v), 3) for v in (g.mean(), *np.quantile(s, [0.05, 0.95]))]


def load(name):
    """המודל, ובו צלע הריבוע שלו. המודל של היישום רץ בריבועים של היישום (from_plan.SIDE), וכל מודל אחר
    בריבועים של 32 מ'."""
    import from_plan as fp, from_report as fr, mean_start

    side = fp.SIDE if name == fr.WEIGHTS.replace(".pt", "") else 128
    m = mean_start.load(name, side)
    m.side = side
    return m


def dev(name):
    Q = cases("dev")
    m = load(name)
    T = {}
    print(len({q[0] for q in Q}), "buildings", flush=True)
    T["extend"] = table(arm("extend", Q), Q)
    print("extend", T["extend"], flush=True)
    for s in (None, 64, 48, 32):
        t = time.time()
        T[str(s)] = table(arm("model", Q, m, s, 4), Q)
        print(s, T[str(s)], f"{time.time() - t:.0f}s", flush=True)
    best = max(T[str(s)]["all"] for s in (64, 48, 32))
    c = next(s for s in (64, 48, 32) if T[str(s)]["all"] >= best - 0.005)
    (O / "choice.json").write_text(json.dumps(dict(model=name, stride=c, dev=T), indent=1))
    print("CHOICE", c)


def run(*names):
    Q = cases("test")
    c = json.loads((O / "choice.json").read_text())
    f = O / "results.json"
    D = json.loads(f.read_text()) if f.exists() else {}
    D["cases"] = [[q[0], q[1], list(q[2].shape)] for q in Q]
    if "extend" not in D:
        D["extend"] = arm("extend", Q)
    for n in names:
        m = load(n)
        for tag, s in (("mosaic", c["stride"]), ("whole", None)):
            t = time.time()
            D[f"{tag}:{n}"] = arm(tag, Q, m, s)
            print(tag, n, table(D[f"{tag}:{n}"], Q), f"{time.time() - t:.0f}s", flush=True)
            f.write_text(json.dumps(D))


def score():
    D = json.loads((O / "results.json").read_text())
    Q = [tuple(c) for c in D["cases"]]
    S = {}
    for k in [k for k in D if k.startswith("mosaic:")]:
        w = k.replace("mosaic", "whole")
        a = D[k]
        e, h = boot(a, D["extend"], Q), boot(a, D[w], Q)
        c = float(np.mean([q["closed"] for q in a]))
        n = sum(q["sure"] for q in a)
        p = sum(q["right"] for q in a) / max(1, n)
        S[k] = dict(
            buildings=len({q[0] for q in Q}),
            cases=len(Q),
            table={"mosaic": table(a, Q), "whole": table(D[w], Q), "extend": table(D["extend"], Q)},
            minus_extend=e,
            minus_whole=h,
            closed=round(c, 3),
            sure_m2=round(n / 16, 1),
            sure_right=round(p, 3),
            B1=e[0] >= 0.03 and e[1] > 0,
            B2=h[0] >= 0.03 and h[1] > 0,
            B3=e[1] > -0.02 and c >= 0.9,
            B4=p >= 0.7,
        )
        print(k, json.dumps(S[k], indent=1))
    (O / "summary.json").write_text(json.dumps(S, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    O.mkdir(parents=True, exist_ok=True)
    import speed

    speed.fast()
    dict(dev=dev, run=run, score=score)[a[0]](*a[1:])

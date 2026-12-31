"""איך מניחים חפירה ברשת של המודל, ומה מספרים לו שכבר נחפר. על מבני הפיתוח האמיתיים, בלי עובדות. התוצאה בוחרת
את הכללים של היישום.

  python src/place_test.py canvas facts_v2_s0 [N ...]
      גודל הרשת סביב החלק שנחפר (128 = 32 מ'). tiles192: רשת של 192, והמודל רץ עליה בריבועים חופפים של 128
  python src/place_test.py known facts_v2_s0 [כלל ...]
      איזה שטח נחשב "נחפר ואין בו קיר", כשהתוכנית מראה רק קירות
  python src/place_test.py pick facts_v2_s0 [כלל ...]
      אותה שאלה בכל השרשרת של היישום: עובדות מהטקסט, 8 מקומות, והציון של ההצעה שמוצגת ראשונה
  python src/place_test.py trust facts_v2_s0 כלל
      כמה פעמים קיר מוצע נמצא שם באמת, לפי ההסכמה בין ההצעות והמרחק ממה שנמצא (sure.py). היישום קורא את התוצאה
      (trust.json)
  python src/place_test.py sure facts_v2_s0 כלל
      האם זה נכון גם על 50 מבני המבחן. קריטריונים: results/place/criteria_sure.md
  python src/place_test.py real facts_v2_s0 כלל
      אותו אחוז על תוכניות של חפירות אמיתיות, ממוצעים בלבד, בלי סף. התוכניות האלה לא במאגר
  python src/place_test.py line facts_v2_s0 כלל
      שני האחוזים האלה כשהמשתמש הקיף את השטח שנחפר, בלי סף. גם כאן צריך את התוכניות שלא במאגר
  python src/place_test.py bare facts_v2_s0 כלל
      האחוז על מבני המבחן כשאין שום עובדה מהדו"ח, בלי סף
  python src/place_test.py unaided facts_v2_s0 כלל
      כיול נפרד למצב הזה, והמבחן שלו. קריטריונים: results/place/criteria_bare.md
  python src/place_test.py unaided_real facts_v2_s0 כלל
      הכיול הזה על התוכניות של חפירות אמיתיות, בלי סף. התוכניות לא במאגר
הציון: F1 של קווי הקיר, בכל מקום חוץ מהקירות שנמצאו. לכן גם קיר שהומצא בתוך השטח שנחפר נחשב טעות.
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import from_plan as fp

O = R / "results/place"
B = 320
K = 3


def disk(r):
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r + r


def shut(w, r):
    """סגירה: כל מה שנמצא בין קירות שהמרחק ביניהם קטן מ-2r."""
    p = r + 2
    return ni.binary_erosion(ni.binary_dilation(np.pad(w, p), disk(r)), disk(r), border_value=1)[p:-p, p:-p] | w


def rooms(w):
    return ni.binary_fill_holes(ni.binary_closing(np.pad(w, 8), iterations=3)[8:-8, 8:-8]) | w


RULES = {
    "true": lambda w, k: k | w,
    "hull": lambda w, k: fp.hull_of(w),
    "walls": lambda w, k: w.copy(),
    "near1": lambda w, k: ni.distance_transform_edt(~w) <= 4,
    "near2": lambda w, k: ni.distance_transform_edt(~w) <= 8,
    "shut1.5": lambda w, k: shut(w, 6),
    "shut2.5": lambda w, k: shut(w, 10),
    "shut3.5": lambda w, k: shut(w, 14),
    "rooms": lambda w, k: rooms(w) | shut(w, 6),
    "closed": lambda w, k: w | fp.closed(w),
}


def cases():
    import dev_dig as V

    return V.cases({k: v for k, v in V.sets().items() if k != "synthetic"})


def run(m, Q, N, rule, spots=False):
    """מחזיר לכל מקרה את ממוצע הציונים של K דגימות."""
    import lines, train_period as tp
    from facts_model import Bound

    tp.N = N
    E = np.full((len(Q), K), np.nan)
    Z = np.zeros((len(Q), 22, 8), np.float32)
    r = np.random.default_rng(5)
    o = (B - 128) // 2
    big = lambda a, d=(0, 0): fp.put(a, o + d[0], o + d[1], B)
    for j in range(K):
        C = np.zeros((len(Q), 2, N, N), bool)
        sh = []
        for i, q in enumerate(Q):
            w = q[2][0]
            k = RULES[rule](w, q[2][1]) | w
            y, x = np.where(k)
            d = (N // 2 - (y.min() + y.max() + 1) // 2, N // 2 - (x.min() + x.max() + 1) // 2)
            if spots:
                s = fp.spots((np.ptp(y) + 1, np.ptp(x) + 1), None, K, r)[j]
                d = (s[0] - y.min(), s[1] - x.min())
            sh.append(d)
            C[i] = np.stack([fp.put(w, *d, N), fp.put(k, *d, N)])
        P = tp.sample(Bound(m, Z, 1, 50, 9), C, 1, 77 + j, 50, 9)[:, 0, 0]
        for i, q in enumerate(Q):
            f = lines.f1(big(P[i], (-sh[i][0], -sh[i][1])) | big(q[2][0]), big(q[3][0]), ~big(q[2][0]))
            E[i, j] = f[0] if f else np.nan
    return np.nanmean(E, 1)


def known(rule, q, i):
    """מה מוכרז כנחפר במקרה אחד. floors: הקירות, וסביב תוויות של רצפה, כשארבע מכל חמש תוויות נקראו. both: גם
    חדרים סגורים. q[6], אם יש: השטח שהמשתמש הקיף."""
    w, k = q[2]
    if len(q) > 6:
        return known(rule, q[:6], i) | q[6]
    if rule == "both":
        return known("floors", q, i) | fp.closed(w)  # תוויות של רצפה, וגם חדרים שכל הקירות שלהם נמצאו
    if rule != "floors":
        return RULES[rule](w, k) | w
    from plan_dev import tags

    L, n = ni.label(q[3][1] & ~q[3][0])
    P = [p for p in ((L == j) & k for j in range(1, n + 1)) if p.sum() >= 20]
    return w | fp.floors(w, tags(P, np.random.default_rng([21, i])), 1 / fp.RES)


def pick(m, Q, rule, n=8):
    """מחזיר לכל מקרה (הציון של ההצעה הראשונה, הציון הממוצע של כל ההצעות)."""
    import lines

    a = (B - 128) // 2
    o = []
    for i, q in enumerate(Q):
        w = q[2][0]
        k = known(rule, q, i)
        y, x = np.where(k)
        y0, x0 = y.min(), x.min()
        b = np.s_[y0 : y.max() + 1, x0 : x.max() + 1]
        T, M = fp.put(q[3][0], a, a, B), ~fp.put(w, a, a, B)
        f = [
            (lines.f1(fp.put(t[0], a + y0 - s[0], a + x0 - s[1], B), T, M) or [np.nan])[0]
            for _, t, _, s in fp.complete(m, w[b], (k & ~w)[b], q[4], n, 1, seed=i)
        ]
        o.append((f[0], np.mean(f)) if f else (np.nan, np.nan))
    return np.array(o)


def trust(m, Q, rule, keep=None):
    """הקירות שהיישום מראה כהצעה הראשונה, יותר מ-0.75 מ' מהקירות שנמצאו: אותה פונקציה בדיוק שהיישום מריץ
    (from_report.around). לכל תא: המקרה, אחוז ההצעות שיש בהן קיר באותו מקום, המרחק ממה שנמצא במטרים, האם יש
    קיר אמיתי עד חצי מטר, והסיכוי לפי הרשת הרגילה (from_plan.chance; בדיפוזיה לבדה 0).
    חפירה שרחבה מרשת אחת (from_plan.FITS) מושלמת בריבועים ובלי אחוזים, ולכן היא לא נספרת. q[5], אם יש: רק שם
    ידוע מה היה באמת.
    keep: תיקייה שבה כל חפירה נשמרת מיד, וריצה שנקטעה ממשיכה ממנה."""
    import from_report as fr, sure

    fr.completer = lambda: m
    o = [np.zeros((0, 5))]
    for i, q in enumerate(Q):
        f = keep and keep / f"{i:03d}.npy"
        if f and f.exists():
            o.append(np.load(f))
            continue
        n = len(o)
        w = q[2][0]
        k = known(rule, q, i)
        y, x = np.where(k)
        y0, x0 = y.min(), x.min()
        b = np.s_[y0 : y.max() + 1, x0 : x.max() + 1]
        fits = max(w[b].shape) <= fp.FITS
        Z, A, H = fr.around((w[b], (k & ~w)[b], {}), q[4], seed=i) if fits else (None, None, None)
        if Z and A is not None:
            _, t, v, s = Z[0]
            real = ni.distance_transform_edt(~fp.put(q[3][0], s[0] - y0, s[1] - x0)) <= 2
            c = t[0] & (ni.distance_transform_edt(~v) > 3)
            c &= fp.put(q[5], s[0] - y0, s[1] - x0) if len(q) > 5 else True
            o.append(
                np.c_[
                    np.full(c.sum(), i),
                    fp.share(A)[c],
                    sure.away(v)[c],
                    real[c],
                    np.zeros(c.sum()) if H is None else fp.put(H, s[0] - fp.PAD, s[1] - fp.PAD, len(v), np.uint8)[c],
                ]
            )
        if f:
            np.save(f.with_suffix(".part.npy"), np.concatenate([o[0], *o[n:]]))
            f.with_suffix(".part.npy").replace(f)
    return np.concatenate(o)


SHARE, FAR = (0, 25, 50, 75, 100, 101), (0.75, 1.5, 3, 6, 99)


def grid(E, b):
    """כמה פעמים הקיר היה נכון, לפי ההסכמה (שורות) והמרחק (עמודות), וכמה תאים יש בכל משבצת."""
    import sure

    w = sure.even(b)
    k = [
        [(E[:, 1] >= l) & (E[:, 1] < h) & (E[:, 2] >= u) & (E[:, 2] < v) for u, v in zip(FAR, FAR[1:])]
        for l, h in zip(SHARE, SHARE[1:])
    ]
    return dict(
        share=SHARE,
        metres=FAR,
        right=[[round(float(np.average(E[j, 3], weights=w[j])), 2) if j.sum() >= 50 else None for j in r] for r in k],
        cells=[[int(j.sum()) for j in r] for r in k],
    )


def signs(E, name):
    """מה שממנו מחושב האחוז: בשתי רשתות הסיכוי לפי הרשת הרגילה, ובדיפוזיה לבדה ההסכמה והמרחק. ולהשוואה, ההסכמה לבדה."""
    import sure

    X = sure.signs(E[:, 1], E[:, 2])
    return sure.odds(E[:, 4]) if "@" in name else X, np.c_[X[:, 0], X[:, 0] ** 2], E[:, 3]


def certain(name, rule):
    """המקדמים של היישום (sure.py), ממבני הפיתוח. הבדיקה כאן היא תמיד על מבנה שלא השתתף בהתאמה."""
    import from_report as fr, sure

    Q = cases()
    fr.WEIGHTS = name
    t = time.time()
    E = trust(fr.completer(), Q, rule)
    b = E[:, 0].astype(int) // 3
    X, one, y = signs(E, name)
    p, q = sure.left_out(X, y, b), sure.left_out(one, y, b)
    g, T = sure.gap(p, y, b)
    J = dict(
        weights=name,
        side=fp.SIDE,
        rule=rule,
        buildings=len(np.unique(b)),
        cases=len(Q),
        cells=len(E),
        coef=sure.fit(X, y, b),
        coef_share=sure.fit(one, y, b),
        auc=sure.compare(p, q, y, b),
        gap=round(g, 3),
        groups=T,
        table=grid(E, b),
    )
    np.savez_compressed(O / f"trust_{name}.npz", E=E.astype(np.float32))
    (O / "trust.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    print(
        json.dumps({k: J[k] for k in ("buildings", "cells", "coef", "auc", "gap", "groups")}),
        json.dumps(J["table"]),
        f"{time.time() - t:.0f}s",
    )


def loaded(name, rule):
    """המודל, והכיול שלו ממבני הפיתוח."""
    import from_report as fr, sure

    J = sure.load()
    assert (J["weights"], J["side"], J["rule"]) == (name, fp.SIDE, rule), "trust.json is of another model"
    fr.WEIGHTS = name
    return fr.completer(), J


def digs(line=False):
    """150 החפירות של 50 מבני המבחן, והמבנה של כל אחת. line: גם השטח שהמשתמש הקיף
    (06_layout_prior/src/outline_test.py)."""
    import eval_dig as V, outline_test as L

    Q, of = [], []
    way = L.T.read("outline_dev.json")["choice"] if line else None
    for s, g, X, ids, M, F in V.sites():
        for j, (i, c) in enumerate(M):
            k = V.DM.KINDS[j % 3]
            q = [71, V.G.SITES.index(s), i, j % 3]
            Q.append(
                (
                    s,
                    k,
                    c,
                    X[i].astype(bool),
                    F[j],
                    *((np.ones_like(c[0]), L.WAYS[way](L.by_hand(L.trench(X[i], k, q), q), c[0])) if line else ()),
                )
            )
            of.append(f"{s}:{i}")
    return Q, of


def field(line=False):
    """החלונות של התוכניות האמיתיות (06_layout_prior/src/real_dig.py), והתוכנית של כל אחד. נמדד רק בתוך השטח שנחפר."""
    import outline_test as L, real_dig as RD

    R = RD.cases()
    way = L.T.read("outline_dev.json")["choice"] if line else None
    return [
        (
            "real",
            "",
            c,
            np.stack([w] * 3),
            np.zeros((22, 8), np.float32),
            RD.hull(w),
            *((L.WAYS[way](L.by_hand(c[1], [80, i]), c[0]),) if line else ()),
        )
        for i, (_, _, c, _, w) in enumerate(R)
    ], [q[0] for q in R]


def scored(m, J, Q, of, rule, keep=None):
    """(הסיכום, החלקים שממנו: E, המבנה של כל תא, מה הובטח, מה הובטח לפי ההסכמה לבדה, האם היה קיר)."""
    import sure

    E = trust(m, Q, rule, keep)
    b = np.unique(of, return_inverse=True)[1][E[:, 0].astype(int)]
    X, one, y = signs(E, J["weights"])
    p, q = sure.guess(X, J["coef"]), sure.guess(one, J["coef_share"])
    g, T = sure.gap(p, y, b)
    w = sure.even(b)
    return dict(
        cases=len(Q),
        digs=len(np.unique(E[:, 0])),
        plans=len(np.unique(b)),
        cells=len(E),
        gap=round(g, 3),
        groups=T,
        promised=round(float(np.average(p, weights=w)), 3),
        there=round(float(np.average(y, weights=w)), 3),
        auc=round(sure.auc(p, y, b), 3),
        each=round(sure.each(p, y, b), 3),
    ), (E, b, p, q, y)


def promised(name, rule):
    """האם מה שהיישום מבטיח נכון גם במבנים חדשים: 50 מבני המבחן, 150 החפירות של המבחן הראשי. קריטריונים:
    results/place/criteria_sure.md. פעם אחת."""
    import sure

    m, J = loaded(name, rule)
    t = time.time()
    Q, of = digs()
    S, (E, b, p, q, y) = scored(m, J, Q, of, rule)
    c = sure.compare(p, q, y, b)
    S = dict(S, weights=J["weights"], side=fp.SIDE, buildings=len(np.unique(b)), auc=c, table=grid(E, b))
    S["pass"] = {"S-1": S["gap"] <= 0.1, "S-2": c["diff"] >= 0.02 and c["lo"] > 0}
    np.savez_compressed(O / f"sure_{name}.npz", E=E.astype(np.float32), b=b)
    (O / "sure_test.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print("RESULT", json.dumps(S), f"{time.time() - t:.0f}s")


def excavated(name, rule):
    """לתיאור, בלי סף: אותו אחוז על התוכניות של חפירות אמיתיות, בתוך השטח שנחפר. יוצאים רק ממוצעים."""
    m, J = loaded(name, rule)
    t = time.time()
    Q, of = field()
    S, (_, b, *_) = scored(m, J, Q, of, rule)
    S = dict(S, weights=name, plans=len(np.unique(b)))
    (O / "sure_real.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print("REAL", json.dumps(S), f"{time.time() - t:.0f}s")


def circled(name, rule):
    """לתיאור, בלי סף: אותו כיול, כשהמשתמש הקיף את השטח שנחפר. על מבני המבחן ועל התוכניות האמיתיות."""
    m, J = loaded(name, rule)
    t = time.time()
    S = dict(weights=name, **{k: scored(m, J, *f(True), rule)[0] for k, f in (("test", digs), ("real", field))})
    (O / "sure_line.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    print("LINE", json.dumps(S), f"{time.time() - t:.0f}s")


def bare(name, rule):
    """לתיאור, בלי סף ואחרי המבחן: אותן 150 חפירות של promised, כשהרשתות לא מקבלות שום עובדה. במבחן עצמו העובדות
    חושבו מהמבנה השלם, ודו"ח אמיתי מוסר פחות מזה."""
    m, J = loaded(name, rule)
    t = time.time()
    Q, of = digs()
    keep = R / "out/sure_bare"
    keep.mkdir(parents=True, exist_ok=True)
    S = scored(m, J, [(*q[:4], np.zeros_like(q[4])) for q in Q], of, rule, keep)[0]
    (O / "sure_bare.json").write_text(json.dumps(dict(S, weights=name), indent=1), encoding="utf-8")
    print("BARE", json.dumps(S), f"{time.time() - t:.0f}s")


def both(m, J, C, Q, of, rule, name):
    """אותן הצעות פעמיים: עם הכיול של היישום (before) ועם מקדמים אחרים C (after). name: התיקייה שבה ההצעות נשמרות."""
    keep = R / "out" / name
    keep.mkdir(parents=True, exist_ok=True)
    return {
        k: scored(m, dict(J, coef=c), Q, of, rule, keep)[0] for k, c in (("before", J["coef"]), ("after", C["coef"]))
    }


def unaided(name, rule):
    """כיול נפרד למצב שבו הרשתות לא מקבלות אף עובדה: המקדמים ממבני הפיתוח, והמבחן על מבני המבחן, על ההצעות ש-bare
    שמר. קריטריונים: results/place/criteria_bare.md. פעם אחת."""
    import sure

    m, J = loaded(name, rule)
    t = time.time()
    keep = R / "out/sure_bare_dev"
    keep.mkdir(parents=True, exist_ok=True)
    E = trust(m, [(*q[:4], np.zeros_like(q[4])) for q in cases()], rule, keep)
    b = E[:, 0].astype(int) // 3
    X, _, y = signs(E, name)
    g, T = sure.gap(sure.left_out(X, y, b), y, b)
    C = dict(
        weights=name,
        side=fp.SIDE,
        rule=rule,
        buildings=len(np.unique(b)),
        cells=len(E),
        coef=sure.fit(X, y, b),
        gap=round(g, 3),
        groups=T,
    )
    Q, of = digs()
    S = both(m, J, C, [(*q[:4], np.zeros_like(q[4])) for q in Q], of, rule, "sure_bare")
    a, z = S["before"], S["after"]
    C = dict(C, test=S, **{"pass": {"T-1": z["gap"] <= 0.05, "T-2": z["each"] <= a["each"]}})
    (O / "trust_bare.json").write_text(json.dumps(C, indent=1), encoding="utf-8")
    print("UNAIDED", json.dumps(C), f"{time.time() - t:.0f}s")


def unaided_real(name, rule):
    """לתיאור, בלי סף: אותו כיול על התוכניות של חפירות אמיתיות, בלי הקו שמקיף את השטח שנחפר ואיתו. ממוצעים בלבד."""
    m, J = loaded(name, rule)
    C = json.loads((O / "trust_bare.json").read_text(encoding="utf-8"))
    assert C["weights"] == name, "trust_bare.json is of another model"
    S = {k: both(m, J, C, *field(k == "line"), rule, f"sure_field_{k}") for k in ("real", "line")}
    (O / "real_bare.json").write_text(json.dumps(dict(weights=name, **S), indent=1), encoding="utf-8")
    print("UNAIDED REAL", json.dumps(S))


def table(e, Q):
    s, k = np.array([q[0] for q in Q]), np.array([q[1] for q in Q])
    return dict(
        all=round(float(np.nanmean(e)), 3),
        **{a: round(float(np.nanmean(e[s == a])), 3) for a in dict.fromkeys(s)},
        **{a: round(float(np.nanmean(e[k == a])), 3) for a in dict.fromkeys(k)},
    )


def main(what, name, *A):
    import dev_dig as V

    O.mkdir(parents=True, exist_ok=True)
    measured = dict(
        trust=certain,
        sure=promised,
        real=excavated,
        line=circled,
        bare=bare,
        unaided=unaided,
        unaided_real=unaided_real,
    )
    if what in measured:
        measured[what](name, A[0])
        return
    Q = cases()
    m = V.load(name)
    f = O / f"{what}_{name}.json"
    T = json.loads(f.read_text()) if f.exists() else {}
    for a in A or (
        ["spots", 128, 160, 192] if what == "canvas" else ["hull", "walls", "floors"] if what == "pick" else list(RULES)
    ):
        if str(a) in T:
            continue
        if what == "pick":
            t = time.time()
            e = pick(m, Q, a)
            T[a] = dict(first=table(e[:, 0], Q), mean=table(e[:, 1], Q))
            np.save(O / f"{what}_{name}_{a}.npy", e)
            print(a, T[a], f"{time.time() - t:.0f}s", flush=True)
            f.write_text(json.dumps(T, indent=1))
            continue
        t = time.time()
        g = m
        if str(a).startswith("tiles"):
            from mosaic import Mosaic

            g = Mosaic(m, stride=32).to(next(m.parameters()).device)
        e = (
            run(g, Q, 128 if a == "spots" else int(str(a).replace("tiles", "")), "true", a == "spots")
            if what == "canvas"
            else run(m, Q, int(T.get("N", 128)), a)
        )
        T[str(a)] = table(e, Q)
        np.save(O / f"{what}_{name}_{a}.npy", e)
        print(a, T[str(a)], f"{time.time() - t:.0f}s", flush=True)
        f.write_text(json.dumps(T, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])

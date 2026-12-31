"""שמונה ההצעות שהיישום מראה: האם הן מתארות את מה שלא ידוע, או שהן כמעט אותה הצעה. קריטריונים:
results/options/criteria.md

  python src/options_test.py draw dev 700:0:0 900:0:0 700:2:4
      שמונה ציורים לכל חפירה, על כרטיס המסך -> runs/options/dev_{שם}.npz
  python src/options_test.py score dev [קבוצה ...]
      כל מה שצויר (או רק הקבוצות האלה), ובקרות של הרשת הרגילה (סף קבוע, או סף משלה: own), על המעבד ->
      results/options/dev.json
  python src/options_test.py draw pool 700:0:0 / score pool
      היישום מצייר 32 ומראה שמונה. אילו שמונה? חפירה אחת לכל מבנה פיתוח -> results/options/pool.json
  python src/options_test.py draw test 700:0:0 STYLE
      המבחן, פעם אחת: 32 ציורים כמו היום, ו-16 בסגנון שנבחר (choice.json)
  python src/options_test.py test                                 -> results/options/test.json
  python src/options_test.py after
      אחרי המבחן, לתיאור: אותם מדדים על המבנים האמיתיים, וגוש לפי מה שנמצא -> results/options/after.json

שם = צעד ההתחלה : עוצמת הרעש שנוסף לניחוש (בלוגיטים) : האורך שלו בתאים : כמה להעז: תוספת קבועה לניחוש, או a:
לפי הביטחון של הרשת (mean_start.boldness) : ממספר איזו הצעה מתחיל הרעש (1).
700:0:0 הוא מה שהיה ביישום. ב-700:2:4:0:4 ארבע ההצעות הראשונות כמו היום, ורק האחרות משתנות.
המדד הוא Generalized Energy Distance עם המרחק 1 - IoU (Kohl et al. 2018, arXiv 1806.05034): פעמיים המרחק
הממוצע מהאמת, פחות המרחק הממוצע בין ההצעות.
קבוצה טובה קרובה לאמת, ושונה בפנים בערך כמו שהיא רחוקה מהאמת. קירות נספרים ברוחב של חצי מטר לכל צד, כמו בשאר המדדים.
"""

import json
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ni

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "08_reconstruction/src")]
import app_test as T
import from_plan as fp
import straight as st
from join_test import loose

E, H, stir = T.E, T.H, T.H.stir
O, W = E.ROOT / "results/options", E.ROOT / "runs/options"
N, K, POOL, NOW = T.S4, 8, 32, "700:0:0"  # NOW: הציורים של היישום לפני הניסוי
PLAIN, DRAW, CUT = "plain_v5_s0_h4", "facts_v3_s0", 0.2
CUTS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)  # הבקרה הראשונה: הרשת הרגילה לבדה בשמונה ספים
STIR = ((1, 4), (2, 4), (2, 10), (3, 10))  # הבקרה השנייה: הרשת הרגילה עם רעש חלק, שמונה פעמים. (עוצמה, אורך)
NAMES = ("ged", "far", "between", "shown", "mean", "best", "rooms", "rooms_any", "lumps", "ends")


def cases(which):
    """(הקלט וההזזה, העובדות, (קירות שנמצאו, שטח שנחפר), האמת, המבנה, הקבוצה) לכל חפירה. pool: חפירה אחת לכל
    מבנה פיתוח, שלושת הסוגים לסירוגין."""
    if which == "pool":
        A = cases("dev")
        return [A[i + i // 3 % 3] for i in range(0, len(A), 3)]
    if which == "dev":
        Q, F = T.buildings()
        A = [(q[2], np.asarray(q[3], bool), i // 3, 0) for i, q in enumerate(Q)]
    else:
        A, F, n = [], [], 0
        for _, g, X, _, M, f in E.sites():
            A += [(c, X[i], n + i, g) for i, c in M]
            F.append(f)
            n += len(X)
        F = np.concatenate(F)
    return [(T.given(d[0], "walls", N), f, d, x, b, g) for (d, x, b, g), f in zip(A, F)]


def parse(name):
    """'700:2:4' -> (700, 2, 4, 0, 1): הצעד, עוצמת הרעש, האורך, התוספת הקבועה, וההצעה הראשונה שמשתנה."""
    v = [a if a.isalpha() else float(a) for a in name.split(":")]
    return (*v, *(0, 0, 0, 0, 1)[len(v) :])


def halves(S):
    """קבוצות שמורכבות ממה שכבר צויר: ארבע ההצעות הראשונות בלי רעש, והאחרות איתו. אלה בדיוק הציורים
    ש-proposals הייתה מציירת, כי כל הצעה מתחילה מאותו זרע."""
    o = {}
    for n, P in S.items():
        t, s, l, b, first = parse(n)
        calm = next((m for m in S if parse(m)[:2] == (t, 0) and parse(m)[3] == b), None)
        if s and first == 1 and calm:
            o[f"{t:g}:{s:g}:{l:g}:{b}:4".replace(".0:", ":")] = np.concatenate([S[calm][:, :4], P[:, 4:]], 1)
    return o


def proposals(m, C, F, name, k=K, u=None):
    """k הצעות לכל חפירה, לפי שם. הראשונה תמיד מהניחוש עצמו, בלי רעש. m: שתי הרשתות (mean_start.Pair). מחזיר
    (חפירות, k, 3, N, N)."""
    step, s, l, b, first = parse(name)
    u = H.prob(m.plain, C, F) if u is None else u
    B = [H.bolder(a, c, b) for a, c in zip(u, C)]
    P = []
    for j in range(k):
        mu = np.stack([stir(a, s if j >= first else 0, l, [5, j, i], q) for i, (a, q) in enumerate(zip(u, B))])
        P.append(H.sample(m, C, F, 1, 78 + j, 50, 40, mu=mu, t0=int(step))[:, 0])
    return np.stack(P, 1)


def many(which, name):
    """כמה ציורים לכל חפירה. היישום מצייר 32 ומראה שמונה. מהסגנון המגוון נדרשים במבחן רק 16, חצי מהם."""
    return K if which == "dev" else POOL if which == "pool" or name == NOW else POOL // 2


def draw(which, names):
    """הציורים של שתי הרשתות לכל החפירות -> runs/options."""
    A = cases(which)
    C, F = np.stack([a[0][0] for a in A]), np.stack([a[1] for a in A])
    W.mkdir(parents=True, exist_ok=True)
    u = m = None
    for name in names:
        f = W / f"{which}_{name.replace(':', '_')}.npz"
        if f.exists():
            print(name, "exists")
            continue
        t = time.time()
        m = m or H.load(f"{PLAIN}+{DRAW}@700", N)
        u = H.prob(m.plain, C, F) if u is None else u
        P = proposals(m, C, F, name, many(which, name), u)
        np.savez_compressed(f, P=np.packbits(P, axis=-1), u=np.round(u * 255).astype(np.uint8))
        print(name, f"{time.time() - t:.0f}s", flush=True)


def tidy(p, c, lean):
    """מה שהיישום מראה: אחרי היישור והסגירה. lean: גם גושים מוחלפים בקו האמצע שלהם, כמו תמיד ברשת הרגילה."""
    t = tuple(np.asarray(a, bool) | c[0] for a in p[:2]) + (np.asarray(p[2], bool) & ~c[0],)
    return st.straight(st.lean(t, c[0]) if lean else t, c[0], free=c[1] & ~c[0])


def far(a, b, m):
    u = ((a | b) & m).sum()
    return 1 - ((a & b) & m).sum() / u if u else 0.0


def rooms(t, L, ids, free):
    """לכל חדר שרובו בשטח הנסתר: האם נמצא לו חלל חופף בחצי (כמו eval_dig.found, חדר אחרי חדר)."""
    A, ia, _ = E.compartments(t[0], t[1] | t[0])
    same = lambda a, b: (a & b).sum() / (a | b).sum()
    q = [L == i for i in ids if (free & (L == i)).sum() > 0.5 * (L == i).sum()]
    return np.array([max([same(r, A == j) for j in ia if (A == j)[r].any()] or [0]) >= 0.5 for r in q], bool)


def lump(w, v, r=3):
    """תאים של קיר מוצע ששייכים לגוש: עיגול ברדיוס r תאים נכנס בו (3 תאים: קיר עבה מ-1.5 מ')."""
    n = w & ~v
    e = ni.distance_transform_edt(n) >= r
    return n & (ni.distance_transform_edt(~e) <= r) if e.any() else np.zeros_like(n)


def one(job):
    """כל המדדים של קבוצת הצעות אחת לחפירה אחת, לפי NAMES. השניים האחרונים: האם ההצעות נראות כמו בניינים,
    כלומר בכמה מהן יש גוש קיר, וכמה קצוות חופשיים ל-100 מ' בשטח הנסתר."""
    (c, d), f, (v, dug), x, P, plain, *first = job
    torch.set_num_threads(1)
    B = T.B
    t = [tidy(p, c, plain) for p in P]
    y = T.put(x[0], *d, N)
    m = ni.distance_transform_edt(~c[0]) > 3
    wide = lambda w: ni.distance_transform_edt(~w) <= 2 if w.any() else w
    V = [wide(a[0]) for a in t]
    a = np.mean([far(w, wide(y), m) for w in V])
    b = np.mean([[far(p, q, m) for p in V] for q in V])
    s = np.array([T.line(p[0], d, v, x[0]) for p in t])
    k = first[0] if first else T.pick(np.asarray(P, bool), c, f) if len(P) > 1 else 0
    L, ids, _ = E.compartments(x[0], x[1] | x[0])
    L = T.put(L, (B - 128) // 2, (B - 128) // 2, B, np.int32)
    r = [rooms(T.whole(p, d, v), L, ids, ~T.big(dug)) for p in t]
    many = len(r[0]) > 0
    odd = np.mean([lump(p[0], c[0]).any() for p in t]), np.mean([loose(p[0], m) for p in t])
    return (
        2 * a - b,
        a,
        b,
        s[k],
        np.nanmean(s),
        np.nanmax(s),
        np.mean(r[k]) if many else np.nan,
        np.any(r, 0).mean() if many else np.nan,
        *odd,
    )


def load(which):
    """{שם: (חפירות, ציורים, 3, N, N)} של כל מה שצויר, והניחוש של הרשת הרגילה."""
    files = sorted(W.glob(f"{which}_*.npz"))
    S = {
        f.stem.split("_", 1)[1].replace("_", ":"): np.unpackbits(np.load(f)["P"], axis=-1)[..., :N].astype(bool)
        for f in files
    }
    return S, np.load(files[0])["u"].astype(np.float32) / 255


def noisy(u, A, s, l, k):
    """הבקרה: k תשובות של הרשת הרגילה לבדה לכל חפירה, עם אותו רעש חלק. הראשונה בלי רעש."""
    return np.stack(
        [
            np.stack([E.binary(stir(u[i], s if j else 0, l, [5, j, i]), CUT, a[0][0]) for j in range(k)])
            for i, a in enumerate(A)
        ]
    )


def score(which, only=None):
    """כל הקבוצות על אותן חפירות: מה שצויר, תשובה אחת של הרשת הרגילה, ושתי הבקרות. ממוצע לכל מבנה."""
    A = cases(which)
    S, u = load(which)
    S.update({n: P for n, P in halves(S).items() if n not in S})
    sets = {n: [(*a[:4], P[i], False) for i, a in enumerate(A)] for n, P in S.items()}
    sets.update(
        {
            f"{n} | lean": [(*a[:4], P[i], True) for i, a in enumerate(A)]
            for n, P in S.items()
            if parse(n)[1:4] != (0, 0, 0)
        }
    )  # גם גושים מוחלפים בקו
    cut = lambda i, t, p=None: E.binary(u[i] if p is None else p, t, A[i][0][0])
    sets["plain, one"] = [(*a[:4], [cut(i, CUT)], True) for i, a in enumerate(A)]
    sets["plain, thresholds"] = [(*a[:4], [cut(i, t) for t in CUTS], True) for i, a in enumerate(A)]
    for s, l in STIR:
        sets[f"plain, noise {s}:{l}"] = [
            (*a[:4], [cut(i, CUT, stir(u[i], s if k else 0, l, [5, k, i])) for k in range(K)], True)
            for i, a in enumerate(A)
        ]
    # גם הרשת הרגילה מקבלת סף משלה לכל חפירה, אחרת ההשוואה לא הוגנת
    own = [H.bolder(p, a[0][0], "a") for p, a in zip(u, A)]
    sets["plain, own"] = [(*a[:4], [cut(i, 0.5, stir(u[i], 0, 0, 0, own[i]))], True) for i, a in enumerate(A)]
    for s, l in STIR[1:3]:
        sets[f"plain, own, noise {s}:{l}"] = [
            (*a[:4], [cut(i, 0.5, stir(u[i], s if k else 0, l, [5, k, i], own[i])) for k in range(K)], True)
            for i, a in enumerate(A)
        ]
    return measure({n: q for n, q in sets.items() if not only or n in only}, A, which)


def misfits(P, c, f):
    """כמה כל הצעה סוטה מהעובדות (from_report.misfit). בלי עובדות: אפס לכולן."""
    return (
        np.array([E.misfit(fp.window(tuple(p), c[0], (0, 0))[0], f, E.D) for p in P])
        if f[:, 0].any()
        else np.zeros(len(P))
    )


def order(P, e):
    """סדר ההצעות ביישום (from_plan.complete): דירוג הדמיון לכל האחרות ועוד דירוג ההתאמה לעובדות. הראשונה היא T.pick."""
    rank = lambda v: v.argsort(kind="stable").argsort()
    a = rank(-T.RD.alike(P[:, 0]))
    return np.argsort(a + rank(e) if e.any() else a, kind="stable")


def shelf(job):
    """אילו שמונה מ-32 הציורים מוצגות, לפי כמה דרכים. הראשונה ברשימה היא זו שמוצגת ראשונה."""
    c, f, P = job
    e = misfits(P, c, f)
    o = order(P, e)
    M = fp.alike(P[:, 0])
    fit = np.argsort(e, kind="stable")[: len(P) // 2]  # חצי מהציורים, אלה שמתאימים יותר לעובדות
    fit = fit if o[0] in fit else np.r_[fit[:-1], o[0]]
    near = fp.varied(M[np.ix_(fit, fit)], [int(np.where(fit == o[0])[0][0])])
    q = dict(
        first=order(P[:K], e[:K]),
        central=o[:K],
        spread16=fp.varied(M[:16, :16], order(P[:16], e[:16])),
        spread32=fp.varied(M, o),
        spreadfit=fit[near],
    )
    # בלי ההצעות שיש בהן גוש קיר, והראשונה היא הראשונה מבין הנותרות
    ok = np.array([i for i in o if not lump(P[i, 0], c[0]).any()] or list(o))
    q["whole32"] = ok[fp.varied(M[np.ix_(ok, ok)], range(len(ok)))]
    return {k: [int(i) for i in v] for k, v in q.items()}


def blend(job, r=3):
    """שמונה מתוך 16 הצעות רגילות (A) ו-16 מגוונות (B). הראשונה נבחרת רק מהרגילות, כמו היום; שבע האחרות
    מייצגות את כל ה-32. הצעה עם גוש לא מוצגת. המספרים: בתוך A ואחריה B."""
    c, f, A, B = job
    P = np.concatenate([A, B])
    good = np.array([not lump(p[0], c[0], r).any() for p in P])
    calm = np.flatnonzero(good[: len(A)]) if good[: len(A)].any() else np.arange(len(A))
    first = calm[order(P[calm], misfits(P[calm], c, f))[0]]
    ok = np.union1d(np.flatnonzero(good), [first])
    M = fp.alike(P[ok][:, 0])
    return [int(i) for i in ok[fp.varied(M, [int(np.searchsorted(ok, first))])]]


def score_pool(only=None):
    """שמונה מתוך 32: הראשונות שצוירו, הדומות ביותר לכל האחרות (כמו ביישום עד היום), או נציגה לכל דרך להשלים.
    גם לרשת הרגילה עם רעש."""
    A = cases("pool")
    S, u = load("pool")
    S = {n: P for n, P in S.items() if not only or n in only}
    for s, l in STIR[1:] if not only or "plain" in only else ():
        S[f"plain, noise {s}:{l}"] = noisy(u, A, s, l, POOL)
    sets = {}
    with mp.Pool(8) as pool:
        for n, P in S.items():
            for i, q in enumerate(pool.map(shelf, [(a[0][0], a[1], p) for a, p in zip(A, P)], chunksize=2)):
                for way, j in q.items():
                    sets.setdefault(f"{n} | {way}", []).append((*A[i][:4], P[i][j], n.startswith("plain"), 0))
        for n in S:
            if NOW in S and n != NOW and not n.startswith("plain"):
                X, Y = S[NOW][:, : POOL // 2], S[n][:, : POOL // 2]
                J = pool.map(blend, [(a[0][0], a[1], x, y) for a, x, y in zip(A, X, Y)], chunksize=2)
                sets[f"{NOW} + {n}"] = [(*a[:4], np.concatenate([x, y])[j], False, 0) for a, x, y, j in zip(A, X, Y, J)]
    return measure(sets, A, "pool")


def measure(sets, A, which):
    """כל קבוצה בשמונה תהליכים, ממוצע לכל מבנה. מחזיר ({קבוצה: (מבנים, NAMES)}, הקבוצה של כל מבנה)."""
    b = np.array([a[4] for a in A])
    done, V = W / f"scores_{which}.json", {}  # קבוצה שכבר נמדדה לא נמדדת שוב, כל עוד הציורים שלה לא השתנו
    old = json.loads(done.read_text()) if done.exists() else {}
    with mp.Pool(8) as pool:
        for n, q in sets.items():
            key = zlib.crc32(b"".join(np.packbits(np.asarray(p, bool)).tobytes() for job in q for p in job[4]))
            if old.get(n, {}).get("key") != key or len(old[n]["v"][0]) < len(NAMES):
                e = np.array(pool.map(one, q, chunksize=4), float)
                old[n] = dict(key=key, v=[np.nanmean(e[b == i], 0).tolist() for i in np.unique(b)])
                done.write_text(json.dumps(old))
            V[n] = np.array(old[n]["v"], float)
            print(f"{n:28s}", dict(zip(NAMES, np.nanmean(V[n], 0).round(3).tolist())), flush=True)
    return V, np.array([next(a[5] for a in A if a[4] == i) for i in np.unique(b)])


def gap(a, b, g):
    """ההפרש הממוצע עם רווח של 90% לפי מבנים. במבחן: ממוצע שווה של ארבע קבוצות המבנים."""
    e = [(a - b)[(g == i) & np.isfinite(a - b)] for i in np.unique(g)]
    return T.G.strat(e)


def test():
    """המבחן, פעם אחת. now: היישום לפני הניסוי, שמונה הדומות ביותר מתוך 32. new: מה שנבחר על מבני הפיתוח.
    plain: הרשת הרגילה לבדה, עם הרעש ודרך הבחירה שהכי טובים לה. התנאים: criteria.md."""
    q = json.loads((O / "choice.json").read_text(encoding="utf-8"))
    out = O / "test.json"
    assert not out.exists(), f"tested already. To run it again, first move {out} to another folder"
    A, (S, u) = cases("test"), load("test")
    (s, l), way = q["control"]["noise"], q["control"]["way"]
    c, f = [a[0][0] for a in A], [a[1] for a in A]
    half = POOL // 2
    X, Y, Z = S[NOW], S[q["style"]], noisy(u, A, s, l, POOL)
    with mp.Pool(8) as pool:
        I = pool.map(shelf, list(zip(c, f, X)), chunksize=2)
        J = pool.map(blend, list(zip(c, f, X[:, :half], Y[:, :half])), chunksize=2)
        L = pool.map(shelf, list(zip(c, f, Z)), chunksize=2)
    put = lambda P, j, lean: [(*a[:4], p[i], lean, 0) for a, p, i in zip(A, P, j)]
    V, g = measure(
        dict(
            now=put(X, [i["central"] for i in I], False),
            new=put(np.concatenate([X[:, :half], Y[:, :half]], 1), J, False),
            plain=put(Z, [i[way] for i in L], True),
        ),
        A,
        "test",
    )
    d = lambda a, b, m: gap(V[a][:, NAMES.index(m)], V[b][:, NAMES.index(m)], g)
    M = {
        n: {m: round(float(np.mean([np.nanmean(v[g == i, j]) for i in np.unique(g)])), 4) for j, m in enumerate(NAMES)}
        for n, v in V.items()
    }
    o = dict(
        choice=q,
        excavations=len(A),
        buildings=len(g),
        means=M,
        new_now={m: d("new", "now", m) for m in NAMES},
        new_plain={m: d("new", "plain", m) for m in NAMES},
    )
    a, b = o["new_now"], o["new_plain"]
    look = M["new"]["lumps"] <= 0.05 and M["new"]["ends"] <= 1.25 * M["now"]["ends"]
    o["pass"] = {
        "K-1": a["ged"]["hi"] < 0,
        "K-2": a["shown"]["lo"] > -0.02,
        "K-3": a["rooms_any"]["lo"] > 0,
        "K-4": bool(look),
        "K-5": b["ged"]["hi"] < 0,
        "K-6": b["ends"]["hi"] < 0,
        "K-7": b["rooms_any"]["lo"] > 0,
    }
    out.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(o, ensure_ascii=False))


def solid(v):
    """מאיזה רדיוס בתאים קיר מוצע הוא גוש: עבה מ-1.5 מ' וגם עבה מכל קיר שנמצא, כמו straight.lumps ביישום."""
    return min(6, max(3, int(ni.distance_transform_edt(np.pad(v, 1)).max()) + 1))


def filled(job):
    """blend עם הסף היחסי, ותמיד שמונה: מה שהיישום מראה מאז המבחן."""
    c, f, A, B = job
    P = np.concatenate([A, B])
    s = blend(job, solid(c[0]))
    return s + [int(i) for i in order(P, misfits(P, c, f)) if i not in s][: K - len(s)]


def real_look(a):
    """המבנה האמיתי באותם מדדי מראה: האם יש גוש בחלק שלא נמצא, וקצוות חופשיים ל-100 מטר אחרי אותו ניקוי."""
    (c, d), _, (v, _), x, *_ = a
    P = np.stack([T.put(q, *d, N) for q in x[:3]]).astype(bool)
    P[0] |= c[0]
    m = ni.distance_transform_edt(~c[0]) > 3
    return bool(lump(x[0], v).any()), loose(P[0], m), loose(tidy(P, c, False)[0], m)


def after():
    """לתיאור בלבד, אחרי שהמבחן נמדד. K-4 נכשל כי גם במבנים האמיתיים יש קירות עבים."""
    q = json.loads((O / "choice.json").read_text(encoding="utf-8"))
    A, (S, _) = cases("test"), load("test")
    X, Y = S[NOW][:, : POOL // 2], S[q["style"]][:, : POOL // 2]
    g, b = np.array([a[5] for a in A]), np.array([a[4] for a in A])
    with mp.Pool(8) as pool:
        r = np.array(pool.map(real_look, A, chunksize=4), float)
        J = pool.map(filled, [(a[0][0], a[1], x, y) for a, x, y in zip(A, X, Y)], chunksize=2)
        e = np.array(
            pool.map(
                one, [(*a[:4], np.concatenate([x, y])[j], False, 0) for a, x, y, j in zip(A, X, Y, J)], chunksize=4
            ),
            float,
        )
    V = np.array([np.nanmean(e[b == i], 0) for i in np.unique(b)])
    G = np.array([g[b == i][0] for i in np.unique(b)])
    each = {int(k): r[g == k].mean(0).round(4).tolist() for k in np.unique(g)}
    now = np.array(json.loads((W / "scores_test.json").read_text())["now"]["v"], float)
    o = dict(
        real=dict(zip(("lumps", "ends_raw", "ends"), np.mean(list(each.values()), 0).round(4).tolist()))
        | dict(groups=each),
        relative={
            m: round(float(np.mean([np.nanmean(V[G == k, j]) for k in np.unique(G)])), 4) for j, m in enumerate(NAMES)
        },
        relative_now={m: gap(V[:, j], now[:, j], G) for j, m in enumerate(NAMES)},
    )
    (O / "after.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
    print(json.dumps(o))


def main(which, only=None):
    V, g = score_pool(only) if which == "pool" else score(which, only)
    O.mkdir(parents=True, exist_ok=True)
    base = f"{NOW} | central" if which == "pool" else NOW
    G = {
        n: {m: gap(v[:, j], V[base][:, j], g) for j, m in enumerate(NAMES)}
        for n, v in V.items()
        if n != base and base in V
    }
    mean = {
        n: {m: round(float(np.mean([np.nanmean(v[g == i, j]) for i in np.unique(g)])), 4) for j, m in enumerate(NAMES)}
        for n, v in V.items()
    }
    q = dict(means=mean, against_now=G)
    (O / f"{which}{'_part' if only else ''}.json").write_text(
        json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    for n, d in G.items():
        print(
            f"{n:28s} against {base}:",
            {m: [round(d[m][k], 3) for k in ("diff", "lo", "hi")] for m in ("ged", "shown", "best", "rooms_any")},
        )


if __name__ == "__main__":
    import speed

    speed.fast()
    draw(sys.argv[2], sys.argv[3:]) if sys.argv[1] == "draw" else dict(test=test, after=after)[
        sys.argv[1]
    ]() if sys.argv[1] in ("test", "after") else main(sys.argv[2], sys.argv[3:])

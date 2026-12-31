"""יישור ההצעות של המודל: קיר מטושטש של תאים הופך לקטע ישר בעובי אחיד. הקירות שנמצאו לא משתנים בכלל, והם
העוגן: קיר שממשיך קיר שנמצא יושב על אותו קו ומקבל אותו עובי.

  python src/straight.py [NAME_bare ...]      בודק על מבני הפיתוח שהציון לא נפגע -> results/straight/dev.json
איך: דילול של הקירות לקווים, גרף של צמתים וקטעים, קיצוץ של זיזים קצרים, התאמה של קו לכל רצף ישר, יישור לשני
הכיוונים הראשיים של המבנה (רק כשזה מזיז פחות מ-25 ס"מ), וציור מחדש.
קיר עקום (אפסיס) הופך לכמה קטעים קצרים. עמוד בודד וגוש אבן נשארים כמו שהם. סביב תוכנית של חפירה גם נסגרים
פתחים שהמודל השאיר בקירות שהוא מציע (joined).
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import lines

EIGHT = np.ones((3, 3), bool)
FAT = 8  # תאים: גוש עבה מזה הוא לא קיר
RING = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def slim(a):
    """הדילול משאיר מדרגות: תא שהשכן שלו למעלה והשכן שלו מימין נוגעים זה בזה באלכסון גם בלעדיו. בלי למחוק
    אותו, קצה של קו נראה כמו לולאה."""
    for k in range(4):
        p = np.pad(np.rot90(a, k), 1)
        n, e, s, w, sw = p[:-2, 1:-1], p[1:-1, 2:], p[2:, 1:-1], p[1:-1, :-2], p[2:, :-2]
        q = p[1:-1, 1:-1]
        a = np.rot90(q & ~(n & e & ~s & ~w & ~sw), -k)
    return a


def near(c, C):
    return [
        q
        for dy, dx in ((-1, 0), (0, 1), (1, 0), (0, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))
        for q in [(c[0] + dy, c[1] + dx)]
        if q in C
    ]


def walk(c, C, stop=None):
    """המסלול הקצר ביותר בתוך C מ-c אל התא הרחוק ביותר, או אל התא הראשון ששייך ל-stop. מוחזר מהסוף להתחלה."""
    back, row = {c: None}, [c]
    for x in row:
        if stop and x in stop:
            row = [x]
            break
        for y in near(x, C):
            if y not in back:
                back[y] = x
                row.append(y)
    path = [row[-1]]
    while back[path[-1]] is not None:
        path.append(back[path[-1]])
    return path


def graph(a):
    """קו ברוחב תא -> (מיקומי הצמתים, קטעים [צומת, צומת, נקודות (n, 2)]). צומת: פיצול או קצה חופשי."""
    a = slim(a)
    p = np.pad(a, 1)
    q = np.stack([np.roll(p, (-dy, -dx), (0, 1)) for dy, dx in RING])[:, 1:-1, 1:-1]
    core = a & ((~q & np.roll(q, -1, 0)).sum(0) >= 3)
    f = a[:-1, :-1] & a[1:, :-1] & a[:-1, 1:] & a[1:, 1:]
    for y, x in zip(*np.where(f)):
        core[y : y + 2, x : x + 2] = True  # ארבעה תאים צמודים: פיצול שמספר החציות לא מגלה
    while True:
        hub = a & ni.binary_dilation(core, EIGHT)
        H, nh = ni.label(hub, EIGHT)
        L, n = ni.label(a & ~hub, EIGHT)
        W, more = [], []  # גם השכנים של הפיצול שייכים לצומת: בלי זה הענפים נוגעים זה בזה באלכסון
        for i, box in enumerate(ni.find_objects(L), 1):
            ys, xs = np.where(L[box] == i)
            C = {(int(y) + box[0].start, int(x) + box[1].start) for y, x in zip(ys, xs)}
            c = min(C, key=lambda c: (len(near(c, C)), c))
            ring = len(C) > 6 and len(near(c, C)) >= 2
            path = walk(walk(c, C)[0], C)
            if ring:
                q = near(c, C)[0]
                path = walk(q, C - {c}) + [c]  # לולאה סגורה: חותכים אותה בתא אחד
            on = set(path)
            rest = [r for r in C if r not in on and not near(r, on)]
            more += [walk(rest[0], C, on)[0]] if rest else []
            W.append((path, ring))  # ענף שנשאר מחוץ למסלול: יש כאן פיצול שלא התגלה
        if not more:
            break
        for y, x in more:
            core[y, x] = True
    P = [np.mean(np.where((H == i) & core), 1) for i in range(1, nh + 1)]
    E = []
    for path, ring in W:
        ends = []
        for c in (path[0], path[-1]):
            hubs = [
                int(H[c[0] + dy, c[1] + dx])
                for dy, dx in RING
                if 0 <= c[0] + dy < a.shape[0] and 0 <= c[1] + dx < a.shape[1] and H[c[0] + dy, c[1] + dx]
            ]
            hubs = [h for h in dict.fromkeys(hubs) if not (len(path) == 1 and ends and h - 1 == ends[0])] or (
                [] if len(path) == 1 else hubs
            )
            if hubs:
                ends.append(hubs[0] - 1)
            else:
                P.append(np.array(c, float))
                ends.append(len(P) - 1)
        E.append([ends[0], ends[0] if ring else ends[1], np.array(path, float)])
    return P, E


def length(e):
    return float(np.hypot(*np.diff(e[2], axis=0).T).sum()) if len(e[2]) > 1 else 0.0


def merge(E, hold=()):
    """צומת שיוצאים ממנו בדיוק שני קטעים נמחק, והם הופכים לקטע אחד."""
    while True:
        D = {}
        for i, e in enumerate(E):
            for j in e[:2]:
                D.setdefault(j, []).append(i)
        k = next((j for j, v in D.items() if len(v) == 2 and v[0] != v[1] and j not in hold), None)
        if k is None:
            return E
        a, b = (E[i] for i in D[k])
        p = a[2] if a[1] == k else a[2][::-1]
        q = b[2] if b[0] == k else b[2][::-1]
        E = [e for i, e in enumerate(E) if i not in D[k]] + [
            [a[0] if a[1] == k else a[1], b[1] if b[0] == k else b[0], np.concatenate([p, q])]
        ]


def prune(E, d, more=2.5):
    """זיז: קטע עם קצה חופשי שבולט מפני הקיר פחות מ-more תאים. d: המרחק מכל תא לשטח ריק."""
    while True:
        D = np.bincount([j for e in E for j in e[:2]], minlength=1) if E else []
        o = []
        for i, e in enumerate(E):
            f = [D[e[0]] == 1, D[e[1]] == 1]
            if e[0] != e[1] and sum(f) == 1:
                at = lambda c: d[tuple(np.clip(c.round().astype(int), 0, np.array(d.shape) - 1))]
                s = length(e) + 1 + at(e[2][0 if f[0] else -1]) - at(e[2][-1 if f[0] else 0])
                o.append((s, i)) if s < more else None  # הדילול מקצר קצה בחצי עובי, והמסלול מתחיל שני תאים מהצומת
        if not o:
            return E
        i = min(o)[1]
        E = merge([e for j, e in enumerate(E) if j != i])


def bends(p, tol):
    """Douglas-Peucker: האינדקסים של נקודות השבירה."""
    a, b = p[0], p[-1]
    u = b - a
    n = np.hypot(*u)
    d = np.hypot(*(p - a).T) if n < 1e-6 else np.abs(u[0] * (p[:, 1] - a[1]) - u[1] * (p[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    return (
        [0, len(p) - 1]
        if d[i] <= tol or len(p) < 3
        else bends(p[: i + 1], tol)[:-1] + [i + k for k in bends(p[i:], tol)]
    )


def corner(p, q):
    """האם זו פינה אמיתית ולא עיקום של הדילול ליד צומת: שני חלקים של 3 תאים לפחות, בזווית של יותר מ-50 מעלות."""
    a, b = p[-1] - p[0], q[-1] - q[0]
    m, n = np.hypot(*a), np.hypot(*b)
    return min(m, n) >= 2.8 and (a @ b) / (m * n) < 0.64


def faces(w, p, u):
    """שתי הדפנות של הקיר בנקודות p, בניצב לכיוון u: (אמצע הקיר, עובי). NaN איפה שזה לא קיר דק, למשל בצומת."""
    n = np.array([-u[1], u[0]])
    s = np.arange(0.125, FAT + 0.2, 0.25)
    inside = lambda q: (
        w[tuple(np.clip(np.floor(q).astype(int), 0, np.array(w.shape)[:, None, None] - 1))]
        & (q >= 0).all(0)
        & (q < np.array(w.shape)[:, None, None]).all(0)
    )
    d = []
    for k in (1, -1):
        g = inside((p[:, None] + 0.5 + k * s[None, :, None] * n).transpose(2, 0, 1))
        d.append(np.where(g.all(1), np.nan, s[np.argmin(g, 1)] - 0.125))
    t = d[0] + d[1]
    return p + n * ((d[0] - d[1]) / 2)[:, None], np.where((t > 0) & (t <= FAT), t, np.nan)


def fit(X, W):
    """קו דרך נקודות עם משקל: (מרכז, כיוון, הסטייה הגדולה מהקו, בלי עשירית הנקודות הרחוקות)."""
    c = (X * W[:, None]).sum(0) / W.sum()
    q = (X - c) * np.sqrt(W)[:, None]
    u = np.linalg.svd(q, full_matrices=False)[2][0]
    d = np.abs((X - c) @ np.array([-u[1], u[0]]))
    return c, u, float(np.quantile(d, 0.9))


def draw(shape, P, k=1):
    """מצולעים (n, 2) בתאים -> מסכה. k: פי כמה הרשת עדינה יותר. תא נצבע כשהמרכז שלו בפנים."""
    m = np.zeros([s * k for s in shape], bool)
    for p in P:
        p = p * k
        a, b = np.maximum(np.floor(p.min(0)).astype(int), 0), np.minimum(np.ceil(p.max(0)).astype(int) + 1, m.shape)
        if (b <= a).any():
            continue
        y, x = np.mgrid[a[0] : b[0], a[1] : b[1]] + 0.5
        q = np.roll(p, -1, 0) - p
        s = [q[i, 0] * (x - p[i, 1]) - q[i, 1] * (y - p[i, 0]) for i in range(len(p))]
        m[a[0] : b[0], a[1] : b[1]] |= np.all([v >= -1e-9 for v in s], 0) | np.all([v <= 1e-9 for v in s], 0)
    return m


def pieces(w, v):
    """w: כל הקירות, v: אלה שנמצאו. מחזיר (קטעים S, רצפים G, הקו של כל רצף K, לאיזה רצף כל קטע שייך, הקטעים
    בכל צומת N, מקומות הצמתים P, העובי האופייני)."""
    d = ni.distance_transform_edt(np.pad(w, 1))[1:-1, 1:-1]
    P, E = graph(lines.thin(w))
    E = prune(merge(E), d)
    P = [np.array(p, float) for p in P]
    old = ni.binary_dilation(v, EIGHT) if v.any() else v
    S = []
    for a, b, p in E:  # שבירה לקטעים ישרים, ובכל מקום שבו קיר שנמצא הופך לקיר מוצע
        c = np.clip(p.round().astype(int), 0, np.array(w.shape) - 1)
        f = old[tuple(c.T)]
        f = ni.median_filter(f.astype(int), 5, mode="nearest") > 0 if len(f) > 5 else f
        K = bends(p, 1.5)
        K = [
            0,
            *(m for l, m, r in zip(K, K[1:], K[2:]) if 4 < m < len(p) - 5 or corner(p[l : m + 1], p[m : r + 1])),
            len(p) - 1,
        ]
        k = sorted({*K, *(i for i in range(1, len(p) - 1) if f[i] != f[i - 1])})
        ids = [a, *range(len(P), len(P) + len(k) - 2), b]
        P += [p[i].copy() for i in k[1:-1]]
        S += [
            dict(a=ids[i], b=ids[i + 1], p=p[k[i] : k[i + 1] + 1], old=bool(f[k[i] : k[i + 1] + 1].mean() > 0.5))
            for i in range(len(k) - 1)
        ]
    for s in S:  # אמצע הקיר בכל נקודה, בדיוק של רבע תא
        q = s["p"]
        u = q[-1] - q[0]
        u = u / max(np.hypot(*u), 1e-9)
        m = q[1:-1] if len(q) > 4 else q
        c, t = faces(w, m, u)
        g = ~np.isnan(t)
        s.update(x=c[g] if g.sum() >= 2 else q, t=t[g], len=float(np.hypot(*(q[-1] - q[0]))))
    S = [s for s in S if s["len"] > 0]
    N = {}
    weight = lambda s: np.full(len(s["x"]), 8.0 if s["old"] else 1.0)
    for i, s in enumerate(S):
        for j in (s["a"], s["b"]):
            N.setdefault(j, []).append(i)
    G, seen = [], set()  # רצפים: קטעים שכנים, או משני צדי פתח, שקו אחד עובר בכולם
    for i in sorted(range(len(S)), key=lambda i: -S[i]["len"] * (3 if S[i]["old"] else 1)):
        if i in seen:
            continue
        g = [i]
        seen.add(i)
        go = True
        while go:
            go = False
            X = np.concatenate([S[j]["x"] for j in g])
            c, u, _ = fit(X, np.concatenate([weight(S[j]) for j in g]))
            r = (X - c) @ u
            next_ = {j for k in g for n in (S[k]["a"], S[k]["b"]) for j in N[n]}
            next_ |= {
                j
                for j, s in enumerate(S)
                if j not in seen
                and s["len"] >= 4
                and np.abs((s["x"] - c) @ np.array([-u[1], u[0]])).max() < 1.2
                and max(((s["x"] - c) @ u).min() - r.max(), r.min() - ((s["x"] - c) @ u).max()) <= 12
            }
            for j in sorted(next_ - seen, key=lambda j: -S[j]["len"]):
                Y = np.concatenate([X, S[j]["x"]])
                _, z, far = fit(Y, np.concatenate([*(weight(S[k]) for k in g), weight(S[j])]))
                q = np.abs((S[j]["x"] - c) @ np.array([-u[1], u[0]]))
                if far <= 0.9 and q.max() <= 2.0:
                    g.append(j)
                    seen.add(j)
                    go = True
                    break
        G.append(g)

    def line(g):
        """הקו של רצף. קיר שנמצא באורך 3 מ' ומעלה קובע אותו לבדו: סטייה קטנה של ההמשך לא מטה אותו."""
        X = np.concatenate([S[j]["x"] for j in g])
        old = [j for j in g if S[j]["old"]]
        if sum(S[j]["len"] for j in old) >= 12:
            c, u, far = fit(Y := np.concatenate([S[j]["x"] for j in old]), np.ones(len(Y)))
            if np.abs((X - c) @ np.array([-u[1], u[0]])).max() <= 2.0:
                return c, u, far
        return fit(X, np.concatenate([weight(S[j]) for j in g]))

    A = [line(g) for g in G]
    size = np.array([sum(S[j]["len"] * (3 if S[j]["old"] else 1) for j in g) for g in G])
    ang = np.array([np.arctan2(u[0], u[1]) for _, u, _ in A]) if A else np.zeros(0)
    z = (size**1.5 * np.exp(4j * ang)).sum() if len(ang) else 0
    main_ = np.angle(z) / 4
    T = [t for s in S for t in s["t"]]
    usual = float(np.median(T)) if T else 3.0
    K = []
    own = {}
    for i, (g, (c, u, _)) in enumerate(zip(G, A)):  # הכיוון, העובי והמקום של כל רצף
        off = (ang[i] - main_ + np.pi / 4) % (np.pi / 2) - np.pi / 4
        X = np.concatenate([S[j]["x"] for j in g])
        span = np.ptp((X - c) @ u)
        if abs(np.sin(off)) * span / 2 <= 1.0:
            r = ang[i] - off
            u = np.array([np.sin(r), np.cos(r)])
        q = np.concatenate([weight(S[j]) for j in g])
        n = np.array([-u[1], u[0]])
        o = (X - c) @ n
        k = np.argsort(o)
        c = c + n * o[k][np.searchsorted(np.cumsum(q[k]), q.sum() / 2)]
        f = [v for j in g if S[j]["old"] for v in S[j]["t"]]
        t = float(np.median(f or [v for j in g for v in S[j]["t"]] or [usual]))
        K.append((c, u, n, min(FAT, max(1.5, usual if not f and abs(t - usual) <= 1 else t))))
        for j in g:
            own[j] = i
    return S, G, K, own, N, P, usual


def spans(v, widest=12):
    """הפתחים בקירות: השטח שבו הקיר היה נמשך, ברוחב של עד widest תאים ובעובי של הקיר. בין שני קטעים על אותו
    קו, מקצה של קיר עד הקיר שמולו, ובפינה שבה שני קצוות חסרים. שם יש קיר מעל הפתח, ולכן קו המתאר של הבניין
    ישר."""
    if v.sum() < 4:
        return np.zeros_like(v)
    S, G, K, own, N, P, _ = pieces(v, v)
    o, E = [], []
    bar = lambda a, b, n, t: o.append(np.array([a + n * t / 2, b + n * t / 2, b - n * t / 2, a - n * t / 2]))
    for g, (c, u, n, t) in zip(G, K):
        I = sorted((float(((s["p"] - c) @ u).min()), float(((s["p"] - c) @ u).max())) for s in (S[j] for j in g))
        end = I[0][1]
        for a, b in I[1:]:
            if 1 < a - end <= widest:
                bar(c + u * (end - 1) + 0.5, c + u * (a + 1) + 0.5, n, t)
            end = max(end, b)
    for k, I in N.items():
        if len(I) > 1:
            continue
        s = S[I[0]]
        c, u, n, t = K[own[I[0]]]
        q = P[k]
        d = q - P[s["b"] if k == s["a"] else s["a"]]
        u = u if d @ u > 0 else -u
        q = c + ((q - c) @ u) * u + 0.5
        g = np.arange(0, FAT + widest + 0.5, 0.5)
        y = np.floor(q + g[:, None] * u).astype(int)
        ok = (y >= 0).all(1) & (y < v.shape).all(1)
        w = ok & v[tuple(np.clip(y, 0, np.array(v.shape) - 1).T)]
        if w.all() or not w[:3].any():
            continue
        i = int(np.argmin(w | (np.arange(len(g)) < int(np.argmax(w)))))
        hit = np.flatnonzero(w[i:])
        if len(hit) and g[i + hit[0]] - g[i] <= widest:
            bar(q + u * (g[i] - 1), q + u * (g[i + hit[0]] + 1), n, t)
        elif not len(hit):
            E.append((q + u * g[i], u, n, t))
    for i, (q, u, n, t) in enumerate(E):  # פינה חסרה: שני קצוות שההמשכים שלהם נפגשים
        for r, z, m, e in E[:i]:
            if abs(x := u[0] * z[1] - u[1] * z[0]) < 0.5:
                continue
            f = r - q
            a, b = (f[0] * z[1] - f[1] * z[0]) / x, (f[0] * u[1] - f[1] * u[0]) / x
            if 0 < a <= widest and 0 < b <= widest:
                bar(q - u, q + u * (a + e / 2), n, t)
                bar(r - z, r + z * (b + t / 2), m, e)
    return draw(v.shape, o) & ~v


def area(w, gap=12):
    """השטח שהקירות סוגרים, גם כשיש בהם פרצות של עד gap תאים. סגירה רגילה ממלאת גם את הפינות הפנימיות של קו
    המתאר, ואז הגג נחתך שם באלכסון. כאן מה שהסגירה הוסיפה נשאר רק אם הוא נוגע בחלל שבפנים, או שרובו מוקף קירות
    (חדר צר)."""
    r = gap // 2
    p = r + 2
    k = np.pad(w | spans(w, gap), p)
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    c = ni.binary_closing(k, x * x + y * y <= r * r + r)
    h = ni.binary_fill_holes(c)
    core = h & ~c
    L, n = ni.label(c & ~k)
    near = ni.binary_dilation(core)
    keep = np.zeros(n + 1, bool)
    for i, o in enumerate(ni.find_objects(L), 1):
        o = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in o)
        q = L[o] == i
        if (near[o] & q).any():
            keep[i] = True
            continue
        e = np.pad(q, 1)
        side = [np.roll(e, s, a)[1:-1, 1:-1] & ~q for s in (1, -1) for a in (0, 1)]
        keep[i] = sum((s & ~h[o]).sum() for s in side) < 0.3 * sum(s.sum() for s in side)
    return (k | core | keep[L])[p:-p, p:-p]


def vector(w, v):
    """w: כל הקירות, v: אלה שנמצאו. מחזיר (מצולעים של הקירות שנוספו, המסכה של מה שלא הפך לקטע: עמודים וגושים)."""
    solid = ni.binary_dilation(
        ni.binary_erosion(np.pad(w, FAT), np.ones((FAT + 1, FAT + 1))), np.ones((FAT + 1, FAT + 1))
    )[FAT:-FAT, FAT:-FAT]
    S, G, K, own, N, P, usual = pieces(w, v)
    Q = {}
    for k, I in N.items():  # מקום הצומת: החיתוך של הקווים שנפגשים בו
        M, b = np.eye(2) * 0.03, P[k] * 0.03
        for i in {own[j] for j in I}:
            c, _, n, _ = K[i]
            M = M + np.outer(n, n)
            b = b + n * (n @ c)
        q = np.linalg.solve(M, b)
        Q[k] = q if np.hypot(*(q - P[k])) < 4 else P[k]
    out = []
    for j, s in enumerate(S):
        c, u, n, t = K[own[j]]
        e = []
        on = lambda q: c + ((q - c) @ u) * u
        half = n * t / 2
        if s["old"]:  # פרצה בקיר שנמצא, שהמודל סתם
            q = np.clip(s["p"].round().astype(int), 0, np.array(w.shape) - 1)
            f = np.concatenate([[False], ~v[tuple(q.T)], [False]])
            I = np.flatnonzero(f[1:] != f[:-1])
            for i, k in zip(I[::2], I[1::2]):
                a, b = on(s["p"][max(0, i - 1)]) + 0.5, on(s["p"][min(len(q) - 1, k)]) + 0.5
                out.append(np.array([a + half, b + half, b - half, a - half]))
            continue
        for k, sign in ((s["a"], -1), (s["b"], 1)):
            q = Q[k]
            o = q - Q[s["b"] if k == s["a"] else s["a"]]
            o = o / max(np.hypot(*o), 1e-9)
            if len(N[k]) == 1:
                g = np.arange(0, FAT, 0.25)
                y = np.floor(P[k] + 0.5 + g[:, None] * o).astype(int)
                ok = (y >= 0).all(1) & (y < w.shape).all(1)
                h = np.where(ok, w[tuple(np.clip(y, 0, np.array(w.shape) - 1).T)], False)
                more = g[np.argmin(h)] if not h.all() else 0.0
                e.append(on(P[k]) + o * more)
            else:  # עד הדופן הרחוקה של הקיר הרחוק ביותר שנפגש כאן
                far = [
                    r / 2 + g
                    for i in N[k]
                    if own[i] != own[j]
                    for z, _, m, r in [K[own[i]]]
                    if abs(u @ m) > 0.3
                    for g in [((c + u * ((z - c) @ m) / (u @ m)) - on(q)) @ o]
                    if abs(g) <= 6
                ]
                e.append(on(q) + o * max(far, default=0.5))
        a, b = (x + 0.5 for x in e)
        if t >= 1.7 * usual and np.hypot(*(b - a)) < 2.5 * t:
            continue  # גוש קצר ועבה הוא לא קיר
        if np.hypot(*(b - a)) >= 0.5:
            out.append(np.array([a + half, b + half, b - half, a - half]))
    L, m = ni.label(w, EIGHT)
    lone = np.zeros_like(w)
    have = np.zeros(m + 1, bool)
    for s in S:
        have[L[tuple(np.clip(s["p"].round().astype(int), 0, np.array(w.shape) - 1).T)]] = True
    big = np.bincount(L.ravel(), minlength=m + 1) >= 4
    lone = (L > 0) & ~have[L] & big[L]
    return out, (lone | solid & w) & ~v


def lumps(w, v):
    """התאים של קיר מוצע ששייכים לגוש: קיר עבה מ-1.5 מ' (3 תאים עד האמצע) וגם עבה מכל קיר שנמצא, ותמיד קיר עבה מ-3 מ'.
    במצודות ובכנסיות יש קירות עבים באמת, ולכן הסף הולך אחרי מה שנמצא
    (06_layout_prior/results/options/criteria.md, K-4)."""
    r = min(6, max(3, int(ni.distance_transform_edt(np.pad(v, 1)).max()) + 1))
    n = w & ~v
    e = ni.distance_transform_edt(n) >= r
    return n & (ni.distance_transform_edt(~e) <= r) if e.any() else np.zeros_like(n)


def lean(t, v, wide=5):
    """תוכנית של הרשת הרגילה (קיר, פנים, חצר) בלי גושים. במקום שהיא לא החליטה איפה עובר הקיר יוצא ממנה כתם
    אטום. כתם של קיר מוצע שריבוע של wide תאים נכנס בו מוחלף בקו האמצע שלו, בעובי של שלושה תאים. v: הקירות
    שנמצאו, לא משתנים. הבדיקה: results/straight/notes.md."""
    w = t[0] | v
    k = ni.binary_opening(w & ~v, np.ones((wide, wide), bool))
    line = lines.thin(w) & ni.binary_dilation(k, EIGHT)
    return w & ~k | ni.binary_dilation(line, EIGHT) & w | v, t[1] | w, t[2] & ~w


def joined(w, v, free=None, widest=9):
    """התאים שסוגרים פתחים של עד widest תאים בקירות מוצעים: באמצע קיר, מקצה של קיר עד הקיר שמולו, ובפינה חסרה.
    הרשת משאירה פי שניים יותר פתחים רחבים וקצוות חופשיים מאשר בבניינים אמיתיים, ולכן חדרים שהיא מציעה נשארים
    פתוחים. את הדלתות מציב הכלל של scene.doors: אלה שהרשת משאירה כמעט לא קרובות לדלתות אמיתיות יותר ממקום
    מקרי.
    לא נסגרים: פתח בין שני קירות שנמצאו (v), רצפה שידוע שהיא שם (free), והמרווח שליד עמוד או גוש של עד 1 מ"ר.
    קטעים קצרים שביניהם עד חצי מטר נספרים יחד: כך הרשת מציירת לפעמים קיר. הבדיקות:
    results/straight/notes.md."""
    L, n = ni.label(ni.binary_dilation(w, EIGHT), EIGHT)
    L, _ = ni.label(spans((np.bincount(L[w], minlength=n + 1) >= 16)[L] & w, widest) & ~w, EIGHT)
    o = np.zeros_like(w)
    for i, b in enumerate(ni.find_objects(L), 1):
        b = tuple(slice(max(0, a.start - 1), a.stop + 1) for a in b)
        g = L[b] == i
        no = g & free[b] if free is not None else g & False
        if (ni.binary_dilation(g, EIGHT) & w[b] & ~v[b]).any() and no.sum() <= 0.25 * g.sum():
            o[b] |= g & ~no
    return o


def straight(t, v, k=1, free=None):
    """(קיר, פנים, חצר) של הצעה -> אותה הצעה עם קירות ישרים. v: הקירות שנמצאו, נשארים תא מול תא. free: איפה
    ידוע שאין קיר. כשהוא ניתן, גם פתחים נסגרים (joined), לפני היישור ואחריו: בלי זה היישור מוחק את הקצוות
    הקצרים שמשני צדי פתח, ושני חדרים מתאחדים. k > 1: גם הקירות החדשים לבדם ברשת עדינה פי k."""
    w = t[0] | v
    close = lambda a: np.zeros_like(a) if free is None else joined(a, v, free)
    w = w | close(w)
    P, rest = vector(w, v)
    new = draw(w.shape, P) | rest
    side = ni.binary_dilation(v, EIGHT) & ~v
    a = new & ~v
    core = a & ~side
    keep = ni.binary_dilation(core, EIGHT, iterations=2) & a
    new = core | keep  # תאים צמודים לדופן של קיר שנמצא, שאין מהם המשך: פירור
    gap = ni.binary_closing(np.pad(v, 4), EIGHT, iterations=2)[4:-4, 4:-4]
    new |= a & gap
    W = v | new
    more = close(W)
    W = W | more
    full = area(W)
    far = ni.binary_erosion(t[1] & ~ni.binary_dilation(full, EIGHT), EIGHT, iterations=2)
    full |= ni.binary_dilation(far, EIGHT, iterations=4) & t[1]
    court = ni.binary_dilation(t[2], EIGHT, iterations=2) & full & ~W
    o = (W, full | W, court)
    return o if k == 1 else (o, draw(w.shape, P, k) | np.kron(rest | more, np.ones((k, k), bool)))


def rooms(t):
    L, n = ni.label(t[1] & ~ni.binary_dilation(t[0]))
    return int((np.bincount(L.ravel(), minlength=n + 1)[1:] >= 24).sum())


def main(names):
    """הציון של ההצעות כמו שהמודל נתן אותן ואחרי יישור, על אותן דגימות שמורות של מבני הפיתוח."""
    import dev_dig as V

    Q = V.cases(V.sets())
    O = R / "results/straight"
    O.mkdir(parents=True, exist_ok=True)
    J = {}
    for n in names:
        P = np.unpackbits(np.load(V.ROOT / f"runs/dev_dig_{n}.npz")["P"], axis=-1).astype(bool)
        D, C, tm = [], [], time.time()
        for i, (s, kind, c, t, _) in enumerate(Q):
            if s == "synthetic":
                continue
            f, r = [], []
            for p in P[i]:
                q = straight((p[0] | c[0], p[1] | p[0] | c[0], p[2] & ~c[0]), c[0])
                assert (q[0] | ~c[0]).all()
                f.append([v for x in (p[0], q[0]) for v in (lines.f1(x | c[0], t[0], ~c[1]) or [np.nan] * 3)])
                r.append([rooms((p[0] | c[0], p[1] | c[0], p[2])), rooms(q), rooms(t)])
            D.append((s, i // 3, np.nanmean(f, 0)))
            C.append(np.mean(r, 0))
        F = np.array([d[2] for d in D])
        g = np.array([f"{d[0]}{d[1]}" for d in D])
        e = np.array([np.nanmean((F[:, 3] - F[:, 0])[g == k]) for k in np.unique(g)])
        r = np.random.default_rng(0)
        b = [np.nanmean(e[r.integers(len(e), size=len(e))]) for _ in range(4000)]
        J[n] = dict(
            cases=len(D),
            buildings=len(e),
            raw=np.nanmean(F[:, :3], 0).round(4).tolist(),
            straight=np.nanmean(F[:, 3:], 0).round(4).tolist(),
            diff=[round(float(x), 4) for x in (np.nanmean(e), *np.quantile(b, [0.05, 0.95]))],
            rooms=dict(zip(("raw", "straight", "real"), np.mean(C, 0).round(2).tolist())),
            seconds=round(time.time() - tm),
        )
        print(n, J[n], flush=True)
    (O / "dev.json").write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or ["facts_v2_s0_bare", "facts_v2_s0_facts"])

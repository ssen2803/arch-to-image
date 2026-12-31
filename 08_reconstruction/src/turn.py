"""המבנה עומד לאורך הצירים של הסצנה.

הסצנה בנויה מתאים, ולכן קיר שעומד באלכסון לרשת יוצא מדורג, והציור הופך כל מדרגה לאומנה. כאן מודדים את הזווית
של הקירות, ומסובבים את התוכנית כך שהם לאורך הרשת.
הזווית נשמרת: הגבעות, השדות והכיוונים שהדו"ח אומר ביחס לצפון מסובבים באותה מידה. התוכניות שמוצגות מלמעלה
נשארות עם הצפון למעלה.
"""

import numpy as np
from contourpy import contour_generator
from scipy import ndimage as ni
import scene as sc


def off(a, b):
    return (a - b + 45) % 90 - 45


def lines(w):
    """קווי המתאר של הקירות: [(כל הנקודות, קודקודי המצולע)], x ו-y בתאים."""
    o = []
    for c in contour_generator(z=np.pad(ni.gaussian_filter(np.pad(w, 1).astype(np.float32), 0.5), 1)).lines(0.5):
        k = int(((c - c.mean(0)) ** 2).sum(1).argmax())
        c = np.r_[c[k:-1], c[: k + 1]] - 2
        j = int(((c - c[0]) ** 2).sum(1).argmax())
        o.append((c, np.r_[sc.simplify(c[: j + 1], 0.3 / sc.CELL)[:-1], sc.simplify(c[j:], 0.3 / sc.CELL)]))
    return o


def angle(w, least=0.7, share=0.35):
    """הזווית במעלות, בין 45- ל-45, שבה רוב הקירות עומדים ביחס לרשת. 0 כשהם לאורכה, או כשאין להם כיוון אחד."""
    A, L = [], []
    for c, s in lines(w):
        i = 0
        for a, b in zip(s[:-1], s[1:]):  # כל צלע מותאמת לכל הנקודות שלה, חוץ מהקצוות
            e = i + 1 + int(np.hypot(*(c[i + 1 :] - b).T).argmin()) if i + 1 < len(c) else i
            q = c[i : e + 1]
            i = e
            n = np.hypot(*(b - a))
            t = np.minimum(np.hypot(*(q - a).T), np.hypot(*(q - b).T)) if len(q) else np.zeros(0)
            q = q[t > min(1.5, 0.3 * n)]
            if n * sc.CELL >= 1.5 and len(q) > 3:
                d = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][0]
                A.append(np.degrees(np.arctan2(d[1], d[0])))
                L.append(n)
    if not A:
        return 0.0
    A, L = np.array(A), np.array(L)
    G = np.arange(-45, 45, 0.5)
    g = G[int(np.argmax([(L**1.5 * np.clip(1 - np.abs(off(A, v)) / 4, 0, 1)).sum() for v in G]))]
    m = np.abs(off(A, g)) < 4
    g = float(off(g + np.average(off(A, g)[m], weights=L[m] ** 2), 0)) if m.any() else 0.0
    return round(g, 2) if abs(g) >= least and L[m].sum() >= share * L.sum() else 0.0


def spin(x, y, a):
    """(x, y) אחרי סיבוב ב-a מעלות. מהסצנה לצפון: a. מהצפון לסצנה: a-."""
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return c * x - s * y, s * x + c * y


def size(full, a):
    """רוחב הרשת שהמבנה המסובב נכנס לתוכה, סביב אותו מרכז. זוגי, ולא קטן מהרשת הקודמת."""
    n = full.shape[0]
    y, x = np.where(full)
    u, v = spin(x + 0.5 - n / 2, y + 0.5 - n / 2, -a)
    m = max(np.abs(u).max(), np.abs(v).max()) + 3 if len(x) else 0
    return max(n, 2 * int(np.ceil(m)))


def grid(n, N, a):
    """המקום ברשת הקודמת (n) של כל תא ברשת המסובבת (N)."""
    y, x = np.mgrid[:N, :N] + 0.5 - N / 2
    u, v = spin(x, y, a)
    return v + n / 2 - 0.5, u + n / 2 - 0.5


def mask(m, at, s=0.4):
    return ni.map_coordinates(ni.gaussian_filter(m.astype(np.float32), s), at, order=1, mode="constant") > 0.5


def near(m, at):
    return ni.map_coordinates(m, at, order=0, mode="constant")


def even(m, ax, k=11, r=2):
    """קירות לאורך הציר ax: שפת הקיר עוברת במקום שבו היא קיימת בחלק מסוים מתוך k תאים סביבה. החלק הזה נבחר לכל
    קיר לבד, קרוב לחצי, כך שהשטח שלו נשמר: סף אחד לכולם מעבה או מדקק אותם. נספר רק המקום שבו הקיר קיים, ולכן
    פתח נשאר פתוח וקיר לא מתארך."""
    if not m.any():
        return m
    E = ni.binary_dilation(m, np.ones((1, 2 * r + 1) if ax == 0 else (2 * r + 1, 1)))
    a, b = (ni.uniform_filter1d(v.astype(np.float32), k, axis=ax, mode="constant") for v in (m, E))
    L, n = ni.label(m, np.ones((3, 3)))
    L = L[tuple(ni.distance_transform_edt(L == 0, return_distances=False, return_indices=True))]
    area = lambda q: np.bincount(L[q], minlength=n + 1)
    best, o = np.full(n + 1, np.inf), np.zeros_like(m)
    for t in (0.5, 0.55, 0.45, 0.6, 0.4, 0.65, 0.7):
        q = E & (a > t * b + 1e-4) | m & (np.abs(a - t * b) <= 1e-4)
        d = np.abs(area(q) - area(m))
        o = np.where((d < best)[L], q, o)
        best = np.minimum(d, best)
    return o


def flat(m, still, run=8, gap=6, least=12):
    """קירות לאורך השורות. כל החלקים שעל אותו קו, גם מעבר לפתח של 3 מ', מקבלים שפה אחת, החציון שלהם: קיר ארוך
    ששפתו זזה בתא יוצא בציור כמו חזית עם מדרגה. שפה זזה בתא אחד לכל היותר, וקו שמשתנה יותר נשאר כמו שהוא.
    still: תאים שלא נוגעים בהם. גם קטע קצר שליד דלת מיושר, אם רוב העובי של הקו נמצא בו. בליטה של תא אחד מהקו
    נעלמת. קיר ניצב, ובליטה של חצי מטר ויותר, ממשיכים להישען על הקו."""
    H = ni.binary_opening(m & ~still, np.ones((1, run)))
    L, n = ni.label(ni.binary_dilation(H, np.ones((3, 2 * gap + 1))), np.ones((3, 3)))
    L = L * H
    o = m.copy()
    N = len(m)
    for k in range(1, n + 1):
        P = L == k
        c = np.where(P.any(0))[0]
        if len(c) < least:
            continue
        a, b = P[:, c].argmax(0), N - 1 - P[::-1][:, c].argmax(0)
        A, B = int(np.median(a)), int(np.median(b))
        ok = (np.abs(a - A) <= 1) & (np.abs(b - B) <= 1)
        if ok.mean() < 0.9:
            continue
        rest = [
            x
            for x in np.setdiff1d(np.arange(c[0], c[-1] + 1), c[ok])
            if m[A : B + 1, x].mean() > 0.5 and not still[A : B + 1, x].any()
        ]
        for x, i, j in [*zip(c[ok], a[ok], b[ok]), *((x, *(A + np.where(m[A : B + 1, x])[0][[0, -1]])) for x in rest)]:
            u, v = m[max(0, i - 2) : i, x][::-1], m[j + 1 : j + 3, x]
            if not u.all():
                o[min(i, A) - u[:1].sum() : A, x] = False
            if not v.all():
                o[B + 1 : max(j, B) + 1 + v[:1].sum(), x] = False
            o[A : B + 1, x] = True
    return o


def tidy(w, n=5):
    """אותם קירות עם שפה ישרה: בליטות ושקעים קצרים, שבאים מהסריקה ומהסיבוב, נעלמים. קיר אלכסוני, עמוד ושבר
    שעומד לבדו נשארים כמו שהם."""
    H, V = (ni.binary_opening(w, np.ones(s)) for s in ((1, n), (n, 1)))
    H, V = (w & ni.binary_dilation(a, np.ones(e)) & ~(b & ~a) for a, b, e in ((H, V, (3, 1)), (V, H, (1, 3))))
    rest = w & ~(H | V)
    rest = ni.binary_propagation(ni.binary_opening(rest, np.ones((2, 2))), mask=rest)
    o = even(H, 1) | even(V, 0) | rest
    k = sc.slanted(w)
    o = flat(flat(o, k).T, k.T).T
    o = np.where(k, w, o)
    L, n = ni.label(w, np.ones((3, 3)))
    back = np.bincount(L[o], minlength=n + 1) == 0
    back[0] = False
    o = o | back[L]  # קיר שנעלם כולו חוזר
    L, n = ni.label(w & ~o, np.ones((3, 3)))
    back = np.bincount(L[ni.distance_transform_edt(~o) > 2], minlength=n + 1) > 0
    back[0] = False
    o = o | back[L]  # וגם בליטה דקה: כל תא של קיר שנמצא רחוק חצי מטר לכל היותר מהקיר שנבנה
    return o


def inside(f, was, W):
    """שטח המבנה אחרי ששפות הקירות יושרו. מקום שהיה קיר ונשאר מחוץ לשפה החדשה שייך לחוץ, וכך גם תאים בודדים
    שנשארו שם. מה שנמצא מהצד השני של הקיר שייך לחדר."""
    F = f & ~W
    L, n = ni.label(F)
    c = lambda m: np.bincount(L[m], minlength=n + 1)
    out = c(F & ni.binary_dilation(~(f | W), border_value=1)) > 0
    return W | F & ~(out & ((c(F & ~was) == 0) | (c(F) < 16)))[L]


def plan(t, more, a=None):
    """(תוכנית, מה שנלווה לה) -> אותם דברים לאורך הרשת, עם שפות ישרות לקירות ועם turn: הזווית. מה שנחפר ומה
    שהוצע נקבע לכל תא לפי הקיר המקורי הקרוב אליו."""
    a = angle(t[0]) if a is None else a
    w, g, c = (np.asarray(m) > 0 for m in t)
    full = w | g | c
    n = len(w)
    N = size(full, a) if a else n
    at = grid(n, N, a)
    f = mask(full, at) if a else full
    C = more.get("C")
    C = C if C is None or not a else np.stack([mask(m, at) for m in C])
    W = mask(w, at) & f if a else w
    W = W if C is None else W | C[0]
    was = W
    W = tidy(W)
    f = inside(f, was, W)
    yard = (mask(c, at) if a else c) & f & ~W
    L = np.where(full & ~w, sc.rooms(w, full), -1)
    q = sc.Plan((W, f & ~W & ~yard, yard))
    q.cells = sc.carry(near(L + 1, at) - 1 if a else L, f & ~W) - (W | ~f)
    out = {k: v for k, v in more.items()}
    out["C"] = (
        C
        if C is None
        else np.stack(
            [W & C[0][tuple(ni.distance_transform_edt(~was, return_distances=False, return_indices=True))], C[1]]
        )
        if was.any()
        else C
    )
    if not a:
        return q, dict(out, turn=0.0)
    for k in ("fence", "upper"):
        v = more.get(k)
        if isinstance(v, np.ndarray) and v.ndim == 2:
            out[k] = mask(v, at)
    if more.get("share") is not None:
        out["share"] = near(more["share"], at)
    if more.get("part") is not None:
        p = near(more["part"], at)
        i = ni.distance_transform_edt(p == 0, return_distances=False, return_indices=True)
        out["part"] = np.where(f | W, p[tuple(i)], 0) if (p != 0).any() else p
    return q, dict(out, turn=a)


def rooms(M, t):
    """ההתאמה בין מילים לחדרים (match.link) מהתוכנית המקורית לתוכנית t שיצאה ממנה. מספרי החדרים זהים."""
    import match as mt

    R = {q["id"]: q for q in mt.rooms(t)}
    return [(e, [R[r["id"]] for r in S]) for e, S in M if all(r["id"] in R for r in S)]

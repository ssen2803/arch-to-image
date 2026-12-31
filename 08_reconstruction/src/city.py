"""העיר שמסביב: כשהאתר עמד בתוך עיר, בתים וסמטאות במקום שדות ועצים.

הכול אווירה מומצאת, ומסומן ככזה (MOOD). אין כאן טענה על אף בית: תוכנית של העיר לא נמצאת במערכת. מגיליון התקופה
באים רק חומר הקירות וסוג הגג.
"""

import copy
import numpy as np
from scipy import ndimage as ni
import scene as sc

# במטרים: רדיוס העיר, אורך גוש ועומקו (שתי שורות בתים גב אל גב), סמטה, חזית של בית
WIDE, BLOCK, DEEP, LANE, PLOT = 215.0, (26.0, 44.0), (17.0, 27.0), (2.8, 4.6), (8.0, 13.5)
# קומה, חלק האגפים עם קומה שנייה, הצלע הקצרה ביותר של בית, הרווח סביב המבנה שהדו"ח מתאר, והרחבה שלפני כניסה
STOREY, TWO, LEAST, FREE, SQUARE = 3.1, 0.36, 5.5, 7.0, 10.0
FIT = [
    (1, 1, 0, 0),
    *((f, 1, e * (1 - f) / 2, 0) for f in (0.75, 0.5) for e in (-1, 1)),
    *((1, f, 0, e * (1 - f) / 2) for f in (0.7, 0.5) for e in (-1, 1)),
    *((0.6, 0.6, e * 0.2, d * 0.2) for e in (-1, 1) for d in (-1, 1)),
]  # איך מגרש שחלקו תפוס מצטמצם: (חלק מהאורך, חלק מהעומק, לאן הוא זז)
cap = lambda roof: sc.EARTH if roof == "earth" else sc.ROOF


def lots(size, seed=0):
    """מגרשים סביב המרכז של סצנה ברוחב size: [(x, y, אורך, עומק, זווית, באיזה צד הסמטה)]. הרחובות מקבילים בערך
    לקירות של המבנה, כי הסצנה מסובבת לפיהם (turn.py)."""
    r = np.random.default_rng([seed, 11])
    c = size / 2
    O = []
    x = c - WIDE - r.uniform(0, 20)
    e = ni.gaussian_filter1d(r.standard_normal(72), 4, mode="wrap")
    e = WIDE * (0.88 + 0.1 * e / np.abs(e).max())  # e: שפת העיר, לא עיגול
    while x < c + WIDE:
        w = r.uniform(*BLOCK)
        y = c - WIDE - r.uniform(0, 25)
        while y < c + WIDE:
            h, a = r.uniform(*DEEP), r.normal(0, 1.2)
            t = np.radians(a)
            k = max(2, int(round(w / r.uniform(*PLOT))))
            for s in (-1, 1):
                q = np.r_[0, np.cumsum(r.uniform(0.8, 1.25, k))]
                q = q / q[-1] * w - w / 2
                for u0, u1 in zip(q, q[1:]):
                    u, v = (u0 + u1) / 2, s * h / 4
                    X, Y = x + w / 2 + u * np.cos(t) - v * np.sin(t), y + h / 2 + u * np.sin(t) + v * np.cos(t)
                    if np.hypot(X - c, Y - c) < e[int(np.degrees(np.arctan2(Y - c, X - c)) % 360 // 5) % 72]:
                        O.append((X, Y, u1 - u0, h / 2, a, s))
            y += h + r.uniform(*LANE)
        x += w + r.uniform(*LANE)
    return O


def settle(Q, free):
    """איפה בית באמת עומד: [(מספר, x, y, אורך, עומק, זווית, צד)]. free: רשת של מטר, ומחוץ לה תמיד פנוי. מגרש
    שחלקו תפוס מצטמצם לחלק הפנוי שלו, וכשגם זה לא מספיק הוא נשאר ריק."""
    H, W = free.shape
    O = []
    for i, (x, y, L, D, a, s) in enumerate(Q):
        c, d = np.cos(np.radians(a)), np.sin(np.radians(a))
        for fu, fv, du, dv in FIT:
            l, w, p, q = L * fu, D * fv, L * du, D * dv
            X, Y = x + p * c - q * d, y + p * d + q * c
            if min(l, w) < LEAST:
                continue
            u, v = np.meshgrid(np.linspace(-l / 2, l / 2, int(l) + 2), np.linspace(-w / 2, w / 2, int(w) + 2))
            j, k = np.floor(Y + u * d + v * c).astype(int), np.floor(X + u * c - v * d).astype(int)
            ok = (j >= 0) & (k >= 0) & (j < H) & (k < W)
            if free[j[ok], k[ok]].all():
                O.append((i, X, Y, l, w, a, s))
                break
    return O


def form(q, seed, u, v):
    """גובה הגג של בית מעל הקרקע שלו, בנקודות (u, v) של הרשת שלו: 0 בחצר, 1- מחוץ לבית. גם הקווים שבין האגפים,
    לאורך ולעומק. אותו בית יוצא זהה ברשת העדינה וברשת הגסה."""
    i, _, _, L, D, _, s = q
    r = np.random.default_rng([seed, 12, i])
    nx, ny = 1 + (L > 6.5) + (L > 11.5), 1 + (D > 7.5)
    cut = lambda n, W: (lambda k: k[:-1] / k[-1] * W - W / 2)(np.cumsum(r.uniform(0.8, 1.25, n)))
    a, b = cut(nx, L), cut(ny, D)
    F = np.where(r.random((ny, nx)) < TWO, 2, 1)
    if nx * ny > 3 and r.random() < 0.8:
        F[0 if s > 0 else -1, r.integers(nx)] = 0  # החצר בצד שרחוק מהסמטה
    T = np.where(F > 0, F * STOREY - 0.2 + r.uniform(-0.2, 0.35, F.shape), 0).astype(np.float32)
    return (
        np.where((abs(u) < L / 2) & (abs(v) < D / 2), T[np.searchsorted(b, v), np.searchsorted(a, u)], np.float32(-1)),
        a,
        b,
        T,
        r,
    )


def raised(S, q, base, seed, roof):
    """בית אחד בסצנה: אגפים בגבהים שונים, מעקה, חצר, דלת עץ לסמטה וחלונות קטנים."""
    i, x, y, L, D, a, s = q
    u, v, at = sc.rect(S, (x, y), L, D, a)
    t, ca, cb, T, r = form(q, seed, u, v)
    yy, xx = np.mgrid[: u.shape[0], : u.shape[1]]
    yy, xx = yy + at[0], xx + at[1]
    ok = (yy >= 0) & (xx >= 0) & (yy < S.n[0]) & (xx < S.n[1])
    g = S.g[yy.clip(0, S.n[0] - 1), xx.clip(0, S.n[1] - 1)] - 0.3
    up, yard = (t > 0) & ok, (t == 0) & ok
    low = ni.minimum_filter(t, 5)
    rim = up & (low < t - 0.3)
    top = base + t
    S.add(up & ~rim, g, top - 0.12, sc.WALL, sc.MOOD, at)
    S.add(up & ~rim, top - 0.12, top, cap(roof), sc.MOOD, at)
    S.add(rim, g, top + 0.4, sc.WALL, sc.MOOD, at)
    S.gm[yy[yard], xx[yard]] = sc.COURT
    S.add(yard & (low < 0), g, base + 2.2, sc.WALL, sc.MOOD, at)
    S.lot[yy[ok & (t >= 0)], xx[ok & (t >= 0)]] = i + 1
    U = np.r_[-L / 2, ca, L / 2]
    door = int(r.integers(len(U) - 1))
    for side in (s, -s):  # חלונות בחזית ובגב, ודלת בחזית. לצדדים צמודים בתים אחרים
        near = up & (D / 2 - side * v < 0.3) & (D / 2 - side * v > 0)
        for k, (u0, u1) in enumerate(zip(U, U[1:])):
            h = float(T[-1 if side > 0 else 0, k])
            m = (u0 + u1) / 2 + r.uniform(-0.5, 0.5)
            if h <= 0:
                continue
            for z in [h - 1.05] if h < 4 else [h - 1.05, h - 1.05 - STOREY]:
                if r.random() < 0.75 and not (side == s and k == door and z < 2.6):
                    sc.carve(S, near & (abs(u - m) < 0.19), at, base + z, 0.55)
            if side == s and k == door:
                n = near & (abs(u - m) < 0.55)
                if n.any():
                    z = float(g[n].mean()) + 0.3
                    sc.carve(S, n, at, z, 1.95)
                    S.add(n & (D / 2 - side * v > 0.16), z, z + 1.95, sc.WOOD, sc.MOOD, at)
    if yard.any() and r.random() < 0.35 and yard.sum() * S.res**2 > 9:
        j = np.argmax(ni.distance_transform_edt(yard))
        sc.tree(S, xx.flat[j] * S.res, yy.flat[j] * S.res, r.uniform(3.4, 4.6), r.uniform(1.1, 1.6), r, z=base)


def beyond(far, H, level, seed, roof, zone=None):
    """אותם בתים בטבעת הקרובה של השטח שמחוץ לסצנה (terrain.rings), וגם אלה שחוצים את הגבול שלה. במקום שבו יש
    עיר (zone) אין עצים ושדות, גם אם בית שעמד שם הוסר (cleared)."""
    n, res = far["z"].shape[0], far["res"]
    T = np.full((n, n), -1.0, np.float32)
    B = np.zeros((n, n), np.float32)
    E = np.zeros((n, n), bool)
    for q, z in zip(H, level):
        i, x, y, L, D, a, s = q
        k = int(np.hypot(L, D) / 2 / res) + 2
        cy, cx = int((y - far["at"]) / res), int((x - far["at"]) / res)
        y0, y1, x0, x1 = (min(max(c, 0), n) for c in (cy - k, cy + k + 1, cx - k, cx + k + 1))
        w = np.s_[y0:y1, x0:x1]
        Y, X = np.mgrid[w]
        if not Y.size:
            continue  # בית שכולו מחוץ לטבעת
        X, Y = (X + 0.5) * res + far["at"] - x, (Y + 0.5) * res + far["at"] - y
        c, d = np.cos(np.radians(a)), np.sin(np.radians(a))
        t = form(q, seed, X * c + Y * d, Y * c - X * d)[0]
        m = t >= 0
        T[w][m] = t[m]
        B[w][m] = z
        E[w][m] = ((t > 0) & (ni.minimum_filter(t, 1 + 2 * int(round(0.5 / res))) < t - 0.3))[
            m
        ]  # מעקה סביב כל גג, כמו בבתים שבתוך הסצנה (raised). בלעדיו הצייר הפך את הגגות הרחוקים לגגות רעפים
    k = int(round(6 / res))
    urban = ni.binary_closing(np.pad(T >= 0, 2 * k), iterations=k)[2 * k : -2 * k, 2 * k : -2 * k] | ni.binary_dilation(
        T >= 0, iterations=2
    )
    urban = urban if zone is None else urban | zone
    z = np.where(urban, far["base"], far["z"])
    mat = np.where(urban, sc.PATH, far["mat"]).astype(np.uint8)
    up = T > 0
    z = np.where(up, B + T + 0.4 * E, z).astype(np.float32)
    mat[up] = cap(roof)
    mat[E] = sc.WALL
    mat[T == 0] = sc.COURT
    mat[ni.maximum_filter(T, 3) > ni.minimum_filter(T, 3) + 1.5] = (
        sc.WALL
    )  # גם התא שלמרגלות הקיר: הגובה בין שני תאים הוא מדרון, והחצי התחתון שלו לוקח את החומר של התא הנמוך
    return dict(far, z=z, base=np.where(urban, z, far["base"]).astype(np.float32), mat=mat, urban=urban)


def fine(far, mid, wide=340.0, k=2):
    """הטבעת הקרובה פעם נוספת, בתאים קטנים פי k, רק סביב הסצנה (mid: האמצע שלה). בתאים של חצי מטר קיר של בית נמרח."""
    res = far["res"]
    n = far["z"].shape[0]
    a = int(np.clip(round((mid - wide / 2 - far["at"]) / res), 0, n))
    b = min(n, a + int(wide / res))
    big = lambda v: ni.zoom(v[a:b, a:b], k, order=1, mode="nearest", grid_mode=True).astype(np.float32)
    return dict(
        far,
        z=big(far["z"]),
        base=big(far["base"]),
        mat=np.kron(far["mat"][a:b, a:b], np.ones((k, k), np.uint8)),
        res=res / k,
        at=far["at"] + a * res,
    )


def put(S, busy, seed=0, roof="plaster", side=None, clear=None):
    """בונה את העיר סביב מה שכבר עומד בסצנה, ומחזיר את הבתים. busy: רשת של מטר, המבנה שהדו"ח מתאר. clear: מה
    שחייב להישאר פנוי, ובתים עומדים ממש על שפתו: כיכר, רחוב, בריכה. side: (x, y, כיוון במעלות) כשהעיר רק מצד
    אחד, כמו בשער."""
    free = ni.distance_transform_edt(~busy) > FREE
    free &= True if clear is None else ni.distance_transform_edt(~clear) > 1.5
    Q = lots(S.n[0] * S.res, seed)
    if side:
        a = np.radians(side[2])
        Q = [q for q in Q if (q[0] - side[0]) * np.sin(a) - (q[1] - side[1]) * np.cos(a) > 6]
    H = settle(Q, free)
    S.lot = np.zeros(S.n, np.uint16)
    far = S.far[0] if S.far else None
    n = S.n[0]
    Z = [sc.ground(S, q[1], q[2]) for q in H]
    size = n * S.res
    for q, z in zip(H, Z):
        k = (q[3] + q[4]) / 2
        if -k < q[1] < size + k and -k < q[2] < size + k:
            raised(S, q, z, seed, roof)
    S.town = dict(
        houses=list(zip(H, Z)),
        seed=seed,
        roof=roof,
        open=S.far,
        far=[fine(far, size / 2), far] if far is not None else [],
    )
    if far is not None:
        S.far = [*(beyond(q, H, Z, seed, roof) for q in S.town["far"]), *S.far[1:]]
    k = int(round(1 / S.res))
    a = np.pad(S.lot[::k, ::k] > 0, 60)
    d = ni.distance_transform_edt(~a) < 42
    m = S.urban = (ni.distance_transform_edt(d) > 38)[60:-60, 60:-60]
    m = np.kron(m, np.ones((k, k), bool))[:n, :n]
    S.gm[m & np.isin(S.gm, (sc.GROUND, sc.GRASS)) & (S.lot == 0)] = sc.PATH
    return H  # בין הבתים האדמה דרוכה, גם ברחבה שסביב המבנה


def without(S):
    """הסצנה בלי העיר, רק כדי לבחור מאיפה מסתכלים."""
    if getattr(S, "town", None) is None:
        return S
    q = copy.copy(S)
    q.mat = np.where((S.lot > 0)[None], 0, S.mat).astype(np.uint8)
    q.far = S.town["open"]
    return q


def crowns(S, m):
    """הצמרות של העצים שעומדים בחצרות m, גם מה שבולט מעבר לגדר. בלי זה, כשבית מוסר, נשארת באוויר צמרת בלי גזע."""
    leaf = (S.mat == sc.LEAF) & (S.src == sc.MOOD)
    n = ni.label(leaf.any(0))[0]
    i = np.unique(n[m])
    return leaf & np.isin(n, i[i > 0])[None]


def cleared(S, eye, P, wide=3.0):
    """מסיר את הבתים המומצאים שעומדים בין העין לבין המבנה (P: הנקודות שלו). הם אווירה, ואסור שיסתירו את מה
    שהדו"ח מתאר. מבנה גדול רואים מנקודה שמחוץ לסצנה, ולכן גם הבתים שבטבעות שסביבה נבנים שוב, בלי אלה
    שהוסרו."""
    t = getattr(S, "town", None)
    if t is None or not t["houses"]:
        return S
    P = np.array(P, float)[:, :2]
    e = np.array(eye[:2])
    c = P.mean(0) - e
    c /= np.hypot(*c)
    n = np.array([-c[1], c[0]])
    far, x = (P - e) @ c, (P - e) @ n
    y, X = np.mgrid[: S.n[0], : S.n[1]] * S.res
    f, u = (X - e[0]) * c[0] + (y - e[1]) * c[1], (X - e[0]) * n[0] + (y - e[1]) * n[1]
    lo, hi = (x / far).min(), (x / far).max()
    hit = (f > -6) & (f < far.max()) & (u > lo * f - wide) & (u < hi * f + wide)
    ids = set(np.unique(S.lot[hit]).tolist())
    for q, _ in t["houses"]:
        r = np.hypot(q[3], q[4]) / 2
        v = np.array(q[1:3]) - e
        a, b = float(v @ c), float(v @ n)
        if (
            -6 - r < a < far.max() + r
            and lo * max(a, 0) - wide - r < b < hi * max(a, 0) + wide + r
            and not (0 < q[1] < S.n[1] * S.res and 0 < q[2] < S.n[0] * S.res)
        ):
            ids.add(q[0] + 1)
    m = np.isin(S.lot, [k for k in ids if k > 0])
    left = [(q, z) for q, z in t["houses"] if q[0] + 1 not in ids]
    if t["far"]:
        S.far = [
            *(
                beyond(q, [h for h, _ in left], [z for _, z in left], t["seed"], t["roof"], w["urban"])
                for q, w in zip(t["far"], S.far)
            ),
            *t["open"][1:],
        ]
    S.town = dict(t, houses=left)
    k = m[None] & (S.src == sc.MOOD) | crowns(S, m)
    S.lo[k] = S.hi[k] = S.mat[k] = S.src[k] = 0
    S.lot[m] = 0
    S.gm[m] = sc.PATH
    return S


def apart(o):
    """צילום של הסצנה (Render.shoot), כשהבתים המומצאים מסומנים בו כקרקע. כך המספר "כמה מקווי המבנה נשמרו
    בציור" מודד רק את המבנה שהדו"ח מתאר."""
    from paint_view import CITY

    return dict(o, mat=np.where(tagged(o["mat"], o["src"]) == CITY, sc.GROUND, o["mat"]).astype(np.uint8))


def tagged(mat, src):
    """החומרים של התמונה, כשבית מומצא מסומן ב-CITY: הצייר מקבל עליו תיאור של בתים, ולא של המבנה שהדו"ח מתאר."""
    from paint_view import CITY

    return np.where(
        (src == sc.MOOD) & np.isin(mat, (sc.WALL, sc.ROOF, sc.EARTH, sc.LINTEL, sc.WOOD)), CITY, mat
    ).astype(np.uint8)

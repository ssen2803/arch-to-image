"""סצנה -> מלבנים שהדפדפן מסובב בזמן אמת (app/viewer.js), בלי כרטיס מסך ובלי ספריות.

כל מלבן נושא חומר, מקור, והמקור של בסיס העמודה שלו. פנים של קיר שהמודל הציע נושאות גם אחוז: כמה הצעות מסכימות
עליו, או כמה קירות כאלה היו נכונים (from_report.load_plan). פנים שחלק ממקור אחר מסתיר נשמרות עם סימון מה מסתיר
אותן: כך אפשר להוריד שכבה (למשל כל מה שהוא כלל) ולראות מה נשאר מתחתיה.
הקובץ: אורך הכותרת (4 בתים), כותרת JSON, ואז המערכים לפי ההיסטים שבכותרת. הכול דחוס ב-gzip.

  python src/mesh.py quarter            out/quarter/model.bin, מהסצנה של quarter.py
  python src/mesh.py site NAME ...      model.bin לאתרים שכבר נבנו, בלי לצייר אותם שוב
  python src/mesh.py marks NAME ...     רק הסימונים מהדו"ח בקובץ שקיים. הצבעים של התקופה והמצלמה נשארים
"""

import gzip, json, struct, sys
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import scene as sc
from render3d import DEV, outward, ways

UNIT = 0.02
FAR = 10**6
QUAD = np.dtype([("at", "<i2", 3), ("size", "<u2", 2), ("pad", "<u2"), ("attr", "<u4"), ("n", "i1", 4)])
WAYS = (0, 1), (0, -1), (1, 0), (-1, 0)  # מזרח, מערב, דרום, צפון. 4: למעלה, 5: למטה
SOFT = sc.LEAF, sc.VINE
ROUGH = sc.RUBBLE, sc.GRAIN, sc.LEAF, sc.VINE
LAND = (
    sc.SOIL,
    sc.GRASS,
)  # ROUGH: גובה מעוגל ל-10 ס"מ. LAND: תלמים ועשב נמוך הופכים לצבע של הקרקע. בלי זה שדה חרוש לבדו הוא חצי מהקובץ


def columns(S, cell):
    """הסצנה בתאים של cell מטרים. בכל עמודה המקטעים ממוינים מלמטה למעלה ולא חופפים (התחתון קובע). גבהים
    ביחידות של UNIT."""
    s = max(1, int(round(cell / S.res)))
    cut = lambda a: a[..., s // 2 :: s, s // 2 :: s]
    lo, hi = (np.round(cut(a) / UNIT).astype(np.int32) for a in (S.lo, S.hi))
    mat, src = cut(S.mat).copy(), cut(S.src).copy()
    g = np.round(cut(S.g) / UNIT).astype(np.int32)
    gm = cut(S.gm).copy()
    mat[hi <= lo] = 0
    low = np.isin(mat, LAND) & (hi - g < 0.5 / UNIT)
    gm = np.where(low.any(0), np.where(low, mat, 0).max(0), gm)
    mat[low] = 0
    q = np.isin(mat, ROUGH)
    k = int(round(0.1 / UNIT))
    hi[q], lo[q & (lo > g + k)] = (
        (np.round(hi[q] / k) * k).astype(np.int32),
        (np.round(lo[q & (lo > g + k)] / k) * k).astype(np.int32),
    )
    mat[hi <= lo] = 0
    lo[mat == 0] = FAR
    i = np.argsort(lo, 0, kind="stable")
    lo, hi, mat, src = (np.take_along_axis(a, i, 0) for a in (lo, hi, mat, src))
    top = g.copy()
    for k in range(len(lo)):
        lo[k] = np.maximum(lo[k], top)
        mat[k][hi[k] <= lo[k]] = 0
        top = np.where(mat[k] > 0, hi[k], top)
    return lo, hi, mat, src, g, gm, s * S.res


def faces(lo, hi, mat, src, g):
    """(כיוון, שורה, עמודה, מגובה, עד גובה, חומר, מקור, מקור הבסיס, מה מסתיר) של כל הפנים, תא אחר תא."""
    K, H, W = lo.shape
    first = (mat > 0).argmax(0)[None]
    base = np.take_along_axis(src, first, 0)[0]
    o = []
    p = lambda a, v=0: np.pad(a, ((0, 0), (1, 1), (1, 1)), constant_values=v)
    L, U, M, R = p(lo), p(hi), p(mat), p(src)
    G = np.pad(g, 1, mode="edge")

    def emit(d, k, y, x, a, b, m, s, q, c):
        if k.any():
            o.append(
                [np.full(int(k.sum()), d, np.int32)]
                + [np.broadcast_to(v, k.shape)[k].astype(np.int32) for v in (y, x, a, b, m, s, q, c)]
            )

    for k in range(K):
        y, x = np.nonzero(mat[k])
        at = y, x
        if not len(y):
            continue
        a, b, m, s, q = lo[k][at], hi[k][at], mat[k][at], src[k][at], base[at]
        for d, others in ((4, range(k + 1, K)), (5, range(k))):
            c = np.zeros_like(s)
            z = b if d == 4 else a
            for i in others:
                t = (mat[i][at] > 0) & (np.abs((lo[i][at] if d == 4 else hi[i][at]) - z) <= 1)
                c = np.where(t, src[i][at], c)
            # c == s: פנים בין שני מקטעים מאותו מקור, שאף פעם לא נראות
            emit(d, c != s, y, x, z + (d == 5) * (z <= g[at] + 1), z, m, s, q, c)
        for d, (dy, dx) in enumerate(WAYS):
            n = y + 1 + dy, x + 1 + dx
            z = np.maximum(a, G[n])
            for i in range(K):
                on = M[i][n] > 0
                l, u, c = L[i][n], U[i][n], R[i][n]
                e = np.minimum(b, l)
                emit(d, on & (e > z), y, x, z, e, m, s, q, 0)
                e0, e1 = np.maximum(z, l), np.minimum(b, u)
                emit(d, on & (e1 > e0) & (c != s), y, x, e0, e1, m, s, q, c)
                z = np.where(on, np.maximum(z, u), z)
            emit(d, b > z, y, x, z, b, m, s, q, 0)
    for d, (dy, dx) in enumerate(WAYS):
        t = G[1 + dy : H + 1 + dy, 1 + dx : W + 1 + dx]
        y, x = np.nonzero(g - t > 0.2 / UNIT)
        emit(d, np.ones(len(y), bool), y, x, t[y, x], g[y, x], sc.WALL, sc.RULE, 0, 0)  # דופן של בריכה או של בור
    return [np.concatenate(v) for v in zip(*o)] if o else [np.zeros(0, np.int32)] * 9


def along(y, x, n, shape, r=7, like=0.7, turns=2):
    """ממוצע של כיווני הקיר לאורכו: רק תאי קיר שכנים שהכיוון שלהם דומה. בלי זה, כל מדרגה של קיר אלכסוני מקבלת
    גוון אחר, ובאור שטוח רואים פסים. פינות נשארות חדות."""
    i = np.unique(y.astype(np.int64) * shape[1] + x, return_index=True)[1]
    y, x, n = y[i], x[i], n[i]
    N = np.zeros((shape[0] + 2 * r, shape[1] + 2 * r, 2), np.float32)
    at = y + r, x + r
    for _ in range(turns):
        N[at] = n
        o = np.zeros_like(n)
        for a in range(-r, r + 1):
            for b in range(-r, r + 1):
                if a * a + b * b <= r * r:
                    q = N[at[0] + a, at[1] + b]
                    o += q * ((q * n).sum(1) > like)[:, None]
        n = o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-6)
    N[at] = n
    return N[r:-r, r:-r]


def steps(d, y, x, shape):
    """פנים ברוחב של עד שני תאים: מדרגה בקיר שכמעט מקביל לרשת, ולא קיר בפני עצמו."""
    o = np.zeros(len(d), bool)
    for e in range(4):
        k = d == e
        E = np.zeros(shape, bool)
        E[y[k], x[k]] = True
        o[k] = (E & ~ni.binary_opening(E, np.ones((3, 1) if e < 2 else (1, 3))))[y[k], x[k]]
    return o


def normals(f, lo, hi, mat, g, cell, core=None):
    """כיוון הפנים לתאורה. קיר אלכסוני בנוי ממדרגות של תא, ולכן הכיוון שלו נלקח מהסביבה, כמו ב-render3d.py.
    ערכים שלמים בין 127- ל-127.
    הסביבה נבדקת בגובה של הפנים עצמן, כדי שגם קיר של קומה שנייה, או קיר מתחת לגג של אכסדרה, יידע לאן הוא פונה.
    גם הדופן הנמוכה של כל מדרגה בגג משופע מקבלת את הכיוון של השיפוע. בלי זה הופיעו פסים על כל הגג. core:
    המרכזים של עמודים עגולים (scene.centres)."""
    d, y, x, a, b, m = f[:6]
    top = np.maximum(np.where(mat > 0, hi, -FAR).max(0), g)
    free = sc.under(lo, hi, mat, g, cell, UNIT)
    k = 9
    H, W = g.shape
    at = lambda q, dy, dx: q[(y + dy).clip(0, H - 1), (x + dx).clip(0, W - 1)].astype(np.float32)
    F = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], np.float32)[d]
    n = F.copy()
    v = np.flatnonzero(d < 4)
    thin = steps(d, y, x, (H, W))
    level = np.maximum(1, np.round(((a + b) / 2 - g[y, x])[v] * UNIT / 0.25)).astype(int)
    send = lambda q: torch.from_numpy(q).to(DEV)
    for l in np.unique(level):
        for e in range(4):
            i = v[(level == l) & (d[v] == e)]
            if not len(i):
                continue
            y0, x0 = max(0, y[i].min() - 2 * k), max(0, x[i].min() - 2 * k)
            c = np.s_[y0 : y[i].max() + 2 * k + 1, x0 : x[i].max() + 2 * k + 1]
            Y, X = y[i] - y0, x[i] - x0
            q = (
                ways(
                    *(send(((v - g)[c] * UNIT).astype(np.float32)) for v in (free, top)),
                    l * 0.25,
                    send(Y),
                    send(X),
                    (1, 0, 3, 2)[e],
                    k,
                )
                .cpu()
                .numpy()
            )
            q /= np.maximum(np.linalg.norm(q, axis=1), 1e-6)[:, None]
            q = along(Y, X, q, g[c].shape)[Y, X]
            t = (q * F[i, :2]).sum(1)
            ok = (t >= 0.25) | (t > -0.05) & thin[i] & (np.linalg.norm(q, axis=1) > 0.5)
            n[i[ok], :2] = q[ok]
    for q in core[0] if core else ():
        c, z = core[1][q[y, x]], (a + b) / 2 * UNIT
        i = (d < 4) & (z > c[:, 2]) & (z < c[:, 3])
        p = np.c_[(x + 0.5 + F[:, 0] / 2) * cell, (y + 0.5 + F[:, 1] / 2) * cell] - c[:, :2]
        n[i, :2] = outward(*(torch.from_numpy(v[i].astype(np.float32)) for v in (p, c))).numpy()
    soft = np.isin(m, SOFT) & (d < 4)
    c = (a + b) / 2 * UNIT
    t = at(top, 0, 0) * UNIT
    n[soft] += np.array([0, 0, 1.0]) * np.clip((c - t + 1.0) / 1.05, -1, 1)[soft, None]
    bow = (m == sc.ROOF) & (d < 5) & sc.curved(np.where(mat > 0, lo * UNIT, 0), hi * UNIT, mat, g * UNIT)[y, x]
    q = (m == sc.TILE) & ((d == 4) | (d < 4) & ((b - a) * UNIT < 0.9 * cell)) | bow & (
        (d == 4) | ((b - a) * UNIT < 2.2 * cell)
    )
    s = max(1, int(round(0.125 / cell)))
    lim = lambda v: np.clip(v * UNIT, -0.5, 0.5)
    n[q] = np.c_[
        lim(at(top, 0, -s) - at(top, 0, s)), lim(at(top, -s, 0) - at(top, s, 0)), np.full(len(d), 2 * s * cell)
    ][q]
    n = np.round(n / np.linalg.norm(n, axis=1, keepdims=True) * 31) * 4
    n[bow & ~n[:, :2].any(1), 0] = 4
    return n.astype(np.int8)  # הדפדפן מזהה כיפה לפי השיפוע, ולכן גם ראש הכיפה מקבל שיפוע קטן


def runs(keys, r):
    """תאים עוקבים (r עולה באחד) שכל המפתחות שלהם שווים -> מפתחות, התחלה ואורך."""
    i = np.lexsort((r, *keys))
    r = r[i]
    keys = [k[i] for k in keys]
    new = np.ones(len(r), bool)
    new[1:] = (np.diff(r) != 1) | np.any([k[1:] != k[:-1] for k in keys], 0)
    s = np.flatnonzero(new)
    return [k[s] for k in keys], r[s], np.diff(np.append(s, len(r)))


def quads(S, cell=0.125):
    """סצנה -> (מלבנים, גובה הקרקע, חומר הקרקע, גודל התא)."""
    lo, hi, mat, src, g, gm, cell = columns(S, cell)
    f = faces(lo, hi, mat, src, g)
    k = max(1, int(round(cell / S.res)))
    vote = np.zeros(g.shape, np.int32) if S.share is None else S.share[k // 2 :: k, k // 2 :: k].astype(np.int32)
    n = normals(f, lo, hi, mat, g, cell, sc.centres(S, cell)).astype(np.int32) & 255
    n = n[:, 0] | n[:, 1] << 8 | n[:, 2] << 16
    d, y, x, a, b, m, s, q, c = f
    attr = m | s << 5 | q << 8 | c << 11 | d << 14 | np.where(q == sc.MODEL, vote[y, x], 0) << 17
    o = []  # 7 הסיביות מ-17: אחוז ועוד 1, או 0

    def add(X, Y, Z, u, v, attr, n):
        z = np.zeros(len(X), QUAD)
        z["at"], z["size"], z["attr"] = np.c_[X, Y, Z], np.c_[u, v], attr
        z["n"] = np.c_[n & 255, n >> 8 & 255, n >> 16 & 255, n * 0].astype(np.uint8).view(np.int8)
        o.append(z)

    for e in (0, 2):
        k = (d >= e) & (d < e + 2)
        p, r = ((x, y), (y, x))[e // 2]
        (A, P, z0, z1, N), r0, u = runs([v[k] for v in (attr, p + (d == e), a, b, n)], r[k])
        X, Y = ((P, r0), (r0, P))[e // 2]
        add(X, Y, z0, u, z1 - z0, A, N)
    k = d > 3
    (A, Y, Z, N), X, u = runs([v[k] for v in (attr, y, a, n)], x[k])
    (A, X, u, Z, N), Y, v = runs([A, X, u, Z, N], Y)
    add(X, Y, Z, u, v, A, N)
    return np.concatenate(o), g, gm, cell


def pinned(S, r=1.0):
    """הסימונים מהדו"ח (S.places: מספרים ומתקנים), ולכל מקום top: הגובה של הקרקע, ושל הראש של כל מקור (1 עד 6) עד
    r מטרים ממנו. הסימון מרחף מעל מה שמוצג, גם כשהמשתמש מוריד שכבה. עצים וצמחים לא נספרים."""
    k = int(round(r / S.res))

    def top(x, y):
        i, j = (int(np.clip(v / S.res, 0, n - 1)) for v, n in zip((y, x), S.n))
        w = np.s_[:, max(0, i - k) : i + k + 1, max(0, j - k) : j + k + 1]
        M, H, Q, z = S.mat[w], S.hi[w], S.src[w], float(S.g[i, j])
        T = [z] + [float(H[(M > 0) & (Q == s) & (s != sc.MOOD)].max(initial=z)) for s in range(1, 7)]
        return [round(v, 2) for v in T]

    return [
        dict(p, at=[[round(float(v), 2) for v in q] for q in p["at"]], top=[top(*q) for q in p["at"]]) for p in S.places
    ]


def packed(head, body):
    head += b" " * (-len(head) % 4)
    return gzip.compress(struct.pack("<I", len(head)) + head + body, 6)


def opened(b):
    """קובץ -> (הכותרת, המערכים)."""
    b = gzip.decompress(b)
    n = struct.unpack("<I", b[:4])[0]
    return json.loads(b[4 : 4 + n]), b[4 + n :]


def pack(S, colors, sources, cell=0.125, **more):
    """קובץ אחד לצפייה. colors, sources: צבעי החומרים והמקורות, 0 עד 255. more: כותרת, מצלמה וטקסטים לממשק."""
    q, g, gm, cell = quads(S, cell)
    H, W = g.shape
    k = max(1, int(round(0.25 / cell)))
    land = gm[k // 2 :: k, k // 2 :: k]
    dry = (
        ni.maximum_filter(np.where(gm == sc.WATER, -FAR, g), int(round(9 / cell)) | 1) if (gm == sc.WATER).any() else g
    )
    dry = np.where(gm == sc.WATER, dry, g)
    j = max(1, int(round(1 / cell)))
    high = dry[::j, ::j] if np.ptp(dry) > 2 else np.zeros((0, 0), np.int32)
    i = max(1, int(round(0.5 / S.res)))
    t = np.maximum(S.g, np.where(S.mat > 0, S.hi, -1e5).max(0))
    t = t[: t.shape[0] // i * i, : t.shape[1] // i * i].reshape(t.shape[0] // i, i, t.shape[1] // i, i).mean((1, 3))
    t = np.round(ni.uniform_filter(t, 13, mode="nearest") / UNIT)
    wet = np.zeros((0,), QUAD)
    if (gm == sc.WATER).any():  # פני המים: מלבנים בגובה הקרקע שלהם
        y, x = np.nonzero(gm == sc.WATER)
        (Y, Z), X, u = runs([y, g[y, x]], x)
        (X, u, Z), Y, v = runs([X, u, Z], Y)
        wet = np.zeros(len(X), QUAD)
        wet["at"], wet["size"], wet["attr"], wet["n"] = np.c_[X, Y, Z], np.c_[u, v], sc.WATER | 4 << 14, (0, 0, 124, 0)
    A = dict(
        quads=np.concatenate([q, wet]),
        land=land.astype(np.uint8),
        high=high.astype("<i2"),
        near=t.clip(-32768, 32767).astype("<i2"),
    )
    body, at = b"", {}
    for name, a in A.items():
        body += b"\0" * (-len(body) % 4)
        at[name] = [len(body), *a.shape]
        body += a.tobytes()
    head = json.dumps(
        dict(
            more,
            cell=cell,
            unit=UNIT,
            size=[W, H],
            land_cell=k * cell,
            high_cell=j * cell,
            near_cell=i * S.res,
            arrays=at,
            top=round(float(np.where(S.mat > 0, S.hi, 0).max()), 2),
            has=[int(v) for v in np.unique(q["attr"] >> 5 & 7) if v],
            colors=np.asarray(colors).round().astype(int).tolist(),
            sources=np.asarray(sources).round().astype(int).tolist(),
            **({} if S.share is None else dict(share=S.trust or True)),
            **{k: True for k in ("ruled", "whole") if getattr(S, k, False)},
            **({"places": pinned(S)} if S.places else {}),
        ),
        ensure_ascii=False,
    ).encode()
    return packed(head, body)


def unpack(b):
    h, b = opened(b)
    o, *s = h["arrays"]["quads"]
    return h, np.frombuffer(b, QUAD, s[0], o)


def save(S, path, camera=None, **more):
    """הצבעים הם אלה שהרינדור משתמש בהם באותו רגע (render3d.look_of). אנשים ובעלי חיים לא נכנסים: מקרוב רואים
    שהם ערמות של תאים."""
    import figures, render3d as r

    Path(path).write_bytes(
        pack(
            figures.without(S),
            r.COL.cpu().numpy() * 255,
            r.SRC,
            camera=[list(map(float, v)) for v in camera] if camera else None,
            rough=float(r.ROUGH[0]),
            dome=(r.dome().cpu().numpy() * 255).round().astype(int).tolist(),
            **({"lead": True} if r.LEAD[0] else {}),
            **({"paved": True} if r.PAVED[0] else {}),
            **more,
        )
    )


def mark(S, path):
    """כותב בקובץ קיים רק את הסימונים מהדו"ח (S.places). הצורות, הצבעים והמצלמה נשארים כמו שנשמרו."""
    h, b = opened(Path(path).read_bytes())
    h = {k: v for k, v in h.items() if k != "places"} | ({"places": pinned(S)} if S.places else {})
    p = Path(path).with_suffix(".new")
    p.write_bytes(packed(json.dumps(h, ensure_ascii=False).encode(), b))
    p.replace(path)


def site(name, only=False):
    """המודל של אתר קיים, מחושב שוב. אתר שכבר צויר נשאר לפי גיליון התקופה שלו (אבן, גובה ומדרגות) ועם אותה מצלמה.
    only: מעדכן רק את מה שהדו"ח אומר על דברים במודל: הסימונים בקובץ שקיים, ורשימת המתקנים."""
    import from_report as fr, match as mt, period, terrain
    from render3d import look_of

    O = fr.SITES / name
    J = json.loads((O / "facts.json").read_text(encoding="utf-8"))
    U = J["facts"]
    p = O / "model.bin"
    h = opened(p.read_bytes())[0] if p.exists() else {}
    was = h.get("period")
    if was:
        import paint_period

        v = paint_period.scene(name, was if was in period.sheets() else None)
        S, info, s = v.S, v.info, v.sheet
    else:
        plan, more = fr.load_plan(O)
        S, info = fr.build(
            plan, U, says=J.get("says"), high=mt.storey(J), **more, place=terrain.of(O), use=fr.use_of(O, U)
        )
        s = period.told(period.NEUTRAL, U)
    if only:
        mark(S, p)
        fr.dump(O / "features.json", info["features"])
        return print(name, len(S.places), "marks of the report", flush=True)
    look_of(s)
    if was:
        save(S, p, h.get("camera"), period=was)
    else:
        save(S, p, fr.frame(fr.points(plan, info), **fr.aim(info)))
    print(name, p.stat().st_size // 1024, "KB", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] in (["site"], ["marks"]):
        [site(n, sys.argv[1] == "marks") for n in sys.argv[2:]]
        sys.exit()
    import time, quarter as Q, render3d as r

    t = time.time()
    T = Q.build()
    r.look_of(T.s)
    save(T.S, Q.O / "model.bin", Q.camera(235, 38, None, (1536, 1024)), title="The East Gate quarter, Umm idj-Djimal")
    h, q = unpack((Q.O / "model.bin").read_bytes())
    print(len(q), "quads", (Q.O / "model.bin").stat().st_size // 1024, "KB", f"{time.time() - t:.0f}s")

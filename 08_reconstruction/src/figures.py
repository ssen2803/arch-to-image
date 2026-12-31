"""אנשים ובעלי חיים חלקים, במקום הגושים שבסצנה.

הסצנה בנויה מתאים של 12.5 ס"מ. קיר נראה בהם טוב, אבל כבשה יוצאת ערימת קוביות, ומודל הציור הופך אותה לקיפוד.
לכן לפני הציור הגושים יורדים מהסצנה יחד עם הצל שלהם (without), ובמקומם נכנסות דמויות חלקות (draw): בעלי חיים
מאליפסואידים, אנשים בקווים של בד, ולכולם צל מאותה שמש.
המקום, הכיוון והגודל נשארים מהסצנה. דמות שקיר מסתיר חלק ממנה נחתכת בדיוק שם.
"""

import copy
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ni
import scene as sc
from render3d import project

# כשאין גיליון: צמר ופשתן לא צבועים
DRESS = dict(colors=[[196, 184, 160], [150, 120, 88], [120, 92, 70], [172, 150, 118]], head="hair")
WARM, COOL = np.array([1.0, 0.93, 0.80]) * 0.95, np.array([0.86, 0.95, 1.1])  # אותו אור כמו ב-render3d: שמש, ושמיים
two = lambda u, v, *q: [(u, v, *q), (u, -v, *q)]
# אליפסואיד: מרכז (קדימה, הצידה, למעלה), חצאי צירים, צבע, הטיה למעלה במעלות. במטרים, והמרכז על הקרקע
BODY = dict(
    sheep=[
        (0, 0, 0.58, 0.50, 0.25, 0.25, "coat", 0),
        (-0.50, 0, 0.52, 0.12, 0.12, 0.17, "coat", 0),
        (0.44, 0, 0.72, 0.21, 0.13, 0.16, "coat", 35),
        (0.68, 0, 0.82, 0.15, 0.075, 0.085, "face", -25),
        *two(0.60, 0.11, 0.86, 0.03, 0.07, 0.025, "face", 0),
        *(q for u in (-0.32, 0.32) for q in two(u, 0.13, 0.19, 0.04, 0.04, 0.22, "face", 0)),
    ],
    goat=[
        (0, 0, 0.60, 0.45, 0.17, 0.20, "coat", 0),
        (-0.46, 0, 0.68, 0.11, 0.035, 0.035, "coat", 125),
        (0.43, 0, 0.80, 0.22, 0.09, 0.11, "coat", 50),
        (0.64, 0, 0.97, 0.15, 0.06, 0.07, "coat", -25),
        *two(0.56, 0.10, 0.98, 0.03, 0.07, 0.02, "coat", 0),
        *two(0.50, 0.045, 1.13, 0.13, 0.02, 0.022, "horn", 125),
        *(q for u in (-0.32, 0.32) for q in two(u, 0.09, 0.22, 0.035, 0.035, 0.25, "coat", 0)),
    ],
    cattle=[
        (0, 0, 1.0, 0.85, 0.35, 0.37, "coat", 0),
        (0.80, 0, 1.12, 0.36, 0.19, 0.27, "coat", 15),
        (1.25, 0, 1.08, 0.27, 0.12, 0.14, "coat", -35),
        *two(1.12, 0.19, 1.28, 0.03, 0.12, 0.03, "horn", 0),
        (-0.86, 0, 0.82, 0.03, 0.03, 0.34, "dark", 0),
        *(q for u in (-0.6, 0.6) for q in two(u, 0.19, 0.36, 0.075, 0.075, 0.39, "coat", 0)),
    ],
    person=[
        (0, 0, 0.72, 0.22, 0.19, 0.76, "coat", 0),
        (0, 0, 1.24, 0.17, 0.24, 0.27, "coat", 0),
        (0, 0, 1.6, 0.11, 0.11, 0.14, "coat", 0),
    ],
)  # של אדם: רק לצל
COATS = dict(
    sheep=([228, 218, 198], [214, 202, 178], [236, 228, 212]),
    goat=([62, 52, 46], [112, 78, 50], [134, 116, 96]),
    cattle=([128, 86, 54], [150, 106, 68]),
)


def without(S):
    """אותה סצנה בלי הדמויות ובעלי החיים."""
    o = copy.copy(S)
    o.lo, o.hi, o.mat, o.src = (v.copy() for v in (S.lo, S.hi, S.mat, S.src))
    for q in S.figs:
        for v in (o.lo, o.hi, o.mat, o.src):
            v[q] = 0
    return o


def axes(eye, look, fov):
    e = np.asarray(eye, float)
    f = np.asarray(look, float) - e
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    return e, f, -r, np.cross(r, f), np.tan(np.radians(fov / 2))


def solids(kind, at, deg):
    """[(מרכז, מטריצה מהעולם לכדור היחידה, צבע)] של גוף שפונה ל-deg מעלות (מזרח 0, דרום 90)."""
    a = np.radians(deg)
    F, V, Z = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]), np.array([0, 0, 1.0])
    o = []
    for u, v, z, p, q, r, tone, up in BODY[kind]:
        t = np.radians(up)
        A = F * np.cos(t) + Z * np.sin(t)
        o.append(
            (
                np.asarray(at, float) + F * u + V * v + Z * z,
                np.stack([A / p, V / q, (Z * np.cos(t) - F * np.sin(t)) / r]),
                tone,
            )
        )
    return o


def strike(P, D, parts):
    """המרחק הראשון לאורך P + tD שבו הקרן פוגעת בגוף, ובאיזה חלק ממנו. P: נקודה אחת או (n, 3)."""
    T = np.full(len(D), np.inf)
    K = np.zeros(len(D), int)
    for k, (c, M, _) in enumerate(parts):
        d, q = D @ M.T, (np.atleast_2d(P) - c) @ M.T
        a, b, g = (d * d).sum(1), (q * d).sum(1), (q * q).sum(1) - 1
        h = b * b - a * g
        t = np.where(h > 0, (-b - np.sqrt(np.maximum(h, 0))) / a, np.inf)
        t = np.where(t > 1e-4, t, np.inf)
        m = t < T
        T[m] = t[m]
        K[m] = k
    return T, K


def light(al, nz, lam, ao=0.95):
    return (
        np.clip(al * (np.asarray(lam)[..., None] * WARM + (ao * (0.36 + 0.1 * np.asarray(nz)))[..., None] * COOL), 0, 1)
        ** 0.92
    )


def figure(rgb, foot, top, k, dress, r):
    """אדם בקווים של בד: גלימה, אדרת, ידיים וראש. foot, top: פיקסלים; k: פיקסלים למטר ברוחב. משנה את rgb ומחזיר מסכה."""
    n, w = rgb.shape[:2]
    foot, top = np.array(foot, float), np.array(top, float)
    up = (top - foot) / 1.7
    rt = np.array([-up[1], up[0]]) / max(np.hypot(*up), 1e-6) * k * r.choice([-1, 1])
    P = lambda q: [tuple(foot + rt * x + up * y) for x, y in q]
    full = np.zeros((n, w), bool)
    g = np.median(rgb.reshape(-1, 3), 0)
    c = [np.array(dress["colors"][i], float) for i in r.permutation(len(dress["colors"]))]
    c = [v for v in c if np.linalg.norm(v - g) >= 45] or c
    c = [c[0], c[1] if len(c) > 1 else c[0] * 0.8] * 2  # בגד בצבע הקרקע נבלע בציור
    skin, hair = np.array([168, 124, 92.0]), np.array([62, 46, 36.0])
    lean = r.uniform(-0.05, 0.08)

    def shape(q, col, big=0):
        m = Image.new("L", (w, n))
        d = ImageDraw.Draw(m)
        d.polygon(P(q), fill=255) if not big else d.ellipse(
            [*(foot + rt * q[0] + up * q[1] - big * k), *(foot + rt * q[0] + up * q[1] + big * k)], fill=255
        )
        a = np.asarray(m.filter(ImageFilter.GaussianBlur(1.2)), float) / 255
        X = np.arange(w)[None] - (foot + up * 0.8)[0]
        lit = np.clip(0.92 + 0.3 * X / (0.3 * k), 0.68, 1.16)
        rgb[:] = rgb * (1 - a[..., None]) + np.clip(col * lit[..., None], 0, 255) * a[..., None]
        full[a > 0.5] = True

    for x in (-0.09, 0.1):
        shape((x, 0.03), skin * 0.8, 0.055)
    shape(
        [
            (-0.28, 0.1),
            (-0.19, 0.75),
            (-0.18, 1.02),
            (-0.23, 1.34),
            (-0.13, 1.47),
            (0.13, 1.47),
            (0.23, 1.34),
            (0.18, 1.02),
            (0.19, 0.75),
            (0.28, 0.1),
            (0.1, 0.05),
            (-0.1, 0.05),
        ],
        c[0],
    )
    shape(
        [
            (0.12, 1.43),
            (0.25, 1.34),
            (0.33 + lean, 1.02),
            (0.25 + lean, 0.8),
            (0.19 + lean, 0.84),
            (0.24, 1.04),
            (0.17, 1.2),
        ],
        c[0] * 0.93,
    )
    shape((0.22 + lean, 0.8), skin, 0.045)
    if dress.get("bands"):  # שני פסים ארוגים מהכתף עד השוליים (clavi)
        b = np.array(dress["bands"][r.integers(len(dress["bands"]))], float)
        [shape([(x * 0.75, 1.46), (x * 0.75 + 0.035, 1.46), (x + 0.035, 0.08), (x, 0.08)], b) for x in (-0.13, 0.09)]
    if not dress.get("bands") or r.random() < 0.5:
        shape(
            [
                (-0.25, 1.36),
                (-0.06, 1.49),
                (0.1, 1.45),
                (0.2, 0.95),
                (0.23, 0.5),
                (-0.1, 0.36),
                (-0.3, 0.5),
                (-0.29, 1.0),
            ],
            c[1],
        )
    if dress["head"] == "scarf":
        shape([(-0.16, 1.38), (-0.13, 1.66), (0.13, 1.66), (0.16, 1.38)], c[2] * 1.12)
    shape((0, 1.58), skin, 0.1)
    shape(
        (0, 1.64),
        hair if dress["head"] == "hair" else np.array([222, 212, 190.0]) if dress["head"] == "turban" else c[2] * 1.12,
        0.1 if dress["head"] == "hair" else 0.13,
    )
    return full


def shot(S, eye, look, fov, size, fine=2, sun=None, dress=None):
    """צילום של סצנה, עם דמויות חלקות במקום הגושים שלה."""
    import render3d as r

    sun = sun or r.SUN
    return draw(
        r.Render(without(S)).shoot(eye, look, fov, size, fine, sun),
        (eye, look, fov),
        size,
        S.marks,
        dress or DRESS,
        sun,
    )[0]


def draw(o, cam, size, marks, dress, sun, seed=0, win=None, skip=()):
    """o: צילום של סצנה בלי דמויות (Render.shoot), של כל התמונה או של חלון win מתוכה. מחזיר אותו עם הדמויות,
    ומסכה: 1 דמות, 2 צל של דמות.
    אותה דמות נראית אותו דבר בכל חלון: הצבעים תלויים במקום שלה ב-marks וב-seed. skip: מקומות ב-marks של דמויות
    שלא מצוירות, גם לא הצל שלהן."""
    q = dict(o, rgb=o["rgb"].astype(float), depth=o["depth"].copy(), mat=o["mat"].copy(), src=o["src"].copy())
    rgb, z, bare = q["rgb"], q["depth"], o["depth"]
    H, W = z.shape
    who = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = win or (0, 0, *size)
    s = W / (x1 - x0)
    e, f, a, b, t = axes(*cam)
    sun = np.asarray(sun, float) / np.linalg.norm(sun)
    lit = o["lit"] if "lit" in o else np.ones((H, W), bool)
    to = lambda P: (project(P, *cam, size)[:, :2] - (x0, y0)) * s
    ray = lambda X, Y: (
        f
        + ((x0 + X / s) / size[0] - 0.5)[..., None] * 2 * t * a
        + (0.5 - (y0 + Y / s) / size[1])[..., None] * 2 * t * size[1] / size[0] * b
    )  # X, Y בפיקסלים של החלון. אורך הקרן נמדד כמו depth

    def box(P, pad):
        p = to(P)
        (l, u), (r, d) = p.min(0) - pad, p.max(0) + pad
        return int(np.clip(l, 0, W)), int(np.clip(u, 0, H)), int(np.clip(r + 1, 0, W)), int(np.clip(d + 1, 0, H))

    C = []
    n = 0
    for j, m in enumerate(marks):
        kind, at = m[0], np.array(m[1:4], float)
        g = np.random.default_rng([seed + n, 7])
        i, n = n, n + (kind == "person")
        far = float((at + [0, 0, 0.5] - e) @ f)
        if far < 1.5 or j in skip:
            continue  # מאחורי המצלמה
        goat = kind == "sheep" and len(m) > 5 and bool(m[5])
        parts = solids("goat" if goat else kind, at, m[4] if len(m) > 4 else 0.0)
        C.append(
            (
                far,
                kind,
                at,
                parts,
                i,
                np.random.default_rng([int(100 * at[0]), int(100 * at[1]), seed]),
                "goat" if goat else kind,
            )
        )
    C.sort(key=lambda c: -c[0])
    hull = lambda parts: np.concatenate(
        [
            [
                c + d * 1.02 / np.linalg.norm(M @ d)
                for d in np.r_[
                    np.eye(3), -np.eye(3), [[x, y, h] for x in (-0.7, 0.7) for y in (-0.7, 0.7) for h in (-0.7, 0.7)]
                ]
            ]
            for c, M, _ in parts
        ]
    )
    for far, kind, at, parts, *_ in C:  # קודם כל הצללים, כדי שצל של דמות רחוקה לא ייפול על קרובה
        B = hull(parts)
        l, u, r, d = box(
            np.r_[
                B,
                B - sun * ((B[:, 2:] - at[2]) / max(sun[2], 0.15)),
                B - sun * ((B[:, 2:] - at[2] + 0.4) / max(sun[2], 0.15)),
            ],
            3,
        )
        if r <= l or d <= u:
            continue
        c = np.s_[u:d, l:r]
        Y, X = np.mgrid[u:d, l:r] + 0.5
        ok = np.isfinite(bare[c]) & lit[c]
        if not ok.any():
            continue
        N = o["normal"][c][ok]
        P = e + ray(X[ok], Y[ok]) * bare[c][ok][:, None] + N * 0.03
        hit = np.zeros(ok.shape)
        hit[ok] = np.isfinite(strike(P, np.broadcast_to(sun, P.shape), parts)[0])
        hit = ni.gaussian_filter(hit, 0.7) * ok
        lam = np.zeros(ok.shape)
        lam[ok] = np.maximum(N @ sun, 0)
        nz = o["normal"][c][..., 2]
        k = light(1.0, nz, 0 * lam) / light(1.0, nz, lam)
        rgb[c] *= 1 - hit[..., None] * (1 - k)
        who[c][hit > 0.5] = 2
    for far, kind, at, parts, i, g, name in C:
        foot, top = to([at])[0], to([at + [0, 0, 1.7]])[0]
        near = (
            lit[int(np.clip(foot[1], 0, H - 1)), int(np.clip(foot[0], 0, W - 1))]
            if 0 <= foot[0] < W and 0 <= foot[1] < H
            else True
        )
        if kind == "person":
            k = s * size[0] / (2 * far * t)
            l, u, r, d = box(np.r_[hull(parts), [at + [0, 0, 1.85], at - [0, 0, 0.1]]], 0.3 * k + 2)
            if r <= l or d <= u:
                continue
            m = int(np.clip(np.ceil(180 / k), 1, 8))
            c = np.s_[u:d, l:r]
            big = lambda v: v.repeat(m, 0).repeat(m, 1)
            old = np.asarray(
                Image.fromarray(rgb[c].clip(0, 255).astype(np.uint8)).resize(((r - l) * m, (d - u) * m), Image.BICUBIC),
                float,
            )
            new = old.copy()
            full = figure(new, (foot - (l, u)) * m, (top - (l, u)) * m, k * m, dress, np.random.default_rng(seed + i))
            Y, X = np.mgrid[: full.shape[0], : full.shape[1]] / m
            v = (top - foot) / max((top - foot) @ (top - foot), 1e-6)
            h = np.clip((X + l - foot[0]) * v[0] + (Y + u - foot[1]) * v[1], 0, 1)
            zf = (at - e) @ f + h * 1.7 * f[2] - 0.15
            seen = zf - 0.15 < big(bare[c])
            cut = full & seen
            if cut.sum() < 0.35 * full.sum():
                continue  # רק קצה של ראש מעל קיר: בציור הוא יוצא כתם
            new = (
                new
                if near
                else np.where(
                    full[..., None],
                    new * (light(1.0, np.full(full.shape, 0.3), 0.0) / light(1.0, np.full(full.shape, 0.3), 0.6)),
                    new,
                )
            )
            mean = lambda v: v.reshape(d - u, m, r - l, m, *v.shape[2:]).mean((1, 3))
            w = mean((ni.binary_dilation(full, iterations=3) & seen).astype(float))
            rgb[c] = np.where(w[..., None] > 0, mean(np.where(seen[..., None], new, old)), rgb[c])
            on = mean(cut.astype(float)) > 0.5
            z[c] = np.where(on, mean(zf), z[c])
            q["mat"][c][on] = sc.CLOTH
        else:
            l, u, r, d = box(hull(parts), 2)
            if r <= l or d <= u:
                continue
            m = 3
            c = np.s_[u:d, l:r]
            Y, X = (np.mgrid[: (d - u) * m, : (r - l) * m] + 0.5) / m
            D = ray(X.ravel() + l, Y.ravel() + u)
            T, K = strike(e, D, parts)
            hit = np.isfinite(T) & (T < bare[c].repeat(m, 0).repeat(m, 1).ravel() + 0.03)
            all_ = np.isfinite(T).sum()
            if hit.sum() < 0.35 * max(all_, 1):
                continue
            P = e + D[hit] * T[hit][:, None]
            N = np.zeros_like(P)
            k = K[hit]
            coat = np.array(COATS[name][g.integers(len(COATS[name]))], float) * g.uniform(0.94, 1.04)
            tone = dict(
                coat=coat,
                face=np.array([[98, 70, 50], [92, 64, 46], [206, 190, 162]][g.integers(3)], float),
                horn=np.array([122, 108, 88.0]),
                dark=np.array([70, 52, 40.0]),
            )
            al = np.array([tone[p[2]] for p in parts])[k] / 255
            for j, (o_, M, _) in enumerate(parts):
                w = k == j
                N[w] = (P[w] - o_) @ M.T @ M
            N /= np.linalg.norm(N, axis=1, keepdims=True)
            curl = ni.gaussian_filter(np.random.default_rng(3).standard_normal((64, 64)), 1.1, mode="wrap")
            curl /= curl.std()
            L = P - at
            v = curl[(L[:, 0] * 23 + L[:, 2] * 9).astype(int) % 64, (L[:, 1] * 23 + L[:, 2] * 17).astype(int) % 64]
            al *= 1 + (0.07 if name == "sheep" else 0.03) * v[:, None]
            lam = np.maximum(N @ sun, 0) * near
            dark = np.isfinite(strike(P + N * 0.012, np.broadcast_to(sun, P.shape), parts)[0])
            col = (
                light(al, N[:, 2], np.where(dark, 0, lam), np.clip(0.6 + 0.5 * L[:, 2] / max(L[:, 2].max(), 0.1), 0, 1))
                * 255
            )
            A = np.zeros(len(D))
            A[hit] = 1
            F = np.zeros((len(D), 3))
            F[hit] = col
            G = np.zeros(len(D))
            G[hit] = T[hit]
            mean = lambda v: v.reshape(d - u, m, r - l, m, *v.shape[1:]).mean((1, 3))
            w = mean(A)
            rgb[c] = rgb[c] * (1 - w[..., None]) + mean(F)
            on = w > 0.5
            z[c] = np.where(on, mean(G) / np.maximum(w, 1e-6), z[c])
            q["mat"][c][on] = sc.WOOD
        q["src"][c][on] = sc.MOOD
        who[c][on] = 1
    q["rgb"] = rgb.clip(0, 255).astype(np.uint8)
    return q, who

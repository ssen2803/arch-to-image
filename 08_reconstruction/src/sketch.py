"""קשר ישיר בין מילה לצורה: כל חצר וחדר שהדו"ח נותן להם מידות מונחים כמלבן בכיוון שנכתב, והמודל משלים סביבם את
שאר הקירות.

המידות והכיוון מהדו"ח; המקום המדויק מוגרל, ולכן מכינים כמה סקיצות שונות. העיקרון זהה לקירות גלויים, שעליהם
facts_v2 אומן.
"""

import numpy as np, torch
from scipy import ndimage as ni
import facts2_data as D, train_period as tp
from from_report import same_side
from refine import STEPS, fit, noise

T = 3  # עובי קיר בתאים, 0.75 מ'. החציון בשבטה 0.725


def thin(T):
    return 2 * T + 7  # מרווח בין קיר משותף (T) לשני קירות וביניהם 1.75 מ'. באמצע נוצרת רצועה שאינה חדר


def side(c, mid, half):
    v = (np.asarray(c, float) - mid) / half
    return tuple(np.where(np.abs(v) < 0.33, 0, np.sign(v)).astype(int))


def guess(F, r):
    """אין מידות מבנה: מוערכות מהחללים שנמסרו (השאר כ-60% מהקטן שבהם, וקירות כ-30% מהשטח)."""
    k = [F[i, 1] * F[i, 2] for i in range(D.RO, D.M) if F[i, 0] and F[i, 5]]
    n = F[1, 1] if F[1, 0] else max(4, len(k))
    a = (F[2, 1] * F[2, 2] if F[2, 5] else 0) + sum(k) + max(0, n - len(k)) * 0.6 * min(k or [12.0])
    q = r.uniform(1, 1.5)
    b = max([F[i, 2] for i in range(D.M) if F[i, 5] and i in (2, *range(D.RO, D.M))] or [2]) + 1.5
    s = a / 0.7 * r.uniform(0.85, 1.2)
    W = max((s / q) ** 0.5, b)
    return max(s / W, W), W


def pack(F, r, size=None, soft=None, T=T):
    """סקיצה אחת: (מלבן המבנה, [(מלבן פנימי, שורה)], כמה לא נכנסו). מלבן: x0, y0, x1, y1 בתאים.
    soft: מידות משוערות לחדרים שתוארו רק במילים, {שורה: (אורך, רוחב)}; משתנות מעט מסקיצה לסקיצה."""
    F = F.copy()
    soft = soft or {}
    THIN = thin(T)
    for i, v in soft.items():
        F[i, 1:3] = np.array(v) * r.uniform(0.85, 1.15)
        F[i, 5] = 1
    L, W = (np.asarray(F[0, 1:3] if F[0, 0] else size or guess(F, r)) * 4).round().astype(int)
    L, W = (L, W) if r.random() < 0.5 else (W, L)
    L, W = min(L, 124), min(W, 124)
    mid, half = np.array([L, W]) / 2, np.array([L, W]) / 2
    put, miss, bad = [], 0, 0
    it = [i for i in [2, *range(D.RO, D.M)] if F[i, 0] and F[i, 5]]
    it = sorted(it, key=lambda i: (i in soft, F[i, 6] <= 0, -F[i, 1] * F[i, 2] * r.uniform(0.7, 1.3)))
    for i, k, off in (
        (i, *v) for i in it for v in ((1.0, 0), (0.94, 0), (0.88, 0), (1.0, 1), (0.88, 1))
    ):  # לא נכנס: עד 12% פחות, ואז כיוון שכן. הטבלה למשתמש מראה מה נבנה
        if any(q[1] == i for q in put):
            continue
        a, b = (F[i, 1:3] * 4 * k).round().astype(int)
        O = []
        for w, h in {(a, b), (b, a)}:
            X = {T, L - T - w} | {v for q in put for v in (q[0][2] + T, q[0][0] - T - w, q[0][0], q[0][2] - w)}
            Y = {T, W - T - h} | {v for q in put for v in (q[0][3] + T, q[0][1] - T - h, q[0][1], q[0][3] - h)}
            X |= {int((L - w) / 2 + r.normal(0, L / 10))}
            Y |= {int((W - h) / 2 + r.normal(0, W / 10))}
            for x in X:
                for y in Y:
                    if (
                        x < T
                        or y < T
                        or x + w > L - T
                        or y + h > W - T
                        or F[i, 6]
                        and not (i in soft and same_side(F[i, 3:5], side((x + w / 2, y + h / 2), mid, half), True))
                        and np.abs(np.subtract(side((x + w / 2, y + h / 2), mid, half), F[i, 3:5])).sum() > off
                    ):
                        continue
                    s = 0
                    ok = True
                    for q, _ in put:
                        gx, gy = max(q[0] - x - w, x - q[2]), max(q[1] - y - h, y - q[3])
                        if max(gx, gy) < T:
                            ok = False
                            break
                        s += (T < gx < THIN and gy < 0) + (T < gy < THIN and gx < 0)
                    if ok:
                        s += sum(T < g < THIN for g in (x, y, L - x - w, W - y - h))
                        O.append((s, (x, y, x + w, y + h)))
        if not O:
            miss += off and k < 1
            continue
        m = min(o[0] for o in O)
        G = [o for o in O if o[0] == m]
        s, R = G[r.integers(len(G))]
        bad += s + 10 * (k < 1) + 30 * off
        put.append((R, i))
    return (L, W), put, miss, bad


def raster(size, put, T=T):
    """-> (2,128,128): קיר ידוע, וחלון ידוע (הקיר, פנים המלבנים, ומה שמחוץ למבנה)."""
    L, W = size
    ox, oy = (128 - L) // 2, (128 - W) // 2
    w = np.zeros((128, 128), bool)
    k = ~w
    k[oy : oy + W, ox : ox + L] = False
    w[oy : oy + W, ox : ox + L] = True
    w[oy + T : oy + W - T, ox + T : ox + L - T] = False
    c = np.zeros_like(w)
    for (x0, y0, x1, y1), i in put:
        w[oy + y0 - T : oy + y1 + T, ox + x0 - T : ox + x1 + T] = True
    for (x0, y0, x1, y1), i in put:
        s = np.s_[oy + y0 : oy + y1, ox + x0 : ox + x1]
        w[s] = False
        k[s] = True
        c[s] |= i == 2
    return np.stack([w, k | w]), c


def sketches(F, n, r, size=None, tries=400, soft=None, T=T):
    P = [pack(F, r, size, soft, T) for _ in range(tries)]
    P.sort(key=lambda p: (p[2], p[3]))
    o, seen = [], set()
    for p in P:
        key = (p[0], tuple(sorted(tuple(np.array(q[0]) // 4) for q in p[1])))
        if key not in seen:
            seen.add(key)
            o.append(p)
        if len(o) == n:
            break
    return [o[i % len(o)] for i in range(n)]


def lots(m, which, bs):
    """אילו הצעות רצות יחד: [(מאיזו, עד איזו, הצעד שממנו הן מתחילות)], עד bs בכל פעם. צעד None: מרעש בלבד."""
    at = [m.start(j) if hasattr(m, "start") else getattr(m, "t0", None) for j in which]
    o = []
    for j, t in enumerate(at):
        if o and o[-1][2] == t and j - o[-1][0] < bs:
            o[-1][1] = j + 1
        else:
            o.append([j, j + 1, t])
    return o


@torch.no_grad()
def fill(m, C, F, seeds, w, bs=16, which=None):
    """המודל משלים. הקירות הידועים מוצמדים בכל צעד, כמו ב-tp.sample; guidance לפי העובדות. מודל של שתי רשתות
    (mean_start.Pair) מתחיל מהניחוש שלו ומצעד t0, ולא מרעש בלבד. which: המספר הסידורי של כל שורה בין ההצעות
    לאותו מבנה. לפיו הסגנון של המודל קובע איך היא מתחילה."""
    ab = torch.tensor(tp.cosine_alpha_bar(), dtype=torch.float32, device=tp.dev)
    out = []
    which = range(len(C)) if which is None else which
    for b, e_, t0 in lots(m, which, bs):
        S = STEPS if t0 is None else STEPS[STEPS <= t0]
        c = torch.from_numpy(C[b:e_]).to(tp.dev).float()
        f = torch.from_numpy(F[b:e_]).float().to(tp.dev)
        z = torch.stack([noise(s, C.shape[-1]) for s in seeds[b:e_]]).to(tp.dev)
        pin, val = tp.pins(c)
        x = z.clone()
        if t0 is not None:
            u = m.vary(m.mean(c, f), c, which[b:e_], [[5, s] for s in seeds[b:e_]])
            x = ab[S[0]].sqrt() * (u * 2 - 1) + (1 - ab[S[0]]).sqrt() * z
            c = m.look(c, u)
        for n, t in enumerate(S):
            a = ab[t]
            p = ab[S[n + 1]] if n + 1 < len(S) else torch.tensor(1.0, device=tp.dev)
            x = torch.where(pin, a.sqrt() * val + (1 - a).sqrt() * z, x)
            q = torch.full((len(x),), float(t), device=tp.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tp.dev == "cuda"):
                e = m(x, q, c, f).float()
                e = e if w == 1 else (lambda u: u + w * (e - u))(m(x, q, c, torch.zeros_like(f)).float())
            x0 = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(-1, 1)
            e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = p.sqrt() * x0 + (1 - p).sqrt() * e
        out.append((torch.where(pin, val, x) > 0).cpu().numpy())
    return np.concatenate(out)


def propose(m, F, n=16, k=4, w=1.0, seed=77, size=None, soft=None, wall=None):
    """n סקיצות, k השלמות לכל אחת. מחזיר תוכניות וסטיות מהטובה לגרועה, ואת הסקיצות שלהן.
    wall: עובי הקיר במטרים אם הדו"ח אומר."""
    t = int(np.clip(round(wall * 4), 2, 6)) if wall else T
    r = np.random.default_rng(seed)
    S = sketches(F, n, r, size, soft=soft, T=t)
    R = [raster(p[0], p[1], t) for p in S]
    C = np.repeat(np.stack([c for c, _ in R]), k, 0)
    P = fill(m, C, np.repeat(F[None], n * k, 0), [seed + 1000 * j for j in range(n * k)], w)
    for j in range(n * k):
        c, court = R[j // k]
        P[j] &= ni.binary_fill_holes(c[0])
        P[j, 1] |= P[j, 0]  # המבנה לא חורג מהמידות שנכתבו
        if F[2, 5] or 2 in (soft or {}):
            P[j, 2] = court
            P[j, 1] |= court
    E = fit(P, F)
    o = np.argsort(E, kind="stable")
    return [P[j] for j in o], [E[j] for j in o], [S[j // k] for j in o]

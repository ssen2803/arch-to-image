"""שתי הרשתות יחד: הרשת הרגילה אומרת איפה קירות סבירים, והדיפוזיה מציירת מזה בניין אחד שלם.

הדיפוזיה מתחילה בדרך כלל מרעש בלבד. כאן היא מתחילה באמצע הדרך (צעד t0), מהניחוש הממוצע של הרשת הרגילה ועליו
רעש. בצעדים שדילגנו עליהם נקבע המבנה הכללי, ובהם הרשת הרגילה טובה יותר. הצעדים שנשארו הופכים כתם מטושטש
לקירות. הרעיון ידוע משחזור תמונות: DifFace (Yue & Loy 2022, arXiv 2212.06512).
דיפוזיה שאומנה לראות את הניחוש (facts_v5, train_facts4.py --guess) מקבלת אותו גם כקלט, בכל צעד. גם זה ידוע:
Deblurring via Stochastic Refinement (Whang et al. 2022, arXiv 2112.02475).
"""

import re, sys
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import train_period as tp
from diffusion_pilot import T_STEPS, cosine_alpha_bar

dev = tp.dev


class Pair(torch.nn.Module):
    """שתי הרשתות כמודל אחד. קריאה רגילה היא של הדיפוזיה, mean הוא הניחוש שממנו היא מתחילה (ממוצע על views
    כיוונים), ו-t0 הוא הצעד. sample כאן ו-sketch.fill של היישום יודעים לעבוד איתו."""

    def __init__(self, plain, draw, t0, views=1, style=(0, 0, 0, 1, 0)):
        super().__init__()
        self.plain, self.draw, self.t0, self.views, self.style = plain, draw, t0, views, style
        self.sees = getattr(getattr(draw, "inc", None), "in_channels", 0) > 20

    def forward(self, x, t, c, f):
        return self.draw(x, t, c, f)

    def mean(self, c, f):
        return chance(self.plain, c, f, self.views)

    def start(self, j):
        """מאיזה צעד מתחילה הצעה מספר j: ההצעות המגוונות יכולות להתחיל מוקדם יותר, ואז הדיפוזיה מחליטה יותר בעצמה."""
        return int(self.style[4]) if len(self.style) > 4 and self.style[4] and j >= self.style[3] else self.t0

    def vary(self, u, c, which, seeds):
        """הניחוש שכל הצעה מתחילה ממנו, לפי style: עוצמת הרעש, האורך שלו, כמה להעז (bolder), וממספר איזו הצעה
        הרעש מתחיל. which: המספר הסידורי של כל שורה בקבוצת ההצעות שלה."""
        s, l, b, first = self.style[:4]
        if not (s or b):
            return u
        v, k = u.float().cpu().numpy(), c.cpu().numpy() > 0.5
        B = {}
        for a, w in zip(v, k):
            if (h := w.tobytes()) not in B:
                B[h] = bolder(a, w, b)  # כל ההצעות לאותה חפירה: אותו ניחוש ואותה תוספת
        return torch.from_numpy(
            np.stack([stir(a, s if j >= first else 0, l, q, B[w.tobytes()]) for a, w, j, q in zip(v, k, which, seeds)])
        ).to(u)

    def look(self, c, u):
        return torch.cat([c, u * 2 - 1], 1) if self.sees else c  # מה שהדיפוזיה רואה. u: הניחוש, בין 0 ל-1


CUTS = (0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


def boldness(u, c):
    """כמה להוסיף ללוגיטים של הניחוש, כדי שהסף הטוב ביותר לחפירה הזאת יהפוך ל-0.5: כך הדיפוזיה קוראת את
    הניחוש. u: (3, N, N) בין 0 ל-1, c: (הקירות שנמצאו, מה שידוע).
    הסף הטוב ביותר הוא זה שה-F1 הצפוי בו הוא הגבוה ביותר, לפי הסיכויים של הרשת עצמה ובלי תשובות. במקום קשה
    הסיכויים נמוכים, ואז כדאי להעז יותר (Lipton et al. 2014, arXiv 1402.1892)."""
    from lines import thin

    p = np.where(c[1], 0, u[0])
    near = ni.maximum_filter(p, footprint=ni.iterate_structure(ni.generate_binary_structure(2, 1), 2))
    o = []  # near: הסיכוי לקיר עד חצי מטר
    for t in CUTS:
        w = thin((p >= t) | c[0]) & ~c[0]
        if not w.any():
            o.append(0.0)
            continue
        a, b = near[w].mean(), p[ni.distance_transform_edt(~w) <= 2].sum() / max(1e-6, p.sum())
        o.append(2 * a * b / max(1e-9, a + b))
    t = max(t for t, v in zip(CUTS, o) if v >= max(o) - 1e-9)
    return float(np.log((1 - t) / t))


def bolder(u, c, b):
    """התוספת לניחוש של חפירה אחת. b: מספר קבוע לשלושת הערוצים, 'a': לפי הביטחון של הרשת ורק לקירות, 'all':
    אותו דבר לשלושתם."""
    return (
        b
        if not isinstance(b, str)
        else np.array([1, 0, 0] if b == "a" else [1, 1, 1], np.float32)[:, None, None] * boldness(u, c)
    )


def stir(u, strength, length, seed, bold=0):
    """ניחוש קצת אחר: רעש חלק נוסף ללוגיטים (strength: סטיית התקן, length: האורך בתאים), ועוד תוספת קבועה
    (bold, ראו bolder). u: (3, N, N) בין 0 ל-1. למה: results/options/notes.md"""
    if not strength and not np.any(bold):
        return u
    z = 0.0
    if strength:
        z = ni.gaussian_filter(np.random.default_rng(seed).standard_normal(u.shape), (0, length, length))
        z = strength * z / z.std()
    u = np.clip(u, 1e-4, 1 - 1e-4)
    return (1 / (1 + np.exp(-(np.log(u / (1 - u)) + z + bold)))).astype(np.float32)


@torch.no_grad()
def chance(net, c, f, views=1):
    """ההסתברויות של הרשת הרגילה: (n, 3, H, W) בין 0 ל-1. views=8: ממוצע על כל הסיבובים והשיקופים של אותה
    חפירה. העובדות מסתובבות איתה, והתשובה חוזרת לכיוון המקורי."""
    from facts2_data import turn
    from train_facts3 import guess

    o = 0.0
    for k in range(views):
        a = torch.rot90(c, k % 4, (-2, -1))
        p = (
            guess(net, a.flip(-1) if k >= 4 else a, torch.from_numpy(turn(f.cpu().numpy(), k)).to(f) if k else f)
            .float()
            .sigmoid()
        )
        o = o + torch.rot90(p.flip(-1) if k >= 4 else p, -(k % 4), (-2, -1))
    return o / views


def prob(m, C, F, bs=32):
    """אותו דבר למערכים, לרשת הרגילה לבדה. מספר הכיוונים לפי השם שבו היא נטענה."""
    return np.concatenate(
        [
            chance(
                m,
                torch.from_numpy(C[b : b + bs]).to(dev).float(),
                torch.from_numpy(F[b : b + bs]).to(dev).float(),
                getattr(m, "views", 1),
            )
            .cpu()
            .numpy()
            for b in range(0, len(C), bs)
        ]
    )


def split(name):
    """'plain+draw@800x8' -> ('plain+draw@800', 8): על כמה כיוונים ממצעים את הניחוש. בלי סיומת: 1."""
    n = name.replace(".pt", "")
    m = re.fullmatch(r"(.+)x(\d+)", n)
    return (m[1], int(m[2])) if m else (n, 1)


def nets(name):
    """'plain+draw@800' -> (['plain', 'draw'], 800). שם אחד בלי צעד: דיפוזיה רגילה, מרעש."""
    a, _, t = split(name)[0].partition("@")
    return re.split(r"\s*\+\s*", a.strip()), int(t.partition("~")[0]) if t else None


def style(name):
    """'plain+draw@700~2,4,a,4,800' -> (2, 4, 'a', 4, 800): עוצמת הרעש, האורך, כמה להעז (מספר, או bolder),
    ההצעה הראשונה שמשתנה, והצעד שממנו ההצעות האלה מתחילות (0: כמו כולן). בלי סיומת: כל ההצעות מאותו ניחוש, כמו
    שהוא."""
    t = split(name)[0].partition("~")[2]
    v = tuple(a if a.isalpha() else float(a) for a in t.split(",")) if t else ()
    return (*v, *(0, 0, 0, 1, 0)[len(v) :])


def load(name, N=128):
    """מודל טעון ומוכן, לפי שם כמו ב-nets, לרשת בצלע N."""
    from facts2_model import read
    from wide import widen

    M, (n, t) = [], nets(name)
    assert len(n) == (2 if t else 1), name
    for a in n:
        m = read(tp.ROOT / f"runs/{a}.pt")
        M.append((m if N == 128 else widen(m, N)).eval())
    if t:
        return Pair(*M, t, split(name)[1], style(name))
    M[0].views = split(name)[1]
    return M[0]


@torch.no_grad()
def sample(m, C, F, k, seed, steps=50, bs=64, mu=None, t0=None):
    """כמו train_period.sample (אותו רעש לאותו זרע), אבל מהניחוש ומצעד t0. m: Pair, או דיפוזיה עם mu ו-t0
    מבחוץ. mu: (n, 3, H, W) בין 0 ל-1."""
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=dev)
    all_ = np.linspace(T_STEPS - 1, 0, steps).round().astype(int)
    N = C.shape[-1]
    out = np.zeros((len(C), k, 3, N, N), bool)
    at = [t0 or m.start(j) for j in range(k)]
    Q = [(i, j) for i in range(len(C)) for j in range(k)]
    Q = [[q for q in Q if at[q[1]] == s] for s in sorted(set(at))]
    for q in (r[b : b + bs] for r in Q for b in range(0, len(r), bs)):  # כל קבוצה מתחילה מאותו צעד
        ts = all_[all_ <= at[q[0][1]]]
        i = [a for a, _ in q]
        c = torch.from_numpy(C[i]).to(dev).float()
        f = torch.from_numpy(F[i]).to(dev).float()
        z = torch.stack(
            [torch.randn(3, N, N, generator=torch.Generator().manual_seed(seed + 1000 * a + j)) for a, j in q]
        ).to(dev)
        pin, val = tp.pins(c)
        u = (
            m.vary(m.mean(c, f), c, [j for _, j in q], [[5, j, a] for a, j in q])
            if mu is None
            else torch.from_numpy(mu[i]).to(dev).float()
        )
        a = ab[ts[0]]
        x = a.sqrt() * (u * 2 - 1) + (1 - a).sqrt() * z
        c = m.look(c, u) if isinstance(m, Pair) else c
        for n, t in enumerate(ts):
            a = ab[t]
            p = ab[ts[n + 1]] if n + 1 < len(ts) else torch.tensor(1.0, device=dev)
            x = torch.where(pin, a.sqrt() * val + (1 - a).sqrt() * z, x)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                e = m(x, torch.full((len(x),), float(t), device=dev), c, f).float()
            x0 = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(-1, 1)
            e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = p.sqrt() * x0 + (1 - p).sqrt() * e
        for (g, j), v in zip(q, torch.where(pin, val, x).cpu().numpy()):
            out[g, j] = v > 0
    return out

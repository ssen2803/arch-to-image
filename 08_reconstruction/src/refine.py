"""תיקון בסבבים: ההצעות הכי מתאימות לעובדות -> רעש חלקי -> יצירה מחדש עם אותן עובדות -> בחירה."""

import numpy as np, torch
import facts2_data as D, train_period as tp
from from_report import clean, misfit


def ddim(m, x, ts, F, w):
    """אותם צעדים כמו tp.sample, מנקודת התחלה כלשהי. x: רועש ברמה ts[0]. F: (n, M, W)."""
    ab = torch.tensor(tp.cosine_alpha_bar(), dtype=torch.float32, device=tp.dev)
    c = torch.zeros(len(x), 2, 128, 128, device=tp.dev)
    f = torch.from_numpy(F).float().to(tp.dev)
    with torch.no_grad():
        for n, t in enumerate(ts):
            a = ab[t]
            p = ab[ts[n + 1]] if n + 1 < len(ts) else torch.tensor(1.0, device=tp.dev)
            T = torch.full((len(x),), float(t), device=tp.dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tp.dev == "cuda"):
                e = m(x, T, c, f).float()
                e = e if w == 1 else (lambda z: z + w * (e - z))(m(x, T, c, torch.zeros_like(f)).float())
            x0 = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(-1, 1)
            e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = p.sqrt() * x0 + (1 - p).sqrt() * e
    return x


STEPS = np.linspace(tp.T_STEPS - 1, 0, 50).round().astype(int)


def noise(seed, N=128):
    return torch.randn(3, N, N, generator=torch.Generator().manual_seed(seed))


def run(m, X, F, w, ts, bs=16):
    return np.concatenate(
        [(ddim(m, X[i : i + bs].to(tp.dev), ts, F[i : i + bs], w) > 0).cpu().numpy() for i in range(0, len(X), bs)]
    )


def fit(P, F):
    return [misfit(c, F, D) if c is not None else 1.0 for c in map(clean, P)]


def first(m, Q, k, w, seed=77):
    return run(
        m,
        torch.stack([noise(seed + 1000 * i + j) for i in range(len(Q)) for j in range(k)]),
        np.repeat(Q, k, 0),
        w,
        STEPS,
    ).reshape(len(Q), k, 3, 128, 128)


def refine(m, Q, k=16, w=3.0, s=0.6, rounds=3, top=4, seed=77):
    """מחזיר לכל בית את כל ההצעות והסטייה שלהן, לפי סדר עולה, ואת הסטייה הטובה אחרי כל סבב."""
    P = [list(p) for p in first(m, Q, k, w, seed)]
    E = [fit(p, q) for p, q in zip(P, Q)]
    hist = [[min(e) for e in E]]
    ts = STEPS[int(round(50 * (1 - s))) :]
    a = float(tp.cosine_alpha_bar()[ts[0]])
    for r in range(1, rounds + 1):
        X = [
            torch.from_numpy(np.where(P[i][j], 1.0, -1.0)).float() * a**0.5
            + (1 - a) ** 0.5 * noise(seed + 10**6 * r + 1000 * i + 10 * n + c)
            for i in range(len(Q))
            for n, j in enumerate(np.argsort(E[i], kind="stable")[:top])
            for c in range(k // top)
        ]
        N = run(m, torch.stack(X), np.repeat(Q, k // top * top, 0), w, ts).reshape(len(Q), -1, 3, 128, 128)
        for i in range(len(Q)):
            P[i] += list(N[i])
            E[i] += fit(N[i], Q[i])
        hist.append([min(e) for e in E])
    o = [np.argsort(e, kind="stable") for e in E]
    return [[P[i][j] for j in o[i]] for i in range(len(Q))], [[E[i][j] for j in o[i]] for i in range(len(Q))], hist

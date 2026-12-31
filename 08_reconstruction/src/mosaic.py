"""מבנה גדול מ-32 מטר, שהוא גודל הרשת שהמודל למד. בכל צעד של הדיפוזיה המודל רץ על ריבועים חופפים של 32 מ',
והניבויים מתמצעים לרשת אחת.

הרעיון: MultiDiffusion (Bar-Tal et al. 2023). המשקלים לא השתנו. כל ריבוע רואה את הקירות של עצמו, והשכנים
משפיעים עליו דרך השטח המשותף.
העובדות מהטקסט לא עוברות לריבועים: הן נמדדות ביחס למבנה שלם, וריבוע רואה רק חלק ממנו.
"""

import torch
from torch import nn


class Mosaic(nn.Module):
    """עוטף מודל (x, t, c, f) -> רעש. קלט שנכנס ברשת אחת עובר ישר למודל, בלי שום שינוי. במודל של שתי רשתות
    (mean_start.Pair) גם הניחוש הראשון נעשה בריבועים."""

    def __init__(self, m, tile=128, stride=48, bs=32):
        super().__init__()
        self.m, self.tile, self.stride, self.bs, self.t0, self.style = (
            m,
            tile,
            stride,
            bs,
            getattr(m, "t0", None),
            getattr(m, "style", ()),
        )
        h = torch.hann_window(tile + 2, periodic=False)[1:-1]
        self.register_buffer(
            "w", h[:, None] * h[None] + 0.01
        )  # אמצע הריבוע קובע יותר מהשוליים: שם המודל רגיל לראות את סוף המבנה

    def starts(self, n):
        return sorted({min(i, n - self.tile) for i in range(0, n - self.tile + self.stride, self.stride)})

    def forward(self, x, t, c, f):
        return (
            self.m(x, t, c, f)
            if max(x.shape[-2:]) <= self.tile
            else self.spread(lambda X, C, g: self.m(X, t[:1].expand(len(X)), C, g), x, c, f)
        )

    @torch.no_grad()
    def mean(self, c, f):
        return (
            self.m.mean(c, f)
            if max(c.shape[-2:]) <= self.tile
            else self.spread(
                lambda X, C, g: self.m.mean(C, g), torch.zeros(len(c), 3, *c.shape[-2:], device=c.device), c, f
            )
        )

    def vary(self, u, c, which, seeds):
        return self.m.vary(u, c, which, seeds)

    def start(self, j):
        return self.m.start(j) if hasattr(self.m, "start") else self.t0

    def look(self, c, u):
        return self.m.look(c, u)

    def spread(self, net, x, c, f):
        """net על כל ריבוע, וממוצע משוקלל בחזרה לרשת אחת."""
        H, W = x.shape[-2:]
        k = self.tile
        T = [(i, j) for i in self.starts(H) for j in self.starts(W)]
        w = self.w.to(x.device)
        o = torch.zeros_like(x, dtype=torch.float32)
        s = torch.zeros(1, 1, H, W, device=x.device)
        n = len(x)
        cut = lambda a: torch.cat([a[..., i : i + k, j : j + k] for i, j in T])
        X, C = cut(x), cut(c)
        g = torch.zeros((len(X), *f.shape[1:]), device=f.device, dtype=f.dtype)
        E = torch.cat(
            [net(X[b : b + self.bs], C[b : b + self.bs], g[b : b + self.bs]).float() for b in range(0, len(X), self.bs)]
        )
        for q, (i, j) in enumerate(T):
            o[..., i : i + k, j : j + k] += E[q * n : q * n + n] * w
            s[..., i : i + k, j : j + k] += w
        return o / s

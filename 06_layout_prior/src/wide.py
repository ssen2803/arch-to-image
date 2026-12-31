"""הרצת מודל העובדות על רשת גדולה מ-32 מ'. הרשת עצמה לא תלויה בגודל, אבל המקום של כל עובדה מקודד כחלק מצלע הרשת.
כאן המקום נמדד באותם מטרים כמו באימון, כך ש"5 מ' מהמרכז" מקבל אותו קידוד. ברשת של 128 תאים התוצאה זהה בדיוק."""

import math, types
import torch
from torch.nn import functional as F
from facts2_model import Ground
from facts_model import D, Link, fourier


def axis(s, ratio, x):
    k = (s - 1) / (s / ratio - 1)
    return torch.linspace(-k, k, s, device=x.device, dtype=x.dtype)


def grid(x, ratio):
    return torch.stack(torch.meshgrid(*[axis(s, ratio, x) for s in x.shape[-2:]], indexing="ij"), -1).reshape(-1, 2)


def link(self, x, z, ok):
    B, C, H, W = x.shape
    q = self.q(self.n(x).flatten(2).transpose(1, 2)) + self.pos(fourier(grid(x, self.ratio) / 2))
    k, v = self.kv(z).chunk(2, -1)
    s = lambda a: a.reshape(B, -1, self.h, C // self.h).transpose(1, 2)
    o = F.scaled_dot_product_attention(s(q), s(k), s(v), attn_mask=ok[:, None, None])
    return x + self.out(o.transpose(1, 2).reshape(B, H * W, C)).transpose(1, 2).reshape(B, C, H, W)


def ground(self, x, z, ok):
    B, C, H, W = x.shape
    q = self.q(self.n(x).flatten(2).transpose(1, 2)) + self.pos(fourier(grid(x, self.ratio) / 2))
    h = q @ self.k(z[:, 1:]).transpose(1, 2) / math.sqrt(D) + self.b
    a = h.sigmoid() * ok[:, None, 1:]
    o = self.out(a @ self.v(z[:, 1:]))
    return x + o.transpose(1, 2).reshape(B, C, H, W), h.transpose(1, 2).reshape(B, -1, H, W)


def widen(m, N):
    """מכין מודל טעון לרשת בצלע N. אפשר לקרוא שוב עם צלע אחרת."""
    for q in m.modules():
        if isinstance(q, (Link, Ground)):
            q.ratio = N / 128
            q.forward = types.MethodType(link if isinstance(q, Link) else ground, q)
    return m

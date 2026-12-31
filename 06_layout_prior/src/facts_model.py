"""מודל העובדות: הדיפוזיה של period_v1, ומקשר שמחבר כל עובדה לאזור בתוכנית בקשב צולב (רזולוציות 16 ו-8).

הקישור מאותחל לאפס, ולכן לפני האימון המודל זהה בדיוק למודל הביזנטי.
"""

import math, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import train_period as tp
from diffusion_pilot import ResBlock, _gn
from facts_data import ROOMS

D = 128


def fourier(v, n=6):
    f = 2.0 ** torch.arange(n, device=v.device) * math.pi
    a = v[..., None] * f
    return torch.cat([a.sin(), a.cos(), v[..., None]], -1).flatten(-2)


class Reader(nn.Module):
    """רשימת עובדות -> טוקנים. טוקן קבוע אחד תמיד קיים, כדי שאפשר יהיה לעבוד גם בלי עובדות."""

    def __init__(self):
        super().__init__()
        self.kind = nn.Embedding(5, D)
        self.val = nn.Linear(2 * 13 + 4, D)
        self.mlp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.SiLU(), nn.Linear(D, D))
        self.null = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.enc = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(D, 4, 256, dropout=0.0, batch_first=True, norm_first=True),
            2,
            enable_nested_tensor=False,
        )
        self.pool = nn.Linear(D, D)
        nn.init.zeros_(self.pool.weight)
        nn.init.zeros_(self.pool.bias)

    def forward(self, f):
        k = f[..., 0].long()
        s = torch.where((k == ROOMS)[..., None], f[..., 1:3] / 20, torch.log1p(f[..., 1:3]) / 4)
        z = self.kind(k) + self.val(torch.cat([fourier(s), f[..., 3:7]], -1))
        z = z + self.mlp(z)
        z = torch.cat([self.null.expand(len(f), -1, -1), z], 1)
        pad = torch.cat([torch.zeros_like(k[:, :1], dtype=torch.bool), k == 0], 1)
        z = self.enc(z, src_key_padding_mask=pad)
        return z, ~pad, self.pool(z[:, 0])


class Link(nn.Module):
    """כל מקום בתוכנית שואל: אילו עובדות מדברות עליי? המיקום מוזן לשאלה, כדי ש"בצפון" יגיע לצפון."""

    def __init__(self, c, h=4):
        super().__init__()
        self.n, self.h = _gn(c), h
        self.q, self.pos, self.kv, self.out = nn.Linear(c, c), nn.Linear(26, c), nn.Linear(D, 2 * c), nn.Linear(c, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, z, ok):
        B, C, H, W = x.shape
        g = torch.stack(
            torch.meshgrid(*[torch.linspace(-1, 1, s, device=x.device) for s in (H, W)], indexing="ij"), -1
        ).reshape(-1, 2)
        q = self.q(self.n(x).flatten(2).transpose(1, 2)) + self.pos(fourier(g / 2))
        k, v = self.kv(z).chunk(2, -1)
        s = lambda a: a.reshape(B, -1, self.h, C // self.h).transpose(1, 2)
        o = F.scaled_dot_product_attention(s(q), s(k), s(v), attn_mask=ok[:, None, None])
        return x + self.out(o.transpose(1, 2).reshape(B, H * W, C)).transpose(1, 2).reshape(B, C, H, W)


class FactsUNet(tp.FoldUNet):
    def __init__(self):
        super().__init__()
        self.reader = Reader()
        mk = lambda blocks: nn.ModuleList(
            [Link(b[0].c2.out_channels) if isinstance(b[0], ResBlock) and len(b) > 1 else nn.Identity() for b in blocks]
        )
        self.ld, self.lu, self.lm = mk(self.down), mk(self.up), Link(self.mid[0].c2.out_channels)

    def forward(self, x, t, c, f):
        z, ok, p = self.reader(f)
        te = self.temb(t) + p
        u = F.pixel_unshuffle
        h = self.inc(torch.cat([u(x, 2), u(c, 2)], 1))
        hs = [h]

        def run(b, l, h):
            h = b[0](h, te)
            for a in b[1:]:
                h = a(h)
            return l(h, z, ok) if isinstance(l, Link) else h

        for b, l in zip(self.down, self.ld):
            h = run(b, l, h) if isinstance(b[0], ResBlock) else b[0](h)
            hs.append(h)
        h = self.mid[2](self.lm(self.mid[1](self.mid[0](h, te)), z, ok), te)
        for b, l in zip(self.up, self.lu):
            h = run(b, l, torch.cat([h, hs.pop()], 1)) if isinstance(b[0], ResBlock) else b[1](b[0](h))
        return F.pixel_shuffle(self.out(h), 2)


class Bound:
    """מצמיד עובדות לכל דוגמה בתוך tp.sample, שקורא ל-m(x, t, c) לפי סדר קבוע: אצווה אחר אצווה, steps צעדים לכל אחת."""

    def __init__(self, m, facts, k, steps=50, bs=64):
        self.m, self.F, self.steps, self.bs, self.n = (
            m,
            torch.from_numpy(facts).float().repeat_interleave(k, 0),
            steps,
            bs,
            0,
        )

    def __call__(self, x, t, c):
        b = self.n // self.steps * self.bs
        self.n += 1
        f = self.F[b : b + self.bs].to(x.device)
        assert len(f) == len(x)
        return self.m(x, t, c, f)


def net(base=True):
    m = FactsUNet()
    if base:
        miss, extra = m.load_state_dict(
            torch.load(tp.ROOT / "runs/period_v1_period.pt", map_location="cpu", weights_only=True), strict=False
        )
        assert not extra and all(k.split(".")[0] in ("reader", "ld", "lu", "lm") for k in miss), (extra, miss[:5])
    return m.to(tp.dev).to(memory_format=torch.channels_last)


class Guided(Bound):
    """כמו Bound, עם הגברת העובדות: e_none + w * (e_facts - e_none). w=1 זהה ל-Bound."""

    def __init__(self, m, facts, k, steps=50, bs=64, w=1.0):
        super().__init__(m, facts, k, steps, bs)
        self.w = w

    def __call__(self, x, t, c):
        b = self.n // self.steps * self.bs
        self.n += 1
        f = self.F[b : b + self.bs].to(x.device)
        assert len(f) == len(x)
        e = self.m(x, t, c, f)
        if self.w == 1:
            return e
        z = self.m(x, t, c, torch.zeros_like(f))
        return z.float() + self.w * (e.float() - z.float())

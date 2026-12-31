"""מודל העובדות 2. ההבדל מהראשון: כל עובדה מצביעה על המקום שלה (Ground), וההצבעה נלמדת מול המקום האמיתי של החפץ.

הבסיס: groups_v1 בתווית "לא ידוע". הקישור מאותחל לאפס, ולכן לפני האימון המודל זהה בדיוק לבסיס. שם התקופה לא נכנס.
"""

import math, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import train_period as tp
from diffusion_pilot import ResBlock, _gn
from facts2_data import WORDS
from facts_model import D, Link, Reader, fourier

BASE = "multi_v1_s20.pt"


class Reader2(Reader):
    def __init__(self):
        super().__init__()
        self.kind = nn.Embedding(len(WORDS), D)


class Ground(nn.Module):
    """לכל עובדה מפה: כמה סביר שהחפץ נמצא בכל מקום. מה שהעובדה אומרת נכתב למקום שעליו היא מצביעה."""

    def __init__(self, c):
        super().__init__()
        self.n = _gn(c)
        self.q, self.pos, self.k, self.v, self.out = (
            nn.Linear(c, D),
            nn.Linear(26, D),
            nn.Linear(D, D),
            nn.Linear(D, c),
            nn.Linear(c, c),
        )
        self.b = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, z, ok):
        B, C, H, W = x.shape
        g = torch.stack(
            torch.meshgrid(*[torch.linspace(-1, 1, s, device=x.device, dtype=x.dtype) for s in (H, W)], indexing="ij"),
            -1,
        ).reshape(-1, 2)
        q = self.q(self.n(x).flatten(2).transpose(1, 2)) + self.pos(fourier(g / 2))
        h = q @ self.k(z[:, 1:]).transpose(1, 2) / math.sqrt(D) + self.b
        a = h.sigmoid() * ok[:, None, 1:]
        o = self.out(a @ self.v(z[:, 1:]))
        return x + o.transpose(1, 2).reshape(B, C, H, W), h.transpose(1, 2).reshape(B, -1, H, W)


class FactsUNet2(tp.FoldUNet):
    def __init__(self):
        super().__init__()
        self.reader = Reader2()
        self.register_buffer("unk", torch.zeros(128))
        ch = lambda b: b[0].c2.out_channels
        at = lambda b: isinstance(b[0], ResBlock) and len(b) > 1
        mk = lambda blocks, T: nn.ModuleList([T(ch(b)) if at(b) else nn.Identity() for b in blocks])
        self.ld, self.lu, self.lm = mk(self.down, Link), mk(self.up, Link), Link(ch(self.mid))
        self.gd, self.gu, self.gm = mk(self.down, Ground), mk(self.up, Ground), Ground(ch(self.mid))

    def forward(self, x, t, c, f, heat=False):
        z, ok, p = self.reader(f)
        te = self.temb(t) + self.unk + p
        u = F.pixel_unshuffle
        h = self.inc(torch.cat([u(x, 2), u(c, 2)], 1))
        hs, K = [h], []

        def link(l, g, h):
            if isinstance(l, Link):
                h, k = g(l(h, z, ok), z, ok)
                K.append(k)
            return h

        def run(b, l, g, h):
            h = b[0](h, te)
            for a in b[1:]:
                h = a(h)
            return link(l, g, h)

        for b, l, g in zip(self.down, self.ld, self.gd):
            h = run(b, l, g, h) if isinstance(b[0], ResBlock) else b[0](h)
            hs.append(h)
        h = self.mid[2](link(self.lm, self.gm, self.mid[1](self.mid[0](h, te))), te)
        for b, l, g in zip(self.up, self.lu, self.gu):
            h = run(b, l, g, torch.cat([h, hs.pop()], 1)) if isinstance(b[0], ResBlock) else b[1](b[0](h))
        y = F.pixel_shuffle(self.out(h), 2)
        return (y, K) if heat else y


NEW = ("reader", "ld", "lu", "lm", "gd", "gu", "gm")


def ground_loss(K, Z, on):
    """BCE מאוזן בין המפה לבין המקום האמיתי, רק לעובדות שנמסרו ויש להן חפץ. Z: (B, M, 16, 16), on: (B, M)."""
    s = 0.0
    for k in K:
        y = F.adaptive_max_pool2d(Z, k.shape[-1])
        e = F.binary_cross_entropy_with_logits(k.float(), y, reduction="none")
        n = y.sum((2, 3)).clamp(min=1)
        m = (1 - y).sum((2, 3)).clamp(min=1)
        s = s + ((((e * y).sum((2, 3)) / n + (e * (1 - y)).sum((2, 3)) / m) / 2) * on).sum() / on.sum().clamp(min=1)
    return s / len(K)


def wider(m, more=12):
    """אותה רשת עם עוד ערוצי קלט: הניחוש של הרשת הרגילה (mean_start.py), 3 ערוצים אחרי pixel_unshuffle.
    המשקלים החדשים מתחילים מאפס, ולכן לפני האימון התשובה זהה לזו של הרשת המקורית."""
    a = m.inc
    b = nn.Conv2d(a.in_channels + more, a.out_channels, 3, padding=1)
    with torch.no_grad():
        b.weight.zero_()
        b.weight[:, : a.in_channels] = a.weight
        b.bias.copy_(a.bias)
    m.inc = b.to(a.weight.device).to(memory_format=torch.channels_last)
    return m


def read(path):
    """רשת עם המשקולות שבקובץ. אם היא אומנה לראות גם ניחוש, זה ניכר במספר ערוצי הקלט."""
    s = torch.load(path, map_location=tp.dev, weights_only=True)
    m = net(False)
    m = wider(m) if s["inc.weight"].shape[1] > m.inc.in_channels else m
    m.load_state_dict(s)
    return m


def net(base=True):
    m = FactsUNet2()
    if base:
        s = torch.load(tp.ROOT / "runs" / BASE, map_location="cpu", weights_only=True)
        s["unk"] = s.pop("lab.weight")[0]
        miss, extra = m.load_state_dict(s, strict=False)
        assert not extra and all(k.split(".")[0] in NEW for k in miss), (extra, miss[:5])
    return m.to(tp.dev).to(memory_format=torch.channels_last)

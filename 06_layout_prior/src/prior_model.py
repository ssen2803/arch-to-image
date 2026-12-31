"""מצפין-מפענח קטן (U-Net מאפס) שמשלים פריסה חלקית.

קלט 6x64x64: ארבעה ערוצים גלויים (קיר, רצפה, מתקן, בור), "ידוע" (איפה הקלט שלם), ו"שטח".
פלט 4x64x64: logits לכל מחלקה, ערוצים בלתי תלויים (sigmoid), כי מתקן יכול לשבת על רצפה.

  מצפין                          מפענח
  6  -> 32 x64 ─────────────────────────────── 32+32  -> 32 x64 -> 1x1 -> 4
  32 -> 64 x32 ───────────────────────── 64+64  -> 64 x32
  64 -> 128 x16 ──────────────── 128+128 -> 128 x16
  128 -> 256 x8 (צוואר בקבוק: שדה ראייה של כל הבד, 16 מ')

כל בלוק: שתי שכבות conv3x3 + BatchNorm + ReLU. כ-1.9 מיליון פרמטרים.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class PriorNet(nn.Module):
    def __init__(self, cin: int = 6, cout: int = 4, base: int = 32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e0, self.e1, self.e2, self.e3 = (
            _block(cin, c[0]),
            _block(c[0], c[1]),
            _block(c[1], c[2]),
            _block(c[2], c[3]),
        )
        self.d2, self.d1, self.d0 = _block(c[3] + c[2], c[2]), _block(c[2] + c[1], c[1]), _block(c[1] + c[0], c[0])
        self.head = nn.Conv2d(c[0], cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.e0(x)
        s1 = self.e1(F.max_pool2d(s0, 2))
        s2 = self.e2(F.max_pool2d(s1, 2))
        z = self.e3(F.max_pool2d(s2, 2))
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)  # noqa: E731
        d = self.d2(torch.cat([up(z), s2], 1))
        d = self.d1(torch.cat([up(d), s1], 1))
        d = self.d0(torch.cat([up(d), s0], 1))
        return self.head(d)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

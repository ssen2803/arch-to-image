"""השלמה בריבועים חופפים: אותה תשובה כמו המודל כשהכול נכנס, ומיזוג נכון כשלא."""

import sys
from pathlib import Path
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mosaic import Mosaic


class Copy(torch.nn.Module):
    """מחזיר את הקלט, וזוכר מה ראה."""

    def forward(self, x, t, c, f):
        self.seen = (x.shape, t.clone(), f.clone())
        return x * 2 + c[:, :1]


def test_small_input_goes_straight_to_the_model():
    m = Copy()
    x, c, f = torch.randn(2, 3, 128, 128), torch.rand(2, 2, 128, 128), torch.ones(2, 22, 8)
    assert torch.equal(Mosaic(m)(x, torch.full((2,), 7.0), c, f), m(x, torch.full((2,), 7.0), c, f)) and m.seen[2].all()


def test_tiles_cover_everything_and_blend_back():
    m = Copy()
    x, c = torch.randn(2, 3, 240, 176), torch.rand(2, 2, 240, 176)
    o = Mosaic(m, bs=5)(x, torch.full((2,), 7.0), c, torch.ones(2, 22, 8))
    assert torch.allclose(o, x * 2 + c[:, :1], atol=1e-4) and m.seen[0][-1] == 128 and (m.seen[1] == 7).all()


def test_facts_do_not_reach_the_tiles():
    m = Copy()
    Mosaic(m)(torch.randn(1, 3, 160, 160), torch.zeros(1), torch.rand(1, 2, 160, 160), torch.ones(1, 22, 8))
    assert not m.seen[2].any()


@pytest.mark.parametrize("n", [129, 176, 200, 288, 401])
def test_starts_reach_both_ends(n):
    s = Mosaic(Copy()).starts(n)
    assert s[0] == 0 and s[-1] == n - 128 and max(b - a for a, b in zip(s, s[1:])) <= 48

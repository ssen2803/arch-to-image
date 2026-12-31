import sys
from pathlib import Path
import torch

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import wide
from facts2_model import FactsUNet2


def inputs(N, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.zeros(2, 22, 8)
    f[:, 2] = torch.tensor([3, 6.0, 5.0, 1.0, -1.0, 1.0, 1.0, 0])
    f[1, 10] = torch.tensor([4, 4.0, 3.0, -1.0, 0.0, 1.0, 1.0, 0])
    return (
        torch.randn(2, 3, N, N, generator=g),
        torch.full((2,), 500.0),
        (torch.rand(2, 2, N, N, generator=g) > 0.9).float(),
        f,
    )


def model():
    torch.manual_seed(0)
    m = FactsUNet2().eval()
    for n, p in m.named_parameters():
        if n.endswith("out.weight") and p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)  # הקישור לעובדות מאותחל לאפס, ואז הבדיקה הייתה עוברת גם עם קידוד שגוי
    return m


@torch.no_grad()
def test_nothing_changes_on_the_training_grid():
    m = model()
    q = inputs(128)
    a = m(*q)
    b = wide.widen(m, 128)(*q)
    assert torch.equal(a, b)
    f = q[3].clone()
    f[:, 2, 3] = -1
    assert not torch.allclose(m(q[0], q[1], q[2], f), b)  # העובדות באמת משפיעות


def test_a_metre_keeps_its_code_on_a_larger_grid():
    for s, N, t in ((16, 160, 20), (32, 192, 48), (8, 192, 12)):
        a, b = wide.axis(s, 1.0, torch.zeros(1)), wide.axis(t, N / 128, torch.zeros(1))
        o = (t - s) // 2
        assert torch.allclose(a, b[o : o + s], atol=1e-6) and abs(a[-1].item() - 1) < 1e-6 and b[-1] > 1


@torch.no_grad()
def test_runs_on_larger_grids():
    m = model()
    for N in (160, 192):
        assert wide.widen(m, N)(*inputs(N)).shape == (2, 3, N, N)

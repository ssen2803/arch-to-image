"""בדיקות למודל העובדות: העובדות נכונות וסובבות עם התוכנית, המודל מתחיל זהה לביזנטי, והעובדות מגיעות לדוגמה הנכונה."""

import sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import facts_data as f, train_facts as T, train_period as tp
from facts_model import Bound, net


def box():
    """בית 20x12 מ': חצר גדולה במערב, שני חדרים במזרח (צפוני ודרומי)."""
    t = np.zeros((3, 128, 128), bool)
    t[1, 40:88, 24:104] = 1
    w = t[0]
    for y in (40, 85):
        w[y : y + 3, 24:104] = 1
    for x in (24, 74, 101):
        w[40:88, x : x + 3] = 1
    w[62:65, 74:104] = 1
    t[2, 43:85, 27:74] = 1
    return t


def test_facts_of_known_house():
    F = f.quant(f.facts(box()))
    assert abs(F[0, 1] - 20) <= 0.5 and abs(F[0, 2] - 12) <= 0.5
    assert F[1, 1] == 2 and F[2, 0] == f.COURT and F[2, 3] == -1
    assert sorted(F[3:5, 4]) == [-1, 1] and (F[3:5, 3] == 1).all() and not F[5:].any()


def test_turn_matches_rotated_plan():
    for k in range(8):
        b = f.quant(f.facts(T.d4np(box(), k)))
        c = f.quant(f.turn(f.facts(box()), k))
        key = lambda F: sorted(map(tuple, F[:5, [0, 3, 4]]))
        assert key(b) == key(c), k
        assert np.array_equal(T.d4np(box(), k), T.tp.d4(torch.from_numpy(box()), k).numpy())


def test_levels():
    t = box()
    vis = t[0].copy()
    vis[:, :90] = 0
    F = f.facts(t, vis)
    assert not f.level(F, "none").any()
    assert set(f.level(F, "basic")[:, 0]) == {0, 1, 2, 3}
    assert (f.level(F, "full")[:, 0] == f.ROOM).sum() == 2
    e = f.level(f.facts(t, t[0] & (np.arange(128)[:, None] < 70)), "excavated")
    assert (e[:, 0] == f.ROOM).sum() == 1 and e[e[:, 0] == f.ROOM][0, 4] == -1


def test_drop_never_invents():
    F = f.facts(box())
    r = np.random.default_rng(0)
    n = 0
    for _ in range(300):
        d = f.drop(F, r)
        on = d[:, 0] > 0
        assert (d[on, 0] == F[on, 0]).all() and not d[~on].any()
        n += not on.any()
    assert 45 <= n <= 110


def test_starts_identical_to_byz_model():
    m = net().eval()
    b = tp.net()
    b.load_state_dict(torch.load(tp.ROOT / "runs/period_v1_period.pt", map_location=tp.dev, weights_only=True))
    b.eval()
    x = torch.randn(2, 3, 128, 128, device=tp.dev)
    c = torch.zeros(2, 2, 128, 128, device=tp.dev)
    t = torch.tensor([10.0, 500.0], device=tp.dev)
    F = torch.from_numpy(np.stack([f.quant(f.facts(box()))] * 2)).to(tp.dev)
    with torch.no_grad():
        assert torch.allclose(m(x, t, c, F), b(x, t, c), atol=1e-4)


def test_order_and_padding_ignored_and_facts_matter():
    """בדיוק כפול ועל המעבד: שם כל הפרש הוא באמת של הלוגיקה, ולא של העיגול."""
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    m = net().cpu().double().eval()
    [torch.nn.init.normal_(l.out.weight, std=0.05) for l in [*m.ld, *m.lu, m.lm] if hasattr(l, "kv")]
    x = torch.randn(1, 3, 128, 128).double()
    c = torch.zeros(1, 2, 128, 128).double()
    F = torch.from_numpy(f.quant(f.facts(box())))[None].double()
    G = F.clone()
    G[0, 0, 1] = 30
    P = F[:, torch.randperm(F.shape[1])]
    Z = torch.cat([F, torch.zeros(1, 9, f.W).double()], 1)
    t = torch.tensor([300.0]).double()
    m.temb.forward = lambda t, q=m.temb: q.mlp(torch.zeros(len(t), q.dim).double())
    try:
        with torch.no_grad():
            a = m(x, t, c, F)
            assert not torch.allclose(a, m(x, t, c, G), atol=1e-4)
            assert torch.allclose(a, m(x, t, c, P), atol=1e-9)
            assert torch.allclose(a, m(x, t, c, Z), atol=1e-9)
    finally:
        torch.set_default_dtype(torch.float32)


def test_bound_gives_each_sample_its_facts():
    seen = []
    F = np.zeros((5, f.M, f.W), np.float32)
    F[:, 0, 1] = range(5)

    def spy(x, t, c, g):
        seen.append((c[:, 0, 0, 0].cpu().numpy(), g[:, 0, 1].cpu().numpy()))
        return torch.zeros_like(x)

    C = np.zeros((5, 2, 128, 128), np.float32)
    C[:, 0] = np.arange(5)[:, None, None]
    tp.sample(Bound(spy, F, 3, steps=2, bs=4), C, 3, 0, steps=2, bs=4)
    assert len(seen) == 8 and all(np.array_equal(a, b) for a, b in seen)


def test_train_and_shivta_test_disjoint():
    from byz_house import HOLD

    S, ids = T.shivta(True)
    assert len(ids) == 16 and all(int(i[1:].split("_")[0]) in HOLD for i in ids)

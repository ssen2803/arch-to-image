import sys
from pathlib import Path
import numpy as np, pytest, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import groups_data as G


@pytest.fixture(scope="module")
def X():
    return {g: G.make(g, 24, 3) for g in range(5)}


def test_shape_and_channels(X):
    for g, x in X.items():
        assert x.shape == (24, 3, 128, 128) and x[:, 0].any((1, 2)).all()
        assert not (x[:, 0] & ~x[:, 1]).any() and not (x[:, 0] & x[:, 2]).any()  # קיר בתוך המבנה, חצר בלי קיר


def test_deterministic(X):
    assert all((G.make(g, 6, 3) == X[g][:6]).all() for g in range(5))


def test_court_only_in_houses(X):
    assert not X[G.CHU][:, 2].any() and all(X[g][:, 2].any((1, 2)).all() for g in (G.ROM, G.BYZ, G.ISL))


def test_no_wall_touches_the_tile_edge(X):
    e = np.ones((128, 128), bool)
    e[1:-1, 1:-1] = False
    assert not any((x[:, 1] & e).any() for x in X.values())


def test_wall_thickness_is_not_a_cue():
    """עובי הקיר נדגם בצייר המשותף, לפני שנעשה שימוש בתוכנית: אותו זרע, אותו עובי."""
    import inspect

    s = inspect.getsource(G.draw)
    assert s.replace("0.", ".").count("t = rng.uniform(.42, .95)") == 1 and "NAMES" not in s and "MAKE" not in s


def test_mask_visible_share(X):
    t = X[G.BYZ][0]
    r = np.random.default_rng(0)
    for v in (0.1, 0.5):
        for mode in ("window", "dropout"):
            vis, kn = G.mask(t, mode, r, v)
            assert not (vis & ~t[0]).any() and abs(vis.sum() / t[0].sum() - v) < 0.06


def test_every_sign_has_a_source():
    assert set(G.SIGNS) == set(G.NAMES[1:]) and all(len(s) == 3 and s[1] for v in G.SIGNS.values() for s in v)


def test_test_sites_are_disjoint_from_side():
    R, S = G.real(), G.side()
    assert not set(R["shivta"][2]) & set(S["shivta_side"][2])
    a = {t.tobytes() for _, T, _ in R.values() for t in T}
    assert not a & {t.tobytes() for _, T, _ in S.values() for t in T}


def test_guidance_one_is_plain_and_unknown_ignores_w():
    import train_groups as T

    f = lambda x, t, c, l: x * 0 + l.float()[:, None, None, None]
    x = torch.zeros(2, 3, 4, 4)
    assert (
        (T.Guide(f, 3, 1.0)(x, None, None) == 3).all()
        and (T.Guide(f, 0, 3.0)(x, None, None) == 0).all()
        and (T.Guide(f, 3, 2.0)(x, None, None) == 6).all()
    )


def test_warm_start_equals_old_unknown():
    import train_groups as T

    p = T.ROOT / "runs/multi_v1_s2.pt"
    if not p.exists():
        pytest.skip("no checkpoint")
    n = T.net().eval()
    s = torch.load(p, map_location="cpu", weights_only=True)
    assert (
        n.lab.weight.shape[0] == 5
        and torch.equal(n.inc.weight.cpu(), s["inc.weight"])
        and (n.lab.weight.cpu() - s["lab.weight"][0]).abs().max() < 0.12
    )


def test_stratified_mean_weights_groups_equally():
    import train_groups as T

    assert abs(T.strat([[1.0] * 50, [0.0] * 2])["diff"] - 0.5) < 1e-9

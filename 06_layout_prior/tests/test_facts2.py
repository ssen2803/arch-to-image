"""בדיקות למודל העובדות 2: העובדות והמקומות נכונים וסובבים יחד, המודל מתחיל זהה לבסיס, וההצבעה נלמדת."""

import sys
from pathlib import Path
import numpy as np, pytest, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import facts2_data as D, facts2_model as FM, train_facts2 as T, train_period as tp
from test_facts import box


def hall():
    """החצר של box עם ארבעה עמודים."""
    t = box()
    for y in (54, 72):
        for x in (40, 58):
            t[0, y : y + 3, x : x + 3] = 1
    t[2] &= ~t[0]
    return t


def test_known_house():
    F, Z = D.facts(hall())
    q = D.quant(F)
    assert q[0, 0] == D.SIZE and q[1, 1] == 2 and q[2, 0] == D.COURT and q[2, 3] == -1
    assert q[D.CO, 0] == D.COLS and q[D.CO, 1] == 4 and abs(q[D.CO, 2] - 4.5) <= 0.5
    assert (q[D.RO :, 0] == D.ROOM).sum() == 2
    assert Z[2, 5:10, 4:9].all() and not Z[2, :, 10:].any() and 4 <= Z[D.CO].sum() <= 16 and not Z[:2].any()


def test_a_wider_grid_gives_the_same_facts():
    """נמצא ב-29.12: חפירה רחבה מ-30 מ' יושבת על רשת של 40 מ', וההשוואה לעובדות נפלה באמצע מבחן. הרשת לא משנה
    את העובדות, והמקומות זזים איתה."""
    F, Z = D.facts(hall())
    a, za = D.facts(np.pad(hall(), ((0, 0), (16, 16), (16, 16))))
    assert np.allclose(a, F) and za.shape == (D.M, 20, 20) and (za[:, 2:18, 2:18] == Z).all() and za.sum() == Z.sum()
    t = np.zeros((3, 160, 160), bool)
    t[1, 0:40, 10:60] = 1
    t[0, 0:40, 10:12] = 1
    assert not D.facts(t)[0][0].any()  # מבנה שנחתך בקצה הרשת: בלי מידות חוץ


def test_turn_moves_facts_and_places_together():
    F, Z = D.facts(hall())
    for k in range(8):
        a, za = D.facts(T.d4np(hall(), k))
        b, zb = D.turn(F, k), T.d4np(Z, k)
        for i in np.where(F[:, 0] > 0)[0]:
            j = [j for j in range(D.M) if a[j, 0] == F[i, 0] and np.abs(a[j, 3:5] - b[i, 3:5]).max() < 0.1]
            assert j and any((za[q] ^ zb[i]).sum() <= max(2, 0.25 * zb[i].sum()) for q in j), (k, i)


def test_generator_facts_match_plans():
    X, F, Z = D.pool(100, 20)
    assert len(X) == 400
    g = np.repeat([1, 2, 3, 4], 100)
    k = F[:, :, 0]
    assert (k[g == 3] == D.APSE).any(1).all() and not (k[g != 3] == D.APSE).any() and not (k[g == 3] == D.COURT).any()
    assert not (Z.any((2, 3)) & ~np.isin(k, D.OBJ)).any()
    from groups_data import make

    assert (
        make(2, 5, 21)
        == D._chunk((2, 5, 21 * 10_000_000))[0].shape[0] * 0
        + np.unpackbits(D._chunk((2, 5, 21 * 10_000_000))[0], axis=-1).astype(bool)
    ).all()


def test_columns_not_counted_as_rooms():
    a, b = D.facts(box())[0], D.facts(hall())[0]
    assert a[1, 1] == b[1, 1] and abs(a[2, 1] - b[2, 1]) < 0.3


def test_drop_never_invents_and_hides():
    F, _ = D.facts(hall())
    r = np.random.default_rng(0)
    n = 0
    for _ in range(300):
        d = D.drop(F, r)
        on = d[:, 0] > 0
        assert (
            (d[on, 0] == F[on, 0]).all() and not d[~on].any() and not d[:, 7].any() and not d[d[:, 5] == 0, 1:3].any()
        )
        n += not on.any()
    assert 27 <= n <= 75  # 15% מ-300, שלוש סטיות תקן


def test_levels_do_not_leak():
    t = hall()
    vis = t[0].copy()
    vis[:, :90] = 0
    F, _ = D.facts(t, None, vis)
    assert not D.level(F, "none").any()
    r = D.level(F, "report")
    assert not r[:, 7].any() and (r[:, 0] == D.ROOM).sum() <= 3
    assert not D.level(F, "excavated")[:2].any() and not (D.level(F, "excavated")[:, 0] == D.COURT).any()


def test_mau_text_only_states_what_is_written():
    from eval_mau import crops

    p = D.ROOT.parent / "data/external/period_sources/geometry/pompeii_mau.npz"
    if not p.exists():
        pytest.skip("no local geometry")
    z = np.load(p)
    assert set(D.MAU) == set(z.files)
    n = 0
    for h in z.files:
        for t, off in crops(z[h], at_=True):
            a = z[h]
            y0, x0 = max(0, -off[0]), max(0, -off[1])
            q = a[:2, max(0, off[0]) : max(0, off[0]) + 128 - y0, max(0, off[1]) : max(0, off[1]) + 128 - x0]
            assert (t[0, y0 : y0 + q.shape[1], x0 : x0 + q.shape[2]] & ~q[0]).sum() == 0, h
            F = D.mau_text(h, z[h].shape[1:], off, t)
            n += (F[:, 0] > 0).sum()
            assert not F[F[:, 5] == 0, 1:3].any() and set(F[:, 0]) <= {0, D.SIZE, D.COURT, D.COLS}
    assert n > 15
    F = D.mau_text("surgeon", z["surgeon"].shape[1:], crops(z["surgeon"], at_=True)[0][1], crops(z["surgeon"])[0])
    assert F[2, 1] == 9.5 and F[2, 2] in (8.0, 8.5) and F[D.CO, 4] == -1
    h = "epidius_rufus"
    assert any(
        tuple(D.mau_text(h, z[h].shape[1:], o, t)[D.CO, :3]) == (D.COLS, 16, 0) for t, o in crops(z[h], at_=True)
    )  # המרווח לא נאמר, ולכן 0


def test_starts_identical_to_base():
    import train_multi as M
    from groups_data import NAMES

    """על המעבד: בכרטיס המסך סדר הזיכרון משנה את העיגול."""
    m = FM.net().cpu().eval()
    keep = M.NAMES
    M.NAMES = NAMES
    b = M.LabelUNet()
    M.NAMES = keep
    b.load_state_dict(torch.load(tp.ROOT / "runs" / FM.BASE, map_location="cpu", weights_only=True))
    b.eval()
    x = torch.randn(2, 3, 128, 128, device="cpu")
    c = torch.zeros(2, 2, 128, 128, device="cpu")
    t = torch.tensor([10.0, 500.0], device="cpu")
    F = torch.from_numpy(np.stack([D.quant(D.facts(hall())[0])] * 2)).to("cpu")
    with torch.no_grad():
        assert torch.allclose(m(x, t, c, F), b(x, t, c, torch.zeros(2, dtype=torch.long, device="cpu")), atol=1e-4)


def test_absent_facts_write_nothing_and_loss_only_sees_given():
    torch.manual_seed(0)
    g = FM.Ground(128)
    torch.nn.init.normal_(g.out.weight)
    x = torch.randn(1, 128, 16, 16)
    z = torch.randn(1, 5, FM.D)
    ok = torch.tensor([[1, 1, 0, 0, 0]], dtype=torch.bool)
    z2 = z.clone()
    z2[:, 2:] = 9
    assert torch.allclose(g(x, z, ok)[0], g(x, z2, ok)[0], atol=1e-5)
    K = [torch.randn(1, 3, 16, 16), torch.randn(1, 3, 8, 8)]
    Z = torch.zeros(1, 3, 16, 16)
    Z[0, 0, 2, 2] = 1
    on = torch.tensor([[1.0, 0, 0]])
    a = FM.ground_loss(K, Z, on)
    K[0][:, 1:] = 50
    K[1][:, 1:] = 50
    assert torch.allclose(a, FM.ground_loss(K, Z, on))


def test_no_period_name_reaches_the_model():
    import inspect

    s = inspect.getsource(FM.FactsUNet2.forward)
    assert "lab" not in s
    assert not any(w in " ".join(D.WORDS) for w in ("roman", "byz", "islam"))


def test_a_network_with_more_input_starts_identical_and_is_known_by_its_file(tmp_path):
    torch.manual_seed(0)
    m = FM.net(False).eval()
    x, c, g, f, t = (
        torch.randn(1, 3, 128, 128, device=tp.dev),
        torch.zeros(1, 2, 128, 128, device=tp.dev),
        torch.randn(1, 3, 128, 128, device=tp.dev),
        torch.zeros(1, 22, 8, device=tp.dev),
        torch.tensor([500.0], device=tp.dev),
    )
    with torch.no_grad():
        a = m(x, t, c, f)
        w = FM.wider(m)
        assert w.inc.in_channels == 32 and torch.allclose(
            a, w(x, t, torch.cat([c, g], 1), f), atol=1e-5
        )  # לפני האימון הניחוש לא משנה כלום
    with torch.no_grad():
        w.inc.weight[:, 20:] = 0.1
        torch.save(w.state_dict(), tmp_path / "w.pt")
        q = FM.read(tmp_path / "w.pt").eval()
        assert q.inc.in_channels == 32 and torch.allclose(
            q(x, t, torch.cat([c, g], 1), f), w(x, t, torch.cat([c, g], 1), f), atol=1e-5
        )
    torch.save(FM.net(False).state_dict(), tmp_path / "n.pt")
    assert FM.read(tmp_path / "n.pt").inc.in_channels == 20

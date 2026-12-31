"""שתי הרשתות יחד: הדיפוזיה מתחילה מהניחוש של הרשת הרגילה. מודלים מזויפים, כדי לבדוק את החישוב ולא את האיכות."""

import sys
from pathlib import Path
import numpy as np, pytest, torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import mean_start as M, sketch as sk, train_period as tp
from mosaic import Mosaic


class Knows(torch.nn.Module):
    """דיפוזיה שכל מה שהיא יודעת הוא שהרעש הוא מה שנשאר אחרי הקלט: היא לא משנה כלום."""

    def __init__(self):
        super().__init__()
        self.t = []

    def forward(self, x, t, c, f):
        self.t.append(int(t[0]))
        return torch.zeros_like(x)


class Guess(torch.nn.Module):
    """רשת רגילה שמנחשת קיר בחצי המערבי."""

    def forward(self, x, t, c, f, heat=False):
        p = torch.full((len(c), 3, *c.shape[-2:]), -9.0, device=c.device)
        p[..., : c.shape[-1] // 2] = 9.0
        return p


def pair(t0=800):
    return M.Pair(Guess(), Knows(), t0)


def test_the_name_says_which_networks_and_from_which_step():
    assert M.nets("plain_v4_s0+facts_v3_s0@800") == (["plain_v4_s0", "facts_v3_s0"], 800) and M.nets(
        "facts_v2_s0.pt"
    ) == (["facts_v2_s0"], None)


@pytest.mark.parametrize("how", ["app", "tests"])
def test_it_starts_in_the_middle_from_the_guess(how):
    m = pair()
    C = np.zeros((2, 2, 128, 128), bool)
    F = np.zeros((2, 22, 8), np.float32)
    P = sk.fill(m, C, F, [1, 2], 1.0) if how == "app" else M.sample(m, C, F, 1, 5)[:, 0]
    # בצעד 800 רוב הקלט הוא עדיין רעש
    assert (
        max(m.draw.t) <= 800 and min(m.draw.t) == 0 and P[:, :, :, :64].mean() > 0.58 and P[:, :, :, 64:].mean() < 0.42
    )


def test_found_walls_stay_and_known_floor_stays_empty():
    C = np.zeros((1, 2, 128, 128), bool)
    C[0, 1, 20:40, 20:90] = True
    C[0, 0, 30, 20:90] = True
    P = sk.fill(pair(), C, np.zeros((1, 22, 8), np.float32), [3], 1.0)[0, 0]
    assert P[30, 20:90].all() and not P[20:30, 20:60].any()


def test_a_single_network_still_starts_from_noise():
    m = Knows()
    sk.fill(m, np.zeros((1, 2, 128, 128), bool), np.zeros((1, 22, 8), np.float32), [1], 1.0)
    assert max(m.t) == tp.T_STEPS - 1


def test_a_large_building_is_guessed_in_the_same_squares():
    m = Mosaic(pair())
    c = torch.zeros(1, 2, 240, 176, device=tp.dev)
    u = m.mean(c, torch.zeros(1, 22, 8, device=tp.dev))
    assert (
        m.t0 == 800
        and u.shape == (1, 3, 240, 176)
        and 0 <= u.min()
        and u.max() <= 1
        and u[..., :40].mean() > 0.95
        and u[..., -40:].mean() < 0.05
    )


class East(torch.nn.Module):
    """רשת שמציעה קיר רק ממזרח למה שנמצא, כלומר טועה באותו כיוון בכל פעם. העובדה הראשונה: הכיוון שכתוב בדו"ח,
    והיא מוסיפה שם סיכוי."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.seen = []

    def forward(self, x, t, c, f, heat=False):
        self.seen.append((c.clone(), f.clone()))
        return (torch.roll(c[:, :1], 4, 3).repeat(1, 3, 1, 1) - 0.5) * 40


def test_the_guess_is_averaged_over_the_eight_directions():
    from facts2_data import turn

    c = torch.zeros(1, 2, 32, 32)
    c[:, :, 10:20, 12] = 1
    f = torch.zeros(1, 22, 8)
    f[0, 3, 0], f[0, 3, 3] = 3, 1.0
    m = East()
    c, f = c.to(M.dev), f.to(M.dev)
    m = m.to(M.dev)
    one = M.chance(m, c, f)
    assert len(m.seen) == 1 and one[0, 0, 15, 16] > 0.99 and one[0, 0, 15, 8] < 0.01
    m.seen.clear()
    p = M.chance(m, c, f, 8)
    assert (
        len(m.seen) == 8 and len({tuple(v[1][0, 3, 3:5].round().tolist()) for v in m.seen}) == 4
    )  # העובדה הסתובבה עם התוכנית
    # כל צד מקבל רבע: הטעות של הרשת כבר לא מעדיפה צד
    assert torch.allclose(p[0, 0, 15, 16], p[0, 0, 15, 8]) and 0.2 < p[0, 0, 15, 16] < 0.3
    for k in (1, 3, 6):
        a = torch.rot90(c, k % 4, (-2, -1))
        q = torch.rot90(p, k % 4, (-2, -1))
        a, q = (a.flip(-1), q.flip(-1)) if k >= 4 else (a, q)
        g = torch.from_numpy(turn(f.cpu().numpy(), k)).to(f)
        assert torch.allclose(M.chance(m, a, g, 8), q, atol=1e-5)


def test_the_number_of_directions_is_part_of_the_name():
    assert (
        M.split("a_s0+b_s0@800x8") == ("a_s0+b_s0@800", 8)
        and M.split("a_s0.pt") == ("a_s0", 1)
        and M.nets("a_s0+b_s0@800x8") == (["a_s0", "b_s0"], 800)
        and M.nets("a_s0x8") == (["a_s0"], None)
    )


class Sees(Knows):
    """דיפוזיה שאומנה לראות את הניחוש: יש לה עוד 12 ערוצי קלט."""

    def __init__(self):
        super().__init__()
        self.inc = torch.nn.Conv2d(32, 4, 3)
        self.c = []

    def forward(self, x, t, c, f):
        self.c.append(c.clone())
        return super().forward(x, t, c, f)


@pytest.mark.parametrize("how", ["app", "tests", "large"])
def test_a_network_that_was_trained_with_the_guess_sees_it_at_every_step(how):
    m = M.Pair(Guess(), Sees(), 800)
    C = np.zeros((1, 2, *[240 if how == "large" else 128] * 2), bool)
    F = np.zeros((1, 22, 8), np.float32)
    C[0, :, 60, 20:50] = True
    P = (
        M.sample(m, C, F, 1, 5)[0, 0]
        if how == "tests"
        else sk.fill(m if how == "app" else Mosaic(m), C, F, [1], 1.0)[0]
    )
    c = m.draw.c
    assert (
        len(c) == len(m.draw.t)
        and all(q.shape[1] == 5 for q in c)
        and P[0, 60, 20:50].all()
        and all((q[:1, 2:, :, :60] > 0.95).all() for q in c)
        and all((q[-1:, 2:, :, 124:] < -0.95).all() for q in c)
    )  # הניחוש: קיר במערב, לא במזרח


def test_other_networks_get_only_the_walls_and_the_known_ground():
    m = pair()
    c = torch.zeros(1, 2, 8, 8)
    assert not m.sees and m.look(c, torch.ones(1, 3, 8, 8)) is c


def test_every_proposal_starts_from_a_guess_of_its_own():
    """הסיומת ~עוצמה,אורך,תוספת: כל הצעה מתחילה מניחוש קצת אחר, והראשונה מהניחוש עצמו. בלי סיומת כולן מאותו ניחוש."""
    assert (
        M.style("a+b@700~2,4,0.5") == (2, 4, 0.5, 1, 0)
        and M.style("a+b@700~2,4,a,4,800") == (2, 4, "a", 4, 800)
        and M.style("a+b@700") == (0, 0, 0, 1, 0)
        and M.nets("a+b@700~2,4,0.5") == (["a", "b"], 700)
        and M.nets("a+b@700~2,4,0.5.pt")[1] == 700
    )
    u = torch.full((3, 3, 64, 64), 0.3)
    u[:, :, :8] = 0.9999
    p = M.Pair(Guess(), Knows(), 700, 1, (2.0, 4.0, 0.0, 1))
    c = torch.zeros(3, 2, 64, 64)
    v = p.vary(u, c, range(3), [[5, 1], [5, 2], [5, 3]])
    assert (
        torch.allclose(v[0], u[0], atol=1e-4)
        and (v[1] - u[1]).abs()[:, 8:].mean() > 0.1
        and (v[1] - v[2]).abs()[:, 8:].mean() > 0.1
        and v[:, :, :8].mean() > 0.98
    )  # מקום בטוח נשאר בטוח
    b = M.Pair(Guess(), Knows(), 700, 1, (0, 0, 1.0, 1)).vary(u, c, range(3), [0, 1, 2])
    assert (b > u - 1e-3).all() and torch.allclose(b[0], b[2])  # תוספת קבועה: אותו דבר לכל ההצעות
    h = M.Pair(Guess(), Knows(), 700, 1, (2.0, 4.0, 0.0, 2)).vary(u, c, range(3), [[5, 1], [5, 2], [5, 3]])
    assert torch.allclose(h[:2], u[:2], atol=1e-4) and torch.allclose(
        h[2], v[2]
    )  # אפשר גם להשאיר את ההצעות הראשונות כמו שהיו
    assert M.Pair(Guess(), Knows(), 700).vary(u, c, range(3), None) is u


@pytest.mark.parametrize("how", ["app", "tests", "large"])
def test_the_drawing_uses_the_guess_of_each_proposal(how):
    m = M.Pair(Guess(), Knows(), 700, 1, (3.0, 8.0, 0.0, 1))
    seen = []
    old = m.vary
    m.vary = lambda u, c, w, s: seen.append((list(w), old(u, c, w, s))) or seen[-1][1]
    N = 240 if how == "large" else 128
    C = np.zeros((3, 2, N, N), bool)
    F = np.zeros((3, 22, 8), np.float32)
    M.sample(m, C[:1], F[:1], 3, 5) if how == "tests" else sk.fill(
        Mosaic(m) if how == "large" else m, C, F, [1, 2, 3], 1.0
    )
    w = sum((a for a, _ in seen), [])
    v = torch.cat([a for _, a in seen])
    assert w == [0, 1, 2] and not torch.allclose(v[1], v[2])


def test_an_unsure_guess_is_made_bolder():
    """אותם קווים, פעם בסיכוי גבוה ופעם בסיכוי נמוך. כשהרשת לא בטוחה, הסף הטוב ביותר נמוך יותר, ולכן התוספת
    גדולה יותר. מה שידוע לא משנה."""
    u = np.full((3, 128, 128), 0.02, np.float32)
    c = np.zeros((2, 128, 128), bool)
    c[:, 20:22, 20:100] = True
    u[0, 20:100, 20:22] = u[0, 98:100, 20:100] = u[0, 20:100, 98:100] = 0.9
    sure = M.boldness(u, c)
    low = u.copy()
    low[0][low[0] > 0.5] = 0.18
    unsure = M.boldness(low, c)
    assert (
        sure == 0
        and unsure >= np.log(0.82 / 0.18) - 1e-6
        and M.stir(low, 0, 0, 0, M.bolder(low, c, "a"))[0, 60, 20] > 0.5
    )  # הקיר הסביר עובר את הסף של הדיפוזיה
    a, b = M.bolder(low, c, "a"), M.bolder(low, c, "all")
    assert a.ravel().tolist() == [unsure, 0, 0] or np.allclose(a.ravel(), [unsure, 0, 0])
    assert np.allclose(b.ravel(), unsure) and M.bolder(low, c, 0.5) == 0.5
    k = c.copy()
    k[1, 40:80, 40:80] = True
    low[0, 40:80, 40:80] = 0.5
    assert abs(M.boldness(low, k) - unsure) < 0.3  # סיכוי לקיר במקום שנחפר ונמצא ריק לא נספר


@pytest.mark.parametrize("how", ["app", "tests", "large"])
def test_some_proposals_may_start_earlier(how):
    """~0,0,0,2,900: ההצעות מהשלישית והלאה מתחילות בצעד 900, והשתיים הראשונות בצעד 700 כמו בלי סיומת. אותן
    שתיים יוצאות זהות."""
    N = 240 if how == "large" else 128
    C = np.zeros((4, 2, N, N), bool)
    F = np.zeros((4, 22, 8), np.float32)
    P = {}
    for name in ("a+b@700", "a+b@700~0,0,0,2,900"):
        m = M.Pair(Guess(), Knows(), 700, 1, M.style(name))
        P[name] = (
            M.sample(m, C[:1], F[:1], 4, 5)[0]
            if how == "tests"
            else sk.fill(Mosaic(m) if how == "large" else m, C, F, [1, 2, 3, 4], 1.0)
        )
        first = [b for a, b in zip([0, *m.draw.t], m.draw.t) if b > a]
        assert first == ([693] if name.endswith("700") else [693, 897])
    a, b = P.values()
    assert (
        (a[:2] == b[:2]).all()
        and not (a[2:] == b[2:]).all()
        and [M.Pair(Guess(), Knows(), 700, 1, M.style(name)).start(j) for j in (0, 1, 2, 9)] == [700, 700, 900, 900]
    )
    if how == "app":
        q = sk.fill(m, C, F, [1, 2, 3, 4], 1.0, which=[0] * 4)
        assert (q == a).all()  # המספר הסידורי קובע, ולא המקום ברשימה

import sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import scene as sc

if not (sc.UNITS / "meta.json").exists():
    pytest.skip("התוכנית של שבטה מקומית בלבד", allow_module_level=True)
import town


def test_pool_areas():
    """שטחי הבריכות לפי Röhl I.4.31: 486 ו-324 מ"ר. נבדק שהקריאה מהתוכנית נכונה."""
    A = [abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(p, p[1:] + p[:1]))) / 2 for p in town.POOLS]
    assert abs(A[0] - 486) / 486 < 0.12 and abs(A[1] - 324) / 324 < 0.12, A


def test_churches_do_not_overlap_pools_or_houses():
    for c, L, W, a, _ in town.CHURCH.values():
        t = np.radians(a)
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        P = np.array([(u, v) for u in np.linspace(-L / 2, L / 2, 25) for v in np.linspace(-W / 2, W / 2, 17)]) @ R + c
        for p in town.POOLS:
            m, o = town.mask(p, 0.25)
            i = ((P - o) / 0.25).astype(int)
            k = (i >= 0).all(1) & (i[:, 0] < m.shape[1]) & (i[:, 1] < m.shape[0])
            assert not m[i[k][:, 1], i[k][:, 0]].any()
        hit = 0
        for q in town.META:
            z = np.load(sc.UNITS / f"{q['id']:03d}.npz")["region"]
            i = ((P - np.array(q["box"][:2]) / sc.PXM) / 0.25).astype(int)
            k = (i >= 0).all(1) & (i[:, 0] < z.shape[1]) & (i[:, 1] < z.shape[0])
            hit += z[i[k][:, 1], i[k][:, 0]].sum()
        assert hit / len(P) < 0.08, hit / len(P)


def test_the_land_follows_the_sheet():
    """ברירת המחדל לא השתנתה, ובגיליון עם תבואה, חריש ובקר רואים אותם ואין גפנים."""
    from scipy import ndimage as ni

    def run(land):
        S = sc.Scene(150, 150, 0.25, 6)
        S.add(np.ones((40, 40), bool), 0.0, 3.0, sc.WALL, sc.RULE, (280, 280))
        b = ni.binary_dilation((S.mat > 0).any(0)[::4, ::4])
        town.env(
            S,
            np.random.default_rng(1),
            b,
            ~ni.binary_dilation(b, iterations=5),
            ni.binary_dilation(b, iterations=9),
            nplots=6,
            groups=4,
            herds=1,
            land=land,
        )
        return S

    a, b, c = (
        run(None),
        run(town.LAND),
        run(dict(fields=dict(grain=0.5, ploughed=0.5), wild=(20, 0.3), herd=dict(sheep=3, cattle=4), ground=[1, 2, 3])),
    )
    has = lambda S: {k for k in (sc.VINE, sc.GRAIN, sc.SOIL) if (S.mat == k).any()}
    assert (a.mat == b.mat).all() and (a.hi == b.hi).all() and has(a) == {sc.VINE} and has(c) == {sc.GRAIN, sc.SOIL}
    n = [m[0] for m in c.marks]
    assert n.count("cattle") == 4 and n.count("sheep") == 3 and c.hi[c.mat == sc.GRAIN].max() < 1.4


def test_vines_grow_in_whole_rows():
    """שורה שנחתכה בגדר נראתה כמו פירורים. כל שיח שלם, ובין הגפנים לגדר יש מעבר."""
    from scipy import ndimage as ni

    S = sc.Scene(560, 560, 0.125, 6)
    free = np.ones((70, 70), bool)
    town.env(
        S,
        np.random.default_rng(3),
        ~free,
        free,
        ~free,
        nplots=2,
        groups=0,
        herds=0,
        land=dict(fields=dict(vine=1.0), wild=(0, 0.3), herd={}),
    )
    m = (S.mat == sc.VINE).any(0)
    lab, n = ni.label(m)
    size = ni.sum(m, lab, np.arange(1, n + 1))
    assert n > 40 and size.min() > 0.75 * np.median(size), (n, size.min(), np.median(size))
    assert not (ni.binary_dilation(m, iterations=4) & (S.mat == sc.RUBBLE).any(0)).any()


def test_no_bush_and_no_animal_stands_on_a_fence():
    """שיח שעמד על גדר צויר כבקתה."""
    from scipy import ndimage as ni

    S = sc.Scene(480, 480, 0.25, 6)
    free = np.ones((120, 120), bool)
    town.env(
        S,
        np.random.default_rng(4),
        ~free,
        free,
        free,
        nplots=6,
        groups=0,
        herds=6,
        land=dict(fields=dict(ploughed=1.0), wild=(900, 0.0), herd=dict(sheep=9), grass=0.0),
    )
    wall = (S.mat == sc.RUBBLE).any(0)
    bush = ((S.mat == sc.LEAF) & (S.lo < 0.9)).any(0)
    beasts = [m for m in S.marks if m[0] == "sheep"]
    assert wall.sum() > 2000 and bush.sum() > 2000 and len(beasts) > 30
    far = ni.distance_transform_edt(~wall) * S.res
    assert not (bush & wall).any() and min(far[int(m[2] / S.res), int(m[1] / S.res)] for m in beasts) > 0.6


def test_a_dry_stone_fence_is_not_a_straight_edge():
    """אבנים בולטות קצת, אבל הגדר רציפה וגובהה סביר."""
    from scipy import ndimage as ni

    d = np.minimum(np.arange(400)[:, None] * 0.125 - 10, 5.0) * np.ones((1, 300))
    for k in range(5):
        m, up = town.dry(d, k)
        t = m.sum(0) * 0.125
        first = m.argmax(0)
        assert (
            ni.label(m, np.ones((3, 3)))[1] == 1
            and 0.2 < t.min()
            and t.max() < 0.9
            and first.std() > 0.3
            and (np.abs(first - np.median(first)) < 3).all()
            and 0.55 < up[m].min()
            and up[m].max() < 1.05
        )

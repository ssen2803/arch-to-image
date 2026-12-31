import sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import real_text as rt


def plan(L, W, xs, ys):
    w = np.zeros((W, L), bool)
    w[:3] = w[-3:] = True
    w[:, :3] = w[:, -3:] = True
    for x in xs:
        w[:, x : x + 3] = True
    for y in ys:
        w[y : y + 3] = True
    return w


def test_closeness_ignores_turn_scale_and_shift_but_not_the_layout():
    a, b = plan(80, 60, [30], [25]), plan(80, 60, [15, 50, 62], [44])
    big = np.kron(a, np.ones((2, 2), bool))
    assert (
        rt.near(np.pad(a, ((5, 9), (3, 20))), a) > 0.98
        and rt.near(a, np.rot90(a)) > 0.98
        and rt.near(a, big[::1]) > 0.9
        and rt.near(a, b) < rt.near(a, big) - 0.15
    )


@pytest.mark.skipif(not (rt.GEO / "period_sources/geometry/syria.npz").exists(), reason="הגאומטריה מקומית בלבד")
def test_every_house_has_a_text_and_a_plan():
    T = rt.truths()
    assert (
        len(T) == 14
        and all(w.sum() > 200 for w in T.values())
        and all((rt.R / f"reports/butler/{k}.txt").exists() for k in rt.ALL)
    )

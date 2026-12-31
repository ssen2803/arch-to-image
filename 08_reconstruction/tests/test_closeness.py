import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import closeness as cl


def house(extra=0):
    w = np.zeros((128, 128), bool)
    w[40:43, 30 : 80 + extra] = w[70:73, 30 : 80 + extra] = True
    w[40:73, 30:33] = w[40:73, 55:58] = w[40:73, 77:80] = True
    if extra:
        w[40:73, 77 + extra : 80 + extra] = True
    return w


def test_shift_map_equals_moving_the_plan_by_hand():
    p, t = house(20), np.roll(house(), (3, -5), (0, 1))
    S = cl.shifts(p, t)
    for i, j in ((0, 0), (3, -5), (-4, 7), (10, 0)):
        assert abs(S[i, j] - cl.f1(np.roll(p, (i, j), (0, 1)), t)) < 1e-6


def test_an_extra_room_on_one_side_does_not_ruin_the_alignment():
    p, t = house(24), house()
    assert (
        cl.aligned(p, t) >= cl.f1(p, t) - 1e-9
        and cl.aligned(p, t) > cl.best(p, t) + 0.1
        and cl.aligned(np.roll(t, (9, -12), (0, 1)), t) > 0.99
    )

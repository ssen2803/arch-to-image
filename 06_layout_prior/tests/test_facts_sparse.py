"""בדיקות ל-facts_sparse: פרופיל ריק לא נותן כלום, ופרופיל נותן בדיוק את מה שהדו"ח אומר."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import facts2_data as D, facts_sparse as S
from test_facts2 import hall

vis = np.zeros((128, 128), bool)
vis[:, 64:] = 1
F, _ = D.facts(hall(), None, vis)
Z = dict(outer_full=0, room_count=0, court=0, court_two=0, apse=0, columns=0, rooms_two=0, room_named=0, room_two_loc=0)
R = lambda: np.random.default_rng(1)


def test_empty_profile():
    assert not S.sparse(F, Z, R()).any()


def test_only_what_is_said():
    o = S.sparse(F, dict(Z, court=1, columns=1), R())
    assert set(o[:, 0]) == {0, D.COURT, D.COLS} and not o[:, 1:].any()
    o = S.sparse(F, dict(Z, outer_full=1, court=1, court_two=1), R())
    assert (
        (o[0] == D.level(F, "report")[0]).all()
        and o[2, 1] > 0
        and o[2, 5] == 1
        and not o[2, 3:5].any()
        and o[2, 6] == 0
    )


def test_most_visible_room_first():
    o = S.sparse(F, dict(Z, rooms_two=1, room_named=1, room_two_loc=1), R())
    i = np.where(o[:, 0] == D.ROOM)[0]
    assert len(i) == 1 and F[i[0], 7] == F[D.RO :, 7].max() and o[i[0], 1] > 0 and o[i[0], 6] == 1
    o = S.sparse(F, dict(Z, room_named=1), R())
    assert (o[:, 0] == D.ROOM).sum() == 1 and not o[:, 1:].any()


def test_estimate_and_plus():
    e = S.estimate(F, R())
    assert e[0, 0] == D.SIZE and not e[1:].any() and (np.abs(e[0, 1:3] / F[0, 1:3] - 1) < 0.27).all()
    a, b = (S.arm(F, n, [dict(Z, room_named=1)], (0, 1, 2)) for n in ("sparse0", "plus0"))
    assert (a[1:] == b[1:]).all() and not a[0].any() and b[0, 0] == D.SIZE

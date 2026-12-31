import sys
from pathlib import Path
import numpy as np

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import facts2_data as D, sketch as sk


def rows():
    F = np.zeros((D.M, D.W), np.float32)
    F[0] = [D.SIZE, 20, 16, 0, 0, 1, 0, 0]
    F[1] = [D.ROOMS, 6, 0, 0, 0, 1, 0, 0]
    F[2] = [D.COURT, 7, 6, 0, 1, 1, 1, 0]
    F[D.RO] = [D.ROOM, 8, 4, 0, -1, 1, 1, 0]
    F[D.RO + 1] = [D.ROOM, 5, 4, 1, 0, 1, 1, 0]
    return F


def test_boxes_keep_written_size_and_side_without_overlap():
    F = rows()
    S = sk.sketches(F, 8, np.random.default_rng(0))
    assert all(p[2] == 0 for p in S)
    for size, put, _, _ in S:
        mid = np.array(size) / 2
        assert sorted(size) == [64, 80]
        for (x0, y0, x1, y1), i in put:
            assert sorted((x1 - x0, y1 - y0)) == sorted((F[i, 1:3] * 4).astype(int)) and sk.side(
                ((x0 + x1) / 2, (y0 + y1) / 2), mid, mid
            ) == tuple(F[i, 3:5].astype(int))
        c, court = sk.raster(size, put)
        assert not (c[0] & court).any() and court.sum() == 28 * 24 and (c[1] | ~c[0]).all()


def test_impossible_room_is_reported_not_forced():
    F = rows()
    F[D.RO] = [D.ROOM, 30, 10, 0, -1, 1, 1, 0]
    assert sk.pack(F, np.random.default_rng(0))[2] == 1


def test_missing_building_size_is_guessed_large_enough():
    F = rows()
    F[0] = 0
    L, W = sk.guess(F, np.random.default_rng(0))
    assert L >= W >= 7.4 and 100 < L * W < 400


def test_no_strip_too_narrow_to_be_a_room():
    for size, put, miss, bad in sk.sketches(rows(), 6, np.random.default_rng(1)):
        assert bad == 0
        for (x0, y0, x1, y1), _ in put:
            assert all(g == sk.T or g >= sk.thin(sk.T) for g in (x0, y0, size[0] - x1, size[1] - y1))


def test_corners_stay_square_and_spurs_go():
    from from_report import clean

    w = np.zeros((128, 128), bool)
    w[30:90, 30:90] = True
    w[33:87, 33:87] = False
    w[60:62, 90:104] = True
    full = np.zeros_like(w)
    full[30:90, 30:90] = True
    c = clean((w, full, np.zeros_like(w)))
    # הבליטה הייתה עד 104
    assert c[1][30, 30] and c[1][89, 89] and c[1][30:90, 30:90].all() and not c[1][:, 95:].any()


def test_room_that_does_not_fit_on_its_side_goes_next_to_it():
    F = rows()
    F[D.RO] = [D.ROOM, 18, 6, 0, -1, 1, 1, 0]
    F[D.RO + 1] = [D.ROOM, 6, 5, 0, -1, 1, 1, 0]
    p = min((sk.pack(F, np.random.default_rng(s)) for s in range(40)), key=lambda p: (p[2], p[3]))
    assert p[2] == 0 and p[3] >= 30 and len(p[1]) == 3


def test_word_rooms_are_placed_on_their_side():
    import report as rp

    U, _ = rp.merge(
        [
            dict(kind="room", v=[], quote=t, src=1)
            for t in (
                "three small rooms in a row on the north of it",
                "a long narrow room on the south",
                "a large arched room, facing west",
            )
        ]
    )
    F = rp.rows(U, (16, 14))
    G = rp.guessed(U, F)
    p = sk.sketches(F, 4, np.random.default_rng(0), soft=G)[0]
    assert (
        p[2] == 0
        and len(p[1]) == 5
        and sorted(
            sk.side(((a + c) / 2, (b + d) / 2), np.array(p[0]) / 2, np.array(p[0]) / 2)[1]
            for (a, b, c, d), i in p[1]
            if F[i, 6]
        )
        == [-1, -1, -1, 1]
    )


def test_wall_width_from_the_report_is_used():
    size, put, miss, _ = sk.sketches(rows(), 1, np.random.default_rng(0), T=2)[0]
    c, _ = sk.raster(size, put, 2)
    y, x = np.where(c[0])
    row = c[0][(y.min() + y.max()) // 2]
    assert miss == 0 and row[x.min() : x.min() + 2].all() and not row[x.min() + 2]

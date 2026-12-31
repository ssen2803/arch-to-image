"""המבחן של הקישור בין מילים לחדרים: הטבלה שהכותב מקבל, ומה נספר כנכון."""

import sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import match as mt, words_test as W


def plan(boxes, N=128):
    w = np.zeros((N, N), bool)
    g = np.zeros((N, N), bool)
    for a, b, c, d in boxes:
        w[b - 2 : d + 2, a - 2 : c + 2] = True
    for a, b, c, d in boxes:
        g[b:d, a:c] = True
    return w & ~g, g, np.zeros_like(w)


FOUR = [(20, 20, 60, 46), (20, 50, 34, 62), (38, 50, 60, 76), (64, 20, 78, 34)]


def test_the_table_has_every_room_and_its_neighbours():
    t = plan(FOUR)
    Q = mt.rooms(t)
    s = W.table(t, Q, ["C", "A", "D", "B"])
    L = s.split("\n")
    assert (
        len(L) == 5
        and L[0].startswith("The building is 15.5 m from west to east and 15.0 m from north to south")
        and [q[:6] for q in L[1:]] == ["Room A", "Room B", "Room C", "Room D"]
    )
    c = L[3]
    assert "10.0 x 6.5 m" in c and c.endswith("Next to: A (east), D (southwest), B (south).")


RAW = dict(
    building=dict(length_m=None, width_m=None, extent="unclear", quote=""),
    room_count=dict(value=None, quote=""),
    courts=[],
    rooms=[
        dict(quote=q, length_m=None, width_m=None, location="")
        for q in ("A large hall lay on the north", "South of the large hall was a small room")
    ],
    columns=dict(count=None, quote=""),
    apse=dict(diameter_m=None, quote=""),
    features=[],
    periods=[],
    wall_width=dict(value_m=None, quote=""),
)


def z(**k):
    return dict(
        dict(
            text=["A large hall lay on the north.", "South of the large hall was a small room."],
            pick=[0, 1],
            find=[0, 2],
            raw=RAW,
        ),
        **k,
    )


def test_answers_are_counted_by_sentence():
    t = plan(FOUR)
    Q = mt.rooms(t)
    o = [tuple(np.argwhere(q["mask"]).min(0)[::-1]) for q in Q]
    a, b, c = (o.index(v) for v in ((20, 20), (20, 50), (64, 20)))
    j = W.judge(z(pick=[a, b], find=[a, c]), t)
    assert (
        j["link"] == {0: True, 1: True}
        and j["model"] == {0: True, 1: False}
        and j["both"] == {0: True}
        and 0 in j["place"]
    )
    assert W.judge(z(pick=[b, b], find=[None, None]), t)["link"][0] is False and W.judge(
        z(pick=[a, b], find=[a, c]), t, 5
    )["link"] == {0: True, 1: True}


def test_only_buildings_with_rooms_to_choose_from(monkeypatch):
    import types

    one, four = (np.stack(plan(b)) for b in (FOUR[:1], FOUR))
    monkeypatch.setitem(
        sys.modules, "dev_dig", types.SimpleNamespace(sets=lambda: dict(synthetic=[four], a=[one, four]))
    )
    assert [(n, g) for n, g, _ in W.houses("dev")] == [("a_1", "a")]

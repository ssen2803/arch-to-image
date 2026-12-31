"""מה ליד מה: חוקי האימות, הסידור, והבדיקה העצמאית של היחסים."""

import sys
from pathlib import Path
import numpy as np, pytest

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / "src"),
    str(Path(__file__).resolve().parents[2] / "06_layout_prior/src"),
]
import relate as rl


def sp(id, quote, kind="room", side="", of="", anchor=None, between=(), count=1, l=None, w=None):
    return dict(
        id=id,
        quote=quote,
        kind=kind,
        count=count,
        length_m=l,
        width_m=w,
        side=side,
        of=of,
        anchor=anchor,
        between=list(between),
    )


def E(i, n, kind, word, side="", to=None, mid=(), both=False, v=()):
    return dict(i=i, n=n, kind=kind, word=word, v=list(v), side=side, to=to, mid=list(mid), both=both, quote="")


HOUSE = "The plan shows a large arched room, facing west, with three small rooms in a row on the north of it, and a long narrow room on the south. A passage adjoins the narrow room."


def test_count_size_and_side_come_from_the_quote():
    L, bad = rl.checked(
        dict(
            spaces=[
                sp(1, "a large arched room, facing west", side="W", of="building"),
                sp(2, "three small rooms in a row on the north of it", side="S", of="space", anchor=1, count=9),
                sp(3, "a long narrow room on the south", side="S", of="space", anchor=1),
            ]
        ),
        HOUSE,
    )
    assert [(e["n"], e["word"], e["side"], e["to"]) for e in L] == [
        (1, "large", "", None),
        (3, "small", "N", 0),
        (1, "narrow", "S", 0),
    ] and bad == 1  # 'פונה מערבה' אינו מיקום


def test_quote_must_be_in_the_text():
    L, bad = rl.checked(dict(spaces=[sp(1, "four large rooms on the east", side="E", of="building")]), HOUSE)
    assert not L and bad == 1


def test_relation_without_a_supporting_word_is_dropped():
    L, bad = rl.checked(
        dict(
            spaces=[
                sp(1, "a large arched room"),
                sp(2, "a long narrow room", of="space", anchor=1),
                sp(3, "A passage adjoins the narrow room", "passage", of="space", anchor=2),
            ]
        ),
        HOUSE,
    )
    assert L[1]["to"] is None and L[2]["to"] == 1 and bad == 1


def test_upper_rooms_do_not_enter_the_ground_floor():
    t = "The upper rooms were reached by a stair. On the ground floor is a large room."
    L, bad = rl.checked(
        dict(spaces=[sp(1, "The upper rooms were reached by a stair"), sp(2, "On the ground floor is a large room")]), t
    )
    assert len(L) == 1 and L[0]["word"] == "large"


CASES = dict(
    row=[E(0, 1, "room", "large"), E(1, 3, "room", "small", "N", 0), E(2, 1, "room", "narrow", "S", 0)],
    beyond=[
        E(0, 1, "court", ""),
        E(1, 3, "room", "large", "N", 0),
        E(2, 1, "passage", "narrow", "W", 1),
        E(3, 1, "vestibule", "small", "W", 1),
        E(4, 1, "room", "narrow", "", 2),
    ],
    court=[
        E(0, 1, "court", ""),
        E(1, 2, "room", "large", "E", 0),
        E(2, 1, "stable", "", "S", 0),
        E(3, 1, "tower", "", "NW", "building"),
    ],
    measured=[
        E(0, 1, "court", "", v=(8, 6)),
        E(1, 1, "room", "", "W", 0, v=(4, 3)),
        E(2, 1, "room", "", "N", 1, v=(5, 4)),
    ],
)


@pytest.mark.parametrize("k", CASES)
def test_arrangement_keeps_every_relation(k):
    L = CASES[k]
    for R, s in rl.arrangements(L, 6, np.random.default_rng(1)):
        assert all(ok for _, ok in rl.verify(L, R)), rl.verify(L, R)
        room = [q for i, q in R if L[i]["kind"] != "court"]
        assert sum(e["n"] for e in L) == len(R)
        for a in range(len(room)):
            for b in range(a):
                assert max(rl.gap(room[a], room[b])) >= rl.T  # בין כל שני חדרים יש קיר


def test_measured_sizes_are_kept():
    for R, s in rl.arrangements(CASES["measured"], 5, np.random.default_rng(2)):
        assert [tuple(sorted((q[2] - q[0], q[3] - q[1]), reverse=True)) for _, q in sorted(R)] == [
            (32, 24),
            (16, 12),
            (20, 16),
        ]


def test_verify_catches_a_wrong_side():
    L = CASES["row"]
    R, _ = rl.arrangements(L, 1, np.random.default_rng(3))[0]
    y = max(q[3] for _, q in R)
    flip = [(i, (q[0], y - q[3], q[2], y - q[1])) for i, q in R]
    assert sum(not ok for _, ok in rl.verify(L, flip)) == 2  # צפון ודרום התהפכו


def test_raster_separates_walls_fence_and_unknown():
    L = CASES["beyond"]
    R, _ = rl.arrangements(L, 1, np.random.default_rng(0))[0]
    w, g, c, k, f = rl.raster(R, 0)
    assert (
        f <= 1
        and w.any()
        and g.any()
        and c.any()
        and not (w & g).any()
        and not (w & c).any()
        and not (~k & (w | c | g)).any()
    )


def test_large_house_is_scaled_to_fit():
    L = [E(0, 1, "court", "", v=(30, 25)), E(1, 4, "room", "large", "N", 0), E(2, 3, "room", "large", "W", 0)]
    R, _ = rl.arrangements(L, 1, np.random.default_rng(0))[0]
    w, g, c, k, f = rl.raster(R, 0)
    y, x = np.where(w | g)
    assert f < 1 and x.min() > 0 and x.max() < 127 and y.min() > 0 and y.max() < 127


def test_references_and_nouns():
    t = "Its easternmost room was cut in the rock. There are three large rooms on the north of the court. This room had a niche. The house on the north side of the court is old. A pair of rooms lies beyond the court."
    q = [
        sp(1, "on the north of the court", "court"),
        sp(2, "Its easternmost room was cut in the rock", side="E", of="building"),
        sp(3, "three large rooms on the north of the court", side="N", of="space", anchor=1),
        sp(4, "This room had a niche"),
        sp(5, "The house on the north side of the court", side="N", of="space", anchor=1),
        sp(6, "A pair of rooms lies beyond the court", of="space", anchor=1),
    ]
    w = []
    L, _ = rl.checked(dict(spaces=q), t, w)
    assert [(e["kind"], e["n"]) for e in L] == [("court", 1), ("room", 3), ("room", 2)] and {i for i, _ in w} == {
        2,
        4,
        5,
    }


def test_court_beside_the_house_is_attached_last():
    t = "It occupies the east side of a small court. The plan shows a large room with three small rooms on the north of it."
    L, _ = rl.checked(
        dict(
            spaces=[
                sp(1, "a small court", "court"),
                sp(2, "a large room"),
                sp(3, "three small rooms on the north of it", side="N", of="space", anchor=2),
            ]
        ),
        t,
    )
    assert L[0]["side"] == "W" and L[0]["to"] == "building"
    for R, _ in rl.arrangements(L, 4, np.random.default_rng(0)):
        c = next(q for i, q in R if i == 0)
        assert all(q[0] >= c[2] + rl.T for i, q in R if i)  # כל הבית ממזרח לחצר


def test_one_side_and_the_other():
    t = "The larger room has a narrow room on one side of it and a small room on the other."
    L, _ = rl.checked(
        dict(
            spaces=[
                sp(1, "The larger room"),
                sp(2, "a narrow room on one side of it", of="space", anchor=1),
                sp(3, "a small room on the other", of="space", anchor=1),
            ]
        ),
        t,
    )
    assert L[2]["other"] == 1
    for R, _ in rl.arrangements(L, 4, np.random.default_rng(0)):
        m = {i: ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2) for i, q in R}
        assert (m[1][0] - m[0][0]) * (m[2][0] - m[0][0]) + (m[1][1] - m[0][1]) * (m[2][1] - m[0][1]) < 0


def test_no_rooms_are_invented_when_the_text_does_not_say_there_are_more():
    F = np.zeros((22, 8), np.float32)
    L = CASES["beyond"]
    o = rl.propose(None, F, L, 3, 1)
    assert not rl.lacking(F, L) and len(o) == 3
    from scipy import ndimage as ni

    for s, v, g, R, f in o:
        q = ni.label(v[1] & ~v[0] & ~v[2])[1]
        assert q == 6  # ארבעה סוגי חללים, שישה חדרים, וכלום מעבר לזה
    F[1, :2] = 2, 9
    assert rl.lacking(F, L)


def test_between_two_different_spaces():
    L = [E(0, 1, "court", ""), E(1, 1, "room", "large", "N", 0), E(2, 1, "vestibule", "small", "", None, (0, 1))]
    for R, s in rl.arrangements(L, 5, np.random.default_rng(0)):
        q = dict(R)
        assert (
            rl.touch(q[2], q[0])
            and rl.touch(q[2], q[1])
            and q[1][3] < q[2][1] < q[0][1]
            and all(ok for _, ok in rl.verify(L, R))
        )  # חדר, מבואה, חצר, מצפון לדרום


def test_corner_of_the_building_is_not_inside_the_court():
    L = [
        E(0, 1, "court", ""),
        E(1, 3, "room", "large", "N", 0),
        E(2, 2, "room", "large", "W", 0),
        E(3, 1, "tower", "small", "NW", "building"),
    ]
    for R, s in rl.arrangements(L, 5, np.random.default_rng(0)):
        q = {i: v for i, v in R if i in (0, 3)}
        assert (
            not (q[3][0] >= q[0][0] and q[3][1] >= q[0][1] and q[3][2] <= q[0][2])
            and all(ok for _, ok in rl.verify(L, R))
            and sum(max(rl.gap(q[3], v)) < rl.T for i, v in R if i != 3) == 0
        )


def test_one_room_at_either_end():
    t = "The house has a paved court with a room at either end of it."
    L, _ = rl.checked(
        dict(spaces=[sp(1, "a paved court", "court"), sp(2, "a room at either end of it", of="space", anchor=1)]), t
    )
    assert L[1]["both"] and L[1]["n"] == 1
    for R, _ in rl.arrangements(L, 4, np.random.default_rng(0)):
        assert (
            len(R) == 3
            and len(
                {
                    np.sign((q[0] + q[2]) / 2 - (dict(R)[0][0] + dict(R)[0][2]) / 2)
                    + 3 * np.sign((q[1] + q[3]) / 2 - (dict(R)[0][1] + dict(R)[0][3]) / 2)
                    for i, q in R
                    if i
                }
            )
            == 2
        )


def test_all_walls_have_one_width_and_no_fence_between_house_and_court():
    from scipy import ndimage as ni

    for k in ("beyond", "court"):
        for R, _ in rl.arrangements(CASES[k], 6, np.random.default_rng(4)):
            w, g, c, kn, f = rl.raster(R, 0)
            assert f == 1
            free = rl.inner(R, 0, f)
            assert not (g & ni.binary_dilation(free, iterations=rl.T)).any()  # בין חדר לחצר יש קיר אחד בלבד
            for i, q in R:
                if i:
                    assert int(rl.inner([(i, q)], 0, 1).sum()) >= 0
            t = ni.distance_transform_cdt(w, "chessboard").max()
            assert t <= 2 * rl.T


def test_fence_is_low_and_stairs_lean_on_the_house():
    import scene as sc
    from scipy import ndimage as ni

    R, _ = rl.arrangements(CASES["beyond"], 1, np.random.default_rng(0))[0]
    o = rl.propose(None, np.zeros((22, 8), np.float32), CASES["beyond"], 1, 1)[0]
    v, g = o[1], o[2]
    S = sc.Scene(40, 40, 0.125)
    y, x = np.where(v[2])
    info = sc.house(
        S,
        v[0] | g,
        v[1] | g | v[2],
        4,
        4,
        (x.mean() * 0.25, y.mean() * 0.25),
        known=np.zeros_like(g),
        low=g,
        crisp=True,
    )
    top = S.hi.max(0)
    gy, gx = np.where(g)
    far = ni.distance_transform_edt(~np.kron(v[0] & ~g, np.ones((2, 2), bool))) > 2
    k = int(4 / 0.125)
    q = top[k : k + 256, k : k + 256]
    fy = far[: q.shape[0], : q.shape[1]]
    m_ = ni.binary_dilation(np.kron(g, np.ones((2, 2), bool)), iterations=2)[: q.shape[0], : q.shape[1]] & fy
    assert (q[m_] < 2.3).all()  # אין פס גבוה צמוד לגדר
    m = top[(4 / 0.125 + gy * 2 + 1).astype(int), (4 / 0.125 + gx * 2 + 1).astype(int)]
    assert np.median(m) < 2.3 and info["stairs"] and info["rooms"] == 6
    s = (S.mat[0] == sc.WALL) & (S.src[0] == sc.MOOD)
    yy, xx = np.where(s)
    cy = 4 + y.min() * 0.25
    assert yy.min() * 0.125 < cy + 1.5  # המדרגות בצד הצפוני, ליד החדרים


def test_upper_storey_stands_on_the_rooms_the_text_names():
    import from_report as fr

    U = [dict(kind="feature", name="upper_story", quote="x")]
    L = [
        dict(e, quote=q)
        for e, q in zip(
            CASES["beyond"],
            ("a court", "three large rooms", "a narrow passage", "a small vestibule", "a long narrow room"),
        )
    ]
    R, _ = rl.arrangements(L, 1, np.random.default_rng(0))[0]
    full = rl.inner(R, 0, 1.0)
    room = [e for e in L if e["kind"] != "court"]
    assert fr.storeys([], L, R, 128, "upper storey") is None and fr.storeys(U, L, R, 128, "Nothing about it.") == max(
        1, round(sum(e["n"] for e in room) / 2)
    )
    a = fr.storeys(U, L, R, 128, "The plan of the upper part of the house is a repetition of that of the lower.")
    assert (a == full).all()
    b = fr.storeys(U, L, R, 128, "The large room had two storeys.")
    c = fr.storeys(U, L, R, 128, "The large room had no upper storey.")
    assert isinstance(c, int) and b.any() and (b & ~full).sum() == 0 and b.sum() < full.sum()
    assert (
        fr.stacked("three large rooms, in two stories, on the north of a court, with a narrow passage beside them")
        == [{"large"}]
        and fr.stacked("the upper rooms were reached from the large room") == []
        and fr.stacked("a second arched chamber being placed above the first") == [{"arched"}]
    )


def test_relations_answer_that_is_cut_keeps_whole_entries_once():
    s = '{"spaces": [{"id": 1, "quote": "a small court", "kind": "court"}, {"id": 2, "quote": "a large room", "kind": "room"}, {"id": 3, "quote": "A large room", "kind": "room"}, {"id": 4, "quote": "a lar'
    assert (
        [q["id"] for q in rl.whole(s)["spaces"]] == [1, 2]
        and rl.whole('{"spaces": [{"id": 7}]}') == dict(spaces=[dict(id=7)])
        and rl.whole("") == dict(spaces=[])
    )


def test_count_and_size_belong_to_the_space_itself():
    t = "Three large rooms stand on the north of the court. A narrow passage lies on the west of the three large rooms. A small chamber lies beyond the large hall. The three small rooms on the south were paved."
    L, _ = rl.checked(
        dict(
            spaces=[
                sp(1, "Three large rooms stand on the north of the court", side="N", of="building"),
                sp(
                    2,
                    "A narrow passage lies on the west of the three large rooms",
                    "passage",
                    side="W",
                    of="space",
                    anchor=1,
                ),
                sp(3, "A small chamber lies beyond the large hall"),
                sp(4, "The three small rooms on the south were paved", side="S", of="building"),
            ]
        ),
        t,
    )
    assert (
        [(e["n"], e["word"]) for e in L] == [(3, "large"), (1, "narrow"), (1, "small"), (3, "small")]
        and L[1]["side"] == "W"
        and L[1]["to"] == 0
    )


def test_house_on_one_side_of_a_court():
    for t, a in (
        ("The house stands on the north side of a court.", "S"),
        ("It occupies the east side of a small court.", "W"),
        ("This residence, which occupies the north side of a large courtyard, is old.", "S"),
        ("A stable occupies the east side of the court.", ""),
        ("Three rooms stand on the north side of the court.", ""),
    ):
        assert rl.outside(rl.rp.norm(t)) == a, t
    L, _ = rl.checked(
        dict(spaces=[sp(1, "the north side of a court", "court", side="N", of="building")]),
        "The house stands on the north side of a court.",
    )
    assert L[0]["side"] == "S" and L[0]["to"] == "building"
    L, _ = rl.checked(
        dict(spaces=[sp(1, "the court lies on the north side of the house", "court", side="N", of="building")]),
        "Here the court lies on the north side of the house.",
    )
    assert L[0]["side"] == "N"


def test_rooms_around_a_court():
    t = "In the centre was a paved courtyard. Seven rooms were arranged around the courtyard. A stable lies on the north of the courtyard."
    L, _ = rl.checked(
        dict(
            spaces=[
                sp(1, "a paved courtyard", "court"),
                sp(2, "Seven rooms were arranged around the courtyard", of="space", anchor=1),
            ]
        ),
        t,
    )
    assert L[1]["ring"] == 4 and L[1]["n"] == 7 and L[1]["to"] == 0 and not L[1]["some"]
    for R, s in rl.arrangements(L, 5, np.random.default_rng(0)):
        assert all(ok for _, ok in rl.verify(L, R)) and len(R) == 8
        h = rl.hull([q for _, q in R])
        area = sum((q[2] - q[0] + rl.T) * (q[3] - q[1] + rl.T) for _, q in R)
        assert area / np.prod(np.subtract(h[2:], h[:2]) + rl.T) > 0.7  # מבנה סגור סביב החצר, לא צלב
    assert rl.told(L, R)[1]["asked"] == "מסביב לחצר"


def test_plural_without_a_number_and_three_sides():
    t = "A courtyard was surrounded by rooms. Rooms were found on three sides of the courtyard."
    L, _ = rl.checked(dict(spaces=[sp(1, "A courtyard", "court"), sp(2, "surrounded by rooms")]), t)
    assert (
        L[1]["some"]
        and L[1]["n"] == 4
        and L[1]["to"] == 0
        and "לא כתוב" in rl.told(L, rl.arrangements(L, 1, np.random.default_rng(0))[0][0])[1]["asked"]
    )
    L, _ = rl.checked(
        dict(
            spaces=[
                sp(1, "A courtyard", "court"),
                sp(2, "Rooms were found on three sides of the courtyard", of="space", anchor=1),
            ]
        ),
        t,
    )
    assert L[1]["ring"] == 3 and L[1]["n"] == 3
    R, _ = rl.arrangements(L, 1, np.random.default_rng(0))[0]
    assert all(ok for _, ok in rl.verify(L, R))
    c = next(q for i, q in R if i == 0)
    assert not rl.verify(
        L, [(0, c), *[(1, (c[0] + 30 * k, c[3] + 3, c[0] + 27 + 30 * k, c[3] + 20)) for k in range(3)]]
    )[1][1]  # שלושתם בצד אחד: לא מתקיים


def test_a_long_report_keeps_every_sentence_about_a_space(monkeypatch):
    """הטקסט כולו לא נכנס לחלון של המודל. נשארים המשפטים על חללים, גם אלה שבסוף, והציטוטים נבדקים מול הטקסט המלא."""
    import json

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_layout_pipeline/src"))
    import extract_layout_local as e, report as rp

    seen = []
    text = (
        "A paved courtyard was found. "
        + "The fill contained sherds of cooking pots and jars. " * 400
        + "A small room lies on the north of the courtyard."
    )

    def chat(model, M, schema, ctx, *a, **k):
        seen.append((M[1]["content"], ctx))
        return dict(message=dict(content=json.dumps(dict(spaces=[]))))

    monkeypatch.setattr(e, "chat", chat)
    assert (
        rp.weight(text) > rl.WINDOW
        and rl.read(text) == dict(spaces=[])
        and seen == [("A paved courtyard was found. A small room lies on the north of the courtyard.", 8192)]
    )
    assert rl.short("A wall was found.") == "A wall was found."
    many = "A room with a bench was found in the building, near the other rooms. " * 300
    rl.read(many)
    assert seen[1][1] == 16384 and len(seen[1][0]) > 0.95 * len(many)

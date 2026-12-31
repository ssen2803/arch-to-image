"""מה משפט אחד אומר על חדר, בלי מודל שפה."""

import sys
from pathlib import Path
import numpy as np, pytest

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import describe as ds, match as mt, report as rp


def rel(s):
    return [
        (r[0], *[(w[0], sorted(w[1].get("labels", [])) or sorted(w[1].get("adj", []))) for w in r[1:]])
        for r in ds.parse(s)["rel"]
    ]


@pytest.mark.parametrize(
    "s, labels, adj, places",
    [
        (
            "Room 3 is a small square room in the west of the building, south of Room 2.",
            {"3"},
            {"small", "square"},
            [("W", "")],
        ),
        ("The northeastern room (L244; 4.0 × 5.0 m) was entered from the west.", {"L244"}, set(), [("NE", "")]),
        (
            "A long, narrow room occupies the far northwest corner of the structure.",
            set(),
            {"long", "narrow"},
            [("NW", "corner")],
        ),
        ("The easternmost chamber was paved.", set(), set(), [("E", "most")]),
        ("A room lies in the north-central part of the house.", set(), set(), [("N", ""), ("center", "")]),
        (
            "The largest hall is a rectangular space in the centre of the building.",
            set(),
            {"largest"},
            [("center", "")],
        ),
        ("A large arched room, facing west", set(), {"large", "arched"}, []),
        (
            "A small room, opening to the south, was found along the northern wall of the building.",
            set(),
            {"small"},
            [("N", "most")],
        ),
        (
            "Room C is a small space in the western portion of the building, situated northwest of the central area.",
            {"C"},
            {"small"},
            [("W", ""), ("NW", "")],
        ),
    ],
)
def test_what_one_sentence_says(s, labels, adj, places):
    d = ds.parse(s)
    assert (d["labels"], d["adj"], d["places"]) == (labels, adj, places)


@pytest.mark.parametrize(
    "s, want",
    [
        ("A small room was exposed south of Room 2.", [("S", ("label", ["2"]))]),
        ("A corridor lay between Rooms 2 and L105.", [("between", ("label", ["2"]), ("label", ["L105"]))]),
        ("A court lay south of Rooms 3–5.", [("S", ("label", ["3", "4", "5"]))]),
        ("South of the large hall was a small room.", [("S", ("room", ["large"]))]),
        ("A room to its south was partially excavated.", [("S", ("it", []))]),
        ("A small room opened to the large hall.", [("", ("room", ["large"]))]),
        ("A room lay to the north and west of the court.", [("W", ("court", []))]),
        ("A chamber adjoins the northern end of Room 5.", [("", ("label", ["5"]))]),
        ("A small room is situated north of the easternmost rooms.", [("N", ("many", []))]),
        ("This room is slightly larger than the room to its north.", []),
        ("A room was found north of the street.", []),
        (
            "A small room lay between the large hall and the room to its southwest.",
            [("between", ("room", ["large"]), ("some", []))],
        ),
        ("A small room was found east of the room to its northwest.", [("E", ("some", []))]),
        ("The room is flanked by several smaller rooms to its west.", []),
    ],
)
def test_where_it_is_relative_to_another(s, want):
    assert rel(s) == want


def test_several_rooms_with_numbers():
    d = ds.parse("Rooms 3–5 are three small rooms in the north of the building")
    assert d["labels"] == {"3", "4", "5"} and d["n"] == 3 and d["adj"] == {"small"} and d["places"] == [("N", "")]
    assert ds.parse("Rooms 1 and 2 were paved")["n"] == 2 and ds.parse("The northern rooms were paved")["n"] == 0


T = [
    "Room 1 (3.0 × 4.5 m), in the northwestern corner of the building, was paved with stone slabs.",
    "A doorway in the southern wall of Room 1 led to Room 2 (2.5 × 3.0 m).",
    "Room 4 was built to the north of Room 2 and shared a wall with it.",
    "Two square rooms (L105, L107; each 3 × 3 m) were exposed along the western side of the courtyard.",
    "West of it was a small room (L104), of which only the southern part was exposed.",
    "A narrow opening in its eastern wall led to a small storeroom (1.5 × 2.0 m).",
    "Three rooms (5–7) were located to the south of the courtyard, and the middle one was the largest.",
    "The southern part of the building consisted of a large hall (5 × 9 m) and two small rooms to its west.",
]  # משפטים שהמצאתי, בסגנון של דו"חות
Q = [
    "Room 1 (3.0 × 4.5 m)",
    "Room 2 (2.5 × 3.0 m)",
    "Room 4 was built to the north of Room 2",
    "Two square rooms (L105, L107; each 3 × 3 m)",
    "a small room (L104)",
    "a small storeroom (1.5 × 2.0 m)",
    "Three rooms (5–7) were located to the south of the courtyard",
    "a large hall (5 × 9 m)",
    "two small rooms to its west",
]


def test_sentences_in_the_style_of_a_report():
    E = mt.told(ds.whole(" ".join(T), [dict(kind="room", v=[], quote=q, src=1) for q in Q]))
    assert [e["hidden"] for e in E] == [False] * 9
    assert [(sorted(e["labels"]), e["places"], e["rel"], e["n"]) for e in E] == [
        (["1"], [("NW", "corner")], [], 1),
        (["2"], [], [("S", 0), ("", 0)], 1),
        (["4"], [], [("N", 1)], 1),
        (["L105", "L107"], [], [("W", "court")], 2),
        (["L104"], [], [("W", 3)], 1),
        ([], [], [("E", 4), ("", 4)], 1),
        (["5", "6", "7"], [], [("S", "court")], 3),
        ([], [("S", "")], [], 1),
        ([], [], [("W", 7)], 2),
    ]


@pytest.mark.parametrize(
    "s",
    [
        "Room 2 was entered via an opening set in the middle of its eastern wall.",
        "A square pillar stood in the center of the room, and in its northeastern corner was an oven.",
        "In the northeastern corner of the room was an oven.",
        "A bench was built along its western wall, and the room was paved with flagstones.",
        "A room (3 × 4 m) with a tabun in its center",
    ],
)
def test_places_inside_a_room_are_not_its_place_in_the_building(s):
    d = ds.parse(s)
    assert d["places"] == [] and all(w[0] == "some" for r in d["rel"] for w in r[1:]) and d["labels"] <= {"2"}


def fact(q, whole=None):
    return rp.told(dict(kind="room", v=[], quote=q, src=1, **({} if whole is None else dict(whole=whole))))


def test_a_number_is_the_same_room_in_every_sentence():
    E = mt.told(
        [
            fact("Room 1 is a large hall in the north of the building"),
            fact("Room 2 is south of Room 1"),
            fact("Room 1 was paved"),
            fact("A small room lay east of Room 7"),
        ]
    )
    assert (
        [sorted(e["labels"]) for e in E] == [["1"], ["2"], ["7"], []]
        and E[1]["rel"] == [("S", 0)]
        and E[2]["hidden"]
        and E[3]["rel"] == [("E", 2)]
        and not E[0]["hidden"]
    )
    E = mt.told([fact("A small room lay east of Room 7"), fact("Room 7 was a large hall")])
    assert (
        len(E) == 2
        and E[0]["labels"] == {"7"}
        and E[0]["adj"] == {"large"}
        and not E[0]["hidden"]
        and E[1]["rel"] == [("E", 0)]
    )


def test_the_whole_sentence_is_read_even_when_half_of_it_was_quoted():
    T = "The hall was paved. A small room is located in the southwest corner of the building, situated south of the large hall. Two rooms were found: a large room in the north, and a small room in the south."
    q = lambda s: dict(kind="room", v=[], quote=s, src=1)
    F = ds.whole(
        T,
        [
            q("A small room is located in the southwest corner of the building"),
            q("situated south of the large hall"),
            q("a large room in the north"),
            q("a small room in the south"),
            q("not in the text"),
        ],
    )
    assert (
        [f["whole"] for f in F]
        == [
            "A small room is located in the southwest corner of the building, situated south of the large hall.",
            None,
            "Two rooms were found: a large room in the north, and",
            "a small room in the south.",
            "not in the text",
        ]
        and len(mt.told(F[:2])) == 2
        and [e["hidden"] for e in mt.told(F[:2])] == [True, False]
    )


def test_a_room_that_only_helps_to_find_another_is_not_a_description():
    T = "A room is positioned north of the room in the southeast corner."
    F = ds.whole(
        T,
        [
            dict(kind="room", v=[], quote=s, src=1)
            for s in (
                "A room is positioned north of the room in the southeast corner",
                "the room in the southeast corner",
            )
        ],
    )
    assert F[1]["whole"] is None and [e["hidden"] for e in mt.told(F)] == [True, False]


def plan(boxes, N=128):
    w = np.zeros((N, N), bool)
    g = np.zeros((N, N), bool)
    for a, b, c, d in boxes:
        w[b - 2 : d + 2, a - 2 : c + 2] = True
    for a, b, c, d in boxes:
        g[b:d, a:c] = True
    return w & ~g, g, np.zeros_like(w)


NINE = [(20 + 20 * i, 20 + 20 * j, 36 + 20 * i, 36 + 20 * j) for j in range(3) for i in range(3)]


def one(S):
    return tuple(int(v) for v in np.argwhere(S[0]["mask"]).min(0)[::-1])


def test_rooms_are_found_through_other_rooms():
    """תשעה חדרים זהים: רק היחס ביניהם אומר מי הוא מי, וגם כשהחדר שנעזרים בו מתואר אחר כך."""
    M = mt.link(
        plan(NINE),
        [
            fact("Room 2 lies between Room 1 and Room 3"),
            fact("Room 1 is in the northwest corner of the building"),
            fact("Room 3 is in the northeast corner of the building"),
        ],
    )
    assert {next(iter(e["labels"])): one(S) for e, S in M} == {"1": (20, 20), "2": (40, 20), "3": (60, 20)}


def test_a_medium_room_is_neither_the_largest_nor_the_smallest():
    t = plan([(20, 20, 60, 46), (20, 50, 34, 60), (38, 50, 60, 66)])
    M = mt.link(t, [fact("A medium-sized room was paved")])
    assert len(M) == 1 and one(M[0][1]) == (38, 50)


def test_words_without_any_place_or_size_stay_out_of_the_network():
    F = ds.whole(
        "A room was found east of Room 2 and north of Room 3.",
        [dict(kind="room", v=[], quote="A room was found east of Room 2 and north of Room 3", src=1)],
    )
    U, _ = rp.merge(F)
    assert [f["kind"] for f in U] == ["room"] and rp.listed(U) == [] and not rp.rows(U).any()

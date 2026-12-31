"""איזה חדר בתוכנית הוא איזה חדר בטקסט, ומה נבנה מזה."""

import sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import from_report as fr, match as mt, scene as sc, section

TEXT = (
    "The ground-plan shows a large arched room, with three small rooms in a row on the north of it, one of which protrudes beyond the west wall of the large room, and with a long narrow room on the south. The transverse arch of the large room raises the ceiling to such a height that there is room for two storeys in the three small rooms, within the same space. "
    "It had fourteen rooms. The plan of the upper part of the house is a repetition of that of the lower; but the projection was complete in two stories, its flat roof serving as a terrace."
)


def room(q, loc="", n=1, word="", v=()):
    return dict(kind="room", v=list(v), quote=q, loc=loc, n=n, word=word, src=1)


ROOMS = [
    room("a large arched room", word="large"),
    room("three small rooms in a row on the north of it", "N", 3, "small"),
    room("a long narrow room on the south", "S", word="narrow"),
]
U = [
    *ROOMS,
    dict(kind="rooms", v=[14.0], quote="It had fourteen rooms", src=1),
    dict(kind="feature", v=[], name="upper_story", where="", quote="room for two storeys", src=1),
]


def plan(boxes, piers=(), N=128):
    """קירות סביב כל חדר (x0, y0, x1, y1), ואומנות של קשת."""
    w, full = np.zeros((N, N), bool), np.zeros((N, N), bool)
    for a, b, c, d in boxes:
        full[b - 2 : d + 2, a - 2 : c + 2] = True
    g = np.zeros_like(w)
    for a, b, c, d in boxes:
        g[b:d, a:c] = True
    w = full & ~g
    for a, b, c, d in piers:
        w[b:d, a:c] = True
    return w, full & ~w, np.zeros_like(w)


XIX = [(20, 20, 32, 31), (36, 20, 48, 31), (52, 20, 64, 31), (36, 35, 64, 65), (50, 69, 64, 110)]
PIERS = [(48, 35, 52, 39), (48, 61, 52, 65)]


def ids(M, word):
    return next(([tuple(np.argwhere(r["mask"]).min(0)[::-1]) for r in S] for e, S in M if word in e["adj"]), None)


def test_words_find_their_rooms():
    M = mt.link(plan(XIX, PIERS), U)
    assert (
        ids(M, "arched") == [(36, 35)]
        and sorted(ids(M, "small")) == [(20, 20), (36, 20), (52, 20)]
        and ids(M, "narrow") == [(50, 69)]
    )


def test_a_place_is_relative_to_the_room_before_it():
    t = plan([(20, 20, 36, 36), (20, 40, 36, 56), (20, 60, 36, 76), (40, 20, 56, 76)])
    M = mt.link(
        t,
        [
            room("The northwestern room (4.0 x 4.0 m)", "NW", v=[4.0, 4.0]),
            room("A room to its south was partially excavated", "S"),
        ],
    )
    assert [tuple(np.argwhere(S[0]["mask"]).min(0)) for _, S in M] == [(20, 20), (40, 20)]


def test_no_answer_when_two_rooms_fit():
    t = plan([(20, 20, 36, 36), (40, 20, 56, 36), (20, 40, 56, 70)])
    assert (
        mt.link(t, [room("a small room on the north", "N", word="small")]) == []
        and mt.link(t, [room("a room")]) == []
        and len(mt.link(t, [room("two small rooms on the north", "N", 2, "small")])) == 1
    )


def test_the_same_words_twice_are_one_item():
    E = mt.told([*ROOMS, room("a third pair of small rooms on the north of it", "N", 1, "small")])
    assert len(E) == 3 and E[1]["n"] == 3 and E[1]["rel"] == [("N", 0)]


def test_what_the_text_says_about_storeys():
    s = mt.says(TEXT)
    assert s["repeat"] and s["terrace"] and s["bulge"] == [["small"], "W"] and ["small"] in s["stacked"]
    assert mt.says("A small room and a court.") == dict(stacked=[], repeat=False, bulge=None, terrace=False)


def test_storeys_follow_the_words():
    t = plan(XIX, PIERS)
    M = mt.link(t, U)
    s = mt.says(TEXT)
    up = mt.upper(t, M, s)
    at = lambda m, b: bool(m[(b[1] + b[3]) // 2, (b[0] + b[2]) // 2])
    assert [at(up, b) for b in XIX] == [False, True, True, True, True]  # החדר הבולט נגמר נמוך
    h = mt.halves(t, M, s)
    assert [int(h[(b[1] + b[3]) // 2, (b[0] + b[2]) // 2]) for b in XIX] == [sc.TEXT] * 3 + [
        0,
        sc.RULE if 14 * 41 / 16 <= 28 * 30 / 32 and 14 / 4 <= 4 else 0,
    ]
    assert mt.upper(t, M, mt.says("Nothing.")) is None


def test_the_written_count_decides_what_the_rule_adds():
    boxes = [*XIX[:4], (50, 69, 64, 90)]
    t = plan(boxes, PIERS)
    M = mt.link(t, U)
    s = mt.says(TEXT)
    up = mt.upper(t, M, s)
    c = lambda n: int(mt.floors(t, M, s, up, n)["halves"][80, 57])
    assert c(None) == sc.RULE and c(14) == 0 and c(9) == sc.RULE


def test_the_arch_stands_on_its_piers():
    t = plan(XIX, PIERS)
    r = mt.arched(t, mt.link(t, U))[0]
    A, seen = mt.arch(t, r)
    m, ax = A[0]
    y, x = np.where(m)
    assert seen and len(A) == 1 and ax == 0 and x.min() >= 47 and x.max() <= 52 and y.min() >= 39 and y.max() <= 60
    t = plan(XIX)
    A, seen = mt.arch(t, mt.arched(t, mt.link(t, U))[0])
    assert not seen and len(A) == 1  # 7 מטר בלי אומנות: קשת אחת באמצע, וכל לוח אבן מכסה עד 3.5 מ'


def test_the_house_is_built_like_the_text():
    t = plan(XIX, PIERS)
    S, i = fr.build(t, U, C=np.stack([t[0]] * 2), upper=2, crisp=True, high=2, says=mt.says(TEXT))
    assert (
        i["chambers"] == 14
        and i["upper"] == 4
        and i["exposed"] == 0
        and next(f for f in i["features"] if f["name"] == "upper_story")["assumed"] == []
    )
    o = fr.origin(t)
    x = o + 42 * 0.25
    D, A, _ = section.cut(S, "x", x)
    solid = D == 0
    v = int((o + 25 * 0.25) / S.res) - int(round(_ / S.res))
    q = solid[:, v]
    assert int((np.diff(q.astype(int)) == 1).sum()) == 4 and not q[0]  # חדר קטן: שתי רצפות ביניים, תקרה וגג
    assert (A[solid] == sc.TEXT).any() and (A[solid] == sc.EXC).any()
    D2 = section.cut(S, "x", x, -1)[0]
    assert np.isfinite(D2).sum() != np.isfinite(D).sum() or not np.array_equal(D, D2)
    plain, j = fr.build(t, U, C=np.stack([t[0]] * 2), upper=2, crisp=True, high=2)
    assert j["chambers"] == 7 and j["upper"] == 2  # בלי הטקסט: רק מספר, בלי לדעת אילו חדרים


def test_inner_walls_go_on_in_the_upper_storey():
    t = plan(XIX, PIERS)
    S, i = fr.build(t, U, C=np.stack([t[0]] * 2), upper=2, crisp=True, says=mt.says(TEXT))
    o = fr.origin(t)
    f = lambda c: int((o + c * 0.25) / S.res)
    y, x = f(33), f(42)
    top = i["top"]
    k = (S.mat[:, y, x] == sc.WALL) & (S.lo[:, y, x] < top + 2.3) & (S.hi[:, y, x] > top + 2.3)
    assert k.any()  # מעל גובה הדלת


def test_section_is_a_drawing_with_a_scale():
    t = plan(XIX, PIERS)
    S, _ = fr.build(t, U, C=np.stack([t[0]] * 2), upper=2, crisp=True, high=2, says=mt.says(TEXT))
    D, A, a = section.cut(S, "x", fr.origin(t) + 42 * 0.25)
    b = np.asarray(section.draw(D, A))
    g = np.asarray(section.draw(D))
    assert b.shape == g.shape and np.ptp(b.astype(int), axis=2).max() > 40 and np.ptp(g.astype(int), axis=2).max() == 0


def test_the_section_goes_through_the_arched_room_and_looks_at_the_arch():
    t = plan(XIX, PIERS)
    S, i = fr.build(t, U, C=np.stack([t[0]] * 2), upper=2, crisp=True, high=2, says=mt.says(TEXT))
    o = fr.origin(t)
    ((ax, at, lo, hi),) = i["arches"]
    assert ax == "x" and abs(at - (o + 50 * 0.25)) < 0.3 and abs(hi - lo - 7) < 0.6
    k, p, look = section.best(S, i["arches"])
    assert k == "x" and lo < p < hi and abs(p - at) > 0.6 and look == (1 if at > p else -1)
    b = section.best(S)
    assert b[0] in "xy" and np.isfinite(b[1])
    b = np.asarray(section.sheet(S, i["arches"]))
    assert b.shape[1] > 10 * section.PX


def test_the_app_shows_which_words_are_which_room():
    t = plan(XIX, PIERS)
    M = mt.link(t, U)
    N = mt.named(M)
    assert (
        [n["rooms"] for n in N] == [1, 3, 1] and N[0]["quote"] == "a large arched room" and abs(N[0]["area"] - 52.5) < 6
    )
    a = np.asarray(mt.picture(t, M, t[0]))
    assert (
        (a == (176, 214, 190)).all(-1).mean() > 0.2
        and (a == (40, 90, 170)).all(-1).any()
        and not (a == (200, 105, 25)).all(-1).any()
    )
    sys.path.insert(0, str(R / "app"))
    import labels

    c = labels.built("rooms.png", True, dict(links=N))
    assert "\n1. \u2068a large arched room\u2069" in c and 'מ"ר יחד' in c and c.count("\n") == 3


def test_a_room_keeps_the_name_that_the_report_gives_it():
    for q, w in (
        ("The northeastern room (L244; 4.0 × 5.0 m) was entered from the west.", "L244"),
        ("Room 12 lay to its south", "Room 12"),
        ("Locus 31 was a small room", "L31"),
        ("A room (L. 7a) on the west", "L7a"),
        ("two rooms (L10, L11)", ""),
        ("a long narrow room, 4 m long", ""),
        ("Room for doubt remains", ""),
        ("the L-shaped room", ""),
    ):
        assert mt.own(q) == w, q
    assert mt.own("Three rooms (L10) in a row", 3) == ""
    t = plan(XIX, PIERS)
    M = mt.link(t, U)
    assert not any(n["name"] for n in mt.named(M))
    bare = np.asarray(mt.picture(t, M))
    e, S = M[0]
    M[0] = dict(e, quote=e["quote"] + " (L244)"), S
    assert mt.named(M)[0]["name"] == "L244" and (np.asarray(mt.picture(t, M)) != bare).any()
    sys.path.insert(0, str(R / "app"))
    import labels

    c = lambda N: labels.built("rooms.png", True, dict(links=N))
    assert 'השם של החדר בדו"ח:' in c(mt.named(M)) and "השם של החדר" not in c(mt.named(M[1:]))


def test_counted_only_when_the_number_is_of_all_storeys():
    assert (
        fr.counted(U) == 14
        and fr.counted(U[:3]) is None
        and fr.counted([*ROOMS, dict(kind="rooms", v=[5.0], quote="The ground floor had five rooms", src=1), U[-1]])
        is None
    )


def test_the_text_decides_how_high_a_storey_is():
    a = mt.says(TEXT)
    arch3 = mt.says(
        "The arrangement gives a double set of arched rooms in two storeys with four storeys of narrow rooms between them."
    )
    assert (
        mt.storey(dict(arched=True, says=a)) == mt.storey(dict(arched=True, says=arch3)) == 2
        and mt.storey(dict(arched=False, says=a))
        == mt.storey(dict(arched=True, says=mt.says("A large arched room.")))
        == 1
        and mt.storey(dict(arched=True), dict(storeys=2)) == 2
        and mt.storey({}, dict(storeys=2)) == 1
    )
    # קומה מעל קומה, ולא שתיים נמוכות
    assert mt.low(mt.says("There are three large rooms, in two stories, on the north of the court.")) == []


def test_two_low_storeys_beside_an_arched_room_are_not_counted_twice():
    """'שתי קומות בשלושת החדרים הקטנים', בלי קומה מעל חדר הקשת: שני חדרים זה מעל זה, ולא ארבעה."""
    t = plan(XIX, PIERS)
    s = mt.says(
        "The ground-plan shows a large arched room, with three small rooms on the north of it. There is room for two storeys in the three small rooms, within the same space."
    )
    M = mt.link(t, U)
    assert (
        s["stacked"] == [["small"]]
        and not mt.upper(t, M, s, 2).any()
        and mt.upper(t, M, s, 1).sum() == sum(r["mask"].sum() for r in M[1][1])
    )
    S, i = fr.build(t, U[:3] + U[-1:], C=np.stack([t[0]] * 2), upper=2, crisp=True, high=2, says=s)
    f = next(f for f in i["features"] if f["name"] == "upper_story")
    assert i["upper"] == 0 and i["chambers"] in (8, 9) and f["placed"] and f["assumed"] == []


# שלוש שורות של שלושה חדרים זהים
NINE = [(20 + 20 * i, 20 + 20 * j, 36 + 20 * i, 36 + 20 * j) for j in range(3) for i in range(3)]


def fact(q, src=1, **k):
    """עובדת חדר כמו שהיישום קורא אותה: הצד, הכמות והגודל נגזרים מהציטוט."""
    import report as rp

    return rp.told(dict(kind="room", v=k.get("v", []), quote=q, src=src))


def one(M, i=0):
    return tuple(int(v) for v in np.argwhere(M[i][1][0]["mask"]).min(0)[::-1])


def test_a_central_room_is_in_the_middle():
    M = mt.link(plan(NINE), [fact("The central room was paved")])
    assert len(M) == 1 and one(M) == (40, 40)


def test_a_room_that_is_only_mentioned_is_not_the_one_described():
    """'מדרום לאולם הגדול חדר קטן': מתואר הקטן, והגדול רק אומר איפה הוא."""
    t = plan([(20, 20, 60, 46), (20, 50, 34, 62), (38, 50, 60, 76), (64, 20, 78, 34), (64, 38, 80, 76)])
    E = mt.told([fact("South of the large hall was a small room")])
    assert (
        [(e["hidden"], e["places"], e["n"]) for e in E] == [(True, [], 1), (False, [], 1)]
        and "small" in E[1]["adj"]
        and "large" not in E[1]["adj"]
        and E[1]["rel"] == [("S", 0)]
    )
    M = mt.link(t, [fact("South of the large hall was a small room")])
    assert len(M) == 1 and one(M) == (20, 50)
    M = mt.link(t, [fact("A large hall on the north"), fact("A small room to the south of the large hall")])
    assert [one(M, i) for i in range(len(M))] == [(20, 20), (20, 50)]


def test_the_adjective_can_come_after_the_noun():
    assert mt.told([fact("The room in the northwest corner is small and square")])[0]["adj"] == {
        "small",
        "square",
    } and mt.told([fact("The northern rooms were long and narrow")])[0]["adj"] == {"long", "narrow"}


def test_rooms_of_almost_the_same_size_are_not_told_apart():
    t = plan([(20, 20, 44, 40), (48, 20, 73, 40), (20, 44, 34, 60), (48, 44, 62, 60)])
    assert (
        mt.link(t, [fact("The largest room was paved")]) == []
        and len(
            mt.link(plan([(20, 20, 44, 40), (48, 20, 90, 44), (20, 48, 34, 60)]), [fact("The largest room was paved")])
        )
        == 1
    )


def test_many_rooms_do_not_hide_an_alternative():
    """תשעה חדרים זהים: 'חדר בצפון' מתאים לשלושה, ואסור שהחיפוש ישכח חלופות."""
    assert mt.link(plan(NINE), [fact(f"A room was found on the {d}") for d in ("north", "south", "east", "west")]) == []
    M = mt.link(
        plan(NINE),
        [fact(f"A room was found in the {d} corner") for d in ("northwest", "northeast", "southwest", "southeast")],
    )
    assert [one(M, i) for i in range(4)] == [(20, 20), (60, 20), (20, 60), (60, 60)]


def test_the_largest_room_is_one_room():
    """'הגדול ביותר' הוא חדר אחד. 'חדר גדול' יכול להיות כל אחד משני הגדולים, ואז אין תשובה."""
    t = plan([(20, 20, 60, 46), (20, 50, 60, 74), (64, 20, 78, 34), (64, 38, 80, 52)])
    assert (
        one(mt.link(t, [fact("The largest room was paved")])) == (20, 20)
        and mt.link(t, [fact("A large room was paved")]) == []
    )
    t = plan([(20, 20, 60, 46), (20, 50, 56, 74), (64, 20, 74, 28), (64, 38, 80, 52)])
    assert one(mt.link(t, [fact("The smallest room was paved")])) == (64, 20)


def test_a_corner_is_the_room_at_the_corner():
    t = plan([(20, 20, 32, 32), (36, 24, 48, 36), (20, 40, 32, 80), (36, 40, 80, 80), (52, 20, 80, 36)])
    q = "A room lay in the northwest {} of the building"
    assert one(mt.link(t, [fact(q.format("corner"))])) == (20, 20) and mt.link(t, [fact(q.format("part"))]) == []


def test_next_to_a_room_without_a_side():
    t = plan([(20, 20, 60, 46), (20, 50, 34, 62), (76, 20, 90, 34), (76, 50, 92, 66)])
    F = [fact("A large hall on the north"), fact("A small room opened to the large hall")]
    E = mt.told(F)
    assert E[1]["rel"] == [("", 0)] and E[0]["rel"] == []
    assert [one(mt.link(t, F), i) for i in (0, 1)] == [(20, 20), (20, 50)]


def test_a_side_of_the_court():
    """החצר בפינה: 'מצפון לחצר' הוא לא 'בצפון הבניין'."""
    w, g, c = plan(
        [(20, 20, 40, 36), (44, 20, 90, 36), (20, 40, 40, 56), (44, 40, 90, 56), (20, 60, 40, 90), (44, 60, 90, 90)]
    )
    m = np.zeros_like(w)
    m[60:90, 20:40] = True
    t = w, g & ~m, c | m
    F = [fact("A small room lay on the north of the court")]
    assert mt.told(F)[0]["rel"] == [("N", "court")] and one(mt.link(t, F)) == (20, 40)

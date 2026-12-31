"""אותו מספר בדו"ח ועל התוכנית: מה נקרא מהטקסט, איפה הוא על התוכנית, ואיזה חדר זה."""

import sys
from pathlib import Path
import numpy as np, pytest

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app"), str(R.parent / "06_layout_prior/src")]
import from_plan as fp, loci, match as mt
from test_match import plan, room

names = lambda t: {k + n for k, n in loci.said(t)}


@pytest.mark.parametrize(
    "text, want",
    [
        ("The northeastern room (L244; 4.0 × 5.0 m) was entered from the west.", {"L244"}),
        ("Loci 101, 102 and 105 were courtyards.", {"L101", "L102", "L105"}),
        ("A floor (L101–L104) abutted walls W3, W4 and W12.", {"L101", "L102", "L103", "L104", "W3", "W4", "W12"}),
        ("The fill (L17-19) sealed Locus 20.", {"L17", "L18", "L19", "L20"}),
        ("In L244, 12 sherds and 105 coins were found.", {"L244"}),
        ("The walls 3 m long and 4 courses high; wall 0.6 m wide, W7 0.8 m wide.", {"W7"}),
        ("Wall 12 was cut by Walls 13 and 14.", {"W12", "W13", "W14"}),
        ("Room 17 and Building 3 were not dated.", set()),
        ("רצפת עפר (לוקוסים 101, 102 ו-105) ניגשה אל קיר 34 ואל W12.", {"L101", "L102", "L105", "W34", "W12"}),
        ("בלוקוס 12 נמצא תנור, במרחק של 17 מ' ל-20 מ' מהקירות 3 ו-4.", {"L12", "W3", "W4"}),
        ("אורך הקיר 34 מ', ועובי הקירות 60 ס\"מ. נמצאו 3 נדבכים בקירות 5 נדבכים.", set()),
    ],
)
def test_numbers_in_the_text(text, want):
    assert names(text) == want


def test_every_sentence_that_mentions_a_number_is_kept_once():
    t = "Room L12 was paved. In L12 and L14 ovens were found; L12 was the larger. The wall was high."
    q = loci.said(t)
    assert (
        q["L", "12"] == ["Room L12 was paved.", "In L12 and L14 ovens were found; L12 was the larger."]
        and len(q["L", "14"]) == 1
    )


def test_a_sentence_that_ends_with_a_number_is_cut_there():
    t = "A floor was found in L202. A bench stood in L365. The wall (Fig. 3) was W21. It dates to 324 CE. L7 was a pit."
    assert [v for v in loci.said(t).values()] == [
        ["A floor was found in L202."],
        ["A bench stood in L365."],
        ["The wall (Fig. 3) was W21."],
        ["L7 was a pit."],
    ]


def test_a_long_sentence_is_cut_around_the_number():
    s = "word " * 90 + "in L244 an oven " + "word " * 90
    c = loci.clip(s, "244")
    assert (
        len(c) <= 322
        and "in L244 an oven" in c
        and c[0] == c[-1] == "…"
        and "wor " not in c
        and loci.clip("short L244", "244") == "short L244"
    )


at = lambda kind, num, x=0.5, y=0.5: dict(kind=kind, num=num, x=x, y=y, row=0.0, col=0.0)


def test_what_the_reports_say_about_every_number_of_the_plan():
    L = [
        at("L", "244", 0.2, 0.3),
        at("W", "39", 0.1, 0.1),
        at("W", "39", 0.9, 0.9),
        at("L", "900"),
        at("", "12"),
        at("", "39"),
    ]
    J = loci.joined(L, ["L244 was a room. W39 was built of stone.", "An oven stood in L244. Locus 12 was a pit."])
    assert (
        [j["name"] for j in J] == ["L12", "L244", "W39"]
        and J[1]["at"] == [[0.2, 0.3]]
        and [s["src"] for s in J[1]["says"]] == [1, 2]
        and len(J[2]["at"]) == 3
        and all(j["more"] == 0 for j in J)
    )  # 900 לא מוזכר. 39 בלי אות: בטקסט יש רק קיר כזה
    # לוקוס וקיר באותו מספר, ועל התוכנית אין אות
    assert loci.joined([at("", "39")], ["L39 was a pit. W39 was built of stone."]) == []
    J = loci.joined([at("L", "5")], [" ".join(f"L5 was seen{' again' * i}." for i in range(9))])
    assert len(J[0]["says"]) == 6 and J[0]["more"] == 3


@pytest.mark.parametrize("north", ["up", "right", "down", "left"])
def test_a_number_keeps_its_room_when_the_plan_is_turned(tmp_path, north):
    """המספר של כל חדר נשאר בחדר שלו, גם כשהצפון לא למעלה וגם אחרי שהקירות עברו לרשת של המבנה השלם."""
    import draw_plan as dp
    from scipy import ndimage as ni
    from test_from_plan import house

    w, a, b = house()
    im, q = dp.draw(w, [a, b], s=40, solid=True, read=1)
    im.save(tmp_path / "p.png")
    g, kn, r = fp.excavated(tmp_path / "p.png", dict(q, north=north))
    A, B = (l["num"] for l in q["labels"] if l["kind"] == "L")
    C = loci.cells(r["loci"], fp.put(g, 20, 30, 140))
    assert set(C) == {A, B} and any(l["kind"] == "W" for l in r["loci"])
    v = fp.put(g, 20, 30, 140)
    room_a = ni.binary_fill_holes(v) & ~v
    y, x = np.where(v)
    assert room_a.sum() > 600  # רק החדר הראשון סגור
    in_a = lambda n: [bool(room_a[int(p), int(t)]) for p, t in C[n]]
    assert (
        in_a(A) == [True]
        and in_a(B) == [False]
        and all(y.min() <= p <= y.max() and x.min() <= t <= x.max() and not v[int(p), int(t)] for p, t in C[B])
    )
    W, H = im.size
    k = next(l for l in r["loci"] if l["num"] == A)
    box = q["labels"][0]["box"]
    assert (
        abs(k["x"] * W - (box[0] + box[2]) / 2) < 1 and abs(k["y"] * H - (box[1] + box[3]) / 2) < 1
    )  # בתמונה המקומית המקום לא מסתובב


BOX = [(20, 20, 40, 40), (44, 20, 64, 40), (20, 44, 40, 64), (44, 44, 64, 64)]
where = lambda M: [tuple(int(v) for v in np.argwhere(S[0]["mask"]).min(0)[::-1]) for _, S in M]


def test_a_room_is_known_by_its_number():
    t = plan(BOX)
    U = [room("Room L12 was paved"), room("a room (Locus 14)")]
    assert mt.link(t, U) == []  # המילים לבדן לא אומרות איזה
    M = mt.link(t, U, at={"12": [(30.2, 55.0)], "14": [(41.4, 30.0)]})
    assert where(M) == [(44, 20), (20, 44)] or where(M) == [(44, 20), (20, 20)]
    assert [q["by"] for q in mt.named(M)] == ["number"] * 2 and mt.named(M)[0]["name"] == "L12"
    M = mt.link(t, U, at={"12": [(30.0, 55.0), (110.0, 20.0)], "14": [(30.0, 30.0), (55.0, 55.0)]})
    assert where(M) == [(44, 20)]  # 12 כתוב גם בחתך שליד התוכנית. 14 כתוב בשני חדרים
    assert mt.link(t, [room("Room 12 was paved")], at={"12": [(30.0, 55.0)]}) == []  # חדר 12 הוא לא לוקוס 12


def test_a_number_that_contradicts_the_words_is_not_used():
    t = plan(BOX)
    U = [room("The northeastern room (L12)", "NE")]
    good = {"12": [(30.0, 55.0)]}
    bad = {"12": [(55.0, 30.0)]}
    assert where(mt.link(t, U, at=good)) == [(44, 20)] and mt.link(t, U, at=good)[0][0]["by"] == "number"
    M = mt.link(t, U, at=bad)
    assert where(M) == [(44, 20)] and "by" not in M[0][0]  # המילים מכריעות


def test_a_known_room_helps_to_find_its_neighbour():
    t = plan(BOX)
    U = [room("A room to the south of L12 was used for storage")]
    assert mt.link(t, U) == []
    M = mt.link(t, U, at={"12": [(30.0, 55.0)]})
    assert where(M) == [(44, 44)] and "by" not in M[0][0]


def test_two_descriptions_of_one_room_and_a_large_plan():
    t = plan(BOX)
    U = [room("Room L12 was paved"), room("A plastered room (L15)")]
    M = mt.link(t, U, at={"12": [(30.0, 55.0)], "15": [(34.0, 58.0)]})
    assert len(M) == 1 and M[0][0]["quote"].startswith("Room L12")
    many = [(10 + 12 * i, 10 + 12 * j, 18 + 12 * i, 18 + 12 * j) for i in range(5) for j in range(4)]
    t = plan(many)
    assert (
        len(mt.rooms(t)) == 20 and mt.link(t, U) == [] and where(mt.link(t, U, at={"12": [(26.0, 26.0)]})) == [(22, 22)]
    )  # יותר מדי חדרים לחיפוש לפי מילים, אבל המספר מספיק


def test_the_caption_says_that_the_number_was_used():
    import labels

    q = [
        dict(quote="Room L12", rooms=1, area=20.0, name="L12", by="number"),
        dict(quote="a small room", rooms=1, area=9.0, name=""),
    ]
    c = labels.rooms(q)
    assert "ולפי המספרים שכתובים עליה" in c and c.count("לפי המספר") == 2 and "לפי המספרים" not in labels.rooms(q[1:])


def test_the_saved_report_shows_the_plan_with_its_numbers(tmp_path):
    import export
    from PIL import Image

    Image.new("RGB", (80, 60), "white").save(tmp_path / "plan_walls.png")
    L = loci.joined([at("L", "12", 0.25, 0.5)], ["Room L12 <b>was</b> paved.", "L12 again."])
    h = export.places(tmp_path, L, True)
    assert (
        'left:25.00%;top:50.00%">L12<' in h
        and "&lt;b&gt;" in h
        and "(דו&quot;ח 2)" in h
        and "(דו" not in export.places(tmp_path, L, False)
    )


def test_a_cistern_stands_where_its_number_is_written():
    """בלי מילה על חצר: המספר שעל התוכנית קובע את המקום. ליד קיר הוא זז מעט, גג מעליו לא מפריע, ומשפט עם שני
    מספרים לא קובע."""
    import features as fe, scene as sc

    none = np.zeros((80, 80), bool)
    region = none.copy()
    region[10:70, 10:70] = True
    f = lambda q, n="cistern", **k: dict(kind="feature", name=n, quote=q, **k)

    def put(q, where, wall=False, roof=False, tags=(), **k):
        S = sc.Scene(40, 40, 0.125)
        S.places = last = list(tags)
        wall and S.add(np.pad(np.ones((8, 160), bool), ((160, 152), (80, 80))), 0.0, 3.0, sc.WALL, sc.EXC)
        roof and S.add(np.ones(S.n, bool), 3.0, 3.3, sc.ROOF, sc.RULE)
        r = fe.put(S, [f(q, **k)], region, none, 0, 0, None, where)
        y, x = np.where((S.mat == sc.EARTH).any(0) if k.get("n") == "oven" else S.gm == sc.WATER)
        fe.mark(S, [f(q, **k)], r)
        marks[:] = last
        return r[0], (x.mean() * 0.125, y.mean() * 0.125) if len(x) else None

    marks = []

    r, c = put("A cistern (L12) was found.", {"12": (15.0, 22.0)})
    assert r["by"] == "L12" and r["assumed"] == ["גודל הפתח"] and np.hypot(c[0] - 15, c[1] - 22) < 0.2
    assert [(p["kind"], p["says"][0]["text"]) for p in marks] == [("cistern", "A cistern (L12) was found.")]
    # כשהמספר עצמו כבר מסומן על המודל, הוא הסימון של הבור, ואין שניים באותו מקום
    put("A cistern (L12) was found.", {"12": (15.0, 22.0)}, tags=[dict(name="L12", says=[], more=0, at=[(15.0, 22.0)])])
    assert [(p["name"], p["kind"], p["guess"]) for p in marks] == [("L12", "cistern", ["גודל הפתח"])]
    assert put("An oven stood in L12.", {"12": (15.0, 12.0)}, roof=True, n="oven")[0]["by"] == "L12"
    r, c = put("A cistern (L12) was found.", {"12": (15.0, 19.7)}, wall=True)
    assert r["placed"] and 0.8 <= 20 - c[1] < 1.6 and abs(c[0] - 15) < 0.3
    for q, w in (
        ("A cistern (L12) near L14.", {"12": (15.0, 22.0), "14": (18.0, 22.0)}),
        ("A cistern (L13) was found.", {"12": (15.0, 22.0)}),
        ("A cistern was found.", {"12": (15.0, 22.0)}),
        ("A cistern (L12) was found.", None),
    ):
        assert put(q, w)[0] == dict(name="cistern", placed=False)
    assert put("A cistern was found.", {"12": (15.0, 22.0)}, whole="In L12 a cistern was found.")[0]["by"] == "L12"


@pytest.mark.parametrize("turn", [0.0, 17.0, -33.0])
def test_a_number_stays_in_place_when_the_building_is_aligned(turn):
    import turn as tn

    w = np.zeros((100, 100), bool)
    w[20:80, 30:32] = w[20:22, 30:90] = True
    p = loci.points(
        {
            "12": [(40.5, 60.5)],
            "13": [(25.0, 40.0), (60.0, 70.0)],
            "14": [(40.0, 50.0), (99.0, 99.0)],
            "15": [(1.0, 1.0)],
        },
        w,
        turn,
    )
    assert set(p) == {"12", "14"}
    N = 160
    i, j = tn.grid(100, N, turn)
    k = np.unravel_index(np.hypot(i - 40, j - 60).argmin(), i.shape)
    o = 75 - N * 0.125
    assert np.hypot(p["12"][0] - o - (k[1] + 0.5) * 0.25, p["12"][1] - o - (k[0] + 0.5) * 0.25) < 0.2


def test_every_number_of_the_report_is_marked_on_the_model():
    """הסימון עומד במקום שבו המספר כתוב. מספר שכתוב פעמיים מסומן פעמיים, ומספר שרחוק מהקירות או שהדו"ח לא מזכיר לא
    מסומן."""
    w = np.zeros((100, 100), bool)
    w[20:80, 30:32] = w[20:22, 30:90] = True
    P = lambda k, n, y, x: dict(kind=k, num=n, x=0.5, y=0.5, row=y, col=x)
    L = [P("L", "12", 20.0, 30.0), P("", "13", 5.0, 10.0), P("L", "13", 40.0, 40.0), P("W", "7", 0.0, 58.0)]
    L += [P("L", "14", 95.0, 0.0), P("L", "15", 5.0, 5.0)]
    J = loci.placed(L, ["The floor of L12 was paved. L13 is a room.", "W7 is thick. L14 was empty. L12 again."], w)
    Q = {p["name"]: p for p in loci.pins(J, w)}
    assert set(Q) == {"L12", "L13", "W7"} and [q["src"] for q in Q["L12"]["says"]] == [1, 2]
    at = lambda y, x: (75 + 0.25 * (x - 50), 75 + 0.25 * (y - 50))
    assert np.allclose(Q["L12"]["at"], [at(40, 60)]) and np.allclose(Q["L13"]["at"], [at(25, 40), at(60, 70)])
    turned = loci.pins(J, w, 30.0)[0]["at"][0]
    assert np.isclose(np.hypot(*np.subtract(turned, 75)), np.hypot(*np.subtract(at(40, 60), 75)))
    assert not np.allclose(turned, at(40, 60)) and loci.pins(None, w) == [] == loci.placed([], ["L12"], w)


def test_the_test_of_the_numbers_counts_right_and_wrong_places():
    import loci_test as lt

    truth = [
        dict(text="L105", box=[100, 100, 140, 115]),
        dict(text="W12", box=[300, 50, 330, 65]),
        dict(text="W12", box=[300, 350, 330, 365]),
        dict(text="L200", box=[50, 50, 90, 65]),
    ]
    j = lambda n, *P: dict(name=n, at=[[x / 400, y / 400] for x, y in P])
    assert lt.judge(
        [j("L105", (120, 107)), j("W12", (315, 57), (200, 200)), j("W77", (70, 57))], truth, ["L105", "W12"], (400, 400)
    ) == dict(joined=4, right=2, possible=3, found=2)
    for lang in ("en", "he"):
        N = [f"L{i}" for i in range(100, 113)] + [f"W{i}" for i in range(20, 31)]
        t, on = lt.report(N, 3, lang)
        s = {k + n for k, n in loci.said(t)}
        assert len(on) == 12 and set(on) <= s and len(s) == 24 and len(s - set(N)) == 12  # כל מה שנכתב גם נקרא מהטקסט
    q = lt.summary([dict(right=9, joined=10, found=8, possible=10), dict(right=10, joined=10, found=7, possible=10)])
    assert q["right"]["share"] == 0.95 and q["right"]["low"] == 0.9 and q["criteria"] == {"N-1": True, "N-2": True}

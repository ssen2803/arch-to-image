import sys
from pathlib import Path
import numpy as np

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import report as r

T1 = (R / "reports/demo_farm_season1.txt").read_text(encoding="utf-8")
T2 = (R / "reports/demo_farm_season2.txt").read_text(encoding="utf-8")


def ans(**k):
    e = dict(
        building=dict(length_m=None, width_m=None, extent="unclear", quote=""),
        room_count=dict(value=None, quote=""),
        courts=[],
        rooms=[],
        columns=dict(count=None, quote=""),
        apse=dict(diameter_m=None, quote=""),
        features=[],
        periods=[],
        wall_width=dict(value_m=None, quote=""),
    )
    return {**e, **k}


def test_invented_quote_or_number_is_rejected():
    f, bad = r.verified(
        ans(
            rooms=[
                dict(length_m=9.0, width_m=9.0, location="", quote="a large room (5.0 × 7.0 m)"),
                dict(length_m=3.0, width_m=3.0, location="", quote="a tiny room (3 × 3 m)"),
            ]
        ),
        T1,
        1,
    )
    assert not f and bad == 2


def test_direction_comes_from_the_quote():
    f, _ = r.verified(
        ans(
            rooms=[
                dict(
                    length_m=4.0,
                    width_m=4.5,
                    location="SE",
                    quote="A second room (4.0 × 4.5 m), in the northwest of the building",
                )
            ]
        ),
        T1,
        1,
    )
    assert f[0]["loc"] == "NW" and f[0]["v"] == [4.5, 4.0]


def test_merge_and_rows():
    a, _ = r.verified(
        ans(
            courts=[
                dict(
                    length_m=6.0,
                    width_m=7.5,
                    location="",
                    quote="In the center of the building was a courtyard (6.0 × 7.5 m)",
                )
            ],
            building=dict(length_m=6.0, width_m=7.5, extent="exposed_part", quote="courtyard (6.0 × 7.5 m)"),
        ),
        T1,
        1,
    )
    b, _ = r.verified(
        ans(
            building=dict(length_m=16.0, width_m=20.0, extent="full", quote="The building measured 16 × 20 m"),
            room_count=dict(value=8, quote="included eight rooms"),
        ),
        T2,
        2,
    )
    U, clash = r.merge(a + b)
    F = r.rows(U)
    assert (
        tuple(F[0, :3]) == (r.SIZE, 20, 16)
        and tuple(F[1, :2]) == (r.ROOMS, 8)
        and tuple(F[2, :7]) == (r.COURT, 7.5, 6, 0, 0, 1, 1)
        and not clash
    )


def test_same_columns_as_the_model():
    sys.path.insert(0, str(R.parent / "06_layout_prior/src"))
    import facts2_data as D

    assert (r.SIZE, r.ROOMS, r.COURT, r.ROOM, r.APSE, r.COLS) == (
        D.SIZE,
        D.ROOMS,
        D.COURT,
        D.ROOM,
        D.APSE,
        D.COLS,
    ) and (r.AP, r.CO, r.RO, r.M, r.W) == (D.AP, D.CO, D.RO, D.M, D.W)


def test_direction_prefers_the_building_phrase():
    assert (
        r.direction("north of the courtyard a large room (5.0 × 7.0 m) was cleared, in the northeast of the building")
        == "NE"
        and r.direction("a room in the southwest corner of the building") == "SW"
        and r.direction("in the center of the building was a courtyard") == "center"
    )


def test_words_the_model_skipped():
    k = {f["name"]: f["quote"] for f in r.missed(T2, [dict(kind="feature", name="stairs")], 2)}
    assert "25 m west" in k["winepress"] and "stairs" not in k and not r.missed("No cistern was found.", [], 1)


def test_wrong_courtyard_side_is_seen():
    sys.path.insert(0, str(R.parent / "06_layout_prior/src"))
    import facts2_data as D, from_report as fr

    w = np.zeros((128, 128), bool)
    w[20:84, 20:84] = True
    w[23:50, 23:81] = False
    w[53:81, 23:81] = False
    full = np.zeros_like(w)
    full[20:84, 20:84] = True
    c = np.zeros_like(w)
    c[53:81, 23:81] = True
    t = (w, full, c)
    q = D.quant(D.facts(np.stack(t))[0])
    good = np.zeros_like(q)
    good[2] = q[2]
    good[2, 7] = 0
    bad = good.copy()
    bad[2, 3:5] = (0, -1)
    assert (
        tuple(q[2, 3:5]) == (0, 1)
        and fr.misfit(t, good, D) == 0
        and fr.misfit(t, bad, D) > 0.3
        and fr.check(t, good, D)[0]["ok"]
        and not fr.check(t, bad, D)[0]["ok"]
    )


def test_a_minute_chamber_is_found_where_the_report_puts_it():
    """באטלר כותב על חדרון זעיר מצפון לאפסיס. הוא קטן מ-3 מ"ר, ולכן לא נספר כחדר. חדר עם מידות עדיין צריך
    להתאים למידות."""
    sys.path.insert(0, str(R.parent / "06_layout_prior/src"))
    import facts2_data as D, from_report as fr

    w = np.zeros((128, 128), bool)
    w[30:90, 30:100] = True
    w[34:86, 34:96] = False
    w[34:41, 70:81] = True
    w[34:38, 72:79] = False
    w[38:41, 74:77] = False
    full = np.zeros_like(w)
    full[30:90, 30:100] = True
    t = (w, full, np.zeros_like(w))
    F = np.zeros((D.M, D.W), np.float32)
    F[D.RO] = [D.ROOM, 0, 0, 0, -1, 0, 1, 0]
    q = fr.nooks(t)
    assert len(q) == 1 and q[0][0] == (0, -1) and 1.5 <= q[0][1] <= 2
    a, b = fr.check(t, F, D, small=True)[0], fr.check(t, F, D)[0]
    assert a["ok"] and a["built"].startswith("צפון, חדרון") and not b["ok"]
    F[D.RO, 3:5] = 0, 1
    assert not fr.check(t, F, D, small=True)[0]["ok"]
    F[D.RO] = [D.ROOM, 4, 3, 0, -1, 1, 1, 0]
    assert not fr.check(t, F, D, small=True)[0]["ok"]
    w = w.copy()
    w[34:41, 70:81] = False
    assert fr.nooks((w, full, t[2])) == []


def test_the_largest_of_them_is_a_room():
    """המודל מצטט 'the largest of them (6.0 × 3.5 m)', בלי המילה חדר. המשפט אומר על מה מדובר. כשהוא מזכיר עוד
    דבר ברבים, העובדה נזרקת."""
    g = lambda text, quote, v: r.verified(
        ans(rooms=[dict(length_m=v[0], width_m=v[1], location="", quote=quote)]), text, 1
    )
    a = "There were three rooms in it, and the largest of them (6.0 × 3.5 m) is located on the western side."
    f, bad = g(
        "The house was of basalt. " + a, "the largest of them (6.0 × 3.5 m) is located on the western side", (6.0, 3.5)
    )
    assert (
        not bad
        and f[0]["v"] == [6, 3.5]
        and f[0]["loc"] == "W"
        and f[0]["quote"] == a
        and (lambda k: (k["n"], k["word"], k["loc"]))(r.told(f[0])) == (1, "", "W")
    )
    f, bad = g(
        "Four rooms were excavated around the courtyard. The largest (7.2 × 4.0 m) lies in the northeast.",
        "The largest (7.2 × 4.0 m) lies in the northeast",
        (7.2, 4.0),
    )
    assert not bad and f[0]["loc"] == "NE" and f[0]["quote"].startswith("The largest")
    for t, q, v in (
        (
            "Two cisterns were found beneath the floors, the larger of which measured 5 × 4 m.",
            "the larger of which measured 5 × 4 m",
            (5.0, 4.0),
        ),
        (
            "Three rooms and two cisterns were found. The largest (5 × 4 m) was plastered.",
            "The largest (5 × 4 m) was plastered",
            (5.0, 4.0),
        ),
        (
            "Three rooms were found. A wall was built. The largest (5 × 4 m) was plastered.",
            "The largest (5 × 4 m) was plastered",
            (5.0, 4.0),
        ),
        (
            "Three rooms were found. The largest cistern (5 × 4 m) was plastered.",
            "The largest cistern (5 × 4 m) was plastered",
            (5.0, 4.0),
        ),
        ("There were three rooms. The largest (6 × 4 m) was paved.", "The largest (6 × 5 m) was paved", (6.0, 5.0)),
    ):
        assert g(t, q, v) == ([], 1), t
    k = lambda q, v: r.told(dict(kind="room", v=v, quote=q, src=1))["n"]
    assert (
        k(a, [6, 3.5]) == 1
        and k("three rooms, each 3 × 3 m, on the north", [3, 3]) == 3
        and k("three rooms (3 × 3 m)", [3, 3]) == 3
        and k("three small rooms in a row, one of them with an oven", []) == 3
    )


def test_rooms_around_a_courtyard():
    """המודל דילג על החצר ב'חמישה חדרים סביב חצר', ועל מספר החדרים ב'חצר מרכזית וארבעה חדרים סביבה'. חצר של
    שכן, שלילה והשוואה לא נכנסות."""
    g = lambda t, F=(): [(f["kind"], f["v"]) for f in r.around(t, list(F), 1)]
    loc = lambda t: [(k["loc"], k["outside"]) for k in map(r.told, r.around(t, [], 1)) if k["kind"] == "court"]
    assert (
        g("It had five rooms around a courtyard.") == [("court", []), ("rooms", [5])]
        and g("The building consisted of a central courtyard and four rooms around it.")
        == [("court", []), ("rooms", [4])]
        and g("The courtyard was surrounded on three sides by 12 small rooms.") == [("court", []), ("rooms", [12])]
    )
    assert (
        g("It had five rooms around a courtyard.", [dict(kind="court"), dict(kind="rooms")]) == []
        and g("Rooms were built around the open paved courtyard.") == [("court", [])]
        and loc("A room on the north and a central courtyard were found.") == [("center", "")]
        and loc("In the north, three rooms were built around a courtyard.") == [("", "")]
    )
    for t in (
        "It connects, by a doorway in its north wall, with the court yard on the south side of the Masechos church.",
        "No rooms were found around the courtyard.",
        "A similar house, with six rooms around a courtyard, was excavated at Shivta.",
        "Five rooms were cleared.",
        "A wall was built around the two rooms.",
        "The rooms around the church were not dated.",
    ):
        assert g(t) == [], t


def test_a_residential_building_is_a_house():
    """כך מתורגם 'מבנה מגורים' מעברית."""
    assert [f["name"] for f in r.purpose("In the Negev, remains of a residential building were exposed.", 1)] == [
        "house"
    ] == [f["name"] for f in r.purpose("A dwelling was exposed.", 1)] and r.purpose(
        "A residential neighborhood was exposed.", 1
    ) == []


def test_rooms_told_in_words():
    assert (
        r.spoken("three small rooms in a row on the north of it") == (3, "small")
        and r.spoken("a long narrow room on the south") == (1, "narrow")
        and r.spoken("a large arched room, facing west") == (1, "large")
        and r.spoken("room 12 was paved") == (1, "")
    )
    assert (
        r.direction("a large arched room, facing west") == ""
        and r.direction("a room entered from the east") == ""
        and r.direction("a room whose west wall survived") == ""
        and r.direction("three small rooms in a row on the north of it") == "N"
        and r.direction("a hall in the northwest of the building") == "NW"
        and r.direction("the western room") == "W"
    )


def test_word_rooms_become_rows_with_marked_estimates():
    q = lambda t, k="room", **o: dict(kind=k, v=[], quote=t, src=1, **o)
    U, _ = r.merge(
        [
            q("three small rooms in a row on the north of it"),
            q("a long narrow room on the south"),
            dict(kind="rooms", v=[14.0], quote="It had fourteen rooms", src=1),
            q("the upper rooms were reached by two stairs", "feature", name="upper_story"),
        ]
    )
    F = r.rows(U, (16, 14))
    G = r.guessed(U, F)
    assert (
        (F[r.RO :, 0] > 0).sum() == 4
        and not F[r.RO :, 5].any()
        and F[1, 0] == 0
        and r.all_floors(U)
        and len(G) == 4
        and sorted(round(v[1], 1) for v in G.values()) == [2.3, 2.7, 2.7, 2.7]
    )


def test_court_beside_the_house_is_not_inside_it():
    assert (
        r.beside("it occupies the east side of a small court") == "W"
        and r.beside("the house stands on the northern side of the courtyard") == "S"
        and r.beside("a courtyard in the south of the building") == ""
        and r.beside("a room on the east side of the courtyard") == ""
    )
    c = lambda q: dict(kind="court", v=[], quote=q, src=1)
    assert (
        not r.rows(r.merge([c("It occupies the east side of a small court")])[0]).any()
        and r.rows(r.merge([c("In the center of the building was a courtyard")])[0])[2, 0] == r.COURT
    )


def test_fourteen_rooms_on_two_storeys_do_not_fill_one():
    t = "It had fourteen rooms. The upper rooms were reached by two stairs."
    f, bad = r.verified(ans(room_count=dict(value=14, quote="It had fourteen rooms")), t, 1)
    U, _ = r.merge(f + r.missed(t, f, 1))
    assert not bad and r.all_floors(U) and r.rows(U)[1, 0] == 0


def test_other_words_for_a_space_and_a_court_without_size():
    assert (
        r.spoken("on the west side of the court are two large compartments") == (2, "large")
        and r.spoken("a narrow passage and a vestibule at the west end of the row") == (1, "narrow")
        and r.spoken("a row of four very large arched rooms") == (4, "large")
    )
    c = lambda q, k="room": dict(kind=k, v=[], quote=q, src=1)
    U, _ = r.merge([c("The court is small", "court"), c("On the north are two large arched rooms")])
    F = r.rows(U)
    G = r.guessed(U, F)
    assert G[2] == (9.5, 7.2) and set(G) == {2, r.RO, r.RO + 1}


def test_feature_needs_its_own_word():
    t = "It has a flat roof serving as a terrace. Fragments of roof tiles lay on the floor."
    f, bad = r.verified(
        ans(features=[dict(kind="roof_tiles", where="", quote="a flat roof serving as a terrace")]), t, 1
    )
    assert not f and bad == 1
    f, bad = r.verified(
        ans(features=[dict(kind="roof_tiles", where="", quote="Fragments of roof tiles lay on the floor")]), t, 1
    )
    assert len(f) == 1 and bad == 0


def test_answer_that_is_cut_is_read_in_two_halves():
    import json

    none = dict(quote="", length_m=None, width_m=None, extent="unknown")
    base = lambda **k: dict(
        building=none,
        room_count=dict(quote="", value=None),
        courts=[],
        rooms=[],
        columns=dict(quote="", count=None),
        apse=dict(quote="", diameter_m=None),
        features=[],
        periods=[],
        wall_width=dict(quote="", value_m=None),
        **k,
    )
    a = "The hall (4 x 8 m) lies in the north of the building and was paved with basalt, and its walls were well preserved on all sides. "
    b = "A small room (2 x 3 m) lies in the south of the building and was paved with basalt, and its walls were badly preserved. "
    seen, more = [], []

    def chat(model, m, *k, **o):
        t = m[1]["content"]
        seen.append(t)
        more.append(o.get("temperature", 0))
        if t == a + b:
            return dict(message=dict(content='{"rooms": [{"quote": "The hall'))
        d = base()
        d["rooms"] = [
            dict(
                quote="The hall (4 x 8 m)" if "hall" in t else "A small room (2 x 3 m)",
                length_m=8 if "hall" in t else 3,
                width_m=4 if "hall" in t else 2,
            )
        ]
        return dict(message=dict(content=json.dumps(d)))

    o = r.ask(a + b, "x", chat)
    assert (
        seen[:3] == [a + b] * 3
        and len(seen) == 5
        and "".join(seen[3:]) == a + b
        and more[0] == 0 < min(more[1:3])
        and more[3:] == [0, 0]
    )
    F, bad = r.verified(o, a + b, 1)
    assert [f["v"] for f in F] == [[8.0, 4.0], [3.0, 2.0]] and bad == 0


def test_an_answer_that_repeats_itself_is_stopped():
    """הטקסט על סנטה אנה (30.12): המודל כתב את אותו מגדל עד סוף המקום, שלוש דקות בכל פעם."""
    e = '    {\n      "kind": "tower",\n      "where": "outside",\n      "quote": "A small turret stands at the corner."\n    },\n'
    f = e.replace("tower", "stairs")
    start = '{\n  "features": [\n'
    assert (
        r.stuck(start + e * 6)
        and r.stuck(start + (e + f) * 6 + '    {\n      "ki')
        and not r.stuck(start + e * 5)
        and not r.stuck(start + (e + f) * 3 + f)
        and r.stuck(start + e + "a wall " * 80)
        and r.stuck(start + e * 3 + " " * 61)
        and not r.stuck(start + e * 3 + " " * 12)
    )


def test_the_answer_is_read_while_it_is_written(monkeypatch):
    import io, json, urllib.error, extract_layout_local as x

    sent = []

    class Answer:
        def __init__(self, lines):
            self.lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *a):
            sent.append("closed")

        def __iter__(self):
            return iter(self.lines)

        def read(self):
            return b'{"message": {"content": "whole"}}'

    line = lambda t, **k: json.dumps(dict(message=dict(content=t), **k)).encode()
    body = lambda: json.loads(sent[0].data)

    def serve(*lines):
        sent.clear()
        monkeypatch.setattr(x.urllib.request, "urlopen", lambda req, timeout: sent.append(req) or Answer(lines))

    serve(line("a" * 60), line("b" * 60), line("", done=True, done_reason="stop", eval_count=7))
    o = x.chat("m", [], {}, 1, 1, 1, stop=lambda s: False)
    assert (
        o["message"]["content"] == "a" * 60 + "b" * 60
        and o["done_reason"] == "stop"
        and o["eval_count"] == 7
        and body()["stream"]
        and body()["options"]["temperature"] == 0
    )
    serve(*[line("a" * 60)] * 9)
    o = x.chat("m", [], {}, 1, 1, 1, stop=lambda s: len(s) > 200, temperature=0.3, seed=2)
    assert (
        o["done_reason"] == "stuck"
        and 200 < len(o["message"]["content"]) < 540
        and sent[-1] == "closed"
        and body()["options"]["temperature"] == 0.3
        and body()["options"]["seed"] == 2
    )
    serve()
    assert x.chat("m", [], {}, 1, 1, 1)["message"]["content"] == "whole" and not body()["stream"]
    serve(json.dumps(dict(error="no memory")).encode())
    with __import__("pytest").raises(OSError):
        x.chat("m", [], {}, 1, 1, 1, stop=lambda s: False)
    # השרת מפסיק מודל שחוזר על אותה אות. זה לא נפילה: מה שנכתב נשאר, ומי ששאל שואל שוב או מחלק את הטקסט
    said = "prediction aborted, token repeat limit reached"
    serve(line("a" * 60), json.dumps(dict(error=said)).encode())
    o = x.chat("m", [], {}, 1, 1, 1, stop=lambda s: False)
    assert o["done_reason"] == "stuck" and o["message"]["content"] == "a" * 60 and sent[-1] == "closed"

    def refuse(text):
        def open_(req, timeout):
            raise urllib.error.HTTPError(
                "http://localhost", 500, "error", {}, io.BytesIO(json.dumps(dict(error=text)).encode())
            )

        monkeypatch.setattr(x.urllib.request, "urlopen", open_)

    refuse(said)
    o = x.chat("m", [], {}, 1, 1, 1)
    assert o["done_reason"] == "stuck" and o["message"]["content"] == ""
    refuse("no memory")
    with __import__("pytest").raises(OSError):
        x.chat("m", [], {}, 1, 1, 1)


def test_pools_with_a_side_and_a_size():
    say = lambda q: [(p["side"], p["size"], p["far"], p["court"]) for p in r.pools(q)]
    assert say(
        "Two rock-cut pools lay beside the court: the northern pool, about 53 x 40 m, north of it, and the southern pool, about 47 x 52 m, south of it."
    ) == [("north", (53.0, 40.0), None, True), ("south", (52.0, 47.0), None, True)]
    assert say("North of the church was a pool, 53 x 40 m, and south of it another pool, 47 x 52 m.") == [
        ("north", (53.0, 40.0), None, False),
        ("south", (52.0, 47.0), None, False),
    ] and say("Two pools, each 10 x 10 m, lie north and south of the court.") == [
        ("north", (10.0, 10.0), None, True),
        ("south", (10.0, 10.0), None, True),
    ]
    assert (
        say("A rock-cut pool (12 × 8 m) was found c. 15 m west of the building.")
        == [("west", (12.0, 8.0), 15.0, False)]
        and say("The pool is 6 m long and 4 m wide and lies 5 m to the east of the building.")
        == [("east", (6.0, 4.0), 5.0, False)]
        and say("A 12 x 8 m plastered pool was cut in the rock 20 m south of the villa.")
        == [("south", (12.0, 8.0), 20.0, False)]
        and say("A reservoir measuring 30 x 20 m lies to the south-east of the large fort.")
        == [("southeast", (30.0, 20.0), None, False)]
    )
    for q in (
        "West of the church was a court, 17.5 x 19 m, carried on high piers above the pools",
        "The church (22 x 18 m) stands north of the pool (10 x 5 m).",
        "Two pools lie north and south of the church, 10 x 5 m.",
        "A collecting pool, 2 x 2 m, lies west of the building.",
        "No pool, 12 x 8 m, lies north of the house.",
        "On the west side of the court is a pool, 3 x 2 m.",
        "A pool was found in the room (4 x 3 m) north of the building.",
        "A court, 8 x 6 m, lies north of the house.",
    ):
        assert say(q) == [], q


def test_the_sentence_that_places_the_pools_is_the_one_that_is_kept():
    title, where = (
        "A church above the Sheep Pools of Bethesda was exposed.",
        "The northern pool, 53 x 40 m, lies north of the church, and the southern pool, 47 x 52 m, south of the church.",
    )
    t = f"{title} {where} The pools were 7 m deep."
    mine = [dict(kind="feature", v=[], quote=title, src=1, name="pool", where="")]
    pool = lambda F: [f["quote"] for f in r.merge(F)[0] if f["kind"] == "feature" and f["name"] == "pool"]
    assert (
        pool(mine + r.missed(t, mine, 1)) == [where] == pool(r.missed(t, [], 1))
        and pool(mine + r.missed(title, mine, 1)) == [title]
        and pool([dict(mine[0], quote=where)] + r.missed(t, [dict(mine[0], quote=where)], 1)) == [where]
    )
    a, b = (
        dict(mine[0], quote="A pool, 5 x 4 m, lies north of the house."),
        dict(mine[0], quote="A pool, 6 x 4 m, lies east of the house.", src=2),
    )
    assert pool([a, b]) == [a["quote"]]  # שני דו"חות: הראשון שאומר איפה הבריכה


def test_a_short_word_does_not_end_a_sentence():
    assert r.sentences(
        "The church of St. Anne, Jerusalem. The walls (cf. Fig. 3) stand 2.5 m high. Built ca. AD 500 on Mt. Zion. The last. A floor."
    ) == [
        "The church of St. Anne, Jerusalem.",
        "The walls (cf. Fig. 3) stand 2.5 m high.",
        "Built ca. AD 500 on Mt. Zion.",
        "The last.",
        "A floor.",
    ]


def test_wall_material_is_read_from_sentences_about_building_only():
    t = "The walls (W10, W12) were built of large basalt fieldstones. A limestone bowl was found near W12. The building was founded on the limestone bedrock. W14 was constructed of two rows of basalt stones."
    q = r.stone(t, 1)
    assert len(q) == 1 and q[0]["name"] == "basalt" and q[0]["n"] == 2 and q[0]["quote"] in t
    assert (
        r.stone("The superstructure was of mud bricks, set on a fieldstone foundation.", 1)[0]["name"] == "mudbrick"
        and not r.stone("A basalt bowl and a chalk vessel lay beside the wall.", 1)
        and not r.stone("The wall was built on the chalk bedrock.", 1)
    )
    U, clash = r.merge(r.stone("The wall was built of limestone.", 1) + r.stone(t, 2))
    assert [f["name"] for f in U] == ["basalt"] and not clash and not r.rows(U)[:, 0].any()


def test_a_court_beside_the_house():
    c = lambda o: dict(kind="court", v=[], quote="x", outside=o)
    assert (
        r.yard([c("W")]) == "W"
        and r.yard([c("W"), c("")]) == ""
        and r.yard([]) == ""
        and r.yard([dict(kind="court", v=[], quote="x")]) == ""
    )


def test_a_long_report_is_read_in_parts_and_nothing_is_cut():
    """החלון של המודל קטן מדו"ח ארוך, והחלק שלא נכנס היה נעלם בלי הודעה. מידות של המבנה כולו גוברות גם כשהן
    כתובות בחלק האחרון."""
    import json

    fill = "The fill above the floor contained sherds and stones. " * 700
    early = "The exposed part of the building measures 9.0 x 6.0 m. "
    late = "The building measures 18.0 x 14.0 m. A room (4.0 x 3.0 m) was found. "
    seen = []

    def chat(model, M, *a, **k):
        t = M[1]["content"]
        seen.append(t)
        o = {q: [] for q in ("courts", "rooms", "features", "periods")} | dict(
            building=dict(length_m=None, width_m=None, extent="unclear", quote=""),
            room_count=dict(value=None, quote=""),
            columns=dict(count=None, quote=""),
            apse=dict(diameter_m=None, quote=""),
            wall_width=dict(value_m=None, quote=""),
        )
        if "9.0 x 6.0" in t:
            o["building"] = dict(
                length_m=9.0,
                width_m=6.0,
                extent="exposed_part",
                quote="The exposed part of the building measures 9.0 x 6.0 m",
            )
        if "18.0 x 14.0" in t:
            o["building"] = dict(
                length_m=18.0, width_m=14.0, extent="full", quote="The building measures 18.0 x 14.0 m"
            )
        if "4.0 x 3.0" in t:
            o["rooms"] = [dict(length_m=4.0, width_m=3.0, location="", quote="A room (4.0 x 3.0 m)")]
        return dict(message=dict(content=json.dumps(o)))

    text = early + fill + late
    assert r.weight(text) > r.WINDOW
    d = r.ask(text, "x", chat)
    assert "".join(seen) == text and max(map(r.weight, seen)) <= r.WINDOW and len(seen) == 2
    assert (
        d["building"]["extent"] == "full"
        and d["building"]["length_m"] == 18.0
        and [q["length_m"] for q in d["rooms"]] == [4.0]
    )
    assert (
        r.join(dict(building=dict(quote="a", extent="full")), dict(building=dict(quote="b", extent="full")))[
            "building"
        ]["quote"]
        == "a"
    )


def test_a_table_takes_more_room_than_a_text_of_the_same_length():
    """נמדד במודל עצמו על טקסטים שהומצאו: 354 טוקנים לטקסט רגיל, 825 לטקסט עם מידות, 1,775 לטבלה. ההערכה לא
    נמוכה מהם, כי מה שנחתך נעלם בלי הודעה."""
    import long_test as t

    prose = " ".join(t.FILL)[:2000]
    loci = " ".join(
        f"Wall W{100 + i} (0.{60 + i % 9} m wide, {i % 9 + 1}.{i % 7}5 m long, preserved to a height of 0.{i % 9}5 m) bounded the room on the {('north', 'south', 'east', 'west')[i % 4]}; its floor (L{200 + i}) lay at {90 + i % 9}.{10 + i % 80} m asl."
        for i in range(14)
    )[:2000]
    table = "\n".join(
        f"{i}\tBowl\tL{130 + i}\tB{1040 + 3 * i}/{i % 9}\t{i % 5 + 2}.5YR {i % 4 + 4}/{i % 6 + 2}\t{i % 40 + 8}.{i % 9}"
        for i in range(60)
    )[:2000]
    assert all(k <= r.weight(s) <= 1.25 * k for s, k in ((prose, 354), (loci, 825), (table, 1775)))


def test_the_long_texts_of_the_check_keep_the_report_and_add_no_facts():
    """long_test.py: כל משפט של הדו"ח נשאר, לפי הסדר, והטקסט הממולא לא מוסיף עובדות בחוקים שקוראים בלי מודל שפה."""
    import long_test as t

    L = t.longer(T1, 0)
    S = r.sentences(T1.strip())
    at = [L.index(s) for s in S]
    assert at == sorted(at) and abs(len(L) - t.SIZE) < 300 and at[len(S) // 3] > 0.4 * len(L) and at[-1] > 0.9 * len(L)
    fill = " ".join(t.FILL)
    assert not r.missed(fill, [], 1) and not any(
        w in fill.lower() for w in ("room", "court", "wall", "floor", "building", "period", "century")
    )
    a = [dict(kind="room", v=[4.0, 3.0]), dict(kind="period", v=[], name="Byzantine")]
    assert t.compare(a, a + [dict(kind="feature", v=[], name="oven")]) == dict(facts=2, found=2, extra=1)


def test_a_gate_or_a_street_is_the_building_only_when_the_text_is_about_it():
    use = lambda t: next((f["name"] for f in r.purpose(t, 1)), None)
    assert (
        use("The Northern Gate of the city. The gate was built in the Roman period. It had three passages.") == "gate"
        and use("A section of the Cardo. The street is 22.5 m wide.") == "street"
    )
    assert (
        use("The house stood beside a street. The house had a gate. The gate was 2 m wide. The street was paved.")
        == "house"
        and use("A wall was found. It was 2 m wide. Later the gate was blocked. The gate was narrow.") is None
        and use("Remains near the gate. A room was found. A jar was found.") is None
    )


def test_heights_belong_to_what_the_text_says_is_high():
    say = lambda t: [(f["name"], f["v"]) for f in r.tall(t, 1)]
    assert (
        say("The eastern tower is preserved to a height of 12 m, the western tower to a height of 11 m.")
        == [("tower", [12.0]), ("tower", [11.0])]
        and say("The central arch is 5.20 m wide and 6.25 m high.") == [("arch", [5.2, 6.25])]
        and say("The gate is 18.94 m long and 2.8 m thick.") == []
        and say("The gate stands about 9 m high.") == [("gate", [9.0])]
    )
    assert say("The tower is 3 km from the site and 12 m high.") == [] and say("The wall is 4 m high.") == []


def test_a_paved_square_is_not_a_square_room():
    f = r.square
    assert (
        f("South of the gate lay a large paved square, with one tall column in its middle.")
        == dict(side="south", size=None, column=True)
        and f("A large square, paved with slabs, lay in front of the gate.") == dict(side=None, size=None, column=False)
        and f("A paved square, 30 x 20 m, lay east of the gate.")["size"] == (30.0, 20.0)
    )
    assert (
        f("A square room was paved with mosaics.") is None
        and f("A square tower stood there.") is None
        and f("No paved square was found.") is None
    )


def test_heights_and_squares_are_read_only_for_gates_and_streets():
    kinds = lambda t: {(f["kind"], f.get("name")) for f in r.missed(t, [], 1)}
    assert not {("height", "tower"), ("feature", "square")} & kinds(
        "The house had a tower 6 m high. South of the gate lay a paved square. The house was large."
    )
    assert {("height", "arch"), ("feature", "square"), ("use", "gate")} <= kinds(
        "The gate was built by the Romans. The gate has one arch. The arch is 6 m high. South of the gate lay a paved square."
    )

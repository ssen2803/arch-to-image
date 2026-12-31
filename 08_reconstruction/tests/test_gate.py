"""שער, קשת מונומנטלית ורחוב עמודים (gate.py), ומה שהדו"ח אומר עליהם."""

import sys
from pathlib import Path
import numpy as np, pytest

sys.path[:0] = [str(Path(__file__).parents[1] / d) for d in ("src", "app")]
import gate, labels, scene as sc

C = sc.CELL


def arch(turned=False, posts=True, towers=False):
    """שלושה מעברים, 2, 5 ו-2 מ', בין ארבעה גושים של 3 מ' ובעומק 3 מ'. עמודים מדרום."""
    w = np.zeros((80, 160), bool)
    x = 20
    at = []
    for wide in (2, 5, 2, 0):
        w[30:42, x : x + 12] = True
        at.append(x + 6)
        x += 12 + 4 * wide
    if posts:
        for v in at:
            w[48:52, v - 2 : v + 2] = True
    if towers:
        w[14:42, 2:20] = True
        w[18:38, 6:16] = False
        w[14:42, x : x + 18] = True
        w[18:38, x + 4 : x + 14] = False
    return w.T if turned else w


def solid(S, x, y, z):
    j, i = int(y / S.res), int(x / S.res)
    return bool(((S.mat[:, j, i] > 0) & (S.lo[:, j, i] < z) & (S.hi[:, j, i] > z)).any())


@pytest.mark.parametrize("turned", [False, True])
def test_the_passages_of_a_gate_are_found_in_the_plan(turned):
    q = gate.parts(arch(turned))
    assert (
        q["turned"] == turned
        and [round(v["w"], 1) for v in sorted(q["lanes"], key=lambda v: v["at"])] == [2, 5, 2]
        and not q["rooms"]
        and not q["tower"].any()
    )
    assert gate.posts(arch(turned)).sum() == 4 * 16


def test_towers_are_the_blocks_that_stand_out_and_their_rooms_are_not_passages():
    q = gate.parts(arch(posts=False, towers=True))
    assert len(q["lanes"]) == 3 and len(q["rooms"]) == 2 and q["tower"].any() and not q["tower"][60:80].any()


def test_a_house_is_not_a_gate():
    w = np.zeros((80, 80), bool)
    w[10:70, 10:70] = True
    w[13:67, 13:67] = False
    w[40:43, 13:67] = True
    w[40:43, 30:34] = False
    w[67:70, 38:42] = False
    assert gate.parts(w) is None


def test_heights_come_from_the_text_and_a_ruin_does_not_make_the_gate_lower():
    q = gate.parts(arch(towers=True))
    T = [dict(name="arch", v=[5.0, 6.2]), dict(name="tower", v=[4.0])]
    top, mid, far = gate.heights(q, T)
    wide = max(zip(top, q["lanes"]), key=lambda t: t[1]["w"])[0]
    assert (
        wide == (6.2, sc.TEXT)
        and all(s == sc.RULE for (_, s), v in zip(top, q["lanes"]) if v["w"] < 3)
        and mid[0] == pytest.approx(9.2)
        and far == (pytest.approx(11.2), sc.RULE)
    )
    assert gate.heights(q, [dict(name="tower", v=[14.0])])[2] == (14.0, sc.TEXT)


@pytest.mark.parametrize("turned", [False, True])
def test_one_walks_through_the_gate_under_an_arch(turned):
    w = arch(turned)
    S = sc.Scene(60, 60, 0.125, 8)
    q = gate.parts(w)
    info = gate.gate(S, q, 5, 5, np.zeros_like(w), [dict(name="arch", v=[5.0, 6.2])])
    v = max(q["lanes"], key=lambda v: v["w"])
    a, b = 5 + v["at"] * C, 5 + 36 * C
    at = (b, a) if turned else (a, b)
    # פתוח עד ראש הקשת, ומעליה קיר
    assert not solid(S, *at, 1.0) and not solid(S, *at, 6.0) and solid(S, *at, 6.6) and solid(S, *at, info["top"] - 0.5)
    side = (at[0], at[1] + 2.3) if turned else (at[0] + 2.3, at[1])
    assert not solid(S, *side, 2.0) and solid(S, *side, 5.9)  # הקשת נמוכה יותר ליד הקיר
    assert (
        info["peak"] > 9
        and info["columns"] == 4
        and [v["text"] for v in info["lanes"]].count(True) == 1
        and info["tower"] is None
    )
    for p in info["mouths"][0]:
        assert not solid(S, *p, 1.0)


def test_the_sill_of_a_niche_is_a_rule_and_not_a_proposal_of_the_network():
    w = arch(posts=False)
    w[30:32, 24:26] = False
    q = gate.parts(w)
    assert len(q["niches"]) == 1
    S = sc.Scene(150, 150, 0.125, 8)
    gate.gate(S, q, 55.0, 55.0, w)
    m = S.mat > 0
    assert not (m & (S.src == sc.MODEL)).any() and (m & (S.src == sc.EXC)).any()


def test_the_front_is_where_the_square_the_columns_or_the_towers_are():
    q, t, bare = gate.parts(arch()), gate.parts(arch(posts=False, towers=True)), gate.parts(arch(posts=False))
    assert gate.facing(q) == 180 and gate.facing(t) == 0 and gate.facing(bare) == 180 and gate.facing(q, (0, -1)) == 0
    assert gate.facing(gate.parts(arch(True))) == 90 and gate.facing(gate.parts(arch(True)), (-1, 0)) == 270


def street(turned=False):
    """שתי שורות של שבעה עמודים, ומאחורי כל אחת קיר."""
    w = np.zeros((140, 120), bool)
    w[10:130, 10:13] = w[10:130, 100:103] = True
    for y in range(14, 130, 18):
        w[y : y + 3, 30:33] = w[y : y + 3, 80:83] = True
    return w.T if turned else w


@pytest.mark.parametrize("turned", [False, True])
def test_the_walks_of_a_street_lie_between_the_columns_and_the_shops(turned):
    W, M, along = gate.walks(street(turned))
    W, M = (W.T, M.T) if turned else (W, M)
    assert (
        along != turned
        and W[60, 14:30].all()
        and W[60, 84:99].all()
        and not W[60, 40:75].any()
        and M[60, 34:79].all()
        and not (W & M).any()
    )


def test_a_courtyard_with_two_columns_is_not_a_street():
    w = np.zeros((80, 80), bool)
    w[10:70, 10:13] = w[10:70, 60:63] = True
    w[30:33, 30:33] = w[50:53, 30:33] = True
    assert gate.walks(w) is None


def test_the_road_goes_on_to_the_edges_of_the_scene():
    S = sc.Scene(60, 60, 0.125, 4)
    m = gate.road(S, gate.walks(street()), 10.0, 10.0)
    y, x = np.where(m)
    assert y.min() == 0 and y.max() == S.n[0] - 1 and np.ptp(x) * S.res == pytest.approx(47 * C, abs=0.6)


SAY = dict(
    gate="The Northern Gate of the city. The gate was built in the Roman period. It had three arched passages. The central arch is 5.0 m wide and 6.2 m high. South of the gate lay a large paved square, with one tall column in its middle.",
    street="A section of the Cardo. The street is 22 m wide. Two rows of columns separated the open street from the walks.",
)


def scene_of(kind, w, more=()):
    from from_report import build
    from report import merge, skipped
    import straight as st

    U = merge([*skipped(SAY[kind], [], 1), *more])[0]
    t = np.pad(w, ((0, 200 - w.shape[0]), (0, 200 - w.shape[1])))
    return build((t, st.area(t), np.zeros_like(t)), U, C=np.stack([t, t]), crisp=True, use=dict(name=kind)), U


def test_a_gate_is_built_from_the_plan_and_the_text_with_its_square_and_its_road():
    (S, info), _ = scene_of("gate", arch())
    f = next(f for f in info["features"] if f["name"] == "square")
    x0, y0, x1, y1 = f["pools"][0]
    c = np.s_[int((y0 + 2) / S.res) : int((y1 - 2) / S.res), int((x0 + 2) / S.res) : int((x1 - 2) / S.res)]
    assert (
        len(info["lanes"]) == 3
        and info["front"] == 180
        and f["placed"]
        and "גובה העמוד" in f["assumed"]
        and (S.gm[c] == sc.COURT).mean() > 0.95
        and solid(S, (x0 + x1) / 2, (y0 + y1) / 2, 9.0)
    )
    a, b = S.foot["ways"]
    assert {a[1][1], b[1][1]} == {0.0, 150.0} and S.gm[
        4, int(b[1][0] / S.res)
    ] == sc.PATH  # הדרך מגיעה אל קצה הסצנה בצד שמאחורי השער


def test_towers_that_were_built_are_marked_as_built():
    """שער שכם: בטבלה של העמוד היה כתוב שהמגדלים לא נבנו."""
    said = [dict(kind="feature", name="tower", v=[], quote="between two towers", src=1, by="word")]
    got = {
        t: next(f for f in scene_of("gate", arch(towers=t), said)[0][1]["features"] if f["name"] == "tower")
        for t in (True, False)
    }
    assert got[True]["placed"] and got[True]["assumed"] == ["הגובה"] and not got[False]["placed"]


def test_a_street_has_roofed_walks_and_goes_on():
    w = street()
    w[40:43, 100:118] = w[70:73, 100:118] = w[40:73, 115:118] = True
    w[44:69, 100:103] = False
    (S, info), _ = scene_of("street", w)
    o = 75 - 200 * 0.125
    at = lambda i, j, z: solid(S, o + j * C, o + i * C, z)
    assert (
        info["street"]
        and info["columns"] == 14
        and not S.foot["gates"]
        and at(60, 22, info["top"] - 0.1)
        and not at(60, 22, 2.0)
        and not at(60, 55, info["top"] - 0.1)
        and info["top"] > 5
        and at(56, 109, info["top"] - 0.1)
        and not at(56, 109, 2.0)
    )  # גם חנות בלי קיר קדמי
    x = int((o + 55 * C) / S.res)
    assert (S.gm[:, x] == sc.COURT).mean() > 0.95 and not (S.mat[:, :, x] > 0).any(0)[
        : int((o - 1) / S.res)
    ].any()  # הרחוב מרוצף עד הקצה, ושום דבר לא עומד עליו


def test_a_kind_that_does_not_fit_the_plan_is_built_like_a_house():
    w = np.zeros((80, 80), bool)
    w[10:70, 10:70] = True
    w[13:67, 13:67] = False
    w[67:70, 38:42] = False
    (S, info), _ = scene_of("gate", w)
    assert info.get("lanes") is None and info["rooms"] == 1 and info["peak"] < 4


def test_the_ground_is_level_under_courts_and_squares(monkeypatch):
    import terrain
    from from_report import build
    from report import merge, skipped
    import straight as st

    got = []
    monkeypatch.setattr(terrain, "near", lambda place, size, built, **k: got.append(built) or None)
    w = np.pad(arch(), ((0, 120), (0, 40)))
    build(
        (w, st.area(w), np.zeros_like(w)),
        merge(skipped(SAY["gate"], [], 1))[0],
        use=dict(name="gate"),
        place=(31.78, 35.23),
    )
    m = got[0]
    k = m.shape[0] / 150
    assert m[int((50 + 60 * C) * k), int((50 + 60 * C) * k)]  # מדרום לשער, בכיכר


def test_a_row_of_columns_in_a_court_carries_a_roof():
    """כנסיית הקבר: שורות העמודים בחצר הגדולה עמדו לבדן, כמו גדמים."""
    w = np.zeros((90, 140), bool)
    w[5:8, 5:135] = w[82:85, 5:135] = w[5:85, 5:8] = w[5:85, 132:135] = True
    for x in range(16, 128, 12):
        w[22:25, x : x + 3] = True
    import straight as st

    court = st.area(w) & ~w
    m, row = gate.porticoes(w, court)
    assert (
        m[15, 60]
        and not m[50, 60]
        and row[23, 24]
        and not row[15, 24]
        and not (m & w).any()
        and not gate.porticoes(w, np.zeros_like(w))[0].any()
    )
    w[22:25, 40:128] = False
    assert not gate.porticoes(w, court)[0].any()  # שלושה עמודים הם לא שורה


def test_the_corners_of_a_court_with_columns_on_all_sides_are_roofed():
    """הכניסה לכנסיית הקבר: סביב החצר נשארו ארבעה בורות פתוחים, אחד בכל פינה."""
    import straight as st

    w = np.zeros((120, 120), bool)
    w[5:115, 5:8] = w[5:115, 112:115] = w[5:8, 5:115] = w[112:115, 5:115] = True
    for k in range(26, 96, 11):
        w[k : k + 3, 26:29] = w[k : k + 3, 92:95] = w[26:29, k : k + 3] = w[92:95, k : k + 3] = True
    m, row = gate.porticoes(w, st.area(w) & ~w)
    assert (
        all(m[y, x] for y in (12, 108) for x in (12, 108))
        and m[12, 60]
        and m[60, 108]
        and not m[60, 60]
        and not (m & w).any()
        and not row[12, 12]
    )
    w[56:66, 112:115] = False
    m = gate.porticoes(w, st.area(w) & ~w)[0]
    assert m[60, 113] and not m[60, 60]  # גם מעל הפתח שבקיר יש גג


def test_a_street_front_seven_metres_deep_is_roofed():
    w = np.zeros((90, 140), bool)
    w[20:24, 10:130] = True
    for x in range(16, 128, 14):
        w[53:56, x : x + 3] = True  # 29 תאים, 7.25 מ'
    m = gate.porticoes(w, ~w)[0]
    assert m[40, 60] and not m[70, 60] and not m[10, 60]


@pytest.fixture
def colours():
    """הצבעים והמרקם של הרינדור הם משותפים לכל הבדיקות, ולכן הם חוזרים בסוף למה שהיו."""
    import render3d as rd

    keep = rd.COL.clone()
    yield rd
    rd.COL[:] = keep
    rd.LEAD[0], rd.PAVED[0], rd.ROUGH[0] = False, False, 1.0


PAVED = "The street and the walks were paved with large limestone slabs."


def test_paving_is_read_only_where_the_report_says_stone_slabs():
    import report as rp

    got = lambda t, kind="street": [f["quote"] for f in rp.missed(SAY[kind] + " " + t, [], 1) if f["kind"] == "paving"]
    assert (
        got(PAVED) == [PAVED]
        and got("") == []
        and got("", "gate") == ["South of the gate lay a large paved square, with one tall column in its middle."]
    )
    for t in (
        "The street was paved with pebbles.",
        "The street was not paved.",
        "The street was paved with beaten earth.",
        "At a site 3 km away the street was paved with slabs.",
        "The room was paved with stone slabs.",
    ):
        assert got(t) == [], t
    assert not [
        f
        for f in rp.missed(
            "A house of the Byzantine period. A paved street passed by the house. The house has four rooms.", [], 1
        )
        if f["kind"] == "paving"
    ]  # בבית הרחוב הוא לא חלק מהמבנה
    f = rp.paving(PAVED, 1)[0]
    assert (
        rp.merge([f, dict(f, src=2)])[0] == [f]
        and labels.fact(f) == "ריצוף · לוחות אבן"
        and "הריצוף באבן כתוב"
        in " ".join(labels.notes(dict(how="plan", whole=True, dug_m2=100, use="street", street=True, paved=True)))
    )


def test_a_paved_street_shows_slabs_in_the_picture_and_in_the_browser(colours, tmp_path):
    import mesh, period, report as rp
    from paint_period import words
    from paint_view import content

    (S, info), _ = scene_of("street", street())
    s = period.sheets()["byzantine_judea"]
    got = []
    use = dict(name="street")
    for q in (s, period.told(s, rp.paving(PAVED, 1))):
        colours.look_of(q)
        o = colours.Render(S).shoot((75.0, 95.0, 40.0), (75.0, 75.0, 0.0), 30, (300, 200), 1)
        m = (o["mat"] == sc.COURT) & o["lit"]
        j = np.abs(np.diff(o["rgb"].astype(float).mean(-1), axis=0))
        got.append((m.sum(), j[m[1:] & m[:-1]].mean()))
        Q = sc.Scene(6.0, 6.0, 0.125, 3)
        Q.add(np.ones((8, 8), bool), 0.0, 3.0, sc.WALL, sc.EXC, (20, 20))
        mesh.save(Q, tmp_path / "m.bin")
        assert mesh.unpack((tmp_path / "m.bin").read_bytes())[0].get("paved", False) == ("paved" in q)
        t = content(*words(q, info, use, "front", False)[0])
        m = np.full((100, 100), sc.WALL)
        assert "paved" not in t(m)
        m[50:] = sc.COURT
        assert ("paved with large stone slabs" in t(m)) == ("paved" in q) and ("courtyard" in t(m)) != ("paved" in q)
    assert got[0][0] > 3000 and got[1][1] > 3 * got[0][1]  # מישקים: הבהירות קופצת בין פיקסל לשכן שלו


def test_people_walk_in_the_street_and_not_in_the_picture_of_what_was_found():
    import from_report as fr

    w = street()
    t = np.pad(w, ((0, 60), (0, 80)))
    (S, _), U = scene_of("street", w)
    o = 75 - 200 * 0.125
    people = [m for m in S.marks if m[0] == "person"]
    road = [m for m in people if o + 34 * C < m[1] < o + 79 * C]
    assert len(road) >= 4 and all(
        S.foot["road"][int(m[2] / S.res), int(m[1] / S.res)] and o - 15 < m[2] < o + 140 * C + 15 for m in road
    )
    import straight as st

    Q, _ = fr.build(
        (t, st.area(t), np.zeros_like(t)),
        U,
        C=np.stack([t, t]),
        crisp=True,
        use=dict(name="street"),
        bare=True,
        foot=S.foot,
    )
    assert not [m for m in Q.marks if m[0] == "person" and S.foot["road"][int(m[2] / S.res), int(m[1] / S.res)]]


@pytest.mark.parametrize("turned", [False, True])
def test_a_street_is_seen_along_its_length(turned):
    import from_report as fr

    (S, info), _ = scene_of("street", street(turned))
    o = 75 - 200 * 0.125
    w = np.pad(street(turned), ((0, 80 - 20 * (not turned)), (0, 80 - 20 * turned)))[:200, :200]
    P = fr.points((w, w), dict(peak=info["peak"]))
    e, look, sun = fr.stand(S, P, info)
    e, look = np.array(e), np.array(look)
    h = (look - e)[:2] / 20
    assert (
        info["along"]
        and info["raised"] == 0
        and e[2] == pytest.approx(1.7, abs=0.05)
        and np.allclose(h, (1, 0) if turned else (0, -1), atol=0.01)
        and S.foot["road"][int(e[1] / S.res), int(e[0] / S.res)]
        and sun[2] > 0
        and np.dot(sun[:2], h) < 0
    )  # השמש מאחורי המצלמה
    y, x = np.where(gate.posts(street(turned)))
    q = np.c_[o + (x + 0.5) * C, o + (y + 0.5) * C] - e[:2]
    far = q @ h
    side = np.abs(q @ [h[1], -h[0]]) / far / np.tan(np.radians(20))
    seen = side[(far > 0) & (side < 1)]
    assert len(seen) and seen.max() > 0.7  # העמודים הראשונים שרואים הם בשולי התמונה


def test_the_second_picture_of_a_street_is_along_it(tmp_path):
    import json, period
    from paint_period import second

    f = tmp_path / "built.json"
    say = lambda **b: f.write_text(json.dumps(b), encoding="utf-8") and second(tmp_path)
    assert (
        second(tmp_path) == "house"
        and say(front=None, street=True) == "front"
        and say(front=90.0, street=False) == "front"
        and say(front=None, street=False) == "house"
    )
    t = labels.painting("byzantine_judea_front", period.sheets(), dict(along=True, raised=0))
    assert (
        "לאורך הרחוב" in t
        and "הכניסה" not in t
        and "מול הכניסה" in labels.painting("byzantine_judea_front", period.sheets(), dict(raised=0))
    )


def pillar(known=True):
    """עמוד עגול ברדיוס 0.45 מ' עם בסיס, במרכז של סצנה ריקה. known: האם רשום בסצנה איפה המרכז שלו."""
    S = sc.Scene(20, 20, 0.125, 4)
    Y, X = (np.mgrid[: S.n[0], : S.n[1]] + 0.5) * S.res
    d = np.hypot(X - 10, Y - 10)
    S.add(d < 0.45, 0.0, 5.0, sc.LINTEL, sc.RULE)
    S.add((d >= 0.45) & (d < 0.58), 0.0, 0.3, sc.LINTEL, sc.RULE)
    known and S.round(10, 10, 0.58, 0.0, 5.0)
    return S


def test_a_round_column_is_lit_as_a_round_column(colours):
    """בקרדו העמודים יצאו עם פסים, וחצי מהפאות של הבסיסים יצאו שחורות."""
    import mesh

    S = pillar()
    T = colours.Render(S)
    x = np.mgrid[:200, :200][1]
    for eye in ((9.0, 16.0, 1.7), (6.0, 15.0, 1.7), (13.5, 15.0, 1.7)):
        o = T.shoot(eye, (10.0, 10.0, 0.8), 30, (200, 200), 1)
        m = (o["mat"] == sc.LINTEL) & (o["normal"][..., 2] < 0.5)
        f = np.array(eye[:2]) - 10
        f /= np.linalg.norm(f)
        n = o["normal"][m][:, :2]
        assert m.sum() > 500 and (n @ f > -0.05).all() and abs(np.corrcoef(x[m], n @ [f[1], -f[0]])[0, 1]) > 0.97, (
            eye
        )  # הכיוון משתנה ברצף מצד לצד
    q = mesh.quads(S)[0]
    side = q[(q["attr"] >> 14 & 7) < 4]
    c = side["at"][:, :2] * 0.125 - 10
    k = side["size"][:, 0] == 1
    assert k.sum() > 20 and (c[k] * side["n"][k, :2]).sum(1).min() > 0  # גם במודל שבדפדפן כל פאה פונה מהמרכז החוצה


def test_a_square_post_that_stands_alone_has_no_stripes(colours):
    """כנסיית הקבר: הכיוון של קיר נמדד בחלון רחב יותר מעמוד מרובע, והעמודים בחצר יצאו עם פסים כהים ובהירים
    לסירוגין. ברובע שלם הבתים מסובבים, והפאות מסתובבות איתם."""
    w = np.zeros((80, 80), bool)
    w[5:75, 5:75] = True
    w[8:72, 8:72] = False
    full = np.zeros_like(w)
    full[5:75, 5:75] = True
    w[39:42, 39:42] = True
    S = sc.Scene(40, 40, 0.125, 8)
    S.foot = {}
    sc.house(S, w, full, 10.0, 10.0, crisp=True, yard=full & ~w, stairs=False)
    c = 10 + 40.5 * 0.25
    assert (
        len(S.cores) == 1
        and np.allclose(S.cores[0][:2], c, atol=0.07)
        and np.allclose(S.cores[0][5], (0.375, 0.375, 0))
    )
    for turn in (0, 30):
        O = sc.Scene(60, 60, 0.125, 8)
        O.stamp(S, (30.0, 30.0), turn)
        a = np.radians(turn)
        x, y = np.array(S.cores[0][:2]) - 20
        at = np.array([30 + x * np.cos(a) + y * np.sin(a), 30 - x * np.sin(a) + y * np.cos(a)])
        T = colours.Render(O)
        assert np.allclose(O.cores[0][:2], at)
        for eye in ((6, 9, 9.0), (-7, 8, 9.0), (1, 9, 9.0)):
            o = T.shoot((*(at + eye[:2]), eye[2]), (*at, 1.5), 12, (240, 240), 1)
            m = (o["mat"] == sc.WALL) & (np.abs(o["normal"][..., 2]) < 0.3)
            m[:60] = m[180:] = False
            n = np.round(o["normal"][m][:, :2] @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]], 2) + 0.0
            assert m.sum() > 2000 and len(np.unique(n, axis=0)) == 2 and (np.abs(n).min(1) == 0).all(), (
                turn,
                eye,
            )  # שתי פאות, וכל אחת בכיוון אחד


def test_a_square_pedestal_has_flat_faces_and_the_column_on_it_stays_round(colours):
    """מנזר האחיות ציון: הכן המרובע שמתחת לעמוד והקורה הקצרה שמעליו יצאו עם פסים כהים ובהירים."""
    import mesh

    S = sc.Scene(20, 20, 0.125, 4)
    Y, X = (np.mgrid[: S.n[0], : S.n[1]] + 0.5) * S.res
    box = np.maximum(np.abs(X - 10), np.abs(Y - 10)) < 0.75
    d = np.hypot(X - 10, Y - 10)
    beam = (np.abs(X - 10) < 0.75) & (Y > 7) & (Y < 10.75)
    S.add(box, 0.0, 1.5, sc.WALL, sc.RULE)
    S.add(d < 0.45, 1.5, 4.0, sc.LINTEL, sc.RULE)
    S.add(beam, 4.0, 5.0, sc.WOOD, sc.RULE)
    S.round(10, 10, 0.5, 1.5, 4.0)
    S.lone(box, (0, 0), 0.0, 1.5)
    S.lone(beam, (0, 0), 4.0, 5.0)
    assert len(S.cores) == 2
    S.lone(beam, (0, 0), 4.0, 5.0, 4.0)
    S.lone(np.abs(X - 4) + np.abs(Y - 4) < 0.7, (0, 0), 0.0, 1.0)
    assert [c[5] is None for c in S.cores] == [True, False, False, True]
    o = colours.Render(S).shoot((14.0, 16.0, 2.4), (10.0, 10.0, 2.4), 50, (200, 200), 1)
    side = np.abs(o["normal"][..., 2]) < 0.5
    a, b, k = (o["normal"][side & (o["mat"] == m)][:, :2] for m in (sc.WALL, sc.LINTEL, sc.WOOD))
    ok = lambda n: len(n) > 1000 and (np.abs(n).max(1) > 0.999).mean() > 0.98
    # פאות ישרות למטה ולמעלה, ועמוד עגול ביניהן
    assert ok(a) and ok(k) and len(b) > 1000 and (np.abs(b).max(1) < 0.95).mean() > 0.3
    q = mesh.quads(S)[0]
    q = q[((q["attr"] >> 14 & 7) < 4) & (np.abs(q["at"][:, :2] * 0.125 - 10).max(1) < 3.5)]
    z = q["at"][:, 2] * mesh.UNIT
    n = np.abs(q["n"][:, :2].astype(int))
    shaft = (z > 1.45) & (z < 3.9)
    assert (
        shaft.sum() > 8 and (~shaft).sum() >= 8 and n[~shaft].min(1).max() == 0 and n[shaft].min(1).max() > 60
    )  # וכך גם במודל שבדפדפן
    (S, i), _ = scene_of("gate", arch())
    assert (
        sum(c[5] is not None for c in S.cores) == 2 * i["columns"] == 8 and sum(c[5] is None for c in S.cores) == 5
    )  # כן וקורה לכל עמוד. העמוד החמישי עומד ברחבה


def test_the_face_of_a_wall_is_never_lit_from_its_back(colours):
    """פאה בשולי קיר מעוגל: הכיוון הממוצע שלה נוטה מעט מעבר לשוליים, ואסור להפוך אותו."""
    import torch

    T = colours.Render(pillar(False))
    r = np.random.default_rng(0)
    n = 4000
    e = r.uniform((4, 4, 0.5), (16, 16, 2.5), (n, 3))
    e = e[np.hypot(*(e[:, :2] - 10).T) > 2]
    to = np.c_[10 + r.uniform(-0.6, 0.6, (len(e), 2)), r.uniform(0.1, 2.5, len(e))]
    d = to - e
    o, q = (
        torch.tensor(v, dtype=torch.float32, device=colours.DEV) for v in (e, d / np.linalg.norm(d, axis=1)[:, None])
    )
    t = T.march(o, q, 50.0)
    p = o + q * torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None]
    i, j = T.idx(p)
    on = torch.isfinite(t) & (p[:, 2] > 0.02) & (T.mat[:, i, j] > 0).any(0)
    N = T.facing(p, q, i, j, on)
    k = [
        torch.where(q[:, a] > 0, f, 1 - f) / q[:, a].abs().clamp(min=1e-6)
        for a, f in ((0, p[:, 0] / T.res - j), (1, p[:, 1] / T.res - i))
    ]
    x = k[0] < k[1]
    face = torch.where(
        x[:, None], torch.stack([-q[:, 0].sign(), 0 * q[:, 0]], -1), torch.stack([0 * q[:, 1], -q[:, 1].sign()], -1)
    )
    away = (N * q[:, :2]).sum(-1) > 1e-4
    assert on.sum() > 1000 and not (on & away & ((N * face).sum(-1) > 1e-3)).any()


def test_the_sun_does_not_reach_the_underside_of_a_beam(colours):
    S = sc.Scene(20, 20, 0.125, 4)
    Y, X = (np.mgrid[: S.n[0], : S.n[1]] + 0.5) * S.res
    S.add((np.abs(Y - 10) < 0.5) & (np.abs(X - 10) < 4), 3.0, 3.5, sc.LINTEL, sc.RULE)
    o = colours.Render(S).shoot((10.0, 14.0, 1.0), (10.0, 10.0, 3.0), 40, (200, 200), 1)
    m = o["mat"] == sc.LINTEL
    z = o["normal"][..., 2]
    low, face = m & (z < -0.9), m & (np.abs(z) < 0.1)
    assert low.sum() > 500 and face.sum() > 500 and o["rgb"][low].mean() < 0.6 * o["rgb"][face].mean()


def test_the_page_says_what_the_text_gave_and_what_is_a_rule():
    c = dict(
        how="plan",
        whole=True,
        dug_m2=100,
        use="gate",
        gate=dict(lanes=[dict(w=5, high=6.2, text=True), dict(w=2, high=4, text=False)], tower=12.0, tower_text=True),
    )
    t = " ".join(labels.notes(c))
    assert "2 מעברים" in t and "רק ל-1" in t and 'הגובה שכתוב בדו"ח' in t and "חצר" not in t
    assert "לא נמצא מעבר" in " ".join(labels.notes(dict(c, gate=None))) and "הרחוב ממשיך" in " ".join(
        labels.notes(dict(c, use="street", gate=None, street=True))
    )
    church = dict(how="plan", whole=True, dug_m2=100, use="church", hall="gable")
    assert "לפי המודל" not in " ".join(labels.notes(church)) and "חלל רחב מאוד" in " ".join(
        labels.notes(dict(church, courts=1))
    )
    assert labels.fact(dict(kind="height", name="arch", v=[5.2, 6.25])) == "גובה · קשת ברוחב 5.2 מ' · 6.25 מ'"

"""העיר שמסביב: בתים מומצאים כשהאתר עמד בתוך עיר."""

import sys
from pathlib import Path
import numpy as np, pytest, scipy.ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app"), str(R.parent / "06_layout_prior/src")]
import city, report as rp, scene as sc


def town(busy=None, **more):
    S = sc.Scene(100, 100, 0.25, 8)
    b = np.zeros((100, 100), bool)
    b[40:60, 35:65] = True
    b = b if busy is None else busy
    H = city.put(S, b, **more)
    return S, b, H


@pytest.fixture(scope="module")
def built():
    return town()


def test_every_house_is_marked_as_invented(built):
    S, _, H = built
    m = S.mat > 0
    assert (
        len(H) > 60
        and m.any()
        and (S.src[m] == sc.MOOD).all()
        and set(np.unique(S.mat[m])) <= {sc.WALL, sc.ROOF, sc.WOOD, sc.LEAF, sc.TRUNK, sc.LINTEL}
    )


def test_no_house_stands_on_the_building_or_too_close_to_it(built):
    S, b, _ = built
    from scipy import ndimage as ni

    near = ni.distance_transform_edt(~np.kron(b, np.ones((4, 4), bool))) * 0.25
    assert near[S.lot > 0].min() > city.FREE - 1.5


def test_houses_do_not_stand_on_each_other(built):
    S, _, H = built
    area = sum(q[3] * q[4] for q in H if 15 < q[1] < 85 and 15 < q[2] < 85)
    k = [q[0] + 1 for q in H if 15 < q[1] < 85 and 15 < q[2] < 85]
    assert np.isin(S.lot, k).sum() * 0.0625 > 0.93 * area


def test_a_square_stays_empty_and_houses_stand_at_its_edge():
    clear = np.zeros((100, 100), bool)
    clear[62:85, 30:70] = True
    b = np.zeros((100, 100), bool)
    b[40:60, 35:65] = True
    S, _, _ = town(b, clear=clear)
    lot = S.lot > 0
    assert not lot[62 * 4 : 85 * 4, 30 * 4 : 70 * 4].any() and lot[86 * 4 : 92 * 4, 30 * 4 : 70 * 4].mean() > 0.4


def test_outside_a_gate_there_is_no_city():
    S, _, H = town(side=(50, 50, 180))
    y = [q[2] for q in H]
    assert min(y) > 50 and not (S.lot[:180] > 0).any() and (S.lot[260:] > 0).any()


def test_the_same_house_in_the_near_and_in_the_far_ground():
    q = (7, 0.0, 0.0, 12.4, 11.2, 0.0, 1)
    a = np.mgrid[-24:25, -24:25] * 0.25
    b = a[:, ::2, ::2]
    assert (city.form(q, 3, a[1], a[0])[0][::2, ::2] == city.form(q, 3, b[1], b[0])[0]).all() and city.form(
        q, 3, np.array([90.0]), np.array([0.0])
    )[0][0] == -1


def test_beyond_the_scene_the_houses_go_on_and_replace_the_trees():
    n = 400
    z = np.zeros((n, n), np.float32)
    m = np.full((n, n), sc.GROUND, np.uint8)
    z[::7, ::7] = 3.0
    m[::7, ::7] = sc.LEAF
    S = sc.Scene(100, 100, 0.25, 8)
    S.far = [dict(z=z, base=np.zeros_like(z), mat=m, res=0.5, at=-50.0)]
    b = np.zeros((100, 100), bool)
    b[40:60, 40:60] = True
    city.put(S, b)
    f, q = S.far
    near = np.s_[60:98, 100:300]
    assert (
        f["res"] == 0.25
        and f["at"] == -50
        and f["z"].shape == (800, 800)
        and abs(f["z"][::2, ::2] - q["z"])[near].mean() < 0.7
    )
    assert (
        np.isin(q["mat"][near], (sc.WALL, sc.ROOF)).mean() > 0.4
        and (q["mat"][near] == sc.LEAF).mean() < 0.01
        and ((q["z"] - q["base"])[np.isin(q["mat"], (sc.WALL, sc.ROOF))] == 0).all()
        and z.max() == 3.0
    )  # base = z: בית הוא לא עץ, והרינדור לא מכהה אותו


def test_far_roofs_are_flat_with_a_parapet_like_the_near_ones():
    n = 400
    far = dict(
        z=np.zeros((n, n), np.float32),
        base=np.zeros((n, n), np.float32),
        mat=np.full((n, n), sc.GROUND, np.uint8),
        res=0.25,
        at=-50.0,
    )
    q = (7, 0.0, 0.0, 12.4, 11.2, 0.0, 1)
    f = city.beyond(far, [q], [0.0], 3, "plaster")
    Y, X = np.mgrid[:n, :n] * 0.25 - 50 + 0.125
    t = city.form(q, 3, X, Y)[0]
    up = t > 0
    rise = f["z"] - t
    inside = ni.binary_erosion(up, iterations=4) & (ni.maximum_filter(t, 9) - ni.minimum_filter(t, 9) < 0.1)
    edge = up & ~ni.binary_erosion(up)
    assert (
        inside.sum() > 200
        and abs(rise[inside]).max() < 1e-4
        and (f["mat"][inside] == sc.ROOF).all()
        and abs(rise[edge] - 0.4).max() < 1e-4
        and (f["mat"][edge] == sc.WALL).all()
    )


def test_houses_that_hide_the_building_are_removed_only_in_that_view(built):
    S, b, _ = built
    P = [(x, y, 0) for x in (35, 65) for y in (40, 60)]
    q = city.without(S)
    assert not (q.mat[:, S.lot > 0] > 0).any() and (S.mat[:, S.lot > 0] > 0).any()
    import copy

    T = copy.deepcopy(S)
    city.cleared(T, (50, 98, 1.7), P)
    assert (
        not (T.lot[61 * 4 : 97 * 4, 46 * 4 : 54 * 4] > 0).any()
        and (T.lot[: 28 * 4] > 0).sum() == (S.lot[: 28 * 4] > 0).sum()
        and city.cleared(sc.Scene(10, 10, 0.5), (0, 0, 0), P) is not None
    )


def test_when_a_house_is_removed_its_tree_goes_with_it(built):
    S, b, _ = built
    import copy

    T = copy.deepcopy(S)
    y, x = (int(v[0]) for v in np.where(T.lot == np.unique(T.lot[70 * 4 : 80 * 4, 45 * 4 : 55 * 4])[-1]))
    sc.tree(T, x * 0.25, y * 0.25, 4.0, 1.5, np.random.default_rng(0))
    n = lambda Q, m: (Q.mat == m).any(0)[y - 8 : y + 9, x - 8 : x + 9].sum()
    assert n(T, sc.LEAF) > 60 and n(T, sc.TRUNK) > 0
    city.cleared(T, (50, 98, 1.7), [(x, y, 0) for x in (35, 65) for y in (40, 60)])
    assert (
        T.lot[y, x] == 0 and n(T, sc.TRUNK) == 0 and n(T, sc.LEAF) == 0
    )  # העץ עומד בפינה של החצר, וחצי מהצמרת מעבר לה


def test_seen_from_outside_the_scene_no_house_hides_the_building():
    n = 800
    z = np.zeros((n, n), np.float32)
    S = sc.Scene(100, 100, 0.25, 8)
    S.far = [dict(z=z, base=z.copy(), mat=np.full((n, n), sc.GROUND, np.uint8), res=0.5, at=-150.0)]
    b = np.zeros((100, 100), bool)
    b[30:70, 20:80] = True
    city.put(S, b)
    eye = (50, 140, 1.7)
    tall = lambda T, x, y: next(
        float(q["z"][int((y - q["at"]) / q["res"]), int((x - q["at"]) / q["res"])]) for q in T.far
    )
    way = [(50 + (x - 50) * k, 140 + (70 - 140) * k) for x in (25, 50, 75) for k in np.linspace(0.02, 0.55, 60)]
    assert max(tall(S, *p) for p in way) > 2 and max(tall(city.without(S), *p) for p in way) == 0
    before = len(S.town["houses"])
    city.cleared(S, eye, [(x, y, 0) for x in (20, 80) for y in (30, 70)])
    assert (
        max(tall(S, *p) for p in way) == 0
        and all(q["mat"][int((95 - q["at"]) / q["res"]), int((50 - q["at"]) / q["res"])] == sc.PATH for q in S.far)
        and before > len(S.town["houses"]) > 0.6 * before
        and tall(S, 50, 140) == 0
    )


def test_ground_outside_the_scene_comes_from_the_map():
    S = sc.Scene(10, 10, 0.5)
    S.g[:] = 2.0
    assert sc.ground(S, 3, 3) == 2 and sc.ground(S, -5, 3) == 2
    z = np.full((40, 40), 7.0, np.float32)
    S.far = [dict(z=z + 3, base=z, mat=None, res=1.0, at=-15.0)]
    assert sc.ground(S, 3, 3) == 2 and sc.ground(S, -5, 3) == 7 and sc.ground(S, -500, 3) == 2


def test_the_painter_is_told_about_town_houses_and_not_about_a_second_church():
    from paint_view import CITY, content

    f = content("an ancient church in the Judean foothills", "byzantine", "stone walls", kind="church")
    mat = np.full((64, 64), sc.PATH, np.uint8)
    mat[:40] = sc.WALL
    src = np.full((64, 64), sc.MOOD, np.uint8)
    t = city.tagged(mat, src)
    assert (t[:40] == CITY).all() and "town houses" in f(t) and "church" not in f(t) and "ancient town" in f(t)
    src[:20] = sc.EXC
    both = f(city.tagged(mat, src))
    assert "byzantine limestone church" in both and "crowded town houses" in both
    assert "town" not in f(np.where(mat == sc.WALL, sc.WALL, mat))


def test_the_painter_is_not_free_among_the_invented_houses():
    from paint_view import CITY, freedom

    mat = np.full((200, 200), sc.PATH, np.uint8)
    mat[60:100, 60:100] = sc.WALL
    mat[75:85, 105:112] = sc.LEAF
    mat[150:190, 150:190] = sc.TILE
    tag = np.where(mat == sc.WALL, CITY, mat)
    a, b = freedom(mat, 0.35), freedom(mat, 0.35, town=tag == CITY)
    assert (
        (a[75:85, 105:112] == 1).all()
        and (b[75:85, 105:112] < 0.4).all()
        and (b[155:185, 155:185] == 1).all()
        and (b[40:120, 40:120] < 0.4).all()
    )


def test_only_the_building_of_the_report_is_measured():
    mat = np.full((8, 8), sc.GROUND, np.uint8)
    mat[:4] = sc.WALL
    src = np.full((8, 8), sc.MOOD, np.uint8)
    src[:2] = sc.EXC
    o = city.apart(dict(mat=mat, src=src, depth=1))
    assert (
        (o["mat"][:2] == sc.WALL).all()
        and (o["mat"][2:] == sc.GROUND).all()
        and o["depth"] == 1
        and (mat[:4] == sc.WALL).all()
    )


def test_light_reaches_the_lanes_and_the_building_looks_the_same():
    import copy
    from render3d import Render

    S = sc.Scene(60, 60, 0.25, 8)
    b = np.zeros((60, 60), bool)
    b[26:34, 22:38] = True
    m = np.kron(b, np.ones((4, 4), bool))
    S.add(m, 0.0, 5.0, sc.WALL, sc.EXC)
    city.put(S, b, seed=1)
    T = copy.copy(S)
    T.lot = np.zeros_like(S.lot)
    eye, look = (30, 75, 60), (30, 30, 0)
    a, q = (Render(v).shoot(eye, look, 45, (240, 160), 1) for v in (T, S))
    g = lambda o: o["rgb"].astype(int).sum(-1)
    dark = (a["mat"] == sc.PATH) & ~a["lit"] & (g(a) < 200)
    assert (
        dark.sum() > 30
        and (g(q)[dark] > 1.2 * g(a)[dark]).mean() > 0.9
        and (g(q) >= g(a)).all()
        and (a["rgb"] == q["rgb"])[a["src"] == sc.EXC].all()
    )


def test_only_an_explicit_sentence_puts_the_site_in_a_city():
    yes = [
        "The church was built in the ancient city, near the forum.",
        "The house stood within the city walls.",
        "An insula with four houses was excavated.",
        "The church lies in the northern part of the city.",
        "An excavation was conducted in the ancient city of Caesarea.",
        "The house belonged to the residential quarter.",
    ]
    no = [
        "An excavation was conducted in the city of Lod.",
        "A survey was carried out in the northern part of the town.",
        "The farm lies 3 km from the city.",
        "No remains were found in the city.",
        "The site is in the modern city of Lod.",
        "The church stood outside the city walls.",
        "A farmhouse on the slope of a hill.",
        "The city gate had two towers.",
    ]
    assert all(rp.inner(t, 1) for t in yes) and not any(rp.inner(t, 1) for t in no)
    f = rp.inner(yes[1], 2)[0]
    assert (
        f["kind"] == "setting"
        and f["quote"] == yes[1]
        and f["src"] == 2
        and rp.merge([f, dict(f)])[0].count(rp.told(f)) == 1
        and not rp.rows([f])[1:].any()
    )


def test_the_choice_of_the_user_comes_before_the_text(tmp_path):
    import json
    from from_report import setting

    assert setting(tmp_path) == "fields"
    put = lambda *F: (tmp_path / "facts.json").write_text(json.dumps(dict(facts=list(F))), encoding="utf-8")
    put(dict(kind="setting", name="city"))
    assert setting(tmp_path) == "city"
    put(dict(kind="use", name="street"))
    assert setting(tmp_path) == "city"
    (tmp_path / "around.json").write_text('"fields"')
    assert setting(tmp_path) == "fields"
    (tmp_path / "around.json").write_text('""')
    assert setting(tmp_path) == "city"


def test_the_page_says_that_the_city_is_invented():
    import labels

    c = dict(how="plan", whole=True, dug_m2=10)
    assert (
        any("אווירה מומצאת" in t for t in labels.notes(dict(c, city=True)))
        and not any("אווירה מומצאת" in t for t in labels.notes(c))
        and labels.fact(dict(kind="setting", name="city")) == "הסביבה · בתוך עיר"
    )


def test_centuries_are_shown_in_hebrew():
    import labels

    assert [
        labels.age(t)
        for t in (
            "sixth century",
            "late 5th century CE",
            "second century BCE",
            "Byzantine period",
            "the early fourth century",
            "Roman period, in the second century CE",
            "some century",
        )
    ] == [
        "המאה ה-6",
        "סוף המאה ה-5",
        "המאה ה-2 לפני הספירה",
        "ביזנטית",
        "תחילת המאה ה-4",
        "רומית, המאה ה-2",
        "some century",
    ]


def test_the_shadow_of_a_far_house_has_a_straight_edge():
    """קיר של חצי מטר מחוץ לסצנה: כל הקרקע שמאחוריו בצל, עד אותו מרחק. קודם הצל יצא משונן, כי הקרן דילגה עליו."""
    from types import SimpleNamespace

    import render3d as r, torch

    x = torch.linspace(5.6, 12, 641, device=r.DEV)
    p = torch.stack([x, x * 0, x * 0], -1)
    sun = torch.nn.functional.normalize(torch.tensor([-1.0, 0, 0.8], device=r.DEV), dim=0)
    land = lambda q: (3.0 * ((q[:, 0] > 5) & (q[:, 0] < 5.5)), None, None)  # noqa: E731
    lit = r.Render.shade(SimpleNamespace(land=land), p, sun)
    assert (lit[x < 8.5] < 0.5).all() and (lit[x > 9.3] > 0.99).all()

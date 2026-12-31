"""הפתחים של התלת-ממד נשארים בציור, ופתחים שהומצאו מתבהרים."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import fidelity as f, scene as sc

WIN = [(60 + 60 * i, 80 + 70 * (i % 2)) for i in range(6)]
H, W = 300, 480


def view():
    """קיר אבן חלק עם שישה חלונות קטנים, דלת גדולה, ואדם שעומד לידה."""
    rng = np.random.default_rng(0)
    a = np.full((H, W, 3), (205.0, 190.0, 160.0))
    a[::12] *= 0.93
    a *= 1 + 0.03 * rng.standard_normal((H, W, 1))
    z = np.full((H, W), 20.0)
    m = np.full((H, W), sc.WALL)
    s = np.full((H, W), sc.RULE)
    n = np.zeros((H, W, 3))
    n[..., 1] = 1.0
    for x, y in WIN:
        a[y : y + 12, x : x + 8] = 45.0
        z[y : y + 12, x : x + 8] = 20.6
    a[210:290, 220:262] = 40.0
    z[210:290, 220:262] = 24.0
    a[290:] = (180.0, 160.0, 120.0)
    m[290:] = sc.GROUND
    n[290:] = (0, 0, 1)
    a[240:290, 300:312] = (120.0, 30.0, 30.0)
    m[240:290, 300:312] = sc.CLOTH
    s[240:290, 300:312] = sc.MOOD
    z[240:290, 300:312] = 19.0
    return Image.fromarray(a.clip(0, 255).astype(np.uint8)), dict(depth=z, mat=m, src=s, normal=n)


def painted(im, gone, more=()):
    """ציור בגוון אחר ועם משיכות מכחול, שבו חלק מהחלונות נעלמו ואחרים הומצאו."""
    a = np.asarray(im, float).copy()
    a[:, :, 0] *= 1.05
    a[:, :, 2] *= 0.9
    a *= 1 + 0.05 * np.sin(np.arange(W) / 5)[None, :, None]
    for x, y in gone:
        a[y - 1 : y + 13, x - 1 : x + 9] = (212.0, 188.0, 143.0)
    for x, y in more:
        a[y : y + 14, x : x + 9] = 60.0
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def test_windows_that_the_painter_removed_come_back_and_invented_ones_fade():
    im, o = view()
    q = painted(im, WIN[:4], [(400, 200), (150, 200)])
    a = f.openings(im, q, o)
    b = f.openings(im, f.hold(im, q, o), o)
    assert a["openings"] == 7 and a["there"] == 3 and a["added"] == 2 and b == dict(openings=7, there=7, added=0)


def test_an_invented_window_is_covered_with_a_piece_of_the_same_wall(monkeypatch):
    """ההחלשה לבדה השאירה על הקיר צל של החלון שהומצא."""
    im, o = view()
    h = lambda *k: np.asarray(f.hold(im, painted(im, [], *k), o), float)
    box = np.s_[196:218, 396:413]
    clean = h()
    off = lambda a: np.abs(ni.gaussian_filter(a - clean, (2, 2, 0))[box]).mean()
    new = h([(400, 200)])
    assert off(new) < 2 and f.openings(im, Image.fromarray(new.astype(np.uint8)), o) == dict(
        openings=7, there=7, added=0
    )
    monkeypatch.setattr(f, "stamp", lambda a, *k, **j: a)
    assert off(h([(400, 200)])) > 2 * off(new)


def test_the_stamp_takes_only_from_where_it_may():
    im = np.zeros((120, 200, 3))
    im[:, :100] = 50.0
    im[:, 100:] = 200.0
    hole = np.zeros((120, 200), bool)
    hole[50:64, 84:98] = True
    im[hole] = 0.0
    right = np.zeros_like(hole)
    right[:, 105:] = True
    left = ~right & ~hole
    left[:, 98:] = False
    assert (
        np.abs(f.stamp(im, hole, left)[hole] - 50).max() < 1 and np.abs(f.stamp(im, hole, right)[hole] - 200).max() < 1
    )  # לא מה שהכי דומה, אלא מה שמותר
    same = f.stamp(im, hole, np.zeros_like(hole))
    assert (same == im).all() and (
        f.stamp(im, hole, left, least=500) == im
    ).all()  # אין מאיפה לקחת, או כתם קטן מדי: לא נוגעים


def test_the_rest_of_the_painting_stays_as_it_was_painted():
    im, o = view()
    q = painted(im, WIN[:4])
    d = np.abs(np.asarray(f.hold(im, q, o), float) - np.asarray(q, float)).max(-1)
    far = np.ones((H, W), bool)
    for x, y in WIN:
        far[y - 12 : y + 24, x - 12 : x + 20] = False
    assert d[far].mean() < 1.5 and d[240:290, 300:312].max() <= 1 and d[292:].max() <= 1


def test_a_faithful_painting_does_not_change():
    im, o = view()
    assert np.abs(np.asarray(f.hold(im, im, o), float) - np.asarray(im, float)).mean() < 1.0 and f.openings(
        im, im, o
    ) == dict(openings=7, there=7, added=0)


def test_a_violet_stain_beside_a_window_gets_the_hue_of_the_wall():
    """מודל הציור משאיר כתם סגלגל מימין לכל חלון. הבהירות נשארת, הגוון חוזר לקיר, ובגד של אדם נשאר צבעוני."""
    im, o = view()
    q = np.asarray(painted(im, []), float).copy()
    x, y = WIN[1]
    stain = np.zeros((H, W), bool)
    stain[y : y + 12, x + 12 : x + 24] = True
    L = lambda a: a @ (0.299, 0.587, 0.114)
    q[stain] = q[stain] @ np.diag((0.9, 0.97, 1.3))
    h = np.asarray(f.hold(im, Image.fromarray(q.clip(0, 255).astype(np.uint8)), o), float)
    blue = lambda a, m: float((a[m][:, 2] / L(a[m])).mean())
    wall = np.zeros((H, W), bool)
    wall[y : y + 12, x + 40 : x + 52] = True
    assert (
        blue(q, stain) > 1.3 * blue(q, wall)
        and blue(h, stain) < 1.06 * blue(h, wall)
        and np.abs(L(h[stain]) - L(q[stain])).mean() < 4
        and np.abs(h[250:280, 303:309] - q[250:280, 303:309]).max() <= 1
    )


def test_a_wooden_door_is_brown_from_edge_to_edge():
    """דלת עץ רחבה מהחלון שבו נמדד הגוון שמסביב. ההגבלה חלה רק ליד השוליים שלה, ויצאה אליפסה בהירה על הדלת.
    בלי הגבלה יצאה דלת אפורה."""
    im, o = view()
    a = np.asarray(im, float).copy()
    a[210:290, 220:262] = (105.0, 70.0, 40.0)
    im = Image.fromarray(a.astype(np.uint8))
    o["mat"][210:290, 220:262] = sc.WOOD
    o["depth"][210:290, 220:262] = 20.1
    q = a.copy()
    g = lambda c: c / c.mean(-1, keepdims=True)
    for paint in ((110.0, 62.0, 34.0), (95.0, 95.0, 92.0)):
        q[210:290, 220:262] = paint
        h = np.asarray(f.hold(im, Image.fromarray(q.astype(np.uint8)), o), float)[214:286, 224:258]
        assert np.ptp(g(h), axis=(0, 1)).max() < 0.03 and np.abs(g(h) - g(a[215, 225])).max() < 0.04


def test_a_view_without_a_building_has_no_openings():
    im, o = view()
    o = dict(o, mat=np.full((H, W), sc.GROUND))
    assert (
        f.openings(im, im, o)["openings"] == 0
        and (np.asarray(f.hold(im, painted(im, WIN), o)) == np.asarray(painted(im, WIN))).all()
    )


def test_the_verdict_counts_openings_votes_and_views():
    from openings_test import verdict

    rows = {
        "a/x": dict(openings=10, raw=2, held=10, raw_added=3, held_added=1),
        "a/y": dict(openings=5, raw=5, held=4, raw_added=1, held_added=0),
        "a/z": dict(openings=1, raw=0, held=0, raw_added=9, held_added=9),
    }
    key = {f"{j}/{i}": dict(view=str(i), A="held", B="raw") for j in (1, 2, 3) for i in range(1, 7)}
    V = {k: dict(nicer="A" if k[2] in "1234" else "B", changed="B") for k in key}
    q = verdict(rows, key, V)
    assert (
        q["paintings"] == 2
        and q["share"] == dict(held=0.933, raw=0.467)
        and q["worst"] == 0.8
        and q["added"] == dict(held=0.5, raw=2.0)
        and q["nicer"] == dict(held=12, raw=6, same=0)
        and q["changed_views"] == dict(held=0, raw=6)
        and all(q["pass"].values())
        and q["stays"]
    )
    assert not verdict(rows, key, {k: dict(nicer="B" if k[2] in "123" else "same", changed="neither") for k in key})[
        "stays"
    ]


def test_the_second_round_paints_the_views_of_the_first():
    """results/openings/criteria_2.md: אותם 22 מבטים, ובלי מבט הנוף."""
    import json

    import openings_test as o

    q = o.same_views()
    rows = json.loads((o.RES / "results.json").read_text(encoding="utf-8"))["rows"]
    assert len(q) == len(set(q)) == 22 and {v for _, _, v in q} == {"site", "house", "front"}
    assert sum(rows[f"{n}/{o.key_of(p, v)}"]["openings"] for n, p, v in q) == 220


def test_the_verdict_of_the_second_round_needs_no_judges():
    from openings_test import verdict

    r = dict(openings=10, raw=6, held=9, raw_added=2, held_added=1)
    assert verdict({"a": r}, {}, {})["pass"]["O-1"] and verdict({"a": r}, {}, {})["pass"]["O-2"]
    bad = dict(r, held=7)
    assert not verdict({"a": r, "b": bad}, {}, {})["pass"]["O-1"]


def test_a_shadow_on_the_wall_is_not_an_opening():
    """בחלון רואים מה שמאחורי מישור הקיר, ובצל על הקיר לא."""
    import openings_test as o

    n = 80
    look = dict(depth=np.full((n, n), 10.0), normal=np.tile([0.0, -1.0, 0.0], (n, n, 1)))
    window, shadow = np.zeros((n, n), bool), np.zeros((n, n), bool)
    window[30:40, 20:28] = shadow[30:40, 52:60] = True
    look["depth"][window] = 10.5
    around = lambda m: ni.binary_dilation(m, iterations=5) & ~ni.binary_dilation(m)  # noqa: E731
    all_of_it = (slice(0, n), slice(0, n))
    cam = ((0.0, -10.0, 1.5), (0.0, 0.0, 1.5), 40)
    assert o.behind(look, cam, (all_of_it, window, around(window))) == 1
    assert o.behind(look, cam, (all_of_it, shadow, around(shadow))) == 0


def test_the_counter_keeps_shadows_apart():
    import openings_test as o

    spot = lambda share, raw, held: dict(behind=share, raw=raw, held=held)  # noqa: E731
    q = o.told({"a": [spot(1.0, True, True), spot(0.3, False, True)], "b": [spot(0.0, False, False)]})
    assert q["spots"] == 3 and q["openings"] == 2
    assert q["kept"] == dict(held=2, raw=1) and q["kept_of_all"] == dict(held=2, raw=1)

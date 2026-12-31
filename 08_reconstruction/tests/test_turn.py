"""מבנה שעומד באלכסון לצפון: הקירות לאורך הסצנה, וכל מה שנמדד ביחס לצפון מסתובב איתם."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import from_report as fr, match as mt, terrain, turn

ROOMS = [(-22, -16, -4, 14), (0, -16, 20, -4), (0, 0, 20, 14)]  # גדול במערב, ושני חדרים במזרח


def house(a, N=128, k=8):
    """בית של שלושה חדרים, מסובב ב-a מעלות סביב מרכז הרשת. ציור עדין ואז הקטנה, כמו תוכנית סרוקה."""

    def fill(boxes, grow):
        im = Image.new("L", (N * k, N * k))
        d = ImageDraw.Draw(im)
        for x0, y0, x1, y1 in boxes:
            p = np.array(
                [(x0 - grow, y0 - grow), (x1 + grow, y0 - grow), (x1 + grow, y1 + grow), (x0 - grow, y1 + grow)], float
            )
            u, v = turn.spin(p[:, 0], p[:, 1], a)
            d.polygon([(float(i + N / 2) * k, float(j + N / 2) * k) for i, j in zip(u, v)], fill=1)
        return np.asarray(im).reshape(N, k, N, k).mean((1, 3)) > 0.5

    full, g = fill(ROOMS, 2), fill(ROOMS, 0)
    return full & ~g, g & full, np.zeros_like(g)


def test_the_angle_is_measured():
    for a in (-31.0, -5.2, 12.0, 23.75, 44.0):
        assert abs(turn.off(turn.angle(house(a)[0]), a)) < 0.6, a
    assert turn.angle(house(0)[0]) == 0 and turn.angle(np.zeros((40, 40), bool)) == 0
    y, x = np.mgrid[:128, :128] - 64
    d = np.hypot(x, y)
    assert turn.angle((d < 30) & (d > 27)) == 0  # למגדל עגול אין כיוון


def test_walls_become_straight_and_nothing_is_lost():
    t = house(17.0)
    q, m = turn.plan(
        t,
        dict(
            C=np.stack([t[0]] * 2),
            share=np.where(t[0], 80, 0).astype(np.uint8),
            part=(t[0] | t[1]).astype(np.uint8),
            fence=None,
            upper=2,
        ),
    )
    assert abs(m["turn"] - 17) < 0.6 and turn.angle(q[0]) == 0 and m["upper"] == 2 and m["fence"] is None
    for a, b in zip(t[:2], q[:2]):
        assert abs(a.sum() / b.sum() - 1) < 0.06
    assert (
        not (q[0] & q[1]).any()
        and (m["C"][0] <= q[0]).all()
        and m["C"][0].sum() > 0.95 * q[0].sum()
        and (m["part"] > 0)[q[0] | q[1]].all()
        and np.median(m["share"][q[0]]) == 80
    )
    assert len(mt.rooms(q)) == len(mt.rooms(t)) == 3


def test_a_building_along_the_grid_stays_as_it_is():
    t = house(0.0)
    m0 = dict(C=None, share=None, part=None, fence=None, upper=None)
    q, m = turn.plan(t, m0)
    assert all(np.array_equal(a, b) for a, b in zip(q, t)) and m["turn"] == 0 and {k: m[k] for k in m0} == m0


def test_scan_noise_leaves_the_edges_and_openings_stay():
    """תא בודד שנוסף לקיר או חסר בו נעלם. דלת, עמוד ואפסיס נשארים."""
    w = np.zeros((90, 90), bool)
    w[20:70, 20:70] = True
    w[23:67, 23:67] = False
    w[40:44, 20:23] = False
    clean = w.copy()
    w[30, 23] = w[19, 50] = True
    w[69, 35] = w[25, 67] = False
    o = turn.tidy(w)
    assert np.array_equal(o, clean) and not o[40:44, 20:23].any()
    y, x = np.mgrid[:90, :90]
    c = clean.copy()
    c[50:52, 50:52] = True
    assert turn.tidy(c)[50:52, 50:52].all()
    d = np.hypot(x - 69.5, y - 45)
    r = (d > 9) & (d < 12.5) & (x > 69)
    e = clean | r
    k = turn.tidy(e)
    assert (k & r).sum() > 0.97 * r.sum() and (k & ~e).sum() <= 6


def test_noisy_walls_come_closer_to_the_true_ones():
    """עשירית מהתאים שעל שפת הקיר התהפכו. אחרי היישור הקיר קרוב יותר לקיר המקורי, העובי נשמר, ושום תא לא זז
    יותר מחצי מטר."""
    from scipy import ndimage as ni

    r = np.random.default_rng(0)
    iou = lambda a, b: (a & b).sum() / (a | b).sum()
    for a in (0.0, 7.0, 23.75, -41.0):
        w, g, c = house(a)
        edge = ni.binary_dilation(w) & ~w | w & ~ni.binary_erosion(w)
        v = w ^ (edge & (r.random(w.shape) < 0.1))
        q, m = turn.plan((v, (g | edge) & ~v, c), {})
        o = q[0]
        flat = lambda k: turn.mask(k, turn.grid(128, len(o), m["turn"])) if m["turn"] else k
        assert (
            abs(turn.off(m["turn"], a)) < 1.5
            and abs(o.sum() / w.sum() - 1) < 0.07
            and iou(o, flat(w)) > iou(flat(v), flat(w)) + 0.02
            and ni.distance_transform_edt(~flat(v))[o].max() * 0.25 <= 0.5
            and ni.distance_transform_edt(~o)[flat(v)].max() * 0.25 <= 0.5
        ), a
    w = np.zeros((60, 60), bool)
    w[20:24, 5:55] = True
    w[24:28, 30] = True
    o = turn.tidy(w)
    assert o[24:28, 30].all()  # בליטה דקה של מטר היא ממצא, ולא רעש


def test_one_line_gets_one_edge():
    """קיר של 15 מ' ששפתו זזה פעמיים בתא יוצא ישר. הדלת, הקיר הניצב ובליטה של חצי מטר נשארים, ובליטה של תא
    נעלמת. קיר שזז בארבעה תאים נשאר כמו שהוא."""
    w = np.zeros((60, 80), bool)
    for i in range(3):
        w[20 + i : 23 + i, 10 + 20 * i : 30 + 20 * i] = True
    w[:, 34:38] = False
    w[24:50, 50:53] = True
    w[18:20, 14:17] = True
    w[22, 60] = True
    w[21, 60] = True
    k = np.zeros_like(w)
    o = turn.flat(w, k)
    assert (
        o[21:24, 10:34].all()
        and o[21:24, 38:70].all()
        and not o[:, 34:38].any()
        and o[24:50, 50:53].all()
        and o[18:24, 14:17].all()
        and not o[20, 17:].any()
        and not o[24, 53:].any()
    ), o[15:27].astype(int)
    v = np.zeros((60, 80), bool)
    for i in range(5):
        v[20 + i : 23 + i, 10 + 12 * i : 22 + 12 * i] = True
    assert np.array_equal(turn.flat(v, k), v) and np.array_equal(turn.flat(w, ~k), w)
    t = turn.plan((w, ~w & False, w & False), {}, 0.0)[0][0]
    assert t[21:24, 10:34].all() and t[24:50, 50:53].all()


def test_an_opening_at_the_limit_does_not_join_two_rooms():
    """פתח של 1.5 מ' מפריד בין שני חדרים, ופתח של 1.75 מ' לא. הסיבוב מזיז את הקירות בתא, אבל החלוקה לחדרים
    נשארת כמו בתוכנית שנמדדה, וכך גם בבית שנבנה."""
    for k in (6, 7, 8):
        for a in (0.0, 11.0, 23.75, -38.0):
            w, g, c = house(a)
            y, x = np.mgrid[:128, :128] + 0.5 - 64
            u, v = turn.spin(x, y, -a)
            d = (np.abs(v - 7) < k / 2) & (np.abs(u + 2) < 2.6) | (np.abs(u - 10) < 2) & (np.abs(v + 2) < 2.6)
            w, g = w & ~d, g | d & (w | g)
            t = (w, g, c)
            q, m = turn.plan(t, {})
            A, B = mt.rooms(t), mt.rooms(q)
            assert [r["id"] for r in A] == [r["id"] for r in B] and all(
                abs(i["area"] - j["area"]) < 4 for i, j in zip(A, B)
            ), (k, a)
            S, i = fr.build(q, [], turn=m["turn"], raw=t)
            assert i["rooms"] == len(A), (k, a, i["rooms"], len(A))


def test_a_long_building_in_the_corner_still_fits():
    w = np.zeros((128, 128), bool)
    w[2:126, 2:126] = True
    w[4:124, 4:124] = False
    t = (w, ~w & True, np.zeros_like(w))
    q, m = turn.plan(t, {}, 30.0)
    assert q[0].shape[0] > 128 and not (q[0][0].any() or q[0][:, 0].any()) and abs(q[0].sum() / w.sum() - 1) < 0.1


def test_the_words_are_linked_with_north_up():
    """החדר 'בצפון-מזרח' נמצא בתוכנית שהצפון שלה למעלה, ומשם עובר לתוכנית המסובבת."""
    t = house(-20.0)
    U = [dict(kind="room", v=[], quote="a small room in the northeast corner", loc="NE", n=1, word="small", src=1)]
    M = mt.link(t, U)
    q, m = turn.plan(t, {})
    o = turn.rooms(M, q)
    assert len(M) == len(o) == 1
    r = o[0][1][0]
    assert (
        abs(r["area"] - M[0][1][0]["area"]) < 3
        and r["at"][0] > 0.2
        and r["at"][1] < -0.2
        and r["id"] in {v["id"] for v in mt.rooms(q)}
    )


def test_north_turns_with_the_scene():
    x, y = turn.spin(0.0, -1.0, -20.0)
    assert np.allclose(turn.spin(x, y, 20.0), (0, -1))
    up = lambda la, lo, X, Y: -0.1 * Y  # שטח שעולה צפונה
    z = terrain.surface((31.0, 35.0, 20.0), np.array([x * 50, 0.0]), np.array([y * 50, 0.0]), up)
    assert abs(z[0] - 5) < 0.1 and abs(z[1]) < 0.01  # הנקודה שנמצאת 50 מ' צפונה גבוהה ב-5 מ'
    t = house(20.0)
    q, m = turn.plan(t, {})
    U = [
        dict(
            kind="feature",
            name="winepress",
            v=[],
            where="",
            quote="A winepress was found 20 m west of the building",
            src=1,
        )
    ]
    for p, a in ((t, 0.0), (q, m["turn"])):
        S, i = fr.build(p, U, turn=a)
        v = np.array(i["features"][0]["at"]) - 75
        u = np.array(turn.spin(*v, a))
        assert u[0] < -20 and abs(u[1]) < 4, (a, u)


def test_the_saved_plan_is_turned_when_it_is_loaded(tmp_path):
    t = house(9.0)
    np.savez(tmp_path / "plan.npz", plan=np.stack(t), seen=t[0], crisp=True)
    q, m = fr.load_plan(tmp_path)
    assert not m["whole"]
    (tmp_path / "check.json").write_text('{"whole": true}')
    assert fr.load_plan(tmp_path)[1]["whole"]
    (tmp_path / "check.json").unlink()
    r, n = fr.load_plan(tmp_path, False)
    assert (
        abs(m["turn"] - 9) < 0.6
        and np.array_equal(m["raw"], np.stack(t))
        and np.array_equal(r[0], t[0])
        and "turn" not in n
        and turn.angle(q[0]) == 0
    )
    S, i = fr.build(q, [], **m)
    assert S.turn == m["turn"] and i["rooms"] == 3 and i["exposed"] == 0

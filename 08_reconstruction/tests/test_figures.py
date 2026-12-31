import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import figures as fg, render3d as r3, scene as sc

SUN = (-0.62, 0.45, 0.62)
SIZE = (900, 600)
CAM = ((9.0, 27.0, 17.0), (9.0, 9.0, 0.5), 30)


def field(n=18):
    S = sc.Scene(n, n, 0.125, 8)
    S.add(np.ones(S.n, bool), 0.0, 0.01, sc.GROUND, sc.RULE)
    return S


def both(S, cam=CAM, seed=0):
    """אותו מבט עם הגושים של הסצנה, ועם הדמויות החלקות."""
    old = r3.Render(S).shoot(*cam, SIZE, 1, SUN)
    bare = r3.Render(fg.without(S)).shoot(*cam, SIZE, 1, SUN)
    return old, bare, *fg.draw(bare, cam, SIZE, S.marks, fg.DRESS, SUN, seed)


block = lambda o: np.isin(o["mat"], (*sc.CLOTHES, sc.WOOD, sc.FLEECE)) & (o["src"] == sc.MOOD)
iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)


def test_the_blocks_go_and_everything_else_stays():
    """בכל בגד ולכל בעל חיים: אחרי without לא נשאר אף תא של דמות. פעם אנשים בבהיר נשארו עמודים בציור."""
    S = field()
    r = np.random.default_rng(1)
    sc.tree(S, 4.0, 4.0, 3.0, 1.2, r)
    full = [v.copy() for v in (S.lo, S.hi, S.mat, S.src)]
    for k, mat in enumerate(sc.CLOTHES):
        sc.person(S, 7.0 + 3 * k, 8.0, r, mat)
    sc.animal(S, 8.0, 12.0, r)
    sc.animal(S, 13.0, 12.0, r, "cattle")
    n = [v.copy() for v in (S.lo, S.hi, S.mat, S.src)]
    o = fg.without(S)
    assert (
        all((a == b).all() for a, b in zip((o.lo, o.hi, o.mat, o.src), full))
        and all((a == b).all() for a, b in zip((S.lo, S.hi, S.mat, S.src), n))
        and (S.mat != o.mat).sum() > 50
        and len(S.marks) == 4
    )


def test_animals_stand_where_their_blocks_stood_and_face_the_same_way():
    """החיה החלקה מכסה את הגוש שלה טוב יותר מאשר אותה חיה שפונה הצידה או לאחור, והצל שלה נופל לאותו מקום."""
    cam = (*CAM[:2], 12)
    for k in range(6):
        S = field()
        sc.animal(S, 9.0, 9.0, np.random.default_rng(k), ("sheep", "cattle")[k % 2])
        old, bare, new, who = both(S, cam)
        a, b, m = block(old), who == 1, S.marks[0]
        side, back = (
            iou(a, fg.draw(bare, cam, SIZE, [(*m[:4], m[4] + d, *m[5:])], fg.DRESS, SUN)[1] == 1) for d in (90, 180)
        )
        dark = old["lit"] < bare["lit"]
        assert iou(a, b) > max(side + 0.15, back + 0.01, 0.4) and iou(dark & ~a & ~b, (who == 2) & ~a) > 0.45, (k, m)


def test_a_turned_copy_of_a_scene_keeps_the_headings():
    small = field(8)
    sc.animal(small, 4.5, 3.5, np.random.default_rng(3), "cattle")
    S = field()
    S.stamp(small, (9.0, 9.0), 35.0)
    old, _, _, who = both(S)
    assert (
        iou(block(old), who == 1) > 0.55
        and len(S.figs)
        and not block(r3.Render(fg.without(S)).shoot(*CAM, SIZE, 1, SUN)).any()
    )


def test_a_person_stands_on_the_mark_and_has_a_shadow():
    S = field()
    sc.person(S, 9.0, 9.0, np.random.default_rng(1))
    old, bare, new, who = both(S)
    m = who == 1
    y, x = np.where(m)
    foot, top = r3.project([(9, 9, 0), (9, 9, 1.7)], *CAM, SIZE)[:, :2]
    k = foot[1] - top[1]
    assert (
        abs(y.max() - foot[1]) < 0.12 * k + 2
        and abs(y.min() - top[1]) < 0.15 * k + 2
        and abs(x.mean() - foot[0]) < 0.15 * k + 1
        and (who == 2).sum() > 0.3 * m.sum()
        and (new["depth"][m] < bare["depth"][m] + 0.05).all()
        and (new["mat"][m] == sc.CLOTH).all()
        and (new["src"][m] == sc.MOOD).all()
    )
    far = who == 0
    assert (new["rgb"][far] == bare["rgb"][far]).mean() > 0.99 and not (
        new["rgb"][who == 2].mean() > 0.75 * bare["rgb"][who == 2].mean()
    )


def test_a_wall_hides_exactly_what_is_behind_it():
    def one(h):
        S = field()
        w = np.zeros(S.n, bool)
        w[80:84, 40:104] = True
        h and S.add(w, 0.0, h, sc.WALL, sc.EXC)
        sc.person(S, 9.0, 9.4, np.random.default_rng(1))
        cam = ((9.0, 27.0, 5.0), (9.0, 9.0, 0.9), 30)
        o = r3.Render(fg.without(S)).shoot(*cam, SIZE, 1, SUN)
        return fg.draw(o, cam, SIZE, S.marks, fg.DRESS, SUN)[1] == 1, o["mat"] == sc.WALL

    free, _ = one(0)
    low, wall = one(0.9)
    high, _ = one(4.0)
    assert (
        not (low & wall).any()
        and 0.3 * free.sum() < low.sum() < 0.8 * free.sum()
        and not high.any()
        and np.where(low)[0].max() < np.where(free)[0].max() - 5
    )


def test_the_same_creature_in_the_picture_and_in_its_window():
    S = field()
    r = np.random.default_rng(5)
    [sc.animal(S, x, 9.0, r) for x in (6.0, 9.0, 12.0)]
    sc.person(S, 9.0, 11.5, r)
    T = r3.Render(fg.without(S))
    q, who = fg.draw(T.shoot(*CAM, SIZE, 1, SUN), CAM, SIZE, S.marks, fg.DRESS, SUN, 4)
    for x, y in ((6.0, 9.0), (9.0, 9.0), (12.0, 9.0), (9.0, 11.5)):
        c = r3.project([(x, y, 0.6)], *CAM, SIZE)[0]
        w = tuple(int(v) for v in (c[0] - 40, c[1] - 40, c[0] + 40, c[1] + 40))
        p, m = fg.draw(T.shoot(*CAM, SIZE, 1, SUN, win=w, out=(320, 320)), CAM, SIZE, S.marks, fg.DRESS, SUN, 4, w)
        a, b = q["rgb"][w[1] : w[3], w[0] : w[2]].astype(float), p["rgb"].reshape(80, 4, 80, 4, 3).mean((1, 3))
        f = who[w[1] : w[3], w[0] : w[2]] == 1
        assert (
            iou(f, m.reshape(80, 4, 80, 4).max((1, 3)) == 1) > 0.7
            and np.abs(np.median(a[f], 0) - np.median(b[f], 0)).max() < 14
        )


def test_roman_tunics_carry_two_stripes():
    S = field()
    sc.person(S, 9.0, 9.0, np.random.default_rng(1))
    f = r3.project([(9.0, 9.0, 0.8)], *CAM, SIZE)[0]
    w = tuple(int(v) for v in (f[0] - 40, f[1] - 40, f[0] + 40, f[1] + 40))
    o = r3.Render(fg.without(S)).shoot(*CAM, SIZE, 1, SUN, win=w, out=(640, 640))
    plain = dict(colors=[[210, 200, 180]] * 4, head="hair")
    red = lambda q: ((q["rgb"][..., 0].astype(int) - q["rgb"][..., 2]) > 110).sum()
    n = [
        [red(fg.draw(o, CAM, SIZE, S.marks, dict(plain, **b), SUN, s, w)[0]) for b in ({}, dict(bands=[[190, 30, 30]]))]
        for s in range(4)
    ]
    assert all(b - a > 500 for a, b in n), n


def test_robe_is_not_the_colour_of_the_ground():
    d = dict(colors=[[176, 152, 118], [60, 60, 90]], head="hair")
    n = 200
    for k in range(6):
        rgb = np.full((n, n, 3), (178, 154, 120), float)
        m = fg.figure(rgb, (100, 180), (100, 40), 80.0, d, np.random.default_rng(k))
        body = rgb[100:150, 90:110].reshape(-1, 3)
        assert np.linalg.norm(np.median(body, 0) - (178, 154, 120)) > 45 and m.any()


def test_the_pictures_of_the_app_have_smooth_figures_and_its_model_has_none(tmp_path):
    """במודל שמסתובב בדפדפן אנשים נראו כמו עמודים, ובתמונת החפירה כמו גושים אדומים."""
    import mesh

    S = field()
    sc.person(S, 8.0, 8.0, np.random.default_rng(2), sc.CLOTH)
    n = S.mat.copy()
    o = fg.shot(S, *CAM, SIZE, 1)
    assert (o["rgb"] == both(S)[2]["rgb"]).all() and block(o).any()
    mesh.save(S, tmp_path / "m.bin")
    H, _ = mesh.unpack((tmp_path / "m.bin").read_bytes())
    raw, _ = mesh.unpack(mesh.pack(S, np.full((sc.PATH + 1, 3), 128.0), r3.SRC))
    assert sc.MOOD in raw["has"] and sc.MOOD not in H["has"] and (S.mat == n).all()


def test_a_skipped_figure_has_no_shadow_and_the_others_keep_their_clothes():
    S = field()
    for i, x in enumerate((8.0, 11.0, 13.0)):
        sc.person(S, x, 9.0, np.random.default_rng(i))
    o = r3.Render(fg.without(S)).shoot(*CAM, SIZE, 1, SUN)
    a, wa = fg.draw(o, CAM, SIZE, S.marks, fg.DRESS, SUN)
    b, wb = fg.draw(o, CAM, SIZE, S.marks, fg.DRESS, SUN, skip={0})
    gone = (wa > 0) & (wb == 0)
    assert (wb == 2).any() and gone.sum() > 0.2 * (wa > 0).sum()
    assert (b["rgb"][gone] == o["rgb"][gone]).all() and (a["rgb"][wb > 0] == b["rgb"][wb > 0]).all()


def test_the_painter_first_gets_the_scene_without_figures(monkeypatch, tmp_path):
    """כשהאנשים היו בתמונה ובתיאור שהצייר קיבל, הוא הפך גם שיחים ואבנים לאנשים. לכן קודם מצוירת הסצנה הריקה,
    ורק refine מוסיף את הדמויות."""
    import paint_period as P
    from paint_view import content
    from PIL import Image
    from types import SimpleNamespace as N

    S = field()
    sc.person(S, 9.0, 9.0, np.random.default_rng(1))
    _, bare, o, _ = both(S)
    say = ("a farm", "byzantine", "flat roofs", "villagers in tunics", "limestone", "earth")
    got = {}
    v = N(
        key="k",
        im=Image.fromarray(o["rgb"]),
        o=o,
        bare=bare,
        tag=None,
        T=None,
        cam=CAM,
        sun=SUN,
        W=[],
        S=S,
        info={},
        dress=None,
        f=content(*say),
        why="",
        used=[],
        period="k",
    )
    monkeypatch.setattr(P, "shot", lambda *a, **k: v)
    monkeypatch.setattr(P, "Painters", lambda: N(get=lambda k: None))
    monkeypatch.setattr(P, "hold", lambda r, q, o: got.update(held=(np.asarray(r), o["mat"])) or q)
    monkeypatch.setattr(P, "refine", lambda p, q, *a, **k: got.update(refined=True) or q)
    monkeypatch.setattr(
        P,
        "tiled",
        lambda p, im, Z, f, *a, mat, read, less, tag: (
            got.update(im=np.asarray(im), mat=mat, text=f(mat), less=less) or im
        ),
    )
    monkeypatch.setattr(P, "kept", lambda *a: 1.0)
    monkeypatch.setattr(P, "openings", lambda *a: {})
    monkeypatch.setattr(
        P, "Reader", lambda: N(first=0, left=0, look=lambda im: got.update(looked="refined" not in got) or im)
    )
    monkeypatch.setattr("sys.argv", ["x", "site", "--to", str(tmp_path)])
    P.main()
    assert (
        np.isin(o["mat"], sc.CLOTHES).any()
        and not np.isin(got["mat"], sc.CLOTHES).any()
        and got["looked"]
        and got["less"] == 0.35
        and (got["im"] == bare["rgb"]).all()
        and (got["held"][0] == bare["rgb"]).all()
        and (got["held"][1] == bare["mat"]).all()
        and "villagers" not in got["text"]
        and (np.asarray(Image.open(tmp_path / "rgb_k.png")) == o["rgb"]).all()
    )

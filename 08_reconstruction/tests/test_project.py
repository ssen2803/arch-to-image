import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import scene as sc, render3d as rd


def test_projection_and_window_match_the_picture():
    S = sc.Scene(40, 40, 0.125)
    m = np.zeros(S.n, bool)
    m[int(26 / 0.125) : int(28 / 0.125), int(12 / 0.125) : int(14 / 0.125)] = True
    S.add(m, 0.0, 3.0, sc.WALL, sc.EXC)
    eye, look, size = rd.orbit((20, 20, 0), 45, 205, 45), (20, 20, 0), (240, 160)
    T = rd.Render(S)
    a = T.shoot(eye, look, 40, size, 1)
    y, x = np.where(a["mat"] == sc.WALL)
    p = rd.project([[13, 27, 1.5]], eye, look, 40, size)[0]
    assert np.hypot(p[0] - x.mean(), p[1] - y.mean()) < 3 and abs(p[2] - a["depth"][int(p[1]), int(p[0])]) < 2.5
    w = (int(p[0]) - 20, int(p[1]) - 20, int(p[0]) + 20, int(p[1]) + 20)
    b = T.shoot(eye, look, 40, size, 1, win=w, out=(80, 80))
    assert (
        np.kron(a["mat"][w[1] : w[3], w[0] : w[2]] == sc.WALL, np.ones((2, 2), bool)) == (b["mat"] == sc.WALL)
    ).mean() > 0.97


def test_distance_is_measured_like_the_depth_map_also_at_the_edge():
    S = sc.Scene(60, 60, 0.125)
    eye, look, size = rd.orbit((30, 30, 0), 45, 205, 35), (30, 30, 0), (240, 160)
    a = rd.Render(S).shoot(eye, look, 40, size, 1)
    X, Y = np.meshgrid(np.arange(4, 57, 4), np.arange(4, 57, 4))
    p = rd.project(np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()], eye, look, 40, size)
    k = (p[:, 0] > 2) & (p[:, 0] < 237) & (p[:, 1] > 2) & (p[:, 1] < 157)
    p = p[k]
    e = np.abs(p[:, 2] - a["depth"][p[:, 1].astype(int), p[:, 0].astype(int)])
    assert len(p) > 20 and np.ptp(p[:, 0]) > 180 and np.nanmax(e) < 0.8


def test_no_ledge_where_one_wall_piece_meets_the_next():
    S = sc.Scene(20, 20, 0.125)
    m = np.zeros(S.n, bool)
    m[60:100, 60:100] = True
    S.add(m, 0.0, 2.0, sc.WALL, sc.EXC)
    S.add(m, 2.0, 4.0, sc.WALL, sc.RULE)
    T = rd.Render(S)
    o = T.shoot([10, 40, 10], [10, 10, 2], 30, (200, 200), 1)
    w = (o["mat"] == sc.WALL) & (o["normal"][..., 2] > 0.9)
    z = np.where(w)[0]
    assert z.size and z.max() - z.min() < 75 and (o["normal"][..., 2][o["mat"] == sc.WALL] > 0.9).mean() < 0.6
    y, x = np.where(o["mat"] == sc.WALL)
    c = o["normal"][y.min() : y.max(), int(x.mean()), 2] > 0.9
    assert np.diff(c.astype(int)).clip(0).sum() <= 1  # משטח אופקי אחד, הגג


def test_the_edge_of_a_wall_is_straight():
    """קרן שחתכה רק פינה של תא עברה בין שתי דגימות, וקצה הקיר יצא גלי: עד 4 פיקסלים בציור של בית XIX."""
    S = sc.Scene(40, 40, 0.125)
    m = np.zeros(S.n, bool)
    m[120:200, 120:200] = True
    S.add(m, 0.0, 9.0, sc.WALL, sc.EXC)
    T = rd.Render(S)
    o = T.shoot((15.4, 47.0, 2.0), (19.0, 20.0, 4.5), 40, (900, 900), 1)
    w = o["mat"] == sc.WALL
    y = np.where(w.any(1))[0]
    y = y[(y > y.min() + 60) & (y < 540)]
    for x in (w[y].argmax(1), w.shape[1] - 1 - w[y][:, ::-1].argmax(1)):
        d = x - np.polyval(np.polyfit(y, x, 1), y)
        assert len(y) > 200 and np.abs(d).max() <= 1


def test_the_shadow_of_a_wall_is_straight():
    """קרן השמש נבדקה בצעדים גדולים מתא, ולכן שולי כל צל יצאו כמו מסור, והצייר הפך אותם לפרנזים."""
    S = sc.Scene(40, 40, 0.125)
    m = np.zeros(S.n, bool)
    m[120:200, 120:200] = True
    S.add(m, 0.0, 4.0, sc.WALL, sc.EXC)
    o = rd.Render(S).shoot((19.9, 26.0, 30.0), (20.0, 20.0, 0.0), 40, (900, 900), 1)
    dark = (o["mat"] == sc.GROUND) & ~o["lit"]
    assert dark.mean() > 0.02
    y = np.where(dark.sum(1) > 60)[0]
    y = y[len(y) // 4 : -len(y) // 4]
    x = dark.shape[1] - 1 - dark[y][:, ::-1].argmax(1)
    d = x - np.polyval(np.polyfit(y, x, 1), y)
    assert len(y) > 40 and np.abs(d).max() <= 1

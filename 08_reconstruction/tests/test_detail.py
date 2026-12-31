import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import detail as de

CAM = ((30.0, 60.0, 30.0), (30.0, 30.0, 0.0), 40)
SIZE = (1536, 1024)
FAR = np.full((1024, 1536), 999.0)


def test_people_who_touch_share_a_window_and_others_do_not():
    M = [
        ("person", 30, 30, 0.0),
        ("person", 30.4, 30, 0.0),
        ("person", 33, 30, 0.0),
        *[("sheep", 22 + 0.8 * i, 31, 0.0, 40.0, False) for i in range(5)],
    ]
    W = de.group(M, CAM, SIZE, FAR, "villagers in long robes")
    n = sorted((k, c) for k, c, _, _ in W)
    assert n == [("person", 1), ("person", 2), ("sheep", 5)]
    assert (
        all(0 <= x0 < x1 <= 1536 and 0 <= y0 < y1 <= 1024 and x1 - x0 == y1 - y0 for _, _, (x0, y0, x1, y1), _ in W)
        and any("one villager in long robes" in t for *_, t in W)
        and any("group of 2 villagers" in t for *_, t in W)
    )


def test_hidden_and_outside_figures_are_left_alone():
    assert (
        de.group([("person", 30, 30, 0.0)], CAM, SIZE, np.full((1024, 1536), 5.0), "villagers") == []
        and de.group([("person", 90, 30, 0.0)], CAM, SIZE, FAR, "villagers") == []
    )


def test_only_the_figures_and_their_surroundings_change(monkeypatch):
    import types, sys as s
    from PIL import Image
    from render3d import project

    monkeypatch.setitem(
        s.modules,
        "paint",
        types.SimpleNamespace(paint=lambda p, base, d, text, *a, **k: Image.new("RGB", base.size, (0, 0, 255))),
    )
    at = (30.0, 30.0, 0.0)
    f = project([at], *CAM, SIZE)[0]
    w = tuple(int(v) for v in (f[0] - 50, f[1] - 60, f[0] + 50, f[1] + 40))
    img = Image.new("RGB", SIZE, (180, 180, 180))
    T = types.SimpleNamespace(
        shoot=lambda *a, **k: dict(
            rgb=np.full((640, 640, 3), 180, np.uint8),
            depth=np.full((640, 640), np.float32(f[2] + 0.5)),
            mat=np.zeros((640, 640), np.uint8),
            src=np.zeros((640, 640), np.uint8),
            normal=np.tile([0.0, 0.0, 1.0], (640, 640, 1)),
            lit=np.ones((640, 640), bool),
        )
    )
    q = np.asarray(de.refine(None, img, T, CAM, (0, 0, 1), [("person", 1, w, "x")], marks=[("person", *at)])).astype(
        int
    )
    c = np.abs(q - 180).sum(2) > 20
    y, x = np.where(c)
    assert (
        200 < c.sum() < 0.6 * 100 * 100
        and x.min() >= w[0] + 5
        and x.max() < w[2] - 5
        and q[int(f[1]) - 15, int(f[0])][2] > 230
    )


def test_a_figure_cut_by_the_edge_is_left_out_with_its_shadow(monkeypatch):
    """באתר ממלוכי אדם שקצה התמונה חתך לא צויר, אבל קצה הצל שלו נשאר בחלון של השכן: צל בלי אדם."""
    import types, sys as s
    from PIL import Image
    from render3d import project

    Y = np.linspace(30, 60, 600)
    y = Y[np.argmin(abs(project([(30.0, v, 0.85) for v in Y], *CAM, SIZE)[:, 1] - 1010))]
    M = [("person", 30.0, 30.0, 0.0), ("person", 30.0, y, 0.0), ("sheep", 25.0, 30.0, 0.0, 40.0, False)]
    assert [k for k, *_ in de.group(M, CAM, SIZE, FAR, "villagers")] == ["sheep", "person"]
    seen = []
    r = dict(
        rgb=np.full((640, 640, 3), 180, np.uint8),
        depth=np.full((640, 640), 42.0),
        normal=np.tile([0.0, 0.0, 1.0], (640, 640, 1)),
    )
    monkeypatch.setattr(
        de.figures,
        "draw",
        lambda o, cam, size, marks, dress, sun, seed, w, skip: (
            seen.append((len(marks), skip)) or (r, np.zeros((640, 640), np.uint8))
        ),
    )
    monkeypatch.setitem(s.modules, "paint", types.SimpleNamespace(paint=lambda p, base, *a, **k: base))
    de.refine(
        None,
        Image.new("RGB", SIZE),
        types.SimpleNamespace(shoot=lambda *a, **k: r),
        CAM,
        (0, 0, 1),
        [("person", 1, (700, 400, 800, 500), "x")],
        marks=M,
    )
    assert seen == [(3, {1})]


def test_window_rejected_by_the_filter_keeps_the_drawn_figure(monkeypatch):
    import paint as pa
    from PIL import Image

    monkeypatch.setattr(
        pa, "run_with_retry", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("התמונה ריקה גם אחרי 3 ניסיונות"))
    )
    im = Image.new("RGB", (8, 8), "red")
    assert pa.paint(None, im, im, "x") is im
    monkeypatch.setattr(pa, "run_with_retry", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    import pytest

    with pytest.raises(RuntimeError):
        pa.paint(None, im, im, "x")

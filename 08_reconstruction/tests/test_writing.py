"""כתב שהצייר ממציא: אריח שיש בו כתב מצויר שוב, ומה שנקי נשאר כמו שהיה."""

import json, sys
from pathlib import Path
import numpy as np, pytest
from PIL import Image

sys.path[:0] = [str(Path(__file__).parents[1] / k) for k in ("src", "app")]
import writing as w


@pytest.fixture
def read(monkeypatch, tmp_path):
    """גלאי מדומה: הציון של קטע הוא הערוץ הכחול שלו. seen: כמה קטעים נבדקו בכל פעם."""
    seen = []
    p = tmp_path / "layer.json"
    p.write_text(json.dumps(dict(w=[1.0], b=0.0, most=0.5)))
    monkeypatch.setattr(w, "LAYER", p)
    return w.Reader(lambda crops: seen.append(len(crops)) or np.array([[c[..., 2].max()] for c in crops], float)), seen


def picture(i, more=0, score=0):
    return Image.new("RGB", (w.SIDE, w.SIDE), (i, more, score))


def test_only_tiles_with_writing_are_painted_again(read):
    """1 מתוקן בניסיון הראשון, 3 בשני, וב-4 נשאר הניסיון שהכי פחות נראה כמו כתב."""
    r, seen = read
    marks = {(1, 0): 9, (3, 0): 9, (3, 10): 5, (4, 0): 7, (4, 10): 3, (4, 20): 6}
    drawn = []
    new = lambda i, m=0: picture(i, m, marks.get((i, m), 0))
    Q = r.fix({i: new(i) for i in range(5)}, lambda i, m: drawn.append((i, m)) or new(i, m))
    assert (
        [q.getpixel((0, 0)) for q in Q.values()] == [(0, 0, 0), (1, 10, 0), (2, 0, 0), (3, 20, 0), (4, 10, 3)]
        and r.first == 3
        and drawn == [(1, 10), (3, 10), (4, 10), (3, 20), (4, 20)]
        and seen == [5, 3, 2]
    )


def test_a_clean_painting_costs_one_look(read):
    r, seen = read
    Q = {i: picture(i) for i in range(6)}
    assert r.fix(dict(Q), None) == Q and r.first == 0 and seen == [6]


def test_every_place_of_a_tile_is_seen():
    c = w.cut(Image.fromarray((np.arange(768 * 768).reshape(768, 768) % 251).astype(np.uint8)))
    assert len(c) == 11**2 and {q.shape for q in c} == {(224, 224, 3)}
    assert len(w.cut(Image.new("RGB", (1024, 768)))) == 11 * 16
    m = np.zeros((768, 768, 3), np.uint8)
    m[700:720, 100:160] = 255
    assert sum(q.any() for q in w.cut(Image.fromarray(m))) >= 1


def test_the_finished_painting_is_looked_at_once_more(read):
    r, seen = read
    im = Image.new("RGB", (1536, 1024))
    assert r.look(im) is im and r.left == 0 and seen == [6 * 11**2]
    im.paste(picture(0, 0, 200), (1300, 780))
    r.look(im)
    assert r.left == 1


def test_the_other_painting_of_a_tile_starts_from_other_noise(read, monkeypatch):
    """האריח שבו נמצא כתב מצויר שוב מאותו מקום בתמונה, והתוצאה נכנסת לציור השלם."""
    import paint_view as pv

    r, _ = read
    seeds = []
    monkeypatch.setattr(
        pv,
        "paint",
        lambda p, im, d, say, strength, seed, scale, gabled: (
            seeds.append((seed, im.getpixel((0, 0))[2]))
            or Image.new("RGB", im.size, (7, 0, 90) if len(seeds) == 2 else (40, 0, 0))
        ),
    )
    im = Image.fromarray(np.tile(np.arange(1536)[None, :, None] // 8, (768, 1, 3)).astype(np.uint8))
    q = np.asarray(pv.tiled(None, im, np.full((768, 1536), 50.0), "x", 0.5, 1, 1.0, read=r))
    assert (
        [s for s, _ in seeds] == [1, 1, 1, 11]
        and seeds[3][1] == seeds[1][1]
        and r.first == 1
        and np.abs(q[..., 0].astype(int) - 40).max() <= 1
    )


def test_the_label_says_when_writing_may_be_left():
    import labels, period

    S = period.sheets()
    k = next(iter(S))
    say = lambda **m: labels.painting(k, S, dict(kept=0.98, openings=8, there=8, **m))
    assert "כתב" in say(written=[2, 1]) and "כתב" not in say(written=[2, 0]) + say()


def test_the_layer_that_was_learned():
    """השכבה השמורה: 1024 משקלים, ומה שהיא מצאה בכתב שהצייר המציא באמת ובאריחים נקיים."""
    q = json.loads(w.LAYER.read_text(encoding="utf-8"))
    assert (
        len(q["w"]) == 1024
        and q["real"]["found"] == q["real"]["written"] >= 10
        and q["real"]["wrong"] <= 0.1 * q["real"]["clean"]
        and q["auc"] > 0.95
    )


def test_a_pasted_word_is_found_and_the_same_wall_without_it_is_not():
    """מודל הראייה האמיתי, על קיר שמצויר כאן. מדלג כשהמשקלים לא על הדיסק."""
    import glob
    from writing_fit import FONTS, write

    if not FONTS or not glob.glob(
        str(
            Path.home()
            / ".cache/huggingface/hub/models--stable-diffusion-v1-5--stable-diffusion-v1-5/snapshots/*/safety_checker/model.fp16.safetensors"
        )
    ):
        pytest.skip("no weights")
    r = np.random.default_rng(1)
    from scipy import ndimage as ni

    n = ni.gaussian_filter(r.standard_normal((224, 224)), 6)
    a = (np.array([150, 140, 120]) + (n / n.std() * 6)[..., None]).clip(0, 255).astype(np.uint8)
    a[::28] = a[::28] * 0.8
    eye = w.Eye()
    eye.at = "cpu"
    q = w.Reader(eye)
    s = q([Image.fromarray(a), *(Image.fromarray(write(a, r)) for _ in range(8))])
    assert s[0] < q.most and np.median(s[1:]) > q.most and np.median(s[1:]) > s[0] + 2

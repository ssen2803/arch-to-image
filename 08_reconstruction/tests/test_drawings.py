"""הפרדה בין התוכנית לציורים שלידה."""

import io, json, sys
from pathlib import Path
import numpy as np, pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import drawings as dr, from_plan as fp

MODEL = (Path(__file__).resolve().parents[2] / "07_plan_measure/models/plan_graph_v5.pkl").exists()


def picture(section=True):
    """תוכנית של חדר אחד (6 על 5 מ', 20 פיקסלים למטר), ומתחתיה חתך: קרקע ושני קירות מהצד."""
    im = Image.new("L", (400, 400), 255)
    d = ImageDraw.Draw(im)
    d.rectangle((60, 40, 180, 140), outline=0, width=14)
    if section:
        d.rectangle((60, 260, 340, 276), fill=0)
        d.rectangle((80, 190, 96, 260), fill=0)
        d.rectangle((300, 190, 316, 260), fill=0)
    return im


L = [dict(kind="plan", box=[50, 30, 190, 150]), dict(kind="section", box=[50, 180, 350, 290])]
BOTH = [dict(L[0], seen=2.0), dict(L[1], seen=-2.0)]


def test_the_section_is_wiped_and_the_plan_stays():
    g = np.asarray(picture())
    o, gone = dr.wipe(g, L)
    assert (o[180:] == 255).all() and (o[:160] == g[:160]).all() and gone[190:276].any() and not gone[:160].any()


def test_a_wall_that_crosses_the_box_stays_whole():
    """התיבה של התוכנית קצרה מדי ב-20 פיקסלים, והתיבה של החתך גדולה מדי: קו שייך לציור שיש בו יותר ממנו."""
    g = np.asarray(picture())
    o, _ = dr.wipe(g, [dict(kind="plan", box=[50, 30, 190, 120]), dict(kind="section", box=[40, 125, 360, 290])])
    assert (o[:145] == g[:145]).all() and (o[185:] == 255).all()


def test_on_grey_paper_the_wiped_part_gets_the_shade_of_the_paper(tmp_path):
    """לבן בתוך סריקה אפורה הופך את הנייר שנשאר לקיר. כך נמדדו פי 80 יותר קירות בשלושה איורים של Butler
    (results/drawings/notes.md)."""
    p = tmp_path / "p.png"
    g = (np.asarray(picture()) * 0.6 + 40).astype(np.uint8)
    o, gone = dr.wipe(g, L)
    assert gone[190:276].any() and set(np.unique(o[180:])) == {193}
    m = []
    for a in (np.asarray(picture(False)), g):
        Image.fromarray(a).save(p)
        m.append(fp.walls(p, dict(width_m=20, split="plan", drawings=L))["mask"])
    assert m[0].sum() > 4000 and (m[0] == m[1]).all()


@pytest.mark.parametrize("q", [[], None, [L[0]], [L[1]], [L[0], dict(kind="plan", box=[50, 180, 350, 290])]])
def test_nothing_is_wiped_without_a_plan_and_another_drawing(q):
    g = np.asarray(picture())
    o, gone = dr.wipe(g, q)
    assert gone is None and (o == g).all()


def test_the_scale_bar_is_never_wiped():
    g = np.asarray(picture())
    o, _ = dr.wipe(g, L, [(60, 340, 260, 276)])
    assert (o[262:275, 62:339] == g[262:275, 62:339]).all() and (o[190:255] == 255).all()


def test_boxes_are_cleaned():
    q = dr.clean(
        [
            dict(kind="plan", box=[-20, 10, 500, 200]),
            dict(kind="detail", box=[300, 90, 200, 40]),
            dict(kind="map", box=[5, 5, 7, 300]),
        ],
        400,
        300,
    )
    assert q == [dict(kind="plan", box=[0, 10, 400, 200]), dict(kind="detail", box=[200, 40, 300, 90])]


def test_a_number_in_the_section_is_not_a_place_on_the_plan():
    assert (
        dr.inside([100, 200, 130, 210], L)
        and not dr.inside([100, 90, 130, 100], L)
        and not dr.inside([10, 5, 30, 12], L)
        and not dr.inside([100, 200, 130, 210], [])
        and not dr.inside([100, 200, 130, 210], L[1:])
    )


def test_the_model_answer_becomes_boxes_in_pixels(tmp_path, monkeypatch):
    p = tmp_path / "p.png"
    picture().resize((2000, 2000)).save(p)
    sent = {}

    class A(io.BytesIO):
        def __enter__(s):
            return s

        def __exit__(s, *a):
            pass

    def answer(r, timeout):
        sent.update(json.loads(r.data))
        return A(
            json.dumps(
                dict(message=dict(content=json.dumps(dict(drawings=[dict(kind="plan", box_2d=[75, 125, 375, 475])]))))
            ).encode()
        )

    monkeypatch.setattr(dr.urllib.request, "urlopen", answer)
    assert dr.find(p) == [dict(kind="plan", box=[250, 150, 950, 750])]
    assert (
        sent["options"]["temperature"] == 0 and sent["options"]["use_mmap"] and len(sent["messages"][0]["images"]) == 1
    )


def test_only_a_figure_with_a_section_is_asked_about_and_a_bad_answer_changes_nothing(tmp_path, monkeypatch):
    p = tmp_path / "x.png"
    picture().save(p)
    calls = []
    monkeypatch.setattr(dr, "find", lambda p: calls.append(p) or L)
    monkeypatch.setattr(dr, "judge", lambda im, q: [2.0, -2.0])
    assert (
        fp.pictured(p, dict(contains_section_drawing=False)) == []
        and not calls
        and fp.pictured(p, dict(contains_section_drawing=True)) == BOTH
    )

    def bad(*a):
        raise OSError("no weights")

    monkeypatch.setattr(dr, "judge", bad)
    assert fp.pictured(p, dict(contains_section_drawing=True)) == L  # בלי CLIP אין דעה שנייה, והמשתמש בוחר
    monkeypatch.setattr(dr, "find", bad)
    assert fp.pictured(p, dict(contains_section_drawing=True)) == []


@pytest.mark.skipif(not MODEL, reason="המודל של שלב 07 לא הותקן")
def test_only_the_plan_is_measured_when_the_user_asks(tmp_path):
    p = tmp_path / "p.png"
    picture().save(p)
    q = dict(
        width_m=20,
        north="up",
        split="plan",
        drawings=L,
        labels=[dict(kind="L", num="5", box=[110, 85, 130, 95]), dict(kind="W", num="7", box=[190, 215, 210, 225])],
    )
    g, _, r = fp.excavated(p, q)
    assert (
        r["others"] == ["section"]
        and r["split"]
        and r["size_m"][1] < 6
        and [l["num"] for l in r["loci"]] == ["5"]
        and r["gone"].any()
    )
    g2, _, r2 = fp.excavated(p, dict(q, split="all"))
    assert (
        r2["others"] == ["section"]
        and not r2["split"]
        and r2["gone"] is None
        and r2["size_m"][1] > 10
        and g2.sum() > g.sum()
        and len(r2["loci"]) == 2
        and (r["chose"], r2["chose"]) == ("plan", "all")
        and not r2["agree"]
    )
    g3, _, r3 = fp.excavated(p, dict(q, split=None, drawings=BOTH))
    assert (
        r3["agree"] and not r3["split"] and r3["chose"] is None and g3.shape == g2.shape and (g3 == g2).all()
    )  # שני המודלים מסכימים והמשתמש לא בחר: הדף ממליץ, ושום דבר לא נמחק


def test_only_the_user_separates_and_the_advice_needs_two_models_that_agree():
    of = lambda L, split=None: fp.drawings_of(dict(drawings=L, split=split))
    a, b = BOTH
    assert (
        of(BOTH) == []
        and of(BOTH, "all") == []
        and of(BOTH, "plan") == BOTH
        and dr.agreed(BOTH)
        and of(L) == []
        and of(L, "plan") == L
        and of([]) == []
        and fp.drawings_of({}) == []
    )
    assert (
        not dr.agreed([a])
        and not dr.agreed([b])
        and not dr.agreed([a, dict(b, seen=0.8)])
        and not dr.agreed([a, dict(b, seen=-0.2)])
        and not dr.agreed([dict(a, seen=0.3), b])
        and not dr.agreed([dict(L[0], seen=-2.0), dict(L[1], seen=2.0)])
    )  # החליפו, או לא בטוחים


def test_every_drawing_is_shown_to_the_eye_alone_on_white():
    a = dr.alone(picture(), L[0]["box"])
    assert a.shape == (224, 224, 3) and a[0].min() == 255 and a.min() == 0
    b = dr.alone(Image.fromarray((np.asarray(picture()) * 0.4 + 120).astype(np.uint8)), L[0]["box"])
    assert np.abs(a.astype(int) - b).mean() < 3  # נייר אפור ודיו בהיר נראים אותו דבר


def test_the_second_opinion_is_a_plain_linear_layer(monkeypatch, tmp_path):
    q = json.loads(dr.LAYER.read_text(encoding="utf-8"))
    assert len(q["w"]) == 1024 and set(q["plans_and_others_by_book"]) == {
        "butler1913",
        "vogue1",
        "brunnow2",
        "briggs1924",
        "mau1899",
        "vanmillingen1912",
        "synthetic",
    }
    f = tmp_path / "layer.json"
    f.write_text(json.dumps(dict(w=[1.0, 0], b=-0.5)))
    monkeypatch.setattr(dr, "LAYER", f)
    monkeypatch.setattr(dr, "EYE", [lambda c: np.array([[len(c), 9.0]] * len(c))])
    assert dr.judge(picture(), L) == [1.5, 1.5] and dr.judge(picture(), []) == []


def test_the_wiped_drawing_is_pale_in_the_picture(tmp_path):
    p, o = tmp_path / "p.png", tmp_path / "o.png"
    picture().save(p)
    g = np.asarray(picture())
    _, gone = dr.wipe(g, L)
    fp.overlay(p, np.zeros(g.shape, bool), None, o, gone=gone)
    a = np.asarray(Image.open(o).convert("L"))
    assert a[268, 200] > 150 and a[45, 100] < 60


def test_the_truth_of_a_figure_is_the_whole_picture_with_everything_outside_the_plans_erased(tmp_path):
    import drawings_test as dt

    p = tmp_path / "p.png"
    im = picture()
    im.save(p)
    W, H = im.size
    x0, y0, x1, y1 = L[0]["box"]
    m = (x0 + x1) / 2
    box = lambda *b: [v / s for v, s in zip(b, (W, H) * 2)]
    q = dict(style="solid_fill", drawings=L)
    one, two = (
        dt.measure(p, q, 20, [box(x0 - 5, y0 - 5, x1 + 5, y1 + 5)]),
        dt.measure(p, q, 20, [box(x0 - 5, y0 - 5, m, y1 + 5), box(m, y0 - 5, x1 + 5, y1 + 5)]),
    )
    # שתי מסגרות שמכסות את אותה תוכנית נותנות אותה אמת
    assert one == two and one["got"] == 1 and one["extra"] == 0 and one["extra_before"] > 0.3

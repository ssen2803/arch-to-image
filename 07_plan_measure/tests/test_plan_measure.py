"""בדיקות לקריאת תוכניות ולהשוואה. רק נתונים סינתטיים, בלי רשת ובלי המודל המקומי."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare_to_plans import best_overlap, loci_keys, rasterize, shuffled, wall_thickness  # noqa: E402
from plan_cv import binarize, find_scale_bars, iou, structure_mask, wall_stats  # noqa: E402
from read_plan_vlm import SCHEMA, parsed  # noqa: E402
from synth_plans import make_plan  # noqa: E402


@pytest.fixture(scope="module")
def plan():
    return make_plan(1000, style="outline")


def test_scale_bar_found_on_synthetic(plan):
    g = np.asarray(plan.image)
    b = find_scale_bars(binarize(g))[0]
    true_len = plan.bar_px[1] - plan.bar_px[0]
    assert not b.vertical
    assert abs(b.length_px - true_len) <= 0.05 * true_len + 3


def test_scale_bar_vertical(plan):
    g = np.ascontiguousarray(np.asarray(plan.image).T)  # אותה תוכנית, מסובבת: הסרגל לאורך הצד
    b = find_scale_bars(binarize(g))[0]
    true_len = plan.bar_px[1] - plan.bar_px[0]
    assert b.vertical
    assert abs(b.length_px - true_len) <= 0.05 * true_len + 3


def test_structure_mask_matches_truth(plan):
    g = np.asarray(plan.image)
    b = find_scale_bars(binarize(g))[0]
    r = structure_mask(g, b.length_px / plan.bar_m, exclude=[(b.x0, b.x1, b.y0, b.y1)])
    assert iou(r.mask, plan.wall_mask) > 0.6


def test_a_black_and_white_picture_has_ink():
    """בלי אפורים הסף יוצא על השחור עצמו, ופעם כל התמונה נחשבה ריקה."""
    g = np.full((60, 60), 255, np.uint8)
    g[20:30, 5:55] = 0
    assert (binarize(g) == (g == 0)).all()
    h = np.where(g == 0, 40, 230).astype(np.uint8)
    assert (binarize(h) == (g == 0)).all()


def test_wall_thickness_on_drawn_walls():
    s = 50.0  # 50 פיקסלים למטר, קירות של 0.6 מ'
    im = Image.new("1", (800, 600), 0)
    d = ImageDraw.Draw(im)
    d.rectangle((100, 100, 700, 130), fill=1)
    d.rectangle((100, 100, 130, 500), fill=1)
    d.rectangle((400, 300, 700, 330), fill=1)
    st = wall_stats(np.asarray(im, dtype=bool), s)
    assert abs(st["thickness_median_m"] - 0.6) < 0.1


def _toy_layout():
    return {
        "area": {"width_m": 10, "height_m": 8},
        "elements": [
            {"class": "wall", "shape": "rect", "bbox": {"x": 0, "y": 0, "w": 10, "h": 0.6}},
            {"class": "wall", "shape": "rect", "bbox": {"x": 0, "y": 0, "w": 0.6, "h": 8}},
            {"class": "installation", "shape": "ellipse", "bbox": {"x": 5, "y": 4, "w": 1, "h": 1}},
        ],
    }


def test_rasterize_north_up_and_overlap_is_perfect():
    L = _toy_layout()
    E = rasterize(L["elements"], 10, 8, 20)
    assert E.shape == (160, 200)
    assert E[-1, 100] and not E[0, 100]  # הקיר הדרומי (y=0) בשורה התחתונה
    P = np.zeros((400, 500), bool)
    P[100:260, 150:350] = E
    m = best_overlap(P, E, [0])
    assert m["precision"] == pytest.approx(1.0)


def test_best_overlap_finds_rotation():
    E = rasterize(_toy_layout()["elements"], 10, 8, 20)
    P = np.zeros((400, 400), bool)
    R = np.rot90(E, 1)
    P[50 : 50 + R.shape[0], 60 : 60 + R.shape[1]] = R
    m = best_overlap(P, E, [0, 1, 2, 3])
    assert m["k"] == 1 and m["precision"] == pytest.approx(1.0)


def test_shuffle_keeps_sizes_inside_area():
    L = _toy_layout()
    rng = np.random.default_rng(0)
    for _ in range(20):
        for a, b in zip(L["elements"], shuffled(L["elements"], 10, 8, rng)):
            assert (a["bbox"]["w"], a["bbox"]["h"]) == (b["bbox"]["w"], b["bbox"]["h"])
            assert 0 <= b["bbox"]["x"] <= 10 - b["bbox"]["w"] + 1e-9
            assert 0 <= b["bbox"]["y"] <= 8 - b["bbox"]["h"] + 1e-9


def test_wall_thickness_from_layout():
    assert wall_thickness(_toy_layout()["elements"]) == pytest.approx(0.6)
    assert wall_thickness([]) is None


def test_loci_keys_match_by_number():
    assert loci_keys(["W50", "L 105", "1203"]) == {"#50", "#105", "#1203"}
    assert loci_keys(["7", None, ""]) == set()  # ספרה אחת לבדה היא רעש, לא לוקוס
    assert loci_keys(["W50"]) & loci_keys(["50"])


def test_vlm_schema_is_closed():
    assert set(SCHEMA["required"]) == set(SCHEMA["properties"])
    assert "none" in SCHEMA["properties"]["north_arrow_direction"]["enum"]


# ---------------------------------------------------------------- גרסה 2: דפוסי הכשל מהבקרה האנושית
from plan_cv import _close_r, _is_texture, _open_r  # noqa: E402
from synth_plans import VLM_STYLE  # noqa: E402
from compare_loci import _rigid_rmse, arrangement_test, match  # noqa: E402
from plan_text import answered, parse_locus  # noqa: E402


def _mask_for(p, style):
    g = np.asarray(p.image)
    x0, x1, y = p.bar_px
    ex = [(int(x0), int(x1), int(y - 8), int(y + 8))]
    return structure_mask(g, p.px_per_m, exclude=ex, style=VLM_STYLE[style], text_boxes=p.meta["text_boxes"]).mask


@pytest.mark.parametrize("style,min_iou", [("light_gray", 0.7), ("loose_stones", 0.4), ("double_line", 0.5)])
def test_v2_handles_qa_failure_modes(style, min_iou):
    p = make_plan(
        1000 + 7 + ["outline", "gray", "solid", "double_line", "light_gray", "loose_stones"].index(style),
        style=style,
        realism=True,
    )
    assert iou(_mask_for(p, style), p.wall_mask) > min_iou


def test_texture_is_mosaic_not_stone_wall():
    mesh = np.zeros((200, 200), bool)
    mesh[::6, :] = True
    mesh[:, ::6] = True  # רשת של תאים של 5 פיקסלים: 0.1 מ' ב-50 פיקסלים למטר
    assert _is_texture(mesh, 50.0)
    wall = np.zeros((60, 400), bool)
    for x in range(0, 400, 22):  # אבנים של 0.4 מ' בקו מתאר, צמודות
        wall[5:55, x : x + 21] = True
        wall[7:53, x + 2 : x + 19] = False
    assert not _is_texture(wall, 50.0)


def test_edt_morphology_matches_disk_ops():
    from plan_cv import _disk
    from scipy import ndimage as ndi

    rng = np.random.default_rng(1)
    m = ndi.binary_dilation(rng.random((80, 80)) > 0.97, iterations=3)
    for r in (2, 4):
        inner = (slice(2 * r, -2 * r), slice(2 * r, -2 * r))  # בשוליים scipy מכרסם, וההתמרה לא: הבדל מכוון
        assert (np.mean(_open_r(m, r) == ndi.binary_opening(m, structure=_disk(r)))) > 0.95
        assert (np.mean(_close_r(m, r)[inner] == ndi.binary_closing(m, structure=_disk(r))[inner])) > 0.97


def test_parse_locus():
    assert parse_locus("W12") == ("W", "12")
    assert parse_locus("L 105") == ("L", "105")
    assert parse_locus("1203") == (None, "1203")
    assert parse_locus("+12.34") is None and parse_locus("") is None and parse_locus("7") is None


def _pts_layout(pts):
    return [
        {"class": "wall", "locus": f"W{10 + i}", "bbox": {"x": x - 0.5, "y": y - 0.5, "w": 1, "h": 1}}
        for i, (x, y) in enumerate(pts)
    ]


def test_rigid_rmse_ignores_rotation_and_shift():
    A = np.array([[0, 0], [4, 0], [4, 3], [0, 5.0]])
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    assert _rigid_rmse(A, A @ R.T + [10, -3]) == pytest.approx(0, abs=1e-9)


def test_arrangement_test_separates_correct_from_shuffled():
    pts = [(0, 0), (6, 1), (2, 7), (9, 8), (5, 4), (1, 12)]
    els = _pts_layout(pts)
    s, H = 20.0, 400
    labels = [
        {"kind": "W", "num": str(10 + i), "box": [x * s - 5, H - y * s - 5, x * s + 5, H - y * s + 5]}
        for i, (x, y) in enumerate(pts)
    ]
    pairs = match(els, labels)
    assert len(pairs) == 6
    good = arrangement_test(pairs, s, H, "up")
    assert good["rmse_m"] < 0.1 and good["p_value"] < 0.05
    shuffled_labels = [dict(lb, num=labels[(i + 2) % 6]["num"]) for i, lb in enumerate(labels)]
    bad = arrangement_test(match(els, shuffled_labels), s, H, "up")
    assert bad["p_value"] > 0.05


def test_match_respects_letter():
    els = [{"class": "wall", "locus": "W12", "bbox": {"x": 0, "y": 0, "w": 1, "h": 1}}]
    assert match(els, [{"kind": "L", "num": "12", "box": [0, 0, 1, 1]}]) == []
    assert len(match(els, [{"kind": None, "num": "12", "box": [0, 0, 1, 1]}])) == 1


def test_erase_text_keeps_wall_next_to_label():
    from PIL import Image, ImageDraw, ImageFont
    from plan_cv import erase_text

    im = Image.new("L", (300, 120), 255)
    d = ImageDraw.Draw(im)
    d.rectangle([20, 60, 280, 80], fill=0)  # קיר
    f = ImageFont.load_default()
    d.text((100, 40), "W12", fill=0, font=f)  # תווית צמודה לקיר
    box = d.textbbox((100, 40), "W12", font=f)
    out = erase_text(np.asarray(im), [box])
    assert (out[62:78, 22:278] < 128).mean() > 0.99  # הקיר שלם
    assert (out[box[1] : box[3], box[0] : box[2]] < 128).sum() == 0 or box[3] >= 60  # הטקסט נמחק (אם לא נוגע בקיר)


# ------------------------------------------------------------------ גרסה 3 (סבב בקרה 2)
from plan_cv import _glyphs, gap_close, long_lines, open_stones  # noqa: E402
from synth_plans import ALL_STYLES2  # noqa: E402


def _mask2(p, style, **kw):
    g = np.asarray(p.image)
    x0, x1, y = p.bar_px
    ex = [(int(x0), int(x1), int(y - 8), int(y + 8))]
    return structure_mask(
        g, p.px_per_m, exclude=ex, style=VLM_STYLE[style], text_boxes=p.meta["text_boxes_read"], **kw
    ).mask


@pytest.mark.parametrize("style,min_iou", [("open_stones", 0.35), ("two_face", 0.5)])
def test_v3_handles_round2_failure_modes(style, min_iou):
    p = make_plan(1000 + 7 + ALL_STYLES2.index(style), style=style, realism=2)
    m3 = _mask2(p, style)
    m2 = _mask2(p, style, open_outlines=False, core_m=0)  # בלי שני התיקונים של גרסה 3
    assert iou(m3, p.wall_mask) > min_iou
    assert iou(m3, p.wall_mask) > iou(m2, p.wall_mask) + 0.1


def test_open_stone_outline_becomes_stone_but_comb_does_not():
    s = 50.0
    im = Image.new("1", (300, 120), 0)
    d = ImageDraw.Draw(im)
    d.line([(20, 20), (45, 20), (45, 40), (20, 40)], fill=1)  # אבן של 0.5x0.4 מ' בלי צלע שמאלית
    d.line([(150, 60), (290, 60)], fill=1)  # מסרק: קו עם 12 שיניים
    for x in range(155, 290, 11):
        d.line([(x, 60), (x, 72)], fill=1)
    ink = np.asarray(im, dtype=bool)
    st = open_stones(ink, s, line_m=None)
    assert st[23:38, 23:43].mean() > 0.9
    assert st[:, 140:].sum() == 0


def test_long_lines_any_angle():
    s = 50.0
    im = Image.new("1", (400, 400), 0)
    d = ImageDraw.Draw(im)
    d.line([(10, 390), (380, 150)], fill=1)  # קו אלכסוני של כ-8.8 מ'
    d.line([(50, 50), (75, 60)], fill=1)  # צלע של אבן, כחצי מטר
    ink = np.asarray(im, dtype=bool)
    ll = long_lines(ink, s)
    assert ll[200:, :].sum() > 0.8 * ink[200:, :].sum()
    assert ll[40:70, 40:80].sum() == 0


def test_glyph_guard_needs_a_row_of_letter_sized_parts():
    objs = [
        (slice(10, 22), slice(10, 18)),
        (slice(10, 22), slice(20, 28)),  # שתי "אותיות" צמודות בשורה
        (slice(100, 112), slice(100, 108)),  # "אות" בודדת
        (slice(200, 240), slice(200, 230)),
    ]  # אבן גדולה
    assert _glyphs(objs, 12.0) == {1, 2}


def test_gap_close_bridges_short_gap_only():
    s = 50.0
    m = np.zeros((200, 600), bool)
    m[80:110, 20:200] = True
    m[80:110, 220:400] = True  # רווח של 0.4 מ'
    m[80:110, 460:590] = True  # רווח של 1.2 מ' (פתח)
    out = gap_close(m, s, 0.6)
    assert out[85:105, 200:220].mean() > 0.8
    assert out[85:105, 410:450].mean() < 0.1


def test_continuity_counts_whole_walls_only():
    from eval_synth import continuity

    s = 50.0
    ids = np.zeros((200, 400), np.int32)
    ids[20:50, 20:380] = 1  # קיר 1
    ids[120:150, 20:380] = 2  # קיר 2
    m = np.zeros(ids.shape, bool)
    m[20:50, 20:380] = True  # קיר 1 נמצא כחתיכה אחת
    m[120:150, 20:190] = True  # קיר 2 נמצא בשתי חתיכות
    m[120:150, 210:380] = True
    c = continuity(m, ids, s)
    assert c["walls"] == 2 and c["continuous_share"] == 0.5
    assert c["frags_per_found_wall"] == 1.5


def test_level2_generator_reads_part_of_the_text_and_tags_walls():
    p = make_plan(4242, style="two_face", realism=2)
    tb, rd = p.meta["text_boxes"], p.meta["text_boxes_read"]
    assert set(map(tuple, rd)) <= set(map(tuple, tb)) and len(rd) < len(tb)
    ids = p.meta["wall_ids"]
    assert ids.max() >= 3
    assert ((ids > 0) & ~p.wall_mask).sum() == 0  # כל פיקסל של קיר מתויג שייך למסכת האמת


def test_stray_counts_mask_far_from_walls_and_installations():
    from eval_synth import stray

    s = 50.0
    walls = np.zeros((200, 400), bool)
    walls[20:50, 20:380] = True
    other = np.zeros_like(walls)
    other[120:160, 20:60] = True  # מתקן: לא קיר, אבל גם לא לכלוך
    m = walls.copy()
    m[50:55, 20:380] = True  # עיבוי של 0.1 מ' לאורך הקיר: לא לכלוך
    m[120:160, 20:60] = True  # המתקן
    m[150:190, 300:340] = True  # כתם רחוק מכל דבר: לכלוך
    r = stray(m, walls, other, s)
    assert abs(r["stray_m2"] - 40 * 40 / s / s) < 1e-9
    assert r["dirty"] and 0.05 < r["stray_share"] < 0.2
    assert not stray(walls, walls, other, s)["dirty"]


def test_level2_generator_marks_installations_apart_from_walls():
    p = make_plan(4243, style="outline", realism=2)
    om = p.meta["other_mask"]
    assert om.shape == p.wall_mask.shape


def test_v4_less_clutter_than_v3_where_round3_failed():
    """סבב 3: בתוכנית בסגנון שגרסה 2 כבר הצליחה בו, גרסה 3 הוסיפה כתמים על קווקוו של רצפה. גרסה 4 פחות."""
    from eval_synth import stray

    p = make_plan(1000 + 7 * 7 + ALL_STYLES2.index("outline"), style="outline", realism=2)
    m3 = _mask2(p, "outline", core_m=0.4, open_group_m=0.06)  # הפרמטרים של גרסה 3
    m4 = _mask2(p, "outline")
    s3 = stray(m3, p.wall_mask, p.meta["other_mask"], p.px_per_m)["stray_m2"]
    s4 = stray(m4, p.wall_mask, p.meta["other_mask"], p.px_per_m)["stray_m2"]
    assert s4 < s3 - 1.0
    assert iou(m4, p.wall_mask) >= iou(m3, p.wall_mask) - 0.02


def test_an_answer_that_was_cut_keeps_what_was_read():
    """באיור עם הרבה מספרים התשובה של המודל נחתכת. מה שנקרא בשלמותו נשאר, ומספר שחוזר נספר פעם אחת."""
    full = '{"scale_bar_total_m": 5, "wall_drawing_style": "hatched", "contains_section_drawing": true, "loci_labels": ["L105", "W 12", "L105", "1203'
    assert parsed(full) == {
        "scale_bar_total_m": 5,
        "wall_drawing_style": "hatched",
        "contains_section_drawing": True,
        "loci_labels": ["L105", "W 12"],
    }
    assert parsed(full + '"]}')["loci_labels"] == ["L105", "W 12", "L105", "1203"]  # תשובה שלמה לא משתנה
    with pytest.raises(ValueError):
        parsed('{"scale_bar_total_m": 5, "wall_draw')
    assert (
        answered('{"rows": [{"row": 1, "text": "L105"}, {"row": 2, "text": ""}, {"row": 3, "te')
        == [{"row": 1, "text": "L105"}, {"row": 2, "text": ""}]
        and answered('{"rows": []}') == []
    )


# ---------------------------------------------------------------- מודל שפה שנתקע על אות שחוזרת בלי סוף
STUCK = b'{"error":"prediction aborted, token repeat limit reached"}'


class _Model:
    """במקום השרת: כל קופסה היא ריבוע אפור, והאפור שלו הוא המספר שלה. bad: קופסאות שהמודל נתקע עליהן."""

    def __init__(self, monkeypatch, bad=(), error=STUCK):
        import urllib.request

        self.bad, self.error, self.sheets = set(bad), error, []
        monkeypatch.setattr(urllib.request, "urlopen", self.open)

    def open(self, req, timeout=None):
        import base64, io, json, urllib.error
        from PIL import Image

        q = json.loads(req.data)
        im = np.asarray(Image.open(io.BytesIO(base64.b64decode(q["messages"][0]["images"][0]))).convert("L"))
        nums = [int(np.median(im[y + 12 : y + 32, 66:74])) for y in range(0, len(im), 44)]
        self.sheets.append(nums)
        if self.bad & set(nums):
            raise urllib.error.HTTPError("http://localhost", 500, "Internal Server Error", {}, io.BytesIO(self.error))
        rows = [dict(row=i, text=f"L{n}") for i, n in enumerate(nums, 1)]
        return io.BytesIO(json.dumps(dict(message=dict(content=json.dumps(dict(rows=rows))))).encode())


def _boxes(n):
    g = np.full((40, 60 * n), 255, np.uint8)
    for i in range(n):
        g[:, 60 * i : 60 * i + 60] = 100 + 5 * i
    return g, [(60 * i + 15, 12, 60 * i + 45, 28) for i in range(n)]


def test_a_box_that_stops_the_model_does_not_take_the_others_with_it(monkeypatch):
    from plan_text import read_boxes

    g, B = _boxes(14)
    m = _Model(monkeypatch)
    want = [f"L{100 + 5 * i}" for i in range(14)]
    assert read_boxes(g, B) == want and [len(s) for s in m.sheets] == [12, 2]
    m = _Model(monkeypatch, bad=[125])
    assert read_boxes(g, B) == [*want[:5], "", *want[6:]]
    assert len(m.sheets) < 12  # חצאים, ולא שורה אחר שורה
    assert read_boxes(g, []) == []


def test_another_error_of_the_model_is_not_hidden(monkeypatch):
    import urllib.error
    from plan_text import read_boxes

    g, B = _boxes(3)
    _Model(monkeypatch, bad=[105], error=b'{"error":"model requires more system memory"}')
    with pytest.raises(urllib.error.HTTPError):
        read_boxes(g, B)


def test_a_plan_that_stops_the_model_is_asked_again(tmp_path, monkeypatch):
    import json, read_plan_vlm as rv
    from PIL import Image

    Image.new("L", (80, 60), 255).save(tmp_path / "p.png")
    sent, left = [], [2]

    def answer(body, timeout):
        sent.append(body["options"])
        left[0] -= 1
        return None if left[0] >= 0 else json.dumps(dict(scale_bar_total_m=10))

    monkeypatch.setattr(rv, "answer", answer)
    assert rv.read_plan(tmp_path / "p.png")["scale_bar_total_m"] == 10
    assert [q["temperature"] for q in sent] == [0, 0.3, 0.3] and sent[1]["seed"] != sent[2]["seed"]
    left[0] = 9
    with pytest.raises(OSError):
        rv.read_plan(tmp_path / "p.png")

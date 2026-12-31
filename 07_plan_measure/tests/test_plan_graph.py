"""בדיקות לגרסה 5 (גרף הרכיבים). רק נתונים סינתטיים."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plan_cv  # noqa: E402
import plan_graph as pg  # noqa: E402
from synth_plans import ALL_STYLES2, VLM_STYLE, make_plan  # noqa: E402


def _ctx(p, style):
    g = np.asarray(p.image)
    tb = p.meta["text_boxes_read"]
    bars = plan_cv.find_scale_bars(plan_cv.binarize(g))
    ctx = plan_cv.prepare(g, p.px_per_m, exclude=[(b.x0, b.x1, b.y0, b.y1) for b in bars[:1]], text_boxes=tb)
    ctx["style"] = VLM_STYLE[style]
    ctx["loci"] = pg.read_loci(p.meta, tb)
    return ctx


@pytest.fixture(scope="module")
def open_plan():
    st = "open_stones"
    p = make_plan(1000 + 14 + ALL_STYLES2.index(st), style=st, realism=2)
    ctx = _ctx(p, st)
    return p, ctx, pg.build(ctx)


def test_graph_shapes(open_plan):
    _, _, G = open_plan
    assert G.X.shape == (len(G.ids), len(pg.NODE_NAMES))
    assert G.F.shape == (len(G.E), len(pg.EDGE_NAMES))
    assert G.EP.shape == (len(G.E), 4)
    assert len(G.E) > 0 and G.E.min() >= 0 and G.E.max() < len(G.ids)
    assert (G.E[:, 0] != G.E[:, 1]).all()
    assert np.isfinite(G.X).all() and np.isfinite(G.F).all()


def test_oracle_beats_v4_on_open_stones(open_plan):
    """עם התוויות האמיתיות במקום המסווגים, הגרף מגיע הרבה מעבר לגרסה 4: התקרה של השיטה."""
    p, ctx, G = open_plan
    yN, yE = pg.labels(G, p.wall_mask, p.meta.get("other_mask"))
    assert (yN == 1).mean() > 0.1 and (yE == 1).any()
    m = plan_cv.finish_graph(pg.render(G, yN == 1, yE == 1), ctx).mask
    v4 = plan_cv.structure_mask(
        np.asarray(p.image), p.px_per_m, style=VLM_STYLE["open_stones"], text_boxes=p.meta["text_boxes_read"]
    ).mask
    assert plan_cv.iou(m, p.wall_mask) > plan_cv.iou(v4, p.wall_mask) + 0.1


def test_read_loci_deterministic(open_plan):
    p, _, _ = open_plan
    a = pg.read_loci(p.meta, p.meta["text_boxes_read"])
    b = pg.read_loci(p.meta, p.meta["text_boxes_read"])
    assert a == b
    assert {x["kind"] for x in a} <= {"W", "L"}
    assert pg.read_loci(p.meta, []) == []


def test_read_loci_keeps_about_a_fifth_of_w():
    """בתוכניות האמיתיות W נדירה, ולכן הקריאה המדומה משאירה כ-20% מתוויות ה-W שנקראו, ואת כל ה-L."""
    w_read = w_kept = l_read = l_kept = 0
    for i, st in enumerate(ALL_STYLES2):
        p = make_plan(5000 + i, style=st, realism=2)
        got = {tuple(b) for b in p.meta["text_boxes_read"]}
        lab = [x for x in p.meta["labels"] + p.meta.get("extra_texts", []) if tuple(x["box"]) in got]
        w_read += sum(x["text"][:1] == "W" for x in lab)
        l_read += sum(x["text"][:1] == "L" for x in lab)
        kept = pg.read_loci(p.meta, p.meta["text_boxes_read"])
        w_kept += sum(x["kind"] == "W" for x in kept)
        l_kept += sum(x["kind"] == "L" for x in kept)
    assert w_read >= 20 and l_kept == l_read
    assert 0.05 <= w_kept / w_read <= 0.4


def _two_stones(loci):
    im = Image.new("L", (400, 300), 255)
    d = ImageDraw.Draw(im)
    d.rectangle((100, 100, 139, 139), fill=0)
    d.rectangle((160, 100, 199, 139), fill=0)  # רווח של 20 פיקסלים = 0.2 מ'
    ctx = plan_cv.prepare(np.asarray(im.filter(ImageFilter.GaussianBlur(1))), 100.0)  # גווני ביניים, כמו בסריקה
    ctx["style"], ctx["loci"] = "solid_fill", loci
    G = pg.build(ctx)
    return G, pg.render(G, np.ones(len(G.ids), bool), np.ones(len(G.E), bool))


def test_bridge_fills_gap_without_label():
    G, m = _two_stones([])
    assert len(G.E) >= 1
    assert m[120, 150]


def test_no_bridge_over_locus_label():
    """גישור שמכסה מרכז של תווית L לא מצויר: לוקוס הוא שטח פתוח."""
    _, m = _two_stones([{"kind": "L", "box": [142, 112, 158, 128]}])
    assert not m[120, 150]
    assert m[120, 120] and m[120, 180]


@pytest.mark.skipif(not pg.MODEL_PATH.exists(), reason="המודל לא אומן (python 07_plan_measure/src/train_graph.py)")
def test_trained_model_through_structure_mask():
    st = "outline"
    p = make_plan(1000 + 14 + ALL_STYLES2.index(st), style=st, realism=2)
    tb = p.meta["text_boxes_read"]
    r = plan_cv.structure_mask(
        np.asarray(p.image),
        p.px_per_m,
        style=VLM_STYLE[st],
        text_boxes=tb,
        graph=pg.GraphModel.load(pg.MODEL_PATH),
        loci=pg.read_loci(p.meta, tb),
    )
    assert r.params.get("version") == 5
    assert plan_cv.iou(r.mask, p.wall_mask) > 0.6


def test_empty_image_gives_empty_mask():
    z = np.zeros((120, 160), bool)
    ctx = {
        "g": np.full(z.shape, 255, np.uint8),
        "ink": z,
        "ink0": z,
        "s": 100.0,
        "text_h": None,
        "keep_out": z,
        "style": None,
        "loci": [],
    }
    G = pg.build(ctx)
    assert len(G.ids) == 0 and len(G.E) == 0
    assert not pg.render(G, np.zeros(0, bool), np.zeros(0, bool)).any()


def _corner():
    """פס אופקי ופס אנכי מתחתיו, ברווח של 10 פיקסלים: פוגה ישרה, ופינה פנימית מימין לה."""
    im = Image.new("L", (300, 300), 255)
    d = ImageDraw.Draw(im)
    d.rectangle((100, 100, 179, 129), fill=0)
    d.rectangle((100, 140, 129, 219), fill=0)
    ctx = plan_cv.prepare(np.asarray(im.filter(ImageFilter.GaussianBlur(1))), 100.0)
    ctx["style"], ctx["loci"] = "solid_fill", []
    G = pg.build(ctx)
    pos, epos = np.ones(len(G.ids), bool), np.ones(len(G.E), bool)
    return {b: pg.render(G, pos, epos, bridge=b) for b in ("hull", "clip", "between")}


def test_bridge_modes_keep_the_straight_joint():
    m = _corner()
    for b in ("hull", "clip", "between"):
        assert m[b][135, 115], b  # בתוך הפוגה בין שני הפסים


def test_between_cuts_the_inner_corner_wedge():
    """גרסה 5.2: נקודה בפינה הפנימית רואה את שני הפסים בזווית של כ-90 מעלות, ולכן לא מגושרת."""
    m = _corner()
    assert m["between"].sum() < m["hull"].sum()
    assert (m["between"] & ~m["hull"]).sum() == 0


def _three_blobs(neighbors):
    """שתי אבנים קטנות, ופס גבוה ביניהן. הרווח בין שתי האבנים 0.61 מ', פחות מ-GMAX_M."""
    im = Image.new("L", (360, 300), 255)
    d = ImageDraw.Draw(im)
    d.rectangle((100, 140, 129, 159), fill=0)  # A
    d.rectangle((150, 60, 169, 240), fill=0)  # B, הפס שבאמצע
    d.rectangle((190, 140, 219, 159), fill=0)  # C
    ctx = plan_cv.prepare(np.asarray(im.filter(ImageFilter.GaussianBlur(1))), 100.0)
    ctx["style"], ctx["loci"] = "solid_fill", []
    G = pg.build(ctx, neighbors=neighbors)
    cx = [(sl[1].start + sl[1].stop) / 2 for sl in G.sl]
    name = {k: ("A" if x < 140 else "B" if x < 180 else "C") for k, x in enumerate(cx)}
    assert sorted(name.values()) == ["A", "B", "C"]
    return {frozenset((name[i], name[j])) for i, j in G.E}, G


def test_delaunay_no_edge_across_a_third_component():
    """גרסה 6א: בשכנות טבעית אין קשת מעל רכיב שלישי. ב-K השכנים (גרסה 5) יש, כי שתי האבנים קרובות מ-GMAX_M."""
    knn, _ = _three_blobs("knn")
    dl, G = _three_blobs("delaunay")
    assert frozenset("AC") in knn
    assert frozenset("AC") not in dl
    assert frozenset("AB") in dl and frozenset("BC") in dl
    assert G.F.shape == (len(G.E), len(pg.EDGE_NAMES)) and np.isfinite(G.F).all()


def test_delaunay_degenerate_falls_back():
    """נקודות על קו אחד (אין טריאנגולציה): build חוזר ל-K השכנים ולא נופל."""
    allp = np.array([[0, 0], [0, 5], [0, 10], [0, 15]], float)
    assert pg._delaunay_pairs(allp, np.array([0, 0, 1, 1]), 100.0) is None


def test_w_chain_features_toy():
    """גרסה 6ב: שרשרת 0-1-2 עם עוגן ב-0; צומת 3 מחובר ל-4, אבל 4 לא נחזה כקיר, ולכן 3 שרשרת של עצמו."""
    E = np.array([[0, 1], [1, 2], [3, 4], [2, 3]])
    pn = np.array([0.9, 0.9, 0.9, 0.9, 0.1])
    pe = np.array([0.9, 0.9, 0.9, 0.2])  # 2-3 מתחת לסף: לא באותה שרשרת
    boxes = np.array([[0, 10, 0, 10], [0, 10, 20, 30], [0, 10, 40, 50], [100, 110, 0, 10], [100, 110, 20, 30]], float)
    ink = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    CF = pg.chain_features(5, E, pn, pe, 0.5, 0.5, np.array([0]), ink, boxes, 100.0)
    f = {k: CF[:, i] for i, k in enumerate(pg.CHAIN_NAMES)}
    assert list(f["ch_anchor"]) == [1, 1, 1, 0, 0]
    assert list(f["ch_hop"]) == [0, 1, 2, pg.HOP_CAP, pg.HOP_CAP]
    assert list(f["ch_n_anchor"]) == [1, 1, 1, 0, 0]
    assert np.allclose(f["ch_ink_m2"], [0.06, 0.06, 0.06, 0.04, 0.05])
    assert np.isclose(f["ch_extent_m"][0], np.hypot(10, 50) / 100) and np.isclose(
        f["ch_extent_m"][3], np.hypot(10, 10) / 100
    )
    X2 = pg.edge2_matrix(np.zeros((4, 3)), E, pn, pe, CF)
    assert X2.shape == (4, 3 + 3 + 2 * len(pg.CHAIN_NAMES))
    assert X2[2, 3:5].tolist() == [0.1, 0.9]  # הקשת 3-4: מינימום ומקסימום של ההסתברות של הצמתים


def test_w_anchor_is_the_nearest_node_within_half_metre():
    pts = [np.array([[0, 0], [0, 10]]), np.array([[0, 40], [0, 45]]), np.array([[300, 300]])]
    # הראשונה: הכי קרובה לצומת 1 (5 פיקס'). השנייה: רחוקה מדי
    a = pg.w_anchors(pts, np.array([[0, 30.0], [500, 500]]), 100.0)
    assert a.tolist() == [1]
    assert pg.w_anchors(pts, None, 100.0).size == 0

"""בדיקות לפיילוט של מצפין-מפענח על פריסות סינתטיות (06_layout_prior).

מריצים:  .venv/Scripts/python.exe -m pytest 06_layout_prior/tests -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prior_data import (CHANNELS, G, RES, area_mask, dihedral, element_mask, errors_only,  # noqa: E402
                        generate, generate_courtyard, make_sample, rasterize, validate)
from prior_eval import CompletionScore, NearestPlan  # noqa: E402


def _rect(cls, x, y, w, h, shape="rect"):
    return {"class": cls, "shape": shape, "bbox": {"x": x, "y": y, "w": w, "h": h}}


# ---------------------------------------------------------------- מחולל

@pytest.mark.parametrize("seed", range(15))
def test_courtyard_passes_validator_and_has_structure(seed):
    lay = generate_courtyard(seed)
    assert not errors_only(validate(lay))
    classes = [e["class"] for e in lay["elements"]]
    assert classes.count("wall") >= 6          # ארבעה קירות חיצוניים לפחות, ועוד קירות של אגף
    assert lay["area"]["width_m"] in (12, 14, 16)


def test_generation_is_deterministic():
    assert generate("courtyard", 7) == generate("courtyard", 7)
    assert generate("random", 7) == generate("random", 7)
    assert generate("courtyard", 7) != generate("courtyard", 8)


# ---------------------------------------------------------------- רסטור

def test_rect_pixel_count_and_orientation():
    m = element_mask(_rect("wall", 2.0, 3.0, 1.0, 1.0))
    assert m.sum() == (1.0 / RES) ** 2 == 16
    rows, cols = np.nonzero(m)
    assert set(cols) == {8, 9, 10, 11}         # x=2..3 מ' -> עמודות 8..11
    assert set(rows) == {48, 49, 50, 51}       # y=3..4 מ' -> שורות בחצי התחתון (y למעלה)


def test_ellipse_inside_its_box():
    e = element_mask(_rect("pit", 4.0, 4.0, 2.0, 2.0, shape="ellipse"))
    r = element_mask(_rect("pit", 4.0, 4.0, 2.0, 2.0))
    assert 0 < e.sum() < r.sum()
    assert not (e & ~r).any()


def test_area_mask_and_channels():
    lay = {"area": {"width_m": 12, "height_m": 12}}
    assert area_mask(lay).sum() == 48 * 48
    out = rasterize([_rect("floor", 0, 0, 2, 2), _rect("installation", 0.5, 0.5, 0.5, 0.5)])
    assert out.shape == (len(CHANNELS), G, G)
    assert out[CHANNELS.index("floor")].sum() == 64
    assert out[CHANNELS.index("installation")].sum() == 4
    assert out[CHANNELS.index("wall")].sum() == 0


# ---------------------------------------------------------------- הסתרה

@pytest.mark.parametrize("kind", ["random", "courtyard"])
def test_window_mode_invariants(kind):
    rng = np.random.default_rng(0)
    for seed in range(10):
        lay = generate(kind, seed)
        s = make_sample(lay, "window", rng)
        known, area = s.x[4].astype(bool), s.x[5].astype(bool)
        assert np.array_equal(area, area_mask(lay))
        assert known.any() and not (known & ~area).any()
        assert np.array_equal(s.visible, s.target & known)       # בתוך החלון הכול גלוי, מחוצה לו כלום
        assert np.array_equal(s.region, area & ~known)
        assert np.array_equal(s.x[:4].astype(bool), s.visible)
        frac = known.sum() / area.sum()
        assert 0.2 < frac < 0.7


@pytest.mark.parametrize("kind", ["random", "courtyard"])
def test_dropout_mode_invariants(kind):
    rng = np.random.default_rng(1)
    hid = 0
    for seed in range(10):
        lay = generate(kind, seed)
        s = make_sample(lay, "dropout", rng)
        assert not s.x[4].any()                                  # שום אזור לא ידוע כשלם
        assert np.array_equal(s.region, area_mask(lay))
        assert not (s.visible & ~s.target).any()                 # הגלוי הוא תת-קבוצה של האמת
        hid += int((s.target & ~s.visible).sum())
    assert hid > 0


def test_dihedral_group():
    a = np.arange(2 * 5 * 5).reshape(2, 5, 5)
    outs = [dihedral(a, k) for k in range(8)]
    assert np.array_equal(outs[0], a)
    assert len({o.tobytes() for o in outs}) == 8
    assert np.array_equal(dihedral(dihedral(a, 1), 3), a)       # סיבוב 90 ואז 270
    assert np.array_equal(dihedral(dihedral(a, 4), 4), a)       # היפוך פעמיים


# ---------------------------------------------------------------- מדדים ו-baselines

def _one_sample():
    lay = generate("courtyard", 3)
    return lay, make_sample(lay, "window", np.random.default_rng(5))


def test_score_perfect_and_empty_prediction():
    _, s = _one_sample()
    perfect, empty = CompletionScore(), CompletionScore()
    perfect.add(s.target, s.target, s.visible, s.region)
    empty.add(s.visible, s.target, s.visible, s.region)
    tp, te = perfect.table(), empty.table()
    for c in ("wall", "floor"):
        assert tp[c]["hidden_px"] > 0
        assert tp[c]["recall"] == tp[c]["precision"] == tp[c]["iou"] == 1.0 and tp[c]["invented"] == 0.0
        assert te[c]["recall"] == 0.0 and te[c]["iou"] == 0.0 and te[c]["precision"] is None


def test_score_ignores_visible_and_known_pixels():
    _, s = _one_sample()
    sc = CompletionScore()
    outside = ~s.region[None] | s.visible
    sc.add(np.broadcast_to(outside, s.target.shape), s.target, s.visible, s.region)   # "ממציא" רק במקומות שלא נמדדים
    for c in CHANNELS:
        assert sc.table()[c]["invented"] in (0.0, None)


def test_nearest_plan_recovers_a_training_plan_under_symmetry():
    lays = [generate("courtyard", s) for s in range(12)]
    full = np.stack([rasterize(l["elements"]) & area_mask(l) for l in lays])
    area = np.stack([area_mask(l) for l in lays])
    nn_ = NearestPlan(full, area, device="cpu")
    s = make_sample(lays[4], "window", np.random.default_rng(2))
    k = 6
    vis, known, ar = dihedral(s.visible, k), dihedral(s.x[4].astype(bool), k), dihedral(s.x[5].astype(bool), k)
    pred = nn_(vis, known, ar, "window")
    assert np.array_equal(pred, dihedral(s.target, k))
    d = make_sample(lays[4], "dropout", np.random.default_rng(3))
    assert nn_(d.visible, d.x[4].astype(bool), d.x[5].astype(bool), "dropout").shape == (4, G, G)


# ---------------------------------------------------------------- טיפוסי צעצוע ותווית תקופה

@pytest.mark.parametrize("kind", ["hall", "cluster"])
def test_toy_types_valid_and_deterministic(kind):
    from prior_types import generate_any
    for seed in range(10):
        lay = generate_any(kind, seed)
        assert not errors_only(validate(lay))
        assert sum(e["class"] == "wall" for e in lay["elements"]) >= 4
    assert generate_any(kind, 3) == generate_any(kind, 3)
    assert generate_any(kind, 3) != generate_any(kind, 4)


def test_toy_types_differ_from_each_other():
    from prior_types import TYPES, generate_any
    walls = {k: np.mean([rasterize(generate_any(k, s)["elements"])[0].mean() for s in range(20)]) for k in TYPES}
    assert walls["cluster"] < walls["courtyard"] and walls["cluster"] < walls["hall"]   # צבר קטן ודליל יותר


def test_label_planes_and_unknown():
    pytest.importorskip("torch")
    from train_periods import CIN, K, UNK, label_planes
    assert CIN == 6 + K
    assert label_planes(UNK).sum() == 0
    p = label_planes(1)
    assert p.shape == (K, G, G) and p[1].all() and p.sum() == G * G


# ---------------------------------------------------------------- מודל

def test_model_shapes_and_size():
    torch = pytest.importorskip("torch")
    from prior_model import PriorNet, n_params
    m = PriorNet().eval()
    with torch.no_grad():
        y = m(torch.zeros(2, 6, G, G))
    assert y.shape == (2, 4, G, G)
    assert 1_500_000 < n_params(m) < 2_500_000

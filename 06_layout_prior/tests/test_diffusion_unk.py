"""בדיקות לאימון 'לא ידוע' על פריסות מגוונות: המחולל הנפרד, הרכבת האצווה, הפיצול לפי תבנית והקריטריונים.

מריצים:  .venv/Scripts/python.exe -m pytest 06_layout_prior/tests -q
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from diffusion_v2 import build_pool_list, by_template, check_unk, mix_batch, random_templates  # noqa: E402
from prior_data import area_mask, errors_only, generate, make_sample, rasterize, validate  # noqa: E402
from prior_diverse import FAMILIES, generate_diverse  # noqa: E402

LAYS = [generate_diverse(s) for s in range(150)]


def test_diverse_is_deterministic_and_valid():
    assert generate_diverse(7) == generate_diverse(7)
    assert generate_diverse(7) != generate_diverse(8)
    for lay in LAYS:
        assert not errors_only(validate(lay))
        assert lay["elements"]


def test_diverse_areas_are_rectangles_6_to_16():
    dims = [(lay["area"]["width_m"], lay["area"]["height_m"]) for lay in LAYS]
    assert all(6 <= w <= 16 and 6 <= h <= 16 for w, h in dims)
    assert sum(w != h for w, h in dims) > len(dims) // 2        # רוב השטחים לא ריבועיים (ב-random כולם ריבועיים)


def test_all_families_appear_and_open_has_no_walls():
    fams = {lay["source"]["context"].split(":")[1] for lay in LAYS}
    assert fams == set(FAMILIES)
    for lay in LAYS:
        if lay["source"]["context"] == "diverse:open":
            assert not any(e["class"] == "wall" for e in lay["elements"])


def test_diverse_elements_inside_area_after_raster():
    for lay in LAYS[:30]:
        full = rasterize(lay["elements"])
        assert not (full & ~area_mask(lay)).any()             # ה-Builder חותך כל אלמנט לשטח המלבני
        s = make_sample(lay, "window", np.random.default_rng(0))
        assert s.target.shape == (4, 64, 64)


def test_diverse_ids_never_collide_with_random_generator():
    ids = {generate_diverse(s)["source"]["id"] for s in range(20)}
    assert all(i.startswith("diverse_") for i in ids)
    assert not ids & {generate("random", s)["source"]["id"] for s in range(20)}


def test_mix_batch_without_diverse_matches_previous_draw():
    a = np.random.default_rng(3)
    b = np.random.default_rng(3)
    idx, idv = mix_batch(a, 1000, 0, 64, 0.25)
    assert len(idv) == 0 and np.array_equal(idx, b.integers(0, 1000, 64))
    a, b = np.random.default_rng(3), np.random.default_rng(3)
    idx, idv = mix_batch(a, 1000, 500, 64, 0.0)
    assert len(idv) == 0 and np.array_equal(idx, b.integers(0, 1000, 64))


def test_mix_batch_quarter_diverse():
    idx, idv = mix_batch(np.random.default_rng(0), 1000, 500, 64, 0.25)
    assert len(idx) == 48 and len(idv) == 16
    assert idx.max() < 1000 and idv.max() < 500


def test_build_pool_list_shapes():
    X, Y = build_pool_list(LAYS[:3], 2, 0)
    assert X.shape == (6, 6, 64, 64) and Y.shape == (6, 4, 64, 64)
    assert X.dtype == bool and Y.dtype == bool


def test_random_templates_match_generator():
    tpl = random_templates(3000, "val", 10)
    assert len(tpl) == 10 and set(tpl) <= {"rooms", "open"}
    assert tpl[0] == tpl[1]                                    # שתי מסכות לאותה פריסה
    ctx = generate("random", 2400)["source"]["context"]
    assert tpl[0] == ("open" if ctx.startswith("open") else "rooms")


def test_by_template_splits_and_skips_without_tpl():
    from train_prior import fixed_samples
    lays = [generate("random", s) for s in range(2400, 2406)]
    S = fixed_samples(lays, 1_000_000)
    D = np.stack([np.stack([s.target] * 2) for s in S])         # דגימות מושלמות: אין קירות מומצאים
    tpl = random_templates(3000, "val", len(S))
    out = by_template(D, S, tpl)
    for name in set(tpl):
        assert out[f"random_invented_window_{name}"] == 0.0
    assert by_template(D, S, None) == {}


REF = {"random_invented_window": 0.198, "courtyard_wall_iou_window": 0.383, "courtyard_wall_iou_dropout": 0.728,
       "random_wall_iou_window": 0.188, "courtyard_all_agree_true": 0.862}


def _end(**kw):
    e = dict(REF)
    e.update(kw)
    return e


def test_check_unk_pending_without_control():
    out = check_unk(_end(random_invented_window=0.15), REF)
    assert all(c["pass"] for c in out[:-1])
    assert out[-1]["criterion"].startswith("VERDICT pending") and not out[-1]["pass"]


def test_check_unk_needs_real_drop_and_no_harm():
    assert not check_unk(_end(random_invented_window=0.18), REF)[0]["pass"]          # ירידה של 0.018 בלבד
    out = check_unk(_end(random_invented_window=0.15, random_wall_iou_window=0.15), REF)
    assert not next(c for c in out if c["criterion"].startswith("U3"))["pass"]     # "פשוט לא לצייר" נכשל


def test_check_unk_attribution_against_control():
    end = _end(random_invented_window=0.15)
    good = check_unk(end, REF, ctrl=_end(random_invented_window=0.195))
    assert good[-1]["pass"]
    bad = check_unk(end, REF, ctrl=_end(random_invented_window=0.16))               # גם הביקורת ירדה
    assert not bad[-1]["pass"]

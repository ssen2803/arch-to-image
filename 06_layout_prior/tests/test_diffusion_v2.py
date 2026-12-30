"""בדיקות לגרסה 2 של דיפוזיית הפריסה: הצמדה, מצב "רק קירות", ה-loss המשוקלל והדוגם. רץ על CPU.

מריצים:  .venv/Scripts/python.exe -m pytest 06_layout_prior/tests -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from diffusion_pilot import cosine_alpha_bar  # noqa: E402
from diffusion_v2 import (NCOND, UNK, CondUNet, SamplerV2, class_weights, cond7, min_snr_weight,  # noqa: E402
                          pins_v2, score_best, v2_loss, walls_only)
from prior_data import G, generate_courtyard, make_sample  # noqa: E402


def _cond(window=True, seed=0):
    s = make_sample(generate_courtyard(seed), "window" if window else "dropout", np.random.default_rng(seed))
    return s, torch.from_numpy(cond7([s]))


def test_pins_window_pins_all_channels_inside_window():
    s, c = _cond(window=True)
    pin, val = pins_v2(c)
    known = s.x[4].astype(bool)
    area = s.x[5].astype(bool)
    for ch in range(4):
        assert pin[0, ch][torch.from_numpy(known)].all()
        assert pin[0, ch][torch.from_numpy(~area)].all()
    # הערך המוצמד הוא הגלוי: +1 בקיר שנראה, -1 בשאר
    vis_wall = torch.from_numpy(s.visible[0])
    assert (val[0, 0][vis_wall] == 1).all()


def test_walls_only_unpins_other_channels_inside_area():
    s, c = _cond(window=True)
    wo = walls_only(c, torch.tensor([True]))
    assert wo[0, 6].min() == 1 and wo[0, 1:4].abs().sum() == 0
    pin, _ = pins_v2(wo)
    inside = torch.from_numpy(s.x[5].astype(bool))
    known = torch.from_numpy(s.x[4].astype(bool))
    assert pin[0, 0][known].all()                        # הקירות בחלון עדיין מוצמדים
    assert not pin[0, 1][inside].any()                   # רצפה בתוך השטח חופשית
    assert pin[0, 1][~inside].all()                      # ומחוץ לשטח מוצמדת


def test_walls_only_flag_false_changes_nothing():
    _, c = _cond()
    assert torch.equal(walls_only(c, torch.tensor([False])), c)


def test_class_weights_bounded_and_monotone():
    w = class_weights(np.array([0.2, 0.3, 0.01, 0.001]))
    assert np.all(w >= 1) and np.all(w <= 10)
    assert w[2] > w[0] and w[3] == 10


def test_min_snr_weight_caps_low_noise_steps():
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32)
    w = min_snr_weight(ab, 5.0)
    assert torch.all(w <= 1 + 1e-6) and torch.all(w > 0)
    assert w[0] < 0.01 and torch.isclose(w[-1], torch.tensor(1.0))   # t=0 כמעט בלי רעש, t=T-1 משקל 1


def test_loss_ignores_pinned_pixels():
    _, c = _cond(window=True)
    pin, _ = pins_v2(c)
    eps = torch.zeros(1, 4, G, G)
    x0 = -torch.ones(1, 4, G, G)
    pred = torch.zeros(1, 4, G, G)
    pred[pin] = 100.0                                    # שגיאה עצומה רק במוצמד
    cw = torch.ones(4)
    ab = torch.tensor([0.5])
    assert v2_loss(pred, eps, x0, c, ab, cw, gamma=0) == 0
    pred[~pin] = 1.0
    assert torch.isclose(v2_loss(pred, eps, x0, c, ab, cw, gamma=0), torch.tensor(1.0))


def test_loss_supervision_mask_drops_channels():
    _, c = _cond(window=True)
    eps = torch.zeros(1, 4, G, G)
    x0 = -torch.ones(1, 4, G, G)
    pred = torch.zeros(1, 4, G, G)
    pred[:, 1:] = 5.0                                    # שגיאה רק בערוצים 1-3
    sup = torch.zeros(1, 4, G, G)
    sup[:, 0] = 1                                        # אמת רק בקירות, כמו בתוכנית אמיתית
    loss = v2_loss(pred, eps, x0, c, torch.tensor([0.5]), torch.ones(4), gamma=0, sup=sup)
    assert loss == 0


def test_rare_class_weight_raises_loss_on_positive_pixels():
    _, c = _cond(window=True)
    pin, _ = pins_v2(c)
    eps = torch.zeros(1, 4, G, G)
    x0 = -torch.ones(1, 4, G, G)
    free = ~pin[0, 2]
    ys, xs = torch.nonzero(free, as_tuple=True)
    x0[0, 2, ys[:20], xs[:20]] = 1                       # כמה פיקסלי מתקן חיוביים
    pred = torch.zeros(1, 4, G, G)
    pred[0, 2, ys[:20], xs[:20]] = 1.0                   # שגיאה רק בהם
    ab = torch.tensor([0.5])
    lo = v2_loss(pred, eps, x0, c, ab, torch.ones(4), gamma=0)
    hi = v2_loss(pred, eps, x0, c, ab, torch.tensor([1.0, 1.0, 10.0, 1.0]), gamma=0)
    assert hi > lo


@pytest.mark.parametrize("wo", [False, True])
def test_sampler_keeps_excavated_part_as_is(wo):
    torch.manual_seed(0)
    s, c = _cond(window=True, seed=3)
    if wo:
        c = walls_only(c, torch.tensor([True]))
    net = CondUNet().eval()
    out = SamplerV2(net, "cpu", steps=3)(c, torch.tensor([UNK]), torch.randn(1, 4, G, G))
    known = s.x[4].astype(bool)
    assert np.array_equal(out[0, 0][known] > 0, s.visible[0][known])          # הקירות בחלון כפי שנחפרו
    assert not (out[0][:, ~s.x[5].astype(bool)] > 0).any()                    # כלום מחוץ לשטח
    if not wo:
        for ch in range(4):
            assert np.array_equal(out[0, ch][known] > 0, s.visible[ch][known])


def test_cond7_shape_and_flag():
    s, _ = _cond()
    c = cond7([s, s], wo=True)
    assert c.shape == (2, NCOND, G, G) and c[:, 6].min() == 1 and c[:, 1:4].sum() == 0


def test_score_best_not_below_single():
    s, _ = _cond(window=True, seed=1)
    rng = np.random.default_rng(0)
    D = np.stack([rng.random((3, 4, G, G)) > 0.7])
    D[0, 1, 0] = s.target[0]                             # דגימה אחת היא האמת
    best = score_best(D, [s])["window"]["wall"]["iou"]
    assert best == pytest.approx(1.0)


# ---------------------------------------------------------------- ריצה ארוכה

def _vp(minutes, wall=0.37, inst=0.03, pit=0.03, inv=0.20, agree=0.85):
    return {"minutes": minutes, "courtyard_wall_iou_window": wall, "courtyard_inst_iou_window": inst,
            "courtyard_pit_iou_window": pit, "random_invented_window": inv, "courtyard_all_agree_true": agree}


def test_check_long_verdict_pass_by_walls():
    from diffusion_v2 import check_long
    vc = [_vp(75), _vp(150), _vp(420, wall=0.39)]
    res = check_long(vc)
    assert res[0]["pass"] and res[-1]["pass"]
    assert "150" in res[0]["criterion"]                  # ההשוואה מול נקודת 150 הדקות


def test_check_long_fails_when_harm():
    from diffusion_v2 import check_long
    vc = [_vp(150), _vp(420, wall=0.40, inv=0.25)]       # שיפור בקירות אבל יותר המצאה
    assert not check_long(vc)[-1]["pass"]


def test_check_long_pass_by_rare_classes_only():
    from diffusion_v2 import check_long
    vc = [_vp(150), _vp(420, inst=0.06, pit=0.05)]
    res = check_long(vc)
    assert not res[0]["pass"] and res[-1]["pass"]


def test_save_state_roundtrip(tmp_path):
    from diffusion_v2 import save_state
    p = tmp_path / "s.pt"
    save_state(p, step=7, rng=np.random.default_rng(1).bit_generator.state, t=torch.ones(2))
    st = torch.load(p, weights_only=False)
    assert st["step"] == 7 and torch.equal(st["t"], torch.ones(2)) and not (tmp_path / "s.pt.tmp").exists()

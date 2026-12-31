"""הריבוע שכדאי לחפור בו עוד: איפה הוא, מתי היישום מראה אותו, ומה כתוב עליו."""

import json
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app")]
import from_plan as fp
import from_report as fr
import labels
import squares

F = np.zeros((22, 8), np.float32)


class Net(torch.nn.Module):
    """הרשת הרגילה: בטוחה בכול, חוץ מריבוע אחד שהמקום שלו נתון ביחס לפינה של החפירה."""

    t0 = 700

    def __init__(self, at, w):
        super().__init__()
        self.at, self.w, self.one = at, w, torch.nn.Parameter(torch.zeros(1))

    def mean(self, C, F):
        p = torch.full((len(C), 3, *C.shape[-2:]), 0.01)
        y, x = np.where(C[0, 0].cpu().numpy() > 0)
        a, b = y.min() + self.at[0], x.min() + self.at[1]
        p[:, 0, a : a + 20, b : b + 20] = 0.5
        return p


def dig():
    """פינה של בית: קיר צפוני וקיר מערבי, וסביבם השטח שנחפר. שמונה הצעות זהות של בית בן 15 על 15 מטר."""
    w = np.zeros((24, 24), bool)
    w[:3] = w[:, :3] = True
    Z = []
    for d in range(8):
        t = np.zeros((3, 128, 128), bool)
        t[1, 20:80, 20 + d : 80 + d] = True
        t[0] = t[1]
        t[0, 23:77, 23 + d : 77 + d] = False
        Z.append((0.0, tuple(t), fp.put(w, 20, 20 + d), (20, 20 + d)))
    return w, np.ones_like(w), Z


def test_the_square_is_where_the_network_is_least_sure():
    w, free, Z = dig()
    y, x = fp.dig_next(Net((32, 28), w), w, free, F, Z)
    assert abs(y - 32) <= 2 and abs(x - 28) <= 2  # הרשת של הריבועים היא במטרים שלמים


def test_nothing_is_advised_outside_the_building_or_when_all_was_dug():
    w, free, Z = dig()
    y, x = fp.dig_next(Net((-40, -40), w), w, free, F, Z)  # שם הרשת לא בטוחה, אבל זה מחוץ למבנה
    assert y >= -8 and x >= -8
    big = np.zeros((60, 60), bool)
    big[:3] = big[-3:] = big[:, :3] = big[:, -3:] = True
    P = [
        (0.0, (big_ := fp.put(big, 20, 20), fp.put(np.ones_like(big), 20, 20), np.zeros_like(big_)), big_, (20, 20))
    ] * 8
    assert fp.dig_next(Net((10, 10), big), big, np.ones_like(big), F, P) is None


@pytest.mark.parametrize("outlined, tested, asked", [(True, True, True), (True, False, False), (False, True, False)])
def test_the_app_advises_only_after_the_user_outlined_the_ground_and_the_test_passed(
    monkeypatch, outlined, tested, asked
):
    w, free, Z = dig()
    q = dict(dug_m2=36.0) if outlined else {}
    monkeypatch.setattr(fr, "completer", lambda: Net((32, 28), w))
    monkeypatch.setattr(fp, "complete", lambda *a, **k: Z)
    monkeypatch.setattr(fr, "next_square", lambda: dict(ratio=1.4, n=50) if tested else None)
    fr.around((w, free, q), F)
    assert ("next" in q) == asked


def test_the_advice_belongs_to_the_network_that_was_tested(monkeypatch, tmp_path):
    f = tmp_path / "test.json"
    monkeypatch.setattr(squares, "TEST", f)
    assert squares.tested("plain_x") is None
    ok = dict(
        name="plain_x+draw@700",
        ratio=1.41,
        whole={"against random": dict(unsure=dict(n=50))},
        **{"pass": {"G-1": True, "G-2": True, "G-3": False}},
    )
    f.write_text(json.dumps(ok))
    assert squares.tested("plain_x") == dict(ratio=1.41, n=50) and squares.tested("plain_y") is None
    ok["pass"]["G-1"] = False
    f.write_text(json.dumps(ok))
    assert squares.tested("plain_x") is None


def test_the_caption_says_what_was_measured():
    c = dict(trust=dict(n=42, expect=60), next=dict(ratio=1.41, n=50))
    for trust in (c["trust"], None):  # המסגרת מצוירת גם כשאין אחוזים שנמדדו, ולכן גם אז היא מוסברת
        t = labels.built("sure.png", True, dict(c, trust=trust))
        assert "פי 1.4 מריבוע אקראי" in t and "על 50 מבנים" in t
        assert "מסגרת הכהה" not in labels.built("sure.png", True, dict(c, trust=trust, next=None))

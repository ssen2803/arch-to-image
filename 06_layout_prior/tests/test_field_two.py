"""הסבב השני של ההתאמה לחפירות אמיתיות: ממוצע המשקולות, והבחירה לפי השכחה בלבד."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import field_two as X


def test_the_blend_starts_at_the_old_network_and_ends_at_the_new_one():
    a, b = {"w": torch.zeros(3), "n": torch.tensor(4)}, {"w": torch.ones(3), "n": torch.tensor(9)}
    assert X.blend(a, b, 0.0)["w"].tolist() == [0, 0, 0] and X.blend(a, b, 1.0)["w"].tolist() == [1, 1, 1]
    # מונה שאינו מספר עשרוני לא מתערבב
    assert np.allclose(X.blend(a, b, 0.4)["w"], 0.4) and X.blend(a, b, 0.4)["n"] == 4


def test_the_choice_looks_at_the_worst_state_and_can_say_no():
    q = {
        0.2: dict(a=0.004, b=-0.002),
        0.4: dict(a=0.0, b=-0.01),
        0.6: dict(a=0.02, b=-0.011),
        0.8: dict(a=0.03, b=-0.03),
    }
    assert X.choose(q) == 0.4
    assert X.choose({0.2: dict(a=0.1, b=-0.02)}) == 0


def test_the_real_plans_are_scored_once_and_only_after_a_choice(monkeypatch, tmp_path):
    monkeypatch.setattr(X.T, "O", tmp_path)
    (tmp_path / "field_two.json").write_text(json.dumps(dict(base="x", alpha=0.0)), encoding="utf-8")
    with pytest.raises(AssertionError):
        X.real(app=None)
    (tmp_path / "field_two.json").write_text(json.dumps(dict(base="x", alpha=0.4, all={})), encoding="utf-8")
    with pytest.raises(AssertionError):
        X.real(app=None)


def test_a_whole_run_on_made_up_plans(monkeypatch, tmp_path):
    """כל רשת מקבלת רק את התוכניות של הקבוצה שלה, והעובדות באותו אורך. ההרצה הראשונה נפלה בדיוק כאן."""
    w = np.zeros((128, 128), bool)
    w[40:42, 30:90] = w[80:82, 30:90] = w[40:82, 30:32] = w[40:82, 88:90] = True
    left = np.zeros_like(w)
    left[:, :64] = True
    R = [
        (p, p != 3, np.stack([w & left, left & (np.indices(w.shape)[0] > 30)]), ~left, w)
        for p in range(4)
        for _ in range(2)
    ]
    pid = np.array([r[0] for r in R])
    S = [np.array([0, 1, 2]), np.array([3])]
    asked = []

    def guess(m, I, F, th):
        assert len(I) == len(F)
        asked.append((m, len(I)))
        out = []
        for c, d in I:
            t = np.zeros((len(np.atleast_1d(th)), 3, *c[0].shape), bool)
            t[:, 0] = c[0]
            if m != "old":  # הרשת המותאמת מוצאת גם את מה שהוסתר
                t[:, 0] |= X.T.move(np.stack([w] * 3), d, c.shape[-1])[0] if hasattr(X.T, "move") else c[0]
            out.append(t)
        return np.stack(out)

    def app(m, J, F, k):
        assert len(J) == len(F)
        return np.repeat(guess(m, J, F, [0.2]), k, 1)

    (tmp_path / "field_two.json").write_text(json.dumps(dict(base="old", alpha=0.4)), encoding="utf-8")
    (tmp_path / "outline_dev.json").write_text(json.dumps(dict(choice="full")), encoding="utf-8")
    for o, n, v in (
        (X.T, "O", tmp_path),
        (X.RD, "P", tmp_path),
        (X, "groups", lambda: (R, pid, S)),
        (X.RD, "reports", lambda: np.array([0, 0, 1, 2])),
        (X.torch, "load", lambda *a, **k: "old"),
        (X, "network", lambda state, like: state),
        (X, "blend", lambda a, b, alpha: "new"),
        (X.T, "guess", guess),
    ):
        monkeypatch.setattr(o, n, v)
    X.real(app=app, k=2)
    q = json.loads((tmp_path / "field_two.json").read_text(encoding="utf-8"))
    assert q["all"]["plans"] == 4 and q["passed QA"]["plans"] == 3 and set(q["pass"]) == {"A-1", "A-2"}
    assert sorted({n for m, n in asked if m == "new"}) == [2, 6] and {n for m, n in asked if m == "old"} == {8}


def test_erasing_facts_touches_only_the_drawn_half(monkeypatch):
    """בסבב השני בערך חצי מהדוגמאות המצוירות מאבדות את העובדות, ובסבב הראשון אף אחת."""
    seen = []

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

    def guess(m, c, f, ground):
        seen.append((f[..., 0] > 0).any(1).cpu().numpy())
        return (m.w + torch.zeros(len(c), 3, 16, 16, device=c.device)), []

    h = 4
    y, c, f, z = (
        np.zeros((h, 3, 16, 16), np.float32),
        np.zeros((h, 2, 16, 16), np.float32),
        np.ones((h, 22, 8), np.float32),
        np.zeros((h, 22, 16, 16), np.float32),
    )

    class Now:
        def submit(self, *a):
            return self

        def result(self):
            return y, c, f, z

    FT = X.FT
    monkeypatch.setattr(FT.F4, "start", lambda base: Net().to(FT.dev))
    monkeypatch.setattr(FT, "guess", guess)
    monkeypatch.setattr(FT, "ground_loss", lambda *a: 0.0)
    monkeypatch.setattr(FT, "real_batch", lambda X_, G, s, n, seed: np.ones((n, 4, 16, 16), np.uint8))
    for bare in (0.0, 0.5):
        seen.clear()
        FT.tune("x", None, None, Now(), 9, print, bare=bare)
        drawn, real = np.concatenate([s[:h] for s in seen]), np.concatenate([s[h:] for s in seen])
        assert not real.any() and (drawn.all() if not bare else 0.2 < drawn.mean() < 0.8)

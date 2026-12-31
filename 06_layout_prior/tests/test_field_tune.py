"""האימון על תוכניות של חפירות אמיתיות. כאן רק על תוכנית מומצאת: מה הרשת רואה, על מה שואלים אותה, ושכל תוכנית
נספרת אותו דבר."""

import sys
from pathlib import Path
import numpy as np

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import app_view as A, field_tune as F


def plan():
    """חפירה מומצאת של 60 על 45 מ': חמישה חדרים וקיר בודד."""
    w = np.zeros((180, 240), bool)
    for y0, x0, y1, x1 in (
        (20, 20, 60, 70),
        (20, 67, 60, 110),
        (57, 20, 110, 70),
        (57, 67, 110, 110),
        (90, 150, 150, 210),
    ):
        w[y0 : y0 + 3, x0:x1] = w[y1 - 3 : y1, x0:x1] = w[y0:y1, x0 : x0 + 3] = w[y0:y1, x1 - 3 : x1] = True
    w[140:143, 30:90] = True
    return w


def test_a_crop_is_a_piece_of_the_plan_in_the_middle():
    for i in range(25):
        t = F.crop(plan(), np.random.default_rng(i))
        assert t.shape == (128, 128) and t.sum() >= 100
        y, x = np.where(t)
        assert abs(y.min() + y.max() - 127) <= 2 and abs(x.min() + x.max() - 127) <= 2
    # 60 תאים של קיר: מעט מדי
    assert F.crop(np.pad(np.ones((3, 20), bool), 30), np.random.default_rng(0)) is None


def test_the_network_is_asked_only_about_what_was_hidden():
    n, more = 0, []
    for i in range(25):
        q = F.made(plan(), [51, 0, i])
        if q is None:
            continue
        v, k, g, t, m = q
        n += 1
        assert q.shape == (5, A.N, A.N) and not (v & ~k).any() and not (v & ~t).any()  # מה שנמצא ידוע, והוא חלק מהאמת
        assert not (k & ~g).any() and (g & m).sum() < 0.15 * m.sum()
        more.append(g.sum() / k.sum())  # השטח שהוקף: כל מה שהיה ידוע ועוד, וכמעט בלי לגעת בחלק שהוסתר
        # יש קירות מוסתרים, והם באזור שעליו שואלים
        assert not (m & v).any() and (t & m).sum() >= 0.1 * t.sum() and (v.sum() / t.sum()) < 0.85
        assert (t & ~v & ~m).sum() <= 0.05 * t.sum()  # כמעט כל קיר מוסתר נמצא באזור הזה
    assert n >= 20 and np.median(more) > 2


def test_every_plan_counts_the_same():
    X, G = np.zeros((110, 5, 8, 1), np.uint8), np.r_[np.zeros(100, int), np.ones(10, int)]
    X[G == 1] = 255
    q = np.concatenate([F.real_batch(X, G, s, 16, 0) for s in range(60)])
    assert 0.42 < q[:, 0, 0, 0].mean() < 0.58  # תוכנית עם מעט דוגמאות נבחרת כמו תוכנית עם הרבה
    e = np.array([[1.0], [1.0], [1.0], [0.0]])
    assert F.mean_by(e, np.array([4, 4, 4, 9]), [4, 9])[0] == 0.5


def test_half_of_the_examples_know_what_was_dug():
    X = np.zeros((4, 5, 8, 1), np.uint8)
    X[:, 2] = 255
    q = np.concatenate([F.real_batch(X, np.arange(4), s, 16, 0) for s in range(60)])
    assert q.shape[1:] == (4, 8, 8) and 0.42 < q[:, 1].mean((1, 2)).round().mean() < 0.58 and not q[:, [0, 2, 3]].any()


def test_plans_of_one_report_never_stand_on_both_sides():
    ids, rep = np.array([0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13]), np.array([0, 0, 0, 9, 1, 1, 2, 3, 4, 5, 6, 9, 7, 8])
    S = F.split(ids, rep)
    assert sorted(np.concatenate(S)) == ids.tolist() and sorted(len(q) for q in S) == [1, 2, 2, 2, 2, 3]
    side = {int(i): k for k, q in enumerate(S) for i in q}
    assert all(len({side[int(i)] for i in ids if rep[i] == r}) == 1 for r in set(rep[ids]))


def test_a_threshold_is_chosen_on_the_other_groups_only():
    """שלוש תוכניות, כל אחת בקבוצה משלה. לתוכנית 0 טובה אפשרות א, לאחרות אפשרות ב: גם תוכנית 0 מקבלת את ב."""
    e = np.array([[0.9, 0.1], [0.9, 0.1], [0.2, 0.3], [0.2, 0.4]])
    o, k = F.held_out(e, np.array([0, 0, 1, 2]), [np.array([i]) for i in range(3)])
    assert k == [1, 0, 0] and o.tolist() == [0.1, 0.1, 0.2, 0.2]


def test_the_adapted_network_enters_only_if_both_networks_together_do_not_lose(monkeypatch, tmp_path):
    monkeypatch.setattr(F.T, "O", tmp_path)
    row = lambda a, b: dict(bare=dict(real=a), facts=dict(real=b))
    F.T.write("choice_2.json", dict(app="plain_v5_s0+facts_v3_s0@800"))
    J = {"plain_v5_s0+facts_v3_s0@800": row(0.60, 0.66)}
    for a, b, ok, want in ((0.60, 0.64, True, True), (0.59, 0.63, True, False), (0.70, 0.70, False, False)):
        F.T.write("field.json", {"pass": {"F-1": ok, "F-2": False, "F-3": True}})
        F.T.write("dev.json", dict(J, **{"plain_v6_s0+facts_v3_s0@800": row(a, b)}))
        F.enter()
        assert F.T.read("field.json")["enters"] is want

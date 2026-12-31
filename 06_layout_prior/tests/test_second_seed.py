"""הפסיקה של האימון השני (src/second_seed.py) הולכת לפי הספים שנרשמו ב-results/dig_v3/criteria_seed.md."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import second_seed as Z


def scores(**by):
    """ציון לכל אחד מ-12 מבנים בכל אחת מארבע הקבוצות, סביב הממוצע שניתן."""
    r = np.random.default_rng(0)
    e = {g: r.normal(0, 0.02, 12) for g in range(1, 5)}  # אותו מבנה קשה לכל השיטות
    n = lambda: r.normal(0, 0.01, 12)
    R = {(a, s): {g: (m + e[g] + n()).tolist() for g in e} for a, two in by.items() for s, m in enumerate(two)}
    return R | {("extend", 0): {g: (0.37 + e[g] + n()).tolist() for g in e}}


def test_the_same_scores_in_both_trainings_pass():
    q = Z.verdict(scores(regress=(0.59, 0.59), diffusion=(0.50, 0.50), joint=(0.60, 0.60)))
    assert all(q["pass"].values()), q


def test_a_training_that_changes_the_conclusion_fails():
    q = Z.verdict(scores(regress=(0.59, 0.55), diffusion=(0.50, 0.56), joint=(0.60, 0.52)))
    assert not any(q["pass"][k] for k in ("Z-1", "Z-2", "Z-3", "Z-5")) and q["pass"]["Z-4"], q
    assert q["move"]["regress"] < -0.03 and q["f1"]["joint"][1] < q["f1"]["joint"][0]


def test_buildings_without_a_score_are_left_out():
    R = scores(regress=(0.59, 0.59), diffusion=(0.50, 0.50), joint=(0.60, 0.60))
    R[("joint", 1)][2][3] = None
    assert all(Z.verdict(R)["pass"].values())

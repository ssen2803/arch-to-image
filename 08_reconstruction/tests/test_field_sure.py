"""שני הניסיונות לתקן את האחוזים בחפירות אמיתיות (field_sure.py)."""

import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app"), str(R.parent / "06_layout_prior/src")]
import field_sure as FS
import sure


def walls(broken):
    w = np.zeros((80, 80), bool)
    w[10:12, 5:75] = w[60:62, 5:75] = True
    if broken:
        w[:, 8::6] = w[:, 9::6] = False
    return w


def world(seed=0, plans=12, buildings=40):
    """מבנים שהאחוז של הרשת נכון בהם, ותוכניות של חפירות שבהן הוא גבוה מדי, כי הקירות שבורים."""
    r = np.random.default_rng(seed)
    X, y, b, field = [], [], [], []
    for i in range(buildings + plans):
        dig = i >= buildings
        l = r.uniform(1.2, 2) if dig else r.uniform(6, 12)
        z = r.normal(0.3, 1.2, 400)
        p = 1 / (1 + np.exp(-(z - 1.4 * dig)))
        X.append(np.c_[z, np.full(400, FS.worn(l))])
        y.append(r.random(400) < p)
        b.append(np.full(400, i))
        field.append(np.full(400, dig))
    return (np.concatenate(q) for q in (X, y, b, field))


def test_length_tells_broken_walls_from_whole_ones():
    a, b = FS.length(walls(False)), FS.length(walls(True))
    assert a > 15 and b < 2 and FS.worn(a) > FS.worn(b)
    assert FS.worn(0.1) == 0 and FS.length(np.zeros((9, 9), bool)) == 0


def test_the_second_calibration_is_right_for_both_kinds():
    X, y, b, field = world()
    p = FS.left_out(X, y, b, field, b)
    old = sure.guess(X[:, :1], sure.fit(X[~field][:, :1], y[~field], b[~field]))
    assert sure.gap(old[field], y[field], b[field])[0] > 0.2
    assert sure.gap(p[field], y[field], b[field])[0] < 0.06 and sure.gap(p[~field], y[~field], b[~field])[0] < 0.04


def test_a_report_never_calibrates_itself(monkeypatch):
    X, y, b, field = world()
    seen = []
    monkeypatch.setattr(FS, "fit", lambda X, y, b, field: seen.append(set(np.unique(b))) or [0.0, 1.0, 0.0])
    unit = np.where(field, 1000 + b % 3, b)  # שלושה דו"חות, לכל אחד כמה תוכניות
    FS.left_out(X, y, b, field, unit)
    everyone = set(np.unique(b))
    assert len(seen) == 43 and all(len(everyone - s) in (1, 4) for s in seen)
    assert sorted(len(everyone - s) for s in seen)[-3:] == [4, 4, 4]


def test_one_step_lowers_every_wall_alike_and_never_learns_from_its_own_report():
    X, y, b, field = world(seed=1, plans=12, buildings=1)
    z, y, b = X[field][:, 0], y[field], b[field]
    first, rep = 1 / (1 + np.exp(-z)), b // 2  # האחוז גבוה מדי ב-1.4 בכל התוכניות, ולכל דו"ח יש שתיים
    p = FS.one_step(first, y, b, rep)
    assert sure.gap(first, y, b)[0] > 0.2 and sure.gap(p, y, b)[0] < 0.07
    assert FS.by_plan(p, y, b).mean() < FS.by_plan(first, y, b).mean() / 2
    for u in np.unique(b):
        assert (np.argsort(p[b == u], kind="stable") == np.argsort(first[b == u], kind="stable")).all()
    k = rep == rep[0]
    other = np.where(k, 1 - y, y)  # התשובות של הדו"ח עצמו הפוכות, והאחוזים שלו לא משתנים
    assert np.allclose(FS.one_step(first, other, b, rep)[k], p[k]) and not np.allclose(
        FS.one_step(first, other, b, rep)[~k], p[~k]
    )


def test_a_step_is_the_distance_between_what_was_promised_and_what_was_there():
    assert abs(FS.lowered(0.5, FS.step(0.5, 0.25)) - 0.25) < 1e-9 and FS.step(0.4, 0.4) == 0 and FS.step(0.3, 0.5) < 0
    assert (np.diff(FS.lowered(np.linspace(0, 1, 50), 1.0)) >= 0).all()


def test_digs_and_buildings_weigh_the_same():
    """גם כשיש הרבה יותר תאים ממבנים שפורסמו: בלי תכונה שמפרידה, האחוז הוא האמצע ביניהם."""
    y = np.r_[np.ones(9000), np.zeros(300)]
    field = np.r_[np.zeros(9000, bool), np.ones(300, bool)]
    b = np.r_[np.repeat(np.arange(30), 300), np.repeat([100, 101, 102], 100)]
    c = FS.fit(np.random.default_rng(0).normal(size=(9300, 2)) * 1e-3, y, b, field)
    assert abs(sure.guess(np.zeros((1, 2)), c)[0] - 0.5) < 0.02


def test_the_app_does_not_use_a_correction_that_failed(monkeypatch):
    """קירות שבורים לא משנים את האחוז, ולידו כתוב מה קרה בחפירות."""
    chance, share = np.full((80, 80), 80, np.uint8), np.full((80, 80), 50, np.uint8)
    J = dict(
        trust=dict(weights="net", coef=[0.0, 1.0], buildings=42),
        sure_real=dict(weights="net", plans=12, promised=0.5, there=0.26),
    )
    monkeypatch.setattr(sure, "load", lambda name="trust": J.get(name, {}))
    whole, broken = (sure.shown(dict(share=share, chance=chance, seen=walls(k)), '["net.pt"]') for k in (False, True))
    assert (whole[0] == broken[0]).all() and whole[1] == broken[1] == dict(n=42, real=[50, 26, 12])


def test_the_cells_of_approved_plans_stay_out_of_the_repository():
    assert (
        "data/restricted/" in (R.parent / ".gitignore").read_text(encoding="utf-8")
        and "data/restricted" in FS.CELLS.as_posix()
    )

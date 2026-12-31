"""בדיקות לזרועות של facts_kinds: report זהה לפסיקה, כל זרוע מסירה בדיוק את מה ששמה אומר, וההשוואה סופרת רק
מבנים שהשתנו."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import facts2_data as D, facts_kinds as K
from test_facts2 import hall

F, _ = D.facts(hall(), [np.array([(60, 40), (66, 34), (72, 40)], float)])


def test_report_and_none_match_verdict():
    assert (K.arm(F, "report") == D.level(F, "report")).all() and not K.arm(F, "none").any()


def test_kinds_split_report():
    r = K.arm(F, "report")
    assert set(r[:, 0]) >= set(K.KINDS.values())
    for n, k in K.KINDS.items():
        a, b = K.arm(F, f"only_{n}"), K.arm(F, f"no_{n}")
        assert set(a[:, 0]) == {0, k} and k not in b[:, 0] and (a + b == r).all()


def test_details_removed():
    a, b, c, r = (K.arm(F, n) for n in ("no_dims", "no_dir", "bare", "report"))
    o = np.isin(r[:, 0], D.OBJ)
    assert not a[o, 1:3].any() and not a[o, 5].any() and (a[o, 3:5] == r[o, 3:5]).all() and D.SIZE not in a[:, 0]
    assert not b[o, 3:5].any() and not b[o, 6].any() and (b[:, 1:3] == r[:, 1:3]).all()
    assert (c[o, 0] == r[o, 0]).all() and not c[o, 1:].any() and D.ROOMS in c[:, 0]


def test_compare_counts_changed_buildings_only():
    R = {
        "x": dict(
            group=1,
            ids=list("abcd"),
            f1=dict(p=[0.5, 0.5, 0.5, 0.9], q=[0.4, 0.4, 0.4, 0.1]),
            facts=dict(p=["1", "1", "1", "0"], q=["0"] * 4),
        )
    }
    c = K.compare(R, "p", "q", ["x"])
    assert c["n"] == {1: 3} and abs(c["diff"] - 0.1) < 1e-9
    R["x"]["facts"]["p"][0] = "0"
    assert K.compare(R, "p", "q", ["x"]) is None

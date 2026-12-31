"""המדידה בלי עובדות (src/no_facts.py): הציונים "עם עובדות" שבה הם אלה של המבחנים שנרשמו, ולכן ההשוואה היא לאותו דבר."""

import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results"


def test_the_scores_with_facts_are_those_of_the_registered_tests():
    q = json.loads((R / "dig_v3/no_facts.json").read_text(encoding="utf-8"))
    for test, f in (("main", "dig_v3/results.json"), ("app", "app_v4/results_2.json")):
        m = json.loads((R / f).read_text(encoding="utf-8"))["means"]
        for a, v in q[test].items():
            got = v["f1"] if a == "extend" else v["f1_with"]
            assert abs(got - m[a]["pick"]) < 0.0011, (test, a, got, m[a]["pick"])


def test_every_difference_has_its_interval():
    q = json.loads((R / "dig_v3/no_facts.json").read_text(encoding="utf-8"))
    assert "over_plain" in q["main"]["joint"] and "over_plain" in q["app"]["app"]
    for t in q.values():
        for a, v in t.items():
            for k in [k for k in v if isinstance(v[k], dict)]:
                assert v[k]["lo"] <= v[k]["diff"] <= v[k]["hi"]
                assert np.isfinite(list(v[k].values())).all()

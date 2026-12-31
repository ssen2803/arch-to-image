"""בדיקות להמרת כנסיות קושטא: מידות סבירות מול הטקסט, תוויות, וטקסט לכל מבנה."""

import json, re, sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import constantinople as C

if not (C.OUT / "constantinople.npz").exists():
    pytest.skip("הגאומטריה מקומית בלבד", allow_module_level=True)
Z = np.load(C.OUT / "constantinople.npz")
M = json.loads((C.OUT / "constantinople.json").read_text(encoding="utf-8"))
T = json.loads((C.Z.parent / "text_by_building.json").read_text(encoding="utf-8"))


def test_all_buildings_have_plan_label_and_text():
    assert set(Z.files) == set(M) == set(C.P) and len(M) == 18 and set(T) == set(M) - {"sophia_salonica"}
    assert sum(m["phase"] == "original" for m in M.values()) == 10
    for n in T:
        assert len(T[n].split()) > 200, n


def test_walls_inside_region_and_plausible():
    for n in Z.files:
        w, r = Z[n]
        assert not (w & ~r).any() and 0.08 < w.sum() / r.sum() < 0.6, (n, w.sum() / r.sum())


def test_text_and_plan_are_the_same_building():
    for n, k in dict(
        sergius_bacchus="Bacchus",
        andrew_krisei="Andrew",
        theodosia="Theodosia",
        peter_mark="Peter",
        myrelaion="Myrelaion",
        pantokrator="Pantokrator",
        chora="Chora",
        sanjakdar="Gastria",
        balaban="Balaban",
        manuel_refectory="Manuel",
    ).items():
        assert len(re.findall(k, T[n], re.I)) >= 2, n

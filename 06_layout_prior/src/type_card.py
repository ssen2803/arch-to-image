"""כרטיס טיפוס: מגורים ביזנטיים. כל טווח נמדד ממקור; אין כאן ערך מהזיכרון. פלט:
data/period_catalog/type_card_byz_house.json"""

import csv, json
from pathlib import Path
import numpy as np

T = Path(__file__).resolve().parents[2]
G = {
    m["name"]: m
    for m in json.loads((T / "data/external/butler_ummeljimal/geometry/meta.json").read_text(encoding="utf-8"))
}
q = lambda v: dict(
    n=len(v),
    p10=round(float(np.percentile(v, 10)), 2),
    median=round(float(np.median(v)), 2),
    p90=round(float(np.percentile(v, 90)), 2),
)
H = [k for k in G if G[k]["type"] == "house"]
rooms = [r for k in H for r in G[k]["rooms"] if r[2] < 100]
courts = [r for k in H for r in G[k]["rooms"] if r[2] >= 100]
card = {
    "type": "Byzantine dwelling (basalt/limestone village and town)",
    "umm_el_jimal": dict(
        source="Butler 1913, Ill. 174, 177, 178, 182 (public domain); measured from the drawings, both standing and restored walls",
        plates=len(H),
        courtyards=6,
        room_short_m=q([r[0] for r in rooms]),
        room_long_m=q([r[1] for r in rooms]),
        room_area_m2=q([r[2] for r in rooms]),
        court_area_m2=[r[2] for r in courts],
        wall_thickness_m=[G[k]["wall_thick_m"] for k in H],
        note="small sample from one site: 4 plates; two courts (III, XIX) are open on the drawing and not measured",
    ),
}
S = list(csv.DictReader(open(T / "data/period_catalog/shivta_units.csv", encoding="utf-8-sig")))
D = [x for x in S if x["function"].startswith("domestic")]
n = [int(x["rooms"]) for x in D if x["rooms"].isdigit()]
card["shivta"] = dict(
    source="Roehl 2010 text volume, parsed counts (shivta_units.py)",
    units=len(D),
    rooms_per_unit=q(n),
    variants={v: sum(x["variant"].split(".")[0] == v for x in D) for v in "12345"},
)
print(json.dumps(card, indent=1))
M = json.loads((T / "data/external/shivta_roehl2010/units/meta.json").read_text(encoding="utf-8"))
R = [r for m in M for r in m["rooms"]]
card["shivta_geometry"] = dict(
    source="Roehl 2010 general plan, 50 m grid; measured by shivta_plan.py",
    units=len(M),
    note="all units, domestic and economic not separated yet; rooms include courts",
    house_long_m=q([m["long_m"] for m in M]),
    house_short_m=q([m["short_m"] for m in M]),
    house_area_m2=q([m["area_m2"] for m in M]),
    rooms_per_unit=q([len(m["rooms"]) for m in M]),
    room_short_m=q([r[0] for r in R]),
    room_long_m=q([r[1] for r in R]),
    wall_thickness_m=q([m["wall_m"] for m in M if m["wall_m"]]),
    fit_16m=sum(m["long_m"] <= 16 for m in M),
    fit_32m=sum(m["long_m"] <= 32 for m in M),
)
print(json.dumps(card["shivta_geometry"]))
(T / "data/period_catalog/type_card_byz_house.json").write_text(json.dumps(card, indent=1), encoding="utf-8")

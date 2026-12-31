"""סבב 4 של הבקרה האנושית (גרסה 5), מול שלושת הסבבים הקודמים. מצרפי בלבד: אף שם תוכנית לא נכתב ל-results.

python 07_plan_measure/src/round4_metrics.py      # results/qa_round4.json
"""

from __future__ import annotations

import json
import statistics as stt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "data" / "restricted" / "approved"
Q = ("bar", "walls", "clean", "continuous")


def _load(p):
    return json.loads((A / p).read_text(encoding="utf-8"))


def _count(r):
    out = {q: sum(v.get(q) == "yes" for v in r.values()) for q in Q}
    out["all_three"] = sum(all(v.get(q) == "yes" for q in Q[:3]) for v in r.values())
    out["all_four"] = sum(all(v.get(q) == "yes" for q in Q) for v in r.values())
    out["unsure"] = sum(v.get(q) == "unsure" for v in r.values() for q in Q)
    out["plans"] = len(r)
    return out


def main():
    rounds = {
        "round1_v1": _load("plan_masks_v1/qa_human.json"),
        "round2_v2": _load("plan_masks_v2/qa_human_round2.json"),
        "round3_v3": _load("plan_masks_v3/qa_human_round3.json"),
        "round4_v5": _load("plan_masks_v52/qa_human_round4.json"),
    }
    r3, r4 = rounds["round3_v3"], rounds["round4_v5"]
    area = {r["stem"]: r for r in _load("real_v4_vs_v52.json")}
    trans = {}
    for q in Q[1:]:
        t = {}
        for s in r4:
            k = f"{r3.get(s, {}).get(q)}->{r4[s].get(q)}"
            t[k] = t.get(k, 0) + 1
        trans[q] = dict(sorted(t.items()))
    fine = [s for s in r4 if s in area and area[s]["px_per_m"] >= 10]
    coarse = [s for s in r4 if s in area and area[s]["px_per_m"] < 10]
    by_answer = {}
    for q in ("clean", "walls"):
        for ans in ("yes", "no"):
            xs = [area[s]["area_change"] for s in fine if r4[s].get(q) == ans]
            by_answer[f"{q}_{ans}"] = {
                "n": len(xs),
                "median_area_change_v4_to_v5": round(stt.median(xs), 3) if xs else None,
            }
    out = {
        "what": "Human QA, four rounds (14 real plans, yes/no questions). Round 4 judged v5 (masks of v5.2) against v4 shown beside it; "
        "rounds 1-3 judged v1, v2, v3. Aggregates only (src/round4_metrics.py).",
        "yes_counts": {k: _count(v) for k, v in rounds.items()},
        "round3_to_round4_transitions": trans,
        "round4_by_resolution": {
            "fine_plans": len(fine),
            "coarse_plans": len(coarse),
            **{f"{q}_yes_fine": sum(r4[s].get(q) == "yes" for s in fine) for q in Q[1:]},
            **{f"{q}_yes_coarse": sum(r4[s].get(q) == "yes" for s in coarse) for q in Q[1:]},
        },
        "area_change_by_round4_answer_fine": by_answer,
        "notes_round4": sum(bool(v.get("note")) for v in r4.values()),
    }
    (ROOT / "07_plan_measure" / "results" / "qa_round4.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

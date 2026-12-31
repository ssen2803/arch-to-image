"""גרסה 6: טבלת התוצאות וההחלטה לפי הכללים שנקבעו מראש (results/v6_criteria.md). מספרים מצרפיים בלבד.

קורא את results/v6_runs/*.json (מ-run_evals.sh), את results/real_*.json, וכותב results/v6_results.json.
  python 07_plan_measure/src/v6_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"
RUNS = RES / "v6_runs"
SETS = ["200000", "240000"]
VERS = ["v4", "v52", "v6a", "v6b"]
KEYS = {
    "iou": "iou_true_scale_mean",
    "cont": "walls_continuous_share_mean",
    "stray": "stray_m2_median",
    "dirty": "dirty_rate",
    "precision": "precision_mean",
    "recall": "recall_mean",
    "w_cont": "w_walls_continuous_share",
    "w_n": "w_walls_n",
}


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))["all"] if p.exists() else None


def _row(a):
    return {k: (round(a[v], 4) if isinstance(a.get(v), float) else a.get(v)) for k, v in KEYS.items()} if a else None


def passes(new, old):
    """הכלל: IoU גבוה יותר, רציפות לא נמוכה ביותר מנקודת אחוז, לכלוך לא גבוה ביותר מ-0.02 מ"ר, בשני הסטים."""
    per = {}
    for s in SETS:
        n, o = new[s], old[s]
        per[s] = {
            "iou": n["iou"] > o["iou"],
            "cont": n["cont"] >= o["cont"] - 0.01,
            "stray": n["stray"] <= o["stray"] + 0.02,
        }
    return all(all(v.values()) for v in per.values()), per


def main():
    T = {v: {s: _row(_load(RUNS / f"{v}_{s}.json")) for s in SETS} for v in VERS}
    sens = {v: {s: _row(_load(RUNS / f"{v}_{s}_wkeep1.0.json")) for s in SETS} for v in ["v52", "v6a", "v6b"]}
    reg = {
        v: {
            r: (round(a["iou_true_scale_mean"], 4) if (a := _load(RUNS / f"{v}_reg_{r}.json")) else None)
            for r in ["realism1_read08", "base_read08"]
        }
        for v in ["v52", "v6a", "v6b"]
    }
    reg["v4"] = {
        "realism1_read08": round(_load(RES / "eval_synth_realism_read08_v4.json")["iou_true_scale_mean"], 4),
        "base_read08": round(_load(RES / "eval_synth_read08_v4.json")["iou_true_scale_mean"], 4),
    }
    out = {
        "what": "v6 vs v5.2, pre-registered in results/v6_criteria.md. Test sets: seeds 200000 and 240000 (realism 2, 64 plans each).",
        "table": T,
        "w_keep_1.0_sensitivity": sens,
        "regression_iou": reg,
    }
    dec = {}
    if all(T[v][s] for v in ["v52", "v6a"] for s in SETS):
        ok_a, per_a = passes(T["v6a"], T["v52"])
        guard_a = all(reg["v6a"][r] is not None and reg["v6a"][r] >= reg["v52"][r] - 0.02 for r in reg["v52"])
        dec["v6a_vs_v52"] = {"pass_synthetic": ok_a, "detail": per_a, "regression_guard": guard_a}
        win = "v6a" if ok_a and guard_a else "v52"
        if all(T["v6b"][s] for s in SETS):
            ok_b, per_b = passes(T["v6b"], T[win])
            guard_b = all(reg["v6b"][r] is not None and reg["v6b"][r] >= reg["v52"][r] - 0.02 for r in reg["v52"])
            dec["v6b_vs_" + win] = {"pass_synthetic": ok_b, "detail": per_b, "regression_guard": guard_b}
        dec["synthetic_winner_before_real_plan_checks"] = win
    for tag in ["v52_vs_v6a", "v52_vs_v6b", "v4_vs_v6a", "v4_vs_v6b"]:
        p = RES / f"real_{tag}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            out.setdefault("real", {})[tag] = {
                "median_area_change_fine": d["median_area_change_fine"],
                "L_label_inside": d["L_label_inside"],
                "W_hit": d.get("W_hit"),
            }
    out["decision"] = dec
    (RES / "v6_results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    hdr = f"{'set':7s} {'ver':4s} " + " ".join(f"{k:>9s}" for k in KEYS)
    print(hdr)
    for s in SETS:
        for v in VERS:
            r = T[v][s]
            if r:
                print(
                    f"{s:7s} {v:4s} " + " ".join(f"{(r[k] if r[k] is not None else float('nan')):9.4f}" for k in KEYS)
                )
    print("sensitivity w_keep=1.0:", json.dumps(sens))
    print("regression:", json.dumps(reg))
    print("real:", json.dumps(out.get("real", {}), ensure_ascii=False))
    print("decision:", json.dumps(dec))


if __name__ == "__main__":
    main()

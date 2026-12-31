"""מבחן הלוקוסים על התוכניות האמיתיות. על המסך רק מספרים; הפירוט לכל דו"ח נשמר בתיקייה המוגנת,
והסיכום המצרפי ב-results/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import combine_pvalues

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_loci import analyze, summarize_walls  # noqa: E402

R = Path("data/restricted/approved")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-tag", default="gemma4_26b")
    ap.add_argument("--include-invalid", action="store_true")
    ap.add_argument("--public-out", default="07_plan_measure/results/loci_summary.json")
    ap.add_argument("--private-out", default=str(R / "loci_compare.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for pj in sorted((R / "plan_masks").glob("BYZ-*_fig2.plan.json")):
        plan = json.loads(pj.read_text(encoding="utf-8"))
        stem = pj.name.replace(".plan.json", "")
        rid = stem.split("_fig")[0]
        lay_p = R / "layouts_local" / f"{rid}.layout.{a.model_tag}.json"
        meta_p = R / "layouts_local" / f"{rid}.layout.{a.model_tag}.meta.json"
        lab_p = R / "plan_labels" / f"{stem}.labels.json"
        if plan.get("status") != "ok" or not lay_p.exists() or not lab_p.exists():
            continue
        valid = json.loads(meta_p.read_text(encoding="utf-8")).get("valid", False) if meta_p.exists() else False
        if not valid and not a.include_invalid:
            continue
        lay = json.loads(lay_p.read_text(encoding="utf-8"))
        labels = json.loads(lab_p.read_text(encoding="utf-8"))["labels"]
        mask = np.asarray(Image.open(R / "plan_masks" / f"{stem}.mask.png")) > 0
        r = analyze(lay, labels, mask, plan["px_per_m"], plan.get("north"), rng=rng)
        r.update({"rid": rid, "valid": valid, "px_per_m": plan["px_per_m"]})
        rows.append(r)
        ar = r["arrangement"]
        print(
            f"{rid}: לוקוסים בפריסה {r['n_loci_layout']} | תוויות בתוכנית {r['n_labels_plan']} | הותאמו {r['n_matched']} | "
            + (
                f"RMSE {ar['rmse_m']:.1f} מ' מול ערבוב {ar['perm_rmse_median_m']:.1f} מ', p={ar['p_value']:.3f}"
                if ar
                else "פחות מ-4 התאמות"
            )
            + f" | קירות עם עובי {len(r['walls'])}"
        )
    A = [r["arrangement"] for r in rows if r["arrangement"]]
    loc = [r["n_matched"] / r["n_loci_layout"] for r in rows if r["n_loci_layout"]]
    summary = {
        "n_reports": len(rows),
        "located_share_mean": float(np.mean(loc)) if loc else None,
        "n_matched_total": int(sum(r["n_matched"] for r in rows)),
        "n_with_arrangement_test": len(A),
        "n_p_below_0.05": int(sum(x["p_value"] < 0.05 for x in A)),
        "rmse_median_m": float(np.median([x["rmse_m"] for x in A])) if A else None,
        "perm_rmse_median_m": float(np.median([x["perm_rmse_median_m"] for x in A])) if A else None,
        "p_values_sorted": sorted(round(x["p_value"], 3) for x in A),
        "fisher_combined_p": float(combine_pvalues([x["p_value"] for x in A], method="fisher")[1]) if A else None,
        "n_rmse_below_perm_median": int(sum(x["rmse_m"] < x["perm_rmse_median_m"] for x in A)),
        "matched_per_report_median": float(np.median([r["n_matched"] for r in rows])) if rows else None,
        "walls": summarize_walls(rows),
    }
    print("סיכום:", json.dumps(summary, ensure_ascii=False))
    Path(a.private_out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    Path(a.public_out).write_text(
        json.dumps(
            {"what": "מבחן הלוקוסים: פריסות שחולצו מול תוויות הלוקוס בתוכניות (מצרפי בלבד)", "summary": summary},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

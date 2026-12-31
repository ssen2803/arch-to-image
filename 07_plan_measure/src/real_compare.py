"""השוואה במספרים בלבד בין שתי גרסאות של המסכות על התוכניות האמיתיות. אף תמונה לא נפתחת על המסך.

  python 07_plan_measure/src/real_compare.py --before plan_masks --after plan_masks_v5 --tag v4_vs_v5

כותב results/real_<tag>.json (מצרפי בלבד) ואת הפירוט לתיקייה המוגנת.
המדדים: שינוי השטח (חציון, בתוכניות של 10 פיקסלים למטר לפחות, וגם לפי התשובות מסבב 3), החלק של הקווים הפתוחים
בגודל אבן שבמסכה, ותוויות L: איזה חלק מהמרכזים שלהן בתוך המסכה (לוקוס הוא שטח פתוח, ולכן פחות זה טוב).
גרסה 6: "פגיעת W", החלק של תוויות ה-W שיש מסכה במרחק של עד 0.5 מ' ממרכזן (קיר מסומן, ולכן יותר זה טוב).
"""

from __future__ import annotations

import argparse
import json
import statistics as stt
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round2_metrics import open_strokes  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "data" / "restricted" / "approved"


def _med(xs):
    return round(stt.median(xs), 3) if xs else None


def _w_hit(m: np.ndarray, y: int, x: int, r: float) -> bool:
    """האם יש פיקסל של המסכה במרחק של עד r פיקסלים מ-(y, x)."""
    R = int(np.ceil(r))
    y0, y1, x0, x1 = max(0, y - R), min(m.shape[0], y + R + 1), max(0, x - R), min(m.shape[1], x + R + 1)
    if y1 <= y0 or x1 <= x0:
        return False
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return bool((m[y0:y1, x0:x1] & ((yy - y) ** 2 + (xx - x) ** 2 <= r * r)).any())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", default="plan_masks")
    ap.add_argument("--after", default="plan_masks_v5")
    ap.add_argument("--tag", default="v4_vs_v5")
    ap.add_argument("--qa", default="plan_masks_v3/qa_human_round3.json")
    a = ap.parse_args()
    d0, d1 = A / a.before, A / a.after
    qa = json.loads((A / a.qa).read_text(encoding="utf-8")) if (A / a.qa).exists() else {}
    rows = []
    for pj in sorted(d1.glob("*.plan.json")):
        st = pj.name[: -len(".plan.json")]
        rec = json.loads(pj.read_text(encoding="utf-8"))
        if rec.get("status") != "ok" or not (d0 / f"{st}.mask.png").exists():
            continue
        s = rec["px_per_m"]
        m0 = np.asarray(Image.open(d0 / f"{st}.mask.png")) > 127
        m1 = np.asarray(Image.open(d1 / f"{st}.mask.png")) > 127
        g = np.asarray(Image.open(A / "plans" / f"{st}.jpg").convert("L"))
        so = open_strokes(g, s)
        row = {
            "stem": st,
            "px_per_m": s,
            "area_change": float(m1.sum() / max(1, m0.sum()) - 1),
            "open_before": float((so & m0).sum() / max(1, so.sum())),
            "open_after": float((so & m1).sum() / max(1, so.sum())),
            "clean_r3": qa.get(st, {}).get("clean"),
            "walls_r3": qa.get(st, {}).get("walls"),
        }
        lp = A / "plan_labels" / f"{st}.labels.json"
        lj = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
        L = [lb for lb in lj.get("labels", []) if lb.get("kind") == "L"]
        if L:
            c = [(int((lb["box"][1] + lb["box"][3]) / 2), int((lb["box"][0] + lb["box"][2]) / 2)) for lb in L]
            row["L_before"] = float(np.mean([m0[y, x] for y, x in c]))
            row["L_after"] = float(np.mean([m1[y, x] for y, x in c]))
        Wl = [lb for lb in lj.get("labels", []) if lb.get("kind") == "W"]
        if Wl:
            c = [(int((lb["box"][1] + lb["box"][3]) / 2), int((lb["box"][0] + lb["box"][2]) / 2)) for lb in Wl]
            row["W_n"] = len(c)
            row["W_hit_before"] = int(sum(_w_hit(m0, y, x, 0.5 * s) for y, x in c))
            row["W_hit_after"] = int(sum(_w_hit(m1, y, x, 0.5 * s) for y, x in c))
        rows.append(row)
    fine = [r for r in rows if r["px_per_m"] >= 10]
    grp = lambda f: [r["area_change"] for r in fine if f(r)]
    Lr = [r for r in rows if "L_before" in r]
    Wr = [r for r in rows if "W_n" in r]
    agg = {
        "what": f"Real plans, {a.before} vs {a.after}, aggregates only (src/real_compare.py).",
        "plans": len(rows),
        "fine_plans": len(fine),
        "median_area_change_fine": _med([r["area_change"] for r in fine]),
        "area_grew_fine": sum(r["area_change"] > 0.02 for r in fine),
        "area_shrank_fine": sum(r["area_change"] < -0.02 for r in fine),
        "median_area_change_clean_no_r3": _med(grp(lambda r: r["clean_r3"] == "no")),
        "median_area_change_clean_yes_r3": _med(grp(lambda r: r["clean_r3"] == "yes")),
        "median_area_change_walls_yes_r3": _med(grp(lambda r: r["walls_r3"] == "yes")),
        "open_in_mask_median": {
            "before": _med([r["open_before"] for r in rows]),
            "after": _med([r["open_after"] for r in rows]),
        },
        "L_label_inside": {
            "n": len(Lr),
            "increased": sum(r["L_after"] > r["L_before"] + 1e-9 for r in Lr),
            "decreased": sum(r["L_after"] < r["L_before"] - 1e-9 for r in Lr),
            "mean_before": round(float(np.mean([r["L_before"] for r in Lr])), 4) if Lr else None,
            "mean_after": round(float(np.mean([r["L_after"] for r in Lr])), 4) if Lr else None,
        },
        "W_hit": {
            "plans": len(Wr),
            "labels": sum(r["W_n"] for r in Wr),
            "share_before": round(sum(r["W_hit_before"] for r in Wr) / max(1, sum(r["W_n"] for r in Wr)), 4)
            if Wr
            else None,
            "share_after": round(sum(r["W_hit_after"] for r in Wr) / max(1, sum(r["W_n"] for r in Wr)), 4)
            if Wr
            else None,
            "plans_increased": sum(r["W_hit_after"] > r["W_hit_before"] for r in Wr),
            "plans_decreased": sum(r["W_hit_after"] < r["W_hit_before"] for r in Wr),
        },
    }
    (ROOT / "07_plan_measure" / "results" / f"real_{a.tag}.json").write_text(
        json.dumps(agg, indent=1), encoding="utf-8"
    )
    (A / f"real_{a.tag}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in agg.items() if k != "what"}, indent=1))


if __name__ == "__main__":
    main()

"""סבב הבקרה השלישי: תשובות האדם בשלושת הסבבים, ומה בגרסה 3 גרם לירידה בניקיון.

רץ מקומית. בקובץ הציבורי רק מספרים מצרפיים. הפירוט לכל תוכנית נכתב לתיקייה המוגנת.

  1. ספירת התשובות בכל סבב (סרגל, קירות, ניקיון, שלושתן, ורציפות מסבב 3), ומעברים בין סבב 2 לסבב 3.
  2. פירוק (ablation) של שתי התוספות של גרסה 3 על התוכניות האמיתיות (רק 10 פיקסלים למטר לפחות):
     כמה שטח מוסיפות האבנים הפתוחות לבד, ליבת שתי הפנים לבד, ושתיהן, ביחס למסכה בלי שתיהן.
  3. רעש: בתוכניות שהמסכה שלהן כמעט לא השתנתה (פחות מ-2% בשטח), כמה תשובות התחלפו.
  4. גרסה 3 מול גרסה 4 על התוכניות האמיתיות, מהמסכות השמורות (plan_masks_v3 מול plan_masks): שינוי השטח לפי
     קבוצת התשובה בסבב 3, חלק הקווים הפתוחים בגודל אבן שבמסכה, וחלק תוויות L שבתוך המסכה.

python 07_plan_measure/src/round3_metrics.py
"""

from __future__ import annotations

import json
import statistics as stt
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_cv import binarize, find_scale_bars, structure_mask  # noqa: E402
from round2_metrics import open_strokes  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "data" / "restricted" / "approved"
Q3 = ("bar", "walls", "clean")
# הפירוק נעשה על הפרמטרים של גרסה 3, במפורש (ברירות המחדל השתנו בגרסה 4)
V3 = {"core_m": 0.4, "open_group_m": 0.06}
# גרסה 3 הוסיפה שלושה דברים: אבנים פתוחות, מסנן מסרק שמוריד אבנים סגורות עם הרבה קצוות, וגישור ליבה.
# הבסיס כאן הוא גרסה 3 בלי אבנים פתוחות ובלי גישור, אבל עם מסנן המסרק, כך שכל תוספת נמדדת לבד.
# (בגרסה הקודמת של הפירוק כיבוי האבנים הפתוחות כיבה גם את המסנן, וזה ניפח את "גישור לבד".)
CFGS = {
    "v3": V3,
    "open_only": {**V3, "core_m": 0.0},
    "core_only": {**V3, "open_outlines": False, "comb_filter": True},
    "neither": {**V3, "open_outlines": False, "comb_filter": True, "core_m": 0.0},
}


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _med(xs):
    return round(stt.median(xs), 3) if xs else None


def counts(r: dict) -> dict:
    c = {q: sum(v.get(q) == "yes" for v in r.values()) for q in Q3 + ("continuous",)}
    c["all_three"] = sum(all(v.get(q) == "yes" for q in Q3) for v in r.values())
    c["n"] = len(r)
    return c


def ablation(stem: str) -> dict | None:
    g = np.asarray(Image.open(A / "plans" / f"{stem}.jpg").convert("L"))
    vlm = _load(A / "plan_reading" / f"{stem}.vlm.json")
    bars = find_scale_bars(binarize(g))
    if not bars or not vlm.get("scale_bar_total_m"):
        return None
    b = bars[0]
    s = b.length_px / vlm["scale_bar_total_m"]
    if s < 10:
        return None
    lab = A / "plan_labels" / f"{stem}.labels.json"
    tb = _load(lab).get("text_boxes", []) if lab.exists() else []
    area = {
        k: float(
            structure_mask(
                g, s, exclude=[(b.x0, b.x1, b.y0, b.y1)], style=vlm.get("wall_drawing_style"), text_boxes=tb, **kw
            ).mask.sum()
            / s
            / s
        )
        for k, kw in CFGS.items()
    }
    base = area["neither"]
    return {
        "px_per_m": round(s, 2),
        "neither_m2": round(base, 2),
        **{f"add_{k}": round((area[k] - base) / base, 3) for k in ("open_only", "core_only", "v3")},
    }


def v3_vs_v4(r3: dict) -> tuple[dict, list]:
    d3, d4 = A / "plan_masks_v3", A / "plan_masks"
    rows = []
    for st in sorted(r3):
        pj = d4 / f"{st}.plan.json"
        if not pj.exists() or not (d3 / f"{st}.mask.png").exists():
            continue
        rec = _load(pj)
        if rec.get("status") != "ok":
            continue
        s = rec["px_per_m"]
        m3 = np.asarray(Image.open(d3 / f"{st}.mask.png")) > 127
        m4 = np.asarray(Image.open(d4 / f"{st}.mask.png")) > 127
        g = np.asarray(Image.open(A / "plans" / f"{st}.jpg").convert("L"))
        so = open_strokes(g, s)
        lp = A / "plan_labels" / f"{st}.labels.json"
        lj = _load(lp) if lp.exists() else {}
        row = {
            "stem": st,
            "px_per_m": s,
            "area_change": float(m4.sum() / max(1, m3.sum()) - 1),
            "open_v3": float((so & m3).sum() / max(1, so.sum())),
            "open_v4": float((so & m4).sum() / max(1, so.sum())),
            "clean_r3": r3[st].get("clean"),
            "walls_r3": r3[st].get("walls"),
        }
        L = [lb for lb in lj.get("labels", []) if lb.get("kind") == "L"]
        if L:
            c = [(int((lb["box"][1] + lb["box"][3]) / 2), int((lb["box"][0] + lb["box"][2]) / 2)) for lb in L]
            row["L_v3"] = float(np.mean([m3[y, x] for y, x in c]))
            row["L_v4"] = float(np.mean([m4[y, x] for y, x in c]))
        rows.append(row)
    fine = [r for r in rows if r["px_per_m"] >= 10]
    grp = lambda f: [r["area_change"] for r in fine if f(r)]
    Lr = [r for r in rows if "L_v3" in r]
    agg = {
        "plans": len(rows),
        "fine_plans": len(fine),
        "median_area_change_fine": _med([r["area_change"] for r in fine]),
        "median_area_change_clean_no_r3": _med(grp(lambda r: r["clean_r3"] == "no")),
        "median_area_change_clean_yes_r3": _med(grp(lambda r: r["clean_r3"] == "yes")),
        "median_area_change_walls_yes_r3": _med(grp(lambda r: r["walls_r3"] == "yes")),
        "open_in_mask_median": {"v3": _med([r["open_v3"] for r in rows]), "v4": _med([r["open_v4"] for r in rows])},
        "L_label_inside": {
            "n": len(Lr),
            "unchanged": sum(abs(r["L_v4"] - r["L_v3"]) < 1e-9 for r in Lr),
            "median_v3": _med([r["L_v3"] for r in Lr]),
            "median_v4": _med([r["L_v4"] for r in Lr]),
        },
    }
    return agg, rows


def main() -> None:
    r1 = _load(A / "plan_masks_v1" / "qa_human.json")
    r2 = _load(A / "plan_masks_v2" / "qa_human_round2.json")
    # התשובות של סבב 3 הן על המסכות של גרסה 3, ולכן הן נשמרות ליד plan_masks_v3 (שם גם דף סבב 4 מחפש אותן)
    r3p = A / "plan_masks_v3" / "qa_human_round3.json"
    r3 = _load(r3p if r3p.exists() else A / "plan_masks" / "qa_human_round3.json")
    m2 = {d["stem"]: d for d in _load(A / "round2_metrics.json")}
    per, flips = [], {q: {"no_to_yes": 0, "yes_to_no": 0} for q in Q3}
    for st in sorted(r3):
        a, c = r2.get(st, {}), r3[st]
        for q in Q3:
            if a.get(q) != c.get(q):
                flips[q]["no_to_yes" if c.get(q) == "yes" else "yes_to_no"] += 1
        rec = {"stem": st, "r2": {q: a.get(q) for q in Q3}, "r3": {q: c.get(q) for q in Q3 + ("continuous",)}}
        m = m2.get(st)
        if m:
            rec["area_change_v2_v3"] = round(m["built_v3"] / m["built_v2"] - 1, 3) if m["built_v2"] else None
        ab = ablation(st)
        if ab:
            rec.update(ab)
        per.append(rec)
        print(f"{len(per)}/{len(r3)}", flush=True)

    fine = [p for p in per if "add_v3" in p]
    lost = [p for p in fine if p["r2"]["clean"] == "yes" and p["r3"]["clean"] == "no"]
    kept = [p for p in fine if p["r2"]["clean"] == "yes" and p["r3"]["clean"] == "yes"]
    steady = [p for p in per if p.get("area_change_v2_v3") is not None and abs(p["area_change_v2_v3"]) < 0.02]
    steady_flips = sum(p["r2"][q] != p["r3"][q] for p in steady for q in Q3)
    out = {
        "rounds": {"round1_v1": counts(r1), "round2_v2": counts(r2), "round3_v3": counts(r3)},
        "round2_to_round3_flips": flips,
        "continuous_given_walls_yes": [
            sum(p["r3"]["continuous"] == "yes" for p in per if p["r3"]["walls"] == "yes"),
            sum(p["r3"]["walls"] == "yes" for p in per),
        ],
        "ablation_fine_plans": len(fine),
        "ablation_median_added_area": {
            grp: {"n": len(ps), **{k: _med([p[f"add_{k}"] for p in ps]) for k in ("open_only", "core_only", "v3")}}
            for grp, ps in (("lost_clean", lost), ("kept_clean", kept))
        },
        "lost_clean_core_only_ge_0.2": sum(p["add_core_only"] >= 0.2 for p in lost),
        "kept_clean_core_only_ge_0.2": sum(p["add_core_only"] >= 0.2 for p in kept),
        "noise_steady_masks": {"plans": len(steady), "answers": 3 * len(steady), "flipped": steady_flips},
        "note": "ablation base = v3 without open stones and without core bridging, with the comb filter kept on, so each addition is measured alone. Per-plan detail is in the restricted folder only.",
    }
    if (A / "plan_masks_v3").exists():
        out["real_v3_vs_v4"], rows34 = v3_vs_v4(r3)
        (A / "round3_v3_vs_v4.json").write_text(json.dumps(rows34, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "07_plan_measure" / "results" / "qa_rounds.json").write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    (A / "round3_metrics.json").write_text(json.dumps(per, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""המדדים של סבב הבקרה השני: פער הריאליזם, ומה גרסה 3 שינתה בתוכניות האמיתיות.

רץ מקומית. על המסך ובקובץ הציבורי רק מספרים מצרפיים. הפירוט לכל תוכנית נכתב לתיקייה המוגנת.

  1. פער ריאליזם (ink_profile): כמה דיו השלב הראשון של המסכה משאיר לא מסווג. בתוכניות האמיתיות
     (רק תוכניות עם 10 פיקסלים למטר לפחות), בסינתטי של סבב 1, ובסינתטי של סבב 2 לפי סגנון.
  2. גרסה 2 מול גרסה 3 על התוכניות האמיתיות, מתוך המסכות השמורות (plan_masks_v2 מול plan_masks):
     - חלק הקווים הפתוחים בגודל אבן (אלכסון 0.1-0.8 מ', בלי תא סגור) שנכנס למסכה;
     - שינוי השטח המסומן;
     - חלק תוויות L (מרכזי חדרים) שנופלות בתוך המסכה: מדד לסימון שגוי של חדר.

python 07_plan_measure/src/round2_metrics.py
"""

from __future__ import annotations

import argparse
import json
import statistics as stt
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ink_profile import ink_profile  # noqa: E402
from plan_cv import otsu  # noqa: E402
from synth_plans import ALL_STYLES, ALL_STYLES2, make_plan  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "data" / "restricted" / "approved"


def _med(xs):
    xs = [x for x in xs if x is not None]
    return round(stt.median(xs), 3) if xs else None


def synth_gap(level: int, styles) -> list[dict]:
    out = []
    for i in range(4):
        for stl in styles:
            pl = make_plan(5000 + i * 7 + ALL_STYLES2.index(stl), style=stl, realism=level)
            x0, x1, y = pl.bar_px
            tb = pl.meta.get("text_boxes_read", pl.meta["text_boxes"])
            r = ink_profile(np.asarray(pl.image), pl.px_per_m, (x0, x1, y - 4, y + 4), tb)
            out.append({"style": stl, **r})
    return out


def open_strokes(g: np.ndarray, s: float) -> np.ndarray:
    ink = g < min(otsu(g), 200)
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    ok = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        c = lab[sl] == i
        if 0.1 <= np.hypot(*c.shape) / s <= 0.8 and not (ndi.binary_fill_holes(c) & ~c).any():
            ok[i] = True
    return ok[lab]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default=str(A / "plan_masks_v2"))
    ap.add_argument("--v3", default=str(A / "plan_masks_v3"))  # מגרסה 4, plan_masks מחזיק את גרסה 4
    ap.add_argument("--qa", default=str(A / "plan_masks_v2" / "qa_human_round2.json"))
    ap.add_argument("--private-out", default=str(A / "round2_metrics.json"))
    ap.add_argument("--gap-out", default=str(ROOT / "07_plan_measure" / "results" / "ink_gap.json"))
    ap.add_argument("--real-out", default=str(ROOT / "07_plan_measure" / "results" / "real_v2_vs_v3.json"))
    a = ap.parse_args()
    d2, d3 = Path(a.v2), Path(a.v3)
    qa = json.loads(Path(a.qa).read_text(encoding="utf-8")) if Path(a.qa).exists() else {}
    rows = []
    for pj in sorted(d3.glob("*.plan.json")):
        stem = pj.name.replace(".plan.json", "")
        r3 = json.loads(pj.read_text(encoding="utf-8"))
        if r3.get("status") != "ok" or not (d2 / pj.name).exists():
            continue
        r2 = json.loads((d2 / pj.name).read_text(encoding="utf-8"))
        s = r3["px_per_m"]
        g = np.asarray(Image.open(A / "plans" / f"{stem}.jpg").convert("L"))
        m2 = np.asarray(Image.open(d2 / f"{stem}.mask.png")) > 127
        m3 = np.asarray(Image.open(d3 / f"{stem}.mask.png")) > 127
        lp = A / "plan_labels" / f"{stem}.labels.json"
        lj = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
        row = {
            "stem": stem,
            "walls_round2": qa.get(stem, {}).get("walls"),
            "px_per_m": s,
            "built_v2": r2.get("built_m2"),
            "built_v3": r3.get("built_m2"),
        }
        if s >= 10:
            row["gap"] = ink_profile(g, s, r3["bar_px"], lj.get("text_boxes", []))
        so = open_strokes(g, s)
        row["open_in_mask_v2"] = float((so & m2).sum() / max(1, so.sum()))
        row["open_in_mask_v3"] = float((so & m3).sum() / max(1, so.sum()))
        L = [lb for lb in lj.get("labels", []) if lb.get("kind") == "L"]
        if L:
            c = [(int((lb["box"][1] + lb["box"][3]) / 2), int((lb["box"][0] + lb["box"][2]) / 2)) for lb in L]
            row["L_inside_v2"] = float(np.mean([m2[y, x] for y, x in c]))
            row["L_inside_v3"] = float(np.mean([m3[y, x] for y, x in c]))
        rows.append(row)
    Path(a.private_out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    real = [r["gap"] for r in rows if "gap" in r]
    by_grp = {}
    for grp in ("yes", "no"):
        v = sorted(r["gap"]["unkept_share"] for r in rows if "gap" in r and r["walls_round2"] == grp)
        if v:
            by_grp[grp] = {"n": len(v), "median": _med(v), "min": round(v[0], 2), "max": round(v[-1], 2)}
    s1 = synth_gap(1, ALL_STYLES)
    s2 = synth_gap(2, ALL_STYLES2)
    gap = {
        "what": "Realism gap (src/ink_profile.py): share of ink that the first stage of the wall mask leaves unclassified (unkept), "
        "and the part of it that is open strokes. Medians. Real plans: aggregate over plans with >= 10 px/m, no per-plan values; "
        "by_round2_walls_answer groups them by the human answer to 'most walls red?' in QA round 2. Synthetic: level 1 = realism set "
        "of round 1, level 2 = realism set of round 2. Produced by src/round2_metrics.py.",
        "real_median": {
            "n": len(real),
            **{k: _med([r[k] for r in real]) for k in ("unkept_share", "open_share", "open_diag_med_m")},
        },
        "real_by_round2_walls_answer": by_grp,
        "synth_level1_median": {"n": len(s1), **{k: _med([r[k] for r in s1]) for k in ("unkept_share", "open_share")}},
        "synth_level2_median": {"n": len(s2), **{k: _med([r[k] for r in s2]) for k in ("unkept_share", "open_share")}},
        "synth_level2_by_style": {
            stl: {k: _med([r[k] for r in s2 if r["style"] == stl]) for k in ("unkept_share", "open_share")}
            for stl in ALL_STYLES2
        },
    }
    Path(a.gap_out).write_text(json.dumps(gap, ensure_ascii=False, indent=1), encoding="utf-8")

    d = [r["built_v3"] - r["built_v2"] for r in rows]
    Lr = [r for r in rows if "L_inside_v2" in r]
    real_cmp = {
        "what": "Version 2 vs version 3 wall masks on the real plans, aggregates only (src/round2_metrics.py).",
        "n_plans": len(rows),
        "open_strokes_in_mask_median": {
            "v2": _med([r["open_in_mask_v2"] for r in rows]),
            "v3": _med([r["open_in_mask_v3"] for r in rows]),
        },
        "built_area": {
            "grew": sum(x > 0.05 for x in d),
            "shrank": sum(x < -0.05 for x in d),
            "grew_over_5m2": sum(x > 5 for x in d),
            "change_median_m2": _med(d),
        },
        "L_label_inside_mask": {
            "n_plans_with_L": len(Lr),
            "unchanged": sum(abs(r["L_inside_v3"] - r["L_inside_v2"]) < 1e-9 for r in Lr),
            "median_v2": _med([r["L_inside_v2"] for r in Lr]),
            "median_v3": _med([r["L_inside_v3"] for r in Lr]),
        },
    }
    Path(a.real_out).write_text(json.dumps(real_cmp, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {
                k: gap[k]
                for k in ("real_median", "real_by_round2_walls_answer", "synth_level1_median", "synth_level2_median")
            },
            ensure_ascii=False,
        )
    )
    print(json.dumps(gap["synth_level2_by_style"], ensure_ascii=False))
    print(json.dumps({k: v for k, v in real_cmp.items() if k != "what"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

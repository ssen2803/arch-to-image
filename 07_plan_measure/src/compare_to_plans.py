"""השוואת הפריסה שחולצה מהטקסט מול התוכנית שפורסמה עם הדו"ח.

שלושה מדדים, וכל אחד מול קו בסיס, כי בלי קו בסיס מספר כזה לא אומר כלום:

1. חפיפה גאומטרית. הפריסה שחולצה (קירות ומתקנים) מרוסטרת בקנה המידה של התוכנית,
   ומוזזת למקום שבו היא חופפת הכי הרבה לבנוי בתוכנית (ובסיבוב לפי חץ הצפון, אם נקרא).
   precision = כמה מהבנוי שחולץ נופל על בנוי בתוכנית.
   מכיוון שההזזה נבחרת כך שהחפיפה מקסימלית, המספר אופטימי מטבעו. לכן משווים לשני קווי בסיס:
     א. ערבוב: אותם אלמנטים באותם גדלים, במיקומים אקראיים בתוך אותו שטח (20 הגרלות),
        מול אותה תוכנית. זה בודק אם הסידור שהמודל הבין מהטקסט נכון, מעבר לגדלים בלבד.
     ב. אי-התאמה: הפריסה של דו"ח א' מול התוכנית של דו"ח ב'.
2. עובי קיר: העובי החציוני של הקירות שחולצו, מול העובי החציוני שנמדד בתוכנית.
   קו בסיס: לנחש לכל דו"ח את החציון של כל שאר התוכניות.
3. מספרי לוקוסים: כמה מהמספרים שכתובים על התוכנית (נקראו במודל המקומי) מופיעים בפריסה.
   קו בסיס: אותה השוואה מול דו"חות אחרים (חפיפה מקרית של מספרים).

על המסך מודפסים רק מספרים. הפירוט לכל דו"ח נשמר בתיקייה המוגנת, והסיכום המצרפי במאגר.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import fftconvolve

BUILT = ("wall", "installation")
NORTH_K = {
    "up": [0],
    "right": [-1],
    "down": [2],
    "left": [1],
    "up-right": [0, -1],
    "down-right": [-1, 2],
    "down-left": [2, 1],
    "up-left": [1, 0],
}


def rasterize(elements: list[dict], W_m: float, H_m: float, s: float) -> np.ndarray:
    w, h = max(1, int(round(W_m * s))), max(1, int(round(H_m * s)))
    im = Image.new("1", (w, h), 0)
    d = ImageDraw.Draw(im)
    for e in elements:
        b = e["bbox"]
        r = (b["x"] * s, (H_m - b["y"] - b["h"]) * s, (b["x"] + b["w"]) * s, (H_m - b["y"]) * s)
        if r[2] - r[0] < 1 or r[3] - r[1] < 1:
            continue
        (d.ellipse if e.get("shape") == "ellipse" else d.rectangle)(r, fill=1)
    return np.asarray(im, dtype=bool)


def best_overlap(P: np.ndarray, E: np.ndarray, ks: list[int]) -> dict:
    best = {"overlap": 0, "k": None}
    Pf = P.astype(np.float32)
    for k in ks:
        Ek = np.rot90(E, k)
        if Ek.sum() == 0:
            continue
        corr = fftconvolve(Pf, Ek[::-1, ::-1].astype(np.float32), mode="full")
        ov = float(np.round(corr.max()))
        if ov > best["overlap"]:
            best = {"overlap": ov, "k": k}
    e, p = float(E.sum()), float(P.sum())
    ov = best["overlap"]
    best.update(
        {
            "precision": ov / e if e else None,
            "recall": ov / p if p else None,
            "iou": ov / (e + p - ov) if (e + p - ov) else None,
        }
    )
    return best


def shuffled(elements: list[dict], W_m: float, H_m: float, rng: np.random.Generator) -> list[dict]:
    out = []
    for e in elements:
        b = e["bbox"]
        x = rng.uniform(0, max(0.0, W_m - b["w"]))
        y = rng.uniform(0, max(0.0, H_m - b["h"]))
        out.append({**e, "bbox": {"x": x, "y": y, "w": b["w"], "h": b["h"]}})
    return out


def wall_thickness(elements: list[dict]) -> float | None:
    th = [min(e["bbox"]["w"], e["bbox"]["h"]) for e in elements if e["class"] == "wall"]
    return float(st.median(th)) if th else None


def norm_locus(s: str) -> set[str]:
    s = re.sub(r"\s+", "", str(s).upper())
    keys = {s} if s else set()
    digits = re.sub(r"\D", "", s)
    if len(digits) >= 2:
        keys.add("#" + digits)
    return keys


def loci_keys(labels) -> set[str]:
    out = set()
    for l in labels:
        if l:
            out |= {k for k in norm_locus(l) if k.startswith("#")}
    return out


def loci_other(pred_loci: set, x: dict, pairs: list) -> float | None:
    """קו בסיס: כמה מהלוקוסים שבפריסה מופיעים במקרה בתוכניות של דו"חות אחרים."""
    if not pred_loci:
        return None
    hits = [
        len(pred_loci & loci_keys(y["vlm"].get("loci_labels", []))) / len(pred_loci)
        for y in pairs
        if y["rid"] != x["rid"]
    ]
    return float(np.mean(hits)) if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", default="data/restricted/approved/layouts_local")
    ap.add_argument("--masks", default="data/restricted/approved/plan_masks")
    ap.add_argument("--vlm", default="data/restricted/approved/plan_reading")
    ap.add_argument("--private-out", default="data/restricted/approved/compare_plans.json")
    ap.add_argument("--public-out", default="07_plan_measure/results/compare_summary.json")
    ap.add_argument("--model-tag", default="gemma4_26b")
    ap.add_argument("--shuffles", type=int, default=20)
    ap.add_argument("--include-invalid", action="store_true")
    ap.add_argument(
        "--positioned-only", action="store_true", help="רק אלמנטים שהמיקום שלהם נאמר בטקסט (stated/relative)"
    )
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    pairs = []
    for pj in sorted(Path(a.masks).glob("BYZ-*_fig2.plan.json")):
        plan = json.loads(pj.read_text(encoding="utf-8"))
        rid = plan["image"].split("_fig")[0]
        lay_p = Path(a.layouts) / f"{rid}.layout.{a.model_tag}.json"
        meta_p = Path(a.layouts) / f"{rid}.layout.{a.model_tag}.meta.json"
        if plan.get("status") != "ok" or not lay_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        valid = meta.get("n_errors", 1) == 0 if "n_errors" in meta else meta.get("valid", False)
        if not valid and not a.include_invalid:
            continue
        lay = json.loads(lay_p.read_text(encoding="utf-8"))
        P = np.asarray(Image.open(Path(a.masks) / f"{Path(plan['image']).stem}.mask.png")) > 0
        vlm_p = Path(a.vlm) / f"{Path(plan['image']).stem}.vlm.json"
        vlm = json.loads(vlm_p.read_text(encoding="utf-8")) if vlm_p.exists() else {}
        pairs.append({"rid": rid, "plan": plan, "lay": lay, "P": P, "vlm": vlm, "valid": valid})

    MIN_S = 10.0  # פחות מ-10 פיקסלים למטר: קיר של חצי מטר הוא 5 פיקסלים, ואין מה למדוד
    geo = [y for y in pairs if y["plan"]["px_per_m"] >= MIN_S]
    rows = []
    for x in pairs:
        s = x["plan"]["px_per_m"]
        if s < MIN_S:
            plan_loci = loci_keys(x["vlm"].get("loci_labels", []))
            pred_loci = loci_keys(e.get("locus") for e in x["lay"]["elements"])
            rows.append(
                {
                    "rid": x["rid"],
                    "valid": x["valid"],
                    "coarse_plan": True,
                    "n_built": None,
                    "precision": None,
                    "recall": None,
                    "iou": None,
                    "shuffle_mean": None,
                    "shuffle_rank": None,
                    "mismatch_mean": None,
                    "th_pred": wall_thickness(x["lay"]["elements"]),
                    "th_plan": None,
                    "th_err": None,
                    "th_err_baseline": None,
                    "plan_loci": len(plan_loci),
                    "pred_loci": len(pred_loci),
                    "loci_precision": len(pred_loci & plan_loci) / len(pred_loci) if pred_loci else None,
                    "loci_recall": len(pred_loci & plan_loci) / len(plan_loci) if plan_loci else None,
                    "loci_precision_other_reports": loci_other(pred_loci, x, pairs),
                    "th_err_stated": None,
                    "th_err_stated_baseline": None,
                }
            )
            continue
        els = [
            e
            for e in x["lay"]["elements"]
            if e["class"] in BUILT and (not a.positioned_only or e.get("position") in ("stated", "relative"))
        ]
        if not els:
            continue
        W_m, H_m = x["lay"]["area"]["width_m"], x["lay"]["area"]["height_m"]
        ks = NORTH_K.get(x["plan"].get("north") or "", [0, 1, 2, 3])
        E = rasterize(els, W_m, H_m, s)
        m = best_overlap(x["P"], E, ks)
        sh = [
            best_overlap(x["P"], rasterize(shuffled(els, W_m, H_m, rng), W_m, H_m, s), ks)["precision"]
            for _ in range(a.shuffles)
        ]
        sh = [v for v in sh if v is not None]
        mis = []
        for y in geo:
            if y["rid"] == x["rid"]:
                continue
            s2 = y["plan"]["px_per_m"]
            E2 = rasterize(els, W_m, H_m, s2)
            mis.append(best_overlap(y["P"], E2, NORTH_K.get(y["plan"].get("north") or "", [0, 1, 2, 3]))["precision"])
        th_pred = wall_thickness(x["lay"]["elements"])
        th_plan = x["plan"].get("thickness_median_m")
        others = [
            y["plan"].get("thickness_median_m")
            for y in geo
            if y["rid"] != x["rid"] and y["plan"].get("thickness_median_m")
        ]
        plan_loci = loci_keys(x["vlm"].get("loci_labels", []))
        pred_loci = loci_keys(e.get("locus") for e in x["lay"]["elements"])
        th_stated = wall_thickness([e for e in x["lay"]["elements"] if e.get("dims_source") == "stated"])
        rows.append(
            {
                "rid": x["rid"],
                "valid": x["valid"],
                "n_built": len(els),
                "area_m": [W_m, H_m],
                "precision": m["precision"],
                "recall": m["recall"],
                "iou": m["iou"],
                "rot_k": m["k"],
                "shuffle_mean": float(np.mean(sh)) if sh else None,
                "shuffle_rank": float(np.mean([m["precision"] > v for v in sh]))
                if sh and m["precision"] is not None
                else None,
                "mismatch_mean": float(np.mean([v for v in mis if v is not None])) if mis else None,
                "th_pred": th_pred,
                "th_plan": th_plan,
                "th_err": abs(th_pred - th_plan) if th_pred and th_plan else None,
                "th_err_baseline": abs(st.median(others) - th_plan) if others and th_plan else None,
                "plan_loci": len(plan_loci),
                "pred_loci": len(pred_loci),
                "loci_precision": len(pred_loci & plan_loci) / len(pred_loci) if pred_loci else None,
                "loci_recall": len(pred_loci & plan_loci) / len(plan_loci) if plan_loci else None,
                "loci_precision_other_reports": loci_other(pred_loci, x, pairs),
                "th_err_stated": abs(th_stated - th_plan) if th_stated and th_plan else None,
                "th_err_stated_baseline": abs(st.median(others) - th_plan)
                if th_stated and th_plan and others
                else None,
            }
        )

    def mean(k):
        v = [r[k] for r in rows if r[k] is not None]
        return (round(float(np.mean(v)), 3), len(v)) if v else (None, 0)

    summary = {
        k: mean(k)
        for k in [
            "precision",
            "shuffle_mean",
            "mismatch_mean",
            "recall",
            "iou",
            "shuffle_rank",
            "th_err",
            "th_err_baseline",
            "th_err_stated",
            "th_err_stated_baseline",
            "loci_precision",
            "loci_precision_other_reports",
            "loci_recall",
        ]
    }
    summary["n_reports"] = len(rows)
    nb = [r["n_built"] for r in rows if r.get("n_built")]
    summary["n_built_median"] = float(np.median(nb)) if nb else None
    summary["beats_95pct_of_shuffles"] = sum(
        1 for r in rows if r["shuffle_rank"] is not None and r["shuffle_rank"] >= 0.95
    )
    summary["beats_mismatch"] = sum(
        1
        for r in rows
        if r["precision"] is not None and r["mismatch_mean"] is not None and r["precision"] > r["mismatch_mean"]
    )
    for r in rows:
        f = lambda v: "-" if v is None else f"{v:.2f}"
        print(
            f"{r['rid']}: אלמנטים {r['n_built']} | precision {f(r['precision'])} (ערבוב {f(r['shuffle_mean'])}, דירוג {f(r['shuffle_rank'])}, "
            f"אי-התאמה {f(r['mismatch_mean'])}) | עובי חולץ {f(r['th_pred'])} מול תוכנית {f(r['th_plan'])} | "
            f"לוקוסים: בתוכנית {r['plan_loci']}, בפריסה {r['pred_loci']}, precision {f(r['loci_precision'])} (אחרים {f(r['loci_precision_other_reports'])})"
        )
    print("סיכום:", json.dumps(summary, ensure_ascii=False))
    Path(a.private_out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    Path(a.public_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.public_out).write_text(
        json.dumps(
            {"what": "השוואת פריסות שחולצו מטקסט מול התוכניות שפורסמו (מצרפי בלבד)", "summary": summary},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

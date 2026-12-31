"""בדיקת האלגוריתם על תוכניות סינתטיות עם אמת ידועה.

מודד, לכל סגנון ציור:
  - זיהוי הסרגל: האם המועמד הראשון הוא הסרגל, והשגיאה באורך בפיקסלים;
  - מסכת המבנה: IoU מול מסכת הקירות האמיתית, דיוק (precision) וכיסוי (recall),
    פעם עם קנה המידה האמיתי ופעם עם קנה המידה שנמדד מהסרגל;
  - עובי קיר חציוני שנמדד, מול העובי האמיתי מהפריסה;
  - רציפות לכל קיר (סבב 2), ו"לכלוך" (סבב 3): החלק של המסכה שרחוק יותר מ-0.3 מ' מכל קיר ומכל מתקן,
    כלומר שיושב על טקסט, רשת, קווקוו או סלע. זה המקביל הסינתטי לשאלה "כמעט אין אדום על טקסט, רשת או קווקוו".

אורך הסרגל במטרים נלקח מהאמת, כי בתוכניות האמיתיות הוא נקרא מהתווית במודל המקומי.
"""

from __future__ import annotations

import argparse
import random
import json
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect  # noqa: E402

import plan_cv  # noqa: E402
from plan_cv import binarize, find_scale_bars, iou  # noqa: E402
from synth_plans import ALL_STYLES, ALL_STYLES2, STYLES, VLM_STYLE, make_plan  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402


def stray(
    m: np.ndarray, walls: np.ndarray, other: np.ndarray | None, s: float, near_m: float = 0.3, dirty_share: float = 0.05
) -> dict:
    """ "לכלוך": מסכה שאינה ליד קיר אמיתי או מתקן (רחוקה מהם יותר מ-near_m). אחרי הסיבוב והטשטוש קצה של קיר
    יכול לזוז בפיקסל או שניים, ולכן הסף הוא מרחק ולא חפיפה. תוכנית "מלוכלכת" אם יותר מ-dirty_share מהמסכה כזו."""
    base = walls | other if other is not None else walls
    far = ndi.distance_transform_edt(~base) > near_m * s
    st_px = int((m & far).sum())
    share = st_px / max(1, int(m.sum()))
    return {"stray_share": float(share), "stray_m2": st_px / s / s, "dirty": bool(share > dirty_share)}


def continuity(m: np.ndarray, wall_ids: np.ndarray, s: float, min_wall_m2: float = 0.2) -> dict:
    """רציפות לכל קיר, במונחים של הבקרה האנושית ("רציפות האבנים = קיר"):
    קיר נחשב "רציף" אם המסכה מכסה לפחות 60% ממנו, וכחתיכה אחת (רכיב קשירות יחיד בתוך הקיר).
    מחזיר את חלק הקירות הרציפים, את הכיסוי הממוצע לקיר, ואת מספר הרסיסים הממוצע בקיר שנמצא."""
    cont, rec, frags = [], [], []
    for k, sl in enumerate(ndi.find_objects(wall_ids), 1):
        if sl is None:
            continue
        w = wall_ids[sl] == k
        if w.sum() < min_wall_m2 * s * s:
            continue
        inter = m[sl] & w
        r = inter.sum() / w.sum()
        lab, n = ndi.label(inter, structure=np.ones((3, 3)))
        if n:
            n = int((np.bincount(lab.ravel())[1:] >= max(4, 0.01 * s * s)).sum())
        rec.append(r)
        cont.append(r >= 0.6 and n == 1)
        if r >= 0.2:
            frags.append(n)
    return {
        "walls": len(rec),
        "continuous_share": float(np.mean(cont)) if cont else None,
        "wall_recall_mean": float(np.mean(rec)) if rec else None,
        "frags_per_found_wall": float(np.mean(frags)) if frags else None,
    }


def w_wall_ids(meta: dict, loci: list, layout: dict) -> set:
    """גרסה 6: הקירות האמיתיים שתווית ה-W שלהם נקראה ונשארה (read_loci). מספרי הקירות כמו ב-meta["wall_ids"]."""
    boxes = {tuple(b["box"]) for b in loci if b.get("kind") == "W"}
    idx = {e["id"]: k + 1 for k, e in enumerate(layout["elements"]) if e["class"] == "wall"}
    return {
        idx[lb["id"]]
        for lb in meta.get("labels", [])
        if lb["text"][:1] == "W" and lb.get("id") in idx and tuple(lb["box"]) in boxes
    }


def run(
    n: int,
    seed0: int = 1000,
    styles=None,
    realism: bool | int = False,
    cv=plan_cv,
    text_exclude: bool = False,
    read_rate: float | None = None,
    return_rows: bool = False,
):
    """cv: מודול עם structure_mask, כדי להשוות גרסאות של האלגוריתם על אותן תוכניות.
    אם structure_mask מקבל style, מועבר לו הסגנון שהמודל המקומי אמור לזהות.
    ברמת ריאליזם 2 מועברות גם קופסאות הטקסט שנקראו (כ-80%), כמו בתוכניות האמיתיות."""
    styles = styles or STYLES
    params = inspect.signature(cv.structure_mask).parameters
    takes_style, takes_text, takes_loci = "style" in params, "text_boxes" in params, "loci" in params

    def read_boxes(p):
        """הטקסט שנקרא ונמחק לפני המסכה. ברמה 2 זה חלק מהמחולל. read_rate: אותו דבר לרמות 0-1
        (תת-קבוצה קבועה לכל תוכנית), כדי להשוות גרסאות בתנאים של הצנרת האמיתית."""
        if "text_boxes_read" in p.meta:
            return p.meta["text_boxes_read"]
        if read_rate is not None:
            R = random.Random(p.meta["seed"] * 13 + 1)
            return [b for b in p.meta["text_boxes"] if R.random() < read_rate]
        return None

    def kw(st, p):
        out = {
            **({"style": VLM_STYLE[st]} if takes_style else {}),
            **({"text_boxes": read_boxes(p)} if takes_text and read_boxes(p) is not None else {}),
        }
        if takes_loci:  # תוויות W/L שנקראו (גרסה 5 משתמשת בהן; גרסה 4 מתעלמת)
            from plan_graph import read_loci

            out["loci"] = read_loci(p.meta, read_boxes(p))
        return out

    rows = []
    for i in range(n):
        for style in styles:
            p = make_plan(seed0 + i * 7 + ALL_STYLES2.index(style), style=style, realism=realism)
            g = np.asarray(p.image)
            if text_exclude:  # כמו בתוכניות האמיתיות: טקסט שהמודל המקומי קרא נמחק לפני המסכה (זהה לכל הגרסאות)
                g = plan_cv.erase_text(g, p.meta.get("text_boxes", []))
            ink = binarize(g)
            bars = find_scale_bars(ink)
            gx0, gx1, _ = p.bar_px
            true_len = gx1 - gx0
            hit = (
                bool(bars)
                and abs(bars[0].x0 - gx0) < 0.05 * true_len + 3
                and abs(bars[0].x1 - gx1) < 0.05 * true_len + 3
            )
            s_bar = bars[0].length_px / p.bar_m if bars else None
            excl = [(b.x0, b.x1, b.y0, b.y1) for b in bars[:1]]
            r_true = cv.structure_mask(g, p.px_per_m, exclude=excl, **kw(style, p))
            r_bar = cv.structure_mask(g, s_bar, exclude=excl, **kw(style, p)) if s_bar else None
            cont = continuity(r_true.mask, p.meta["wall_ids"], p.px_per_m)
            from plan_graph import read_loci as _rl

            wids = w_wall_ids(p.meta, _rl(p.meta, read_boxes(p)), p.layout)
            wc = (
                continuity(
                    r_true.mask, np.where(np.isin(p.meta["wall_ids"], list(wids)), p.meta["wall_ids"], 0), p.px_per_m
                )
                if wids
                else {"walls": 0, "continuous_share": None}
            )
            sty = stray(r_true.mask, p.wall_mask, p.meta.get("other_mask"), p.px_per_m)
            walls = [e for e in p.layout["elements"] if e["class"] == "wall"]
            true_th = st.median(min(e["bbox"]["w"], e["bbox"]["h"]) for e in walls)
            gt = p.wall_mask
            m = r_true.mask
            rows.append(
                {
                    "style": style,
                    "bar_hit": hit,
                    "bar_len_err": (abs(bars[0].length_px - true_len) / true_len) if bars else None,
                    "iou_true_scale": iou(m, gt),
                    "precision": float((m & gt).sum() / max(1, m.sum())),
                    "recall": float((m & gt).sum() / max(1, gt.sum())),
                    "iou_bar_scale": iou(r_bar.mask, gt) if r_bar else None,
                    "th_true": true_th,
                    "th_est": r_true.stats["thickness_median_m"],
                    "continuous_share": cont["continuous_share"],
                    "wall_recall": cont["wall_recall_mean"],
                    "frags": cont["frags_per_found_wall"],
                    "stray_share": sty["stray_share"],
                    "stray_m2": sty["stray_m2"],
                    "dirty": sty["dirty"],
                    "w_walls": wc["walls"],
                    "w_walls_cont": round(wc["continuous_share"] * wc["walls"]) if wc["walls"] else 0,
                }
            )
    return rows if return_rows else aggregate(rows, styles)


def aggregate(rows: list, styles) -> dict:
    out = {}
    for style in list(styles) + ["all"]:
        R = [r for r in rows if style == "all" or r["style"] == style]
        f = lambda k: [r[k] for r in R if r[k] is not None]
        out[style] = {
            "n": len(R),
            "bar_hit_rate": sum(r["bar_hit"] for r in R) / len(R),
            "bar_len_err_median": st.median(f("bar_len_err")) if f("bar_len_err") else None,
            "iou_true_scale_mean": st.mean(f("iou_true_scale")),
            "precision_mean": st.mean(f("precision")),
            "recall_mean": st.mean(f("recall")),
            "iou_bar_scale_mean": st.mean(f("iou_bar_scale")) if f("iou_bar_scale") else None,
            "thickness_abs_err_median_m": st.median(
                abs(r["th_est"] - r["th_true"]) for r in R if r["th_est"] is not None
            ),
            "walls_continuous_share_mean": st.mean(f("continuous_share")) if f("continuous_share") else None,
            "wall_recall_mean": st.mean(f("wall_recall")) if f("wall_recall") else None,
            "frags_per_found_wall_mean": st.mean(f("frags")) if f("frags") else None,
            "stray_share_mean": st.mean(f("stray_share")),
            "stray_m2_median": st.median(f("stray_m2")),
            "dirty_rate": sum(r["dirty"] for r in R) / len(R),
            # גרסה 6, מדווח בלבד: רציפות על הקירות שתווית ה-W שלהם נקראה ונשארה, על כל הקירות האלה יחד
            "w_walls_n": sum(r.get("w_walls", 0) for r in R),
            "w_walls_continuous_share": (sum(r.get("w_walls_cont", 0) for r in R) / sum(r.get("w_walls", 0) for r in R))
            if sum(r.get("w_walls", 0) for r in R)
            else None,
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--realism",
        type=int,
        nargs="?",
        const=1,
        default=0,
        help="1: דפוסי הכשל מסבב הבקרה הראשון (6 סגנונות). 2: גם מסבב השני (8 סגנונות, סיבוב, סלע, קריאה חלקית)",
    )
    ap.add_argument("--cv", default=None, help="נתיב לגרסה אחרת של plan_cv.py, להשוואה")
    ap.add_argument("--text-exclude", action="store_true")
    ap.add_argument(
        "--read-rate", type=float, default=None, help="ברמות 0-1: חלק הטקסט שנקרא ונמחק לפני המסכה, כמו בצנרת האמיתית"
    )
    ap.add_argument(
        "--seed0", type=int, default=1000, help="זרע ראשון. 1000 = הסט הרגיל; ערך אחר = סט חדש שלא כוונן עליו"
    )
    a = ap.parse_args()
    cv = plan_cv
    if a.cv:
        import importlib.util

        spec = importlib.util.spec_from_file_location("plan_cv_alt", a.cv)
        cv = importlib.util.module_from_spec(spec)
        sys.modules["plan_cv_alt"] = cv  # dataclass צריך את המודול ב-sys.modules
        spec.loader.exec_module(cv)
    t = time.time()
    styles = ALL_STYLES2 if a.realism >= 2 else ALL_STYLES if a.realism else STYLES
    res = run(
        a.n, seed0=a.seed0, styles=styles, realism=a.realism, cv=cv, text_exclude=a.text_exclude, read_rate=a.read_rate
    )
    for k, v in res.items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    print(f"{time.time() - t:.0f} s")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")

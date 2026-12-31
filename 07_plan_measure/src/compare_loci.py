"""השוואה לפי מספר לוקוס: כל אלמנט בפריסה מול התווית שלו בתוכנית.

ההשוואה הקודמת הזיזה את כל הפריסה כגוש אחד, ולכן הייתה חלשה כשיש מעט אלמנטים.
כאן אלמנט W12 בפריסה מותאם לתווית "W12" בתוכנית, שהאלגוריתם מצא והמודל המקומי קרא.
אחרי ההתאמה יש שלושה מבחנים:

1. איתור: כמה מהלוקוסים שבפריסה נמצאו כתובים על התוכנית, עם מיקום.
2. סידור: מתאימים את מרכזי האלמנטים בפריסה לנקודות התוויות בהזזה ובסיבוב, בלי שינוי קנה מידה
   (שני הצדדים במטרים), ומודדים את השגיאה (RMSE, במטרים). קו בסיס: אותה התאמה אחרי ערבוב
   השיוך בין האלמנטים לתוויות (500 ערבובים). אם הסידור שחולץ נכון, השגיאה האמיתית קטנה
   מרוב הערבובים. מבחן כזה דורש לפחות 4 התאמות.
3. עובי קיר: העובי שחולץ לקיר W12, מול העובי שנמדד במסכה ליד התווית "W12".
   קו בסיס: ניחוש קבוע (החציון של כל הקירות שחולצו).
"""

from __future__ import annotations

import re
import statistics as st

import numpy as np
from scipy import ndimage as ndi


def _num(locus) -> tuple[str | None, str] | None:
    if not locus:
        return None
    s = re.sub(r"\s+", "", str(locus).upper())
    m = re.match(r"^([WL])?\.?(\d{2,5})$", s)
    return (m.group(1), m.group(2)) if m else None


def match(elements: list[dict], labels: list[dict]) -> list[tuple[dict, dict]]:
    """שיוך לפי מספר. כשהאות קיימת בשני הצדדים היא חייבת להתאים. תווית שמופיעה כמה פעמים:
    לוקחים את המופע הראשון (המודל קורא כל קופסה בנפרד, ואין עדיפות ברורה)."""
    by_num: dict[str, list] = {}
    for lb in labels:
        by_num.setdefault(lb["num"], []).append(lb)
    out = []
    for e in elements:
        k = _num(e.get("locus"))
        if not k or k[1] not in by_num:
            continue
        cands = [lb for lb in by_num[k[1]] if not (k[0] and lb.get("kind") and lb["kind"] != k[0])]
        if cands:
            out.append((e, cands[0]))
    return out


def _rigid_rmse(A: np.ndarray, B: np.ndarray) -> float:
    """RMSE אחרי ההזזה והסיבוב (בלי שיקוף ובלי קנה מידה) שמביאים את A הכי קרוב ל-B."""
    a, b = A - A.mean(0), B - B.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1, d]) @ vt
    return float(np.sqrt(((a @ R - b) ** 2).sum(1).mean()))


def arrangement_test(
    pairs: list[tuple[dict, dict]], s: float, H_px: int, north: str | None, n_perm: int = 500, rng=None
) -> dict | None:
    if len(pairs) < 4:
        return None
    rng = rng or np.random.default_rng(0)
    A = np.array([[e["bbox"]["x"] + e["bbox"]["w"] / 2, e["bbox"]["y"] + e["bbox"]["h"] / 2] for e, _ in pairs])
    B = np.array(
        [[(lb["box"][0] + lb["box"][2]) / 2 / s, (H_px - (lb["box"][1] + lb["box"][3]) / 2) / s] for _, lb in pairs]
    )
    real = _rigid_rmse(A, B)
    perms = [_rigid_rmse(A[rng.permutation(len(A))], B) for _ in range(n_perm)]
    spread = float(np.sqrt(((B - B.mean(0)) ** 2).sum(1).mean()))
    return {
        "n": len(pairs),
        "rmse_m": real,
        "perm_rmse_median_m": float(np.median(perms)),
        "p_value": float((np.sum(np.array(perms) <= real) + 1) / (n_perm + 1)),
        "label_spread_m": spread,
    }


def local_thickness(mask: np.ndarray, box: list, s: float, search_m: float = 1.5, nbhd_m: float = 0.75) -> float | None:
    """עובי הקיר הקרוב לתווית: הנקודה הקרובה במסכה, ובסביבה שלה פעמיים המרחק מהשפה (אחוזון 90)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = int(search_m * s)
    y0, y1 = max(0, int(cy - r)), min(mask.shape[0], int(cy + r) + 1)
    x0, x1 = max(0, int(cx - r)), min(mask.shape[1], int(cx + r) + 1)
    sub = mask[y0:y1, x0:x1]
    if not sub.any():
        return None
    ys, xs = np.nonzero(sub)
    d2 = (ys + y0 - cy) ** 2 + (xs + x0 - cx) ** 2
    j = int(np.argmin(d2))
    if d2[j] > r * r:
        return None
    py, px = ys[j] + y0, xs[j] + x0
    dt = ndi.distance_transform_edt(sub)
    n = nbhd_m * s
    near = ((ys + y0 - py) ** 2 + (xs + x0 - px) ** 2) <= n * n
    vals = dt[ys[near], xs[near]]
    return float(2 * np.percentile(vals, 90) / s) if vals.size else None


def analyze(layout: dict, labels: list[dict], mask: np.ndarray, s: float, north: str | None = None, rng=None) -> dict:
    els = [e for e in layout["elements"] if _num(e.get("locus"))]
    pairs = match(els, labels)
    walls = []
    for e, lb in pairs:
        if e["class"] != "wall":
            continue
        th = local_thickness(mask, lb["box"], s)
        if th is not None:
            walls.append(
                {"pred": min(e["bbox"]["w"], e["bbox"]["h"]), "plan": th, "stated": e.get("dims_source") == "stated"}
            )
    # הסיבוב חופשי בהתאמה (גם לפריסה וגם לערבובים), ולכן כיוון הצפון לא נדרש כאן
    return {
        "n_loci_layout": len(els),
        "n_labels_plan": len(labels),
        "n_matched": len(pairs),
        "matched_classes": [e["class"] for e, _ in pairs],
        "positions": [e.get("position") for e, _ in pairs],
        "arrangement": arrangement_test(pairs, s, mask.shape[0], north, rng=rng),
        "walls": walls,
    }


def summarize_walls(rows: list[dict]) -> dict:
    W = [w for r in rows for w in r["walls"]]
    if not W:
        return {"n_walls": 0}
    const = st.median(w["pred"] for w in W)
    err = [abs(w["pred"] - w["plan"]) for w in W]
    base = [abs(const - w["plan"]) for w in W]
    stated = [abs(w["pred"] - w["plan"]) for w in W if w["stated"]]
    stated_b = [abs(const - w["plan"]) for w in W if w["stated"]]
    corr = float(np.corrcoef([w["pred"] for w in W], [w["plan"] for w in W])[0, 1]) if len(W) >= 3 else None
    return {
        "n_walls": len(W),
        "mae_m": float(np.mean(err)),
        "mae_const_m": float(np.mean(base)),
        "n_stated": len(stated),
        "mae_stated_m": float(np.mean(stated)) if stated else None,
        "mae_stated_const_m": float(np.mean(stated_b)) if stated_b else None,
        "corr": corr,
    }

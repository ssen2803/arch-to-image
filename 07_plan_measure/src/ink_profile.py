"""פרופיל הדיו של תוכנית: איזה חלק מהדיו האלגוריתם לא מסווג כלל, ומה הצורה שלו.

נועד להשוות בין התוכניות האמיתיות לסינתטיות בלי להסתכל על האמיתיות: אם בסינתטיות יש
הרבה פחות "קווים פתוחים בגודל אבן" מאשר באמיתיות, המחולל לא מחקה את סגנון הציור,
ומספרי ה-IoU עליו אופטימיים. על המסך ובקבצים הציבוריים יוצאים רק ממוצעים.

רכיב דיו "נשמר" אם הוא עבה (מילוי) או סגור (טבעת סביב תא בגודל אבן), כמו בשלב הראשון
של structure_mask. כל השאר מתחלק ל:
  tiny        - פירור קטן מ-10 ס"מ (נקודות, רעש);
  open        - קו פתוח (אין תא סגור), למשל קו מתאר של אבן שלא נסגר, או קווקוו של סלע;
  closed_small- תא סגור קטן מדי לאבן (טסרות, אותיות).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from plan_cv import erase_text, otsu, remove_thin_lines


def ink_profile(g: np.ndarray, s: float, bar: tuple | None = None, text_boxes=None, min_cell_m2: float = 0.025) -> dict:
    thr = min(otsu(g), 200)
    if text_boxes:
        g = erase_text(g, text_boxes)
    ink = g < thr
    if bar:
        x0, x1, y0, y1 = (int(v) for v in bar)
        ink[max(0, y0 - 3) : y1 + 4, max(0, x0 - 3) : x1 + 4] = False
    ink = remove_thin_lines(ink, s)
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if not n:
        return {
            "unkept_share": 0.0,
            "open_share": 0.0,
            "tiny_share": 0.0,
            "closed_small_share": 0.0,
            "open_diag_med_m": None,
        }
    dt = ndi.distance_transform_edt(ink)
    thick_px = max(2.0, 0.06 * s)
    area = np.zeros(n)
    ring = np.zeros(n)
    diag = np.zeros(n)
    thick = np.zeros(n, bool)
    filled = np.zeros(n)
    for i, sl in enumerate(ndi.find_objects(lab)):
        c = lab[sl] == i + 1
        area[i] = c.sum()
        filled[i] = ndi.binary_fill_holes(c).sum()
        ring[i] = (filled[i] - area[i]) / max(filled[i], 1)
        diag[i] = np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) / s
        thick[i] = dt[sl][c].max() >= thick_px
    kept = thick | ((ring >= 0.25) & (filled >= min_cell_m2 * s * s))
    tot = area.sum()
    un = ~kept
    tiny = un & (diag < 0.1)
    opn = un & ~tiny & (ring < 0.25)
    cls = un & ~tiny & (ring >= 0.25)
    return {
        "unkept_share": float(area[un].sum() / tot),
        "open_share": float(area[opn].sum() / tot),
        "tiny_share": float(area[tiny].sum() / tot),
        "closed_small_share": float(area[cls].sum() / tot),
        "open_diag_med_m": float(np.median(diag[opn])) if opn.any() else None,
    }

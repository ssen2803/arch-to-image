"""קריאת תוכנית חפירה בראייה ממוחשבת קלאסית: סרגל קנה מידה ומסכת "מה שבנוי".

אין כאן למידה ואין מודל שפה: רק סף, רכיבים קשירים, מילוי חורים ומורפולוגיה,
ולכן כל שלב ניתן להסבר ולבדיקה.

1. סף: דיו כהה מול רקע לבן (Otsu, עם תקרה).
2. סרגל: רכיב קשיר ארוך ונמוך, שבתוכו מקטעים מלאים וריקים לסירוגין.
3. סינון רכיבים: משאירים רכיב עבה (קיר מלא) או רכיב שסוגר חורים משמעותיים
   (אבנים בקו מתאר, קיר בשני קווים). קווים דקים פתוחים נזרקים: טקסט, רשת,
   קווקוו, קווי מידה.
4. מילוי חורים קטנים בלבד: חור שהרדיוס הפנימי שלו קטן מחצי עובי קיר מקסימלי
   (אבן, פנים של קיר בשני קווים). חדר שלם לא מתמלא.
5. סגירה מורפולוגית לגישור בין אבנים, ופתיחה שמוחקת כל מה שדק מכ-30 ס"מ.
6. זריקת רכיבים קטנים מדי.

כל הספים מוגדרים במטרים ומתורגמים לפיקסלים לפי קנה המידה. בלי קנה מידה אין מדידה,
וזה מדווח במפורש.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


def otsu(g: np.ndarray) -> int:
    h = np.bincount(g.ravel(), minlength=256).astype(float)
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s))


def binarize(g: np.ndarray, cap: int = 200) -> np.ndarray:
    return g < min(otsu(g), cap)


def _disk(r: float) -> np.ndarray:
    r = max(0.5, float(r))
    R = int(np.ceil(r))
    y, x = np.mgrid[-R : R + 1, -R : R + 1]
    return x * x + y * y <= r * r


# ---------- סרגל קנה מידה ----------
@dataclass
class ScaleBar:
    x0: int
    x1: int
    y0: int
    y1: int
    segments: int  # מספר המעברים בין מלא לריק (0 = סרגל אחיד)
    score: float
    vertical: bool = False

    @property
    def length_px(self) -> int:
        return (self.y1 - self.y0 + 1) if self.vertical else (self.x1 - self.x0 + 1)


def _segments(profile: np.ndarray, hi=0.7, lo=0.45) -> list[tuple[int, int]]:
    """רצפים של מלא (1) וריק (0) לאורך הפרופיל, עם היסטרזיס: [(מצב, אורך), ...]."""
    state, runs = None, []
    for v in profile:
        s = 1 if v >= hi else (0 if v <= lo else state)
        if s is None:
            continue
        if runs and runs[-1][0] == s:
            runs[-1] = (s, runs[-1][1] + 1)
        else:
            runs.append((s, 1))
        state = s
    return runs


VERTICAL_PENALTY = 3.0


def find_scale_bars(ink: np.ndarray, max_candidates: int = 5, vertical: bool = True) -> list[ScaleBar]:
    """מועמדים לסרגל, אופקיים ואנכיים (חלק מהתוכניות מציירות את הסרגל לאורך הצד).

    מועמד אנכי מקבל קנס גדול, כך שהוא נבחר רק כשאין מועמד אופקי סביר. בשלוש תוכניות שבהן
    מועמד אנכי מפוצל (קו מקווקו, או סרגל גבהים של חתך) גבר על האופקי, המודל המקומי בחר
    באופקי בבחירה כפויה עם החלפת צבעים."""
    out = _find_bars(ink, max_candidates)
    if vertical:
        for b in _find_bars(np.ascontiguousarray(ink.T), max_candidates):
            out.append(ScaleBar(b.y0, b.y1, b.x0, b.x1, b.segments, b.score - VERTICAL_PENALTY, vertical=True))
    out.sort(key=lambda b: -b.score)
    return out[:max_candidates]


def _find_bars(ink: np.ndarray, max_candidates: int = 5) -> list[ScaleBar]:
    """מועמדים לסרגל קנה מידה.

    מוצאים קווים אופקיים ארוכים (פתיחה בקו אופקי), מאחדים קווים קרובים אנכית
    (קו המתאר העליון והתחתון של הסרגל), ובודקים בתוך כל מועמד את הדיו המקורי:
    סרגל טוב הוא מלא לגמרי, או בנוי ממקטעים מלאים וריקים לסירוגין באורכים שווים.
    אבנים בשורה נותנות סירוגין לא סדיר, ולכן הסדירות היא הסימן המבחין.
    """
    H, W = ink.shape
    Lmin = int(max(20, 0.03 * W))
    hmax = int(max(10, 0.012 * H))
    hl = ndi.binary_opening(ink, structure=np.ones((1, Lmin), bool))
    blob = ndi.binary_closing(hl, structure=np.ones((hmax, 1), bool)) | hl
    boxes = set()
    for m in (blob, ink):  # גם רכיבים קשירים של הדיו עצמו: סרגל קטן בלי קו מתאר רציף
        lab, n = ndi.label(m, structure=np.ones((3, 3)))
        for sl in ndi.find_objects(lab):
            if sl is not None:
                boxes.add((sl[0].start, sl[0].stop, sl[1].start, sl[1].stop))
    out = []
    for y0, y1, x0, x1 in boxes:
        h, w = y1 - y0, x1 - x0
        if w < Lmin or h > hmax + 2 or w < 5 * max(h, 1) or w > 0.7 * W:
            continue
        box = ink[y0:y1, x0:x1]
        fill = box.mean()
        rowfill = box.mean(1)
        inner_rows = np.where(rowfill < 0.85)[0]  # בלי שורות קו המתאר העליון והתחתון
        solid = h >= 4 and (fill > 0.85 or len(inner_rows) == 0)  # קו של 2-3 פיקסלים הוא קו ציור, לא סרגל
        prof = box[inner_rows].mean(0) if len(inner_rows) else box.mean(0)
        runs = _segments(prof)
        while runs and runs[0][1] <= 2:  # שאריות של קו המתאר בקצוות
            runs = runs[1:]
        while runs and runs[-1][1] <= 2:
            runs = runs[:-1]
        regular = 0.0
        if len(runs) >= 2:
            lens = np.array([L for _, L in runs], float)
            cv = lens.std() / max(lens.mean(), 1)
            regular = max(0.0, 1.0 - cv / 0.35)  # 1 = מקטעים שווים לגמרי
        trans = max(0, len(runs) - 1)
        if trans >= 1 and len(runs) >= 2:
            solid = False
        if not solid and (trans < 1 or trans > 21 or regular < 0.3):
            continue
        pad = max(4, h)
        Y0, Y1, X0, X1 = max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)
        around = ink[Y0:Y1, X0:X1].sum() - box.sum()
        iso = 1.0 - min(1.0, around / max(1, box.sum()))
        bottom = (y0 / H) > 0.6
        score = 4.0 * regular + (2.5 if solid else 0) + min(trans, 6) * 0.3 + 2.0 * iso + (1.0 if bottom else 0) + w / W
        out.append(ScaleBar(x0, x1 - 1, y0, y1 - 1, trans, score))
    out.sort(key=lambda b: -b.score)
    uniq = []
    for b in out:  # הסרת כפילויות בין שני מקורות המועמדים
        if not any(abs(b.x0 - u.x0) <= 3 and abs(b.x1 - u.x1) <= 3 and abs(b.y0 - u.y0) <= 4 for u in uniq):
            uniq.append(b)
    return uniq[:max_candidates]


# ---------- מסכת מבנה ----------
@dataclass
class StructureResult:
    mask: np.ndarray
    px_per_m: float
    params: dict
    stats: dict


def _fill_small_holes(m: np.ndarray, r_max: float) -> np.ndarray:
    holes = ndi.binary_fill_holes(m) & ~m
    if not holes.any():
        return m
    lab, n = ndi.label(holes)
    dt = ndi.distance_transform_edt(holes)
    rmax = ndi.maximum(dt, lab, index=np.arange(1, n + 1))
    small = np.zeros(n + 1, bool)
    small[1:] = np.asarray(rmax) <= r_max
    return m | small[lab]


def _line_se(length: int, angle: str) -> np.ndarray:
    L = max(3, int(length))
    if angle == "h":
        return np.ones((1, L), bool)
    if angle == "v":
        return np.ones((L, 1), bool)
    k = max(3, int(L / 1.414))
    e = np.eye(k, dtype=bool)
    return e if angle == "d1" else e[::-1]


def _unpaired(long_lines: np.ndarray, s: float, axis: int, dmin_m: float = 0.25, dmax_m: float = 1.5) -> np.ndarray:
    """מחזיר רק קווים ארוכים שאין להם בן זוג מקביל במרחק של עובי קיר.

    קיר שמצויר בשני קווים מקבילים נשמר. קו רשת או גבול חפירה עומד לבד, ולכן נמחק.
    axis=0: קווים אופקיים (בן הזוג מעל או מתחת). axis=1: קווים אנכיים.
    """
    lab, n = ndi.label(long_lines, structure=np.ones((3, 3)))
    if n == 0:
        return long_lines
    objs = ndi.find_objects(lab)
    spans = []
    for sl in objs:
        a, b = (sl[1], sl[0]) if axis == 0 else (sl[0], sl[1])  # a = לאורך הקו, b = רוחבי
        spans.append((a.start, a.stop, (b.start + b.stop) / 2))
    keep = np.zeros(n + 1, bool)
    for i, (a0, a1, c) in enumerate(spans, 1):
        paired = False
        for j, (b0, b1, d) in enumerate(spans, 1):
            if i == j:
                continue
            ov = min(a1, b1) - max(a0, b0)
            if ov >= 0.5 * (a1 - a0) and dmin_m * s <= abs(c - d) <= dmax_m * s:
                paired = True
                break
        keep[i] = not paired
    return keep[lab]


def remove_thin_lines(ink: np.ndarray, s: float, grid_frac: float = 0.6, hatch_m: float = 0.8) -> np.ndarray:
    """מוחק קווים דקים וישרים: קווי רשת וגבולות שחוצים את רוב התוכנית, וקווקוו אלכסוני של רצפות.

    רק פיקסלים של קו דק (עובי עד כ-2 פיקסלים) נמחקים, כך שקיר מלא לא נפגע.
    אבן מצוירת קצרה מהסף, ולכן קו המתאר שלה נשמר.
    """
    thin = ink & ~ndi.binary_opening(ink, structure=np.ones((3, 3), bool))
    H, W = ink.shape
    lines = _unpaired(ndi.binary_opening(ink, structure=_line_se(grid_frac * W, "h")), s, axis=0) | _unpaired(
        ndi.binary_opening(ink, structure=_line_se(grid_frac * H, "v")), s, axis=1
    )
    lines = ndi.binary_dilation(lines, structure=np.ones((3, 3), bool)) & thin
    # קווקוו אלכסוני: בלי הרחבה, כדי לא לחתוך את קו המתאר של הקיר שהקווקוו נוגע בו
    for a in ("d1", "d2"):
        lines |= ndi.binary_opening(thin, structure=_line_se(hatch_m * s, a))
    return ink & ~lines


def _open_r(m: np.ndarray, r: float) -> np.ndarray:
    """פתיחה בעיגול ברדיוס r פיקסלים, דרך התמרות מרחק: מהיר גם כשהרדיוס גדול."""
    if r <= 0 or not m.any():
        return m.copy()
    core = ndi.distance_transform_edt(m) > r
    if not core.any():
        return np.zeros_like(m)
    return ndi.distance_transform_edt(~core) <= r


def _close_r(m: np.ndarray, r: float) -> np.ndarray:
    """סגירה בעיגול ברדיוס r פיקסלים, דרך התמרות מרחק."""
    if r <= 0 or not m.any():
        return m.copy()
    dil = ndi.distance_transform_edt(~m) <= r
    return ndi.distance_transform_edt(dil) > r


def _is_texture(comp: np.ndarray, s: float, min_width_m: float | None = 1.3) -> bool:
    """רכיב שהוא רשת של תאים זעירים (פסיפס, קווקוו צולב): הרבה חורים, וכמעט אף אחד בגודל של אבן.
    בקיר של אבנים בקו מתאר יש גם רסיסים קטנים בין האבנים, אבל חלק ניכר מהחורים הם האבנים עצמן.
    ובנוסף, רצפה רחבה מקיר: קיר אבן שמצויר ברזולוציה גבוהה, עם פרטים בתוך האבנים, נראה גם הוא כמו רשת
    של תאים קטנים, אבל הוא צר. בלי התנאי הזה נמחקו קירות שלמים בשתי תוכניות אמיתיות (בקרה, סבב 2)."""
    filled = ndi.binary_fill_holes(comp)
    holes = filled & ~comp
    if not holes.any():
        return False
    if min_width_m and 2 * ndi.distance_transform_edt(filled).max() < min_width_m * s:
        return False
    hl, nh = ndi.label(holes)
    if nh < 20:
        return False
    areas = np.bincount(hl.ravel())[1:] / (s * s)
    return float((areas >= 0.04).mean()) < 0.05


def erase_text(g: np.ndarray, text_boxes: list[tuple], frac: float = 0.8) -> np.ndarray:
    """מוחק מהתמונה (צובע בלבן) רכיבי דיו שלפחות frac מהם בתוך קופסת טקסט (x0, y0, x1, y1).
    לא מוחקים את כל הקופסה: קיר שעובר ליד תווית, או נוגע בה, נשאר שלם."""
    ink = binarize(g)
    tmask = np.zeros(g.shape, bool)
    for x0, y0, x1, y1 in text_boxes:
        tmask[max(0, int(y0) - 2) : int(y1) + 3, max(0, int(x0) - 2) : int(x1) + 3] = True
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    if not n:
        return g
    inside = np.asarray(ndi.mean(tmask, lab, index=np.arange(1, n + 1)))
    drop = np.zeros(n + 1, bool)
    drop[1:] = inside >= frac
    out = np.array(g, copy=True)
    out[ndi.binary_dilation(drop[lab], iterations=1)] = 255
    return out


def structure_mask(
    g: np.ndarray,
    px_per_m: float,
    exclude: list[tuple] | None = None,
    style: str | None = None,
    min_wall_m: float = 0.30,
    max_wall_m: float = 1.3,
    bridge_m: float = 0.06,
    min_area_m2: float = 0.35,
    drop_lines: bool = True,
    fill_gray: bool = True,
    gray_thr: int = 236,
    stone_bridge_m: float = 0.13,
    max_band_m: float = 1.8,
    pair_max_m: float = 1.2,
    min_cell_m2: float = 0.025,
    texture_filter: bool = True,
    band_min_area_m2: float = 6.0,
    band_rim_m: float = 0.7,
    text_boxes: list[tuple] | None = None,
) -> StructureResult:
    """מסכת הבנוי (קירות ומתקנים) בתוכנית.

    גרסה 2, אחרי הבקרה האנושית של 14 תוכניות אמיתיות. ארבעה דפוסי כשל שנמצאו, ותיקון לכל אחד:
      1. קירות במילוי אפור בהיר לא נספרו כדיו: אזורים אפורים מלאים ברוחב של קיר לפחות נוספים למסכה.
      2. אבנים בקו מתאר עם רווחים גדולים נשארו בודדות ונמחקו: אבנים נסגרות זו לזו ברדיוס גדול יותר.
      3. פסיפס נסגר לגוש ונראה כמו קיר: רשת של תאים זעירים לא נחשבת, וכל אזור רחב מקיר אפשרי מוסר.
      4. קיר שמצויר כשני קווים עם קצוות פתוחים לא התמלא: כשהמודל המקומי זיהה את הסגנון הזה,
         הרווח בין קווים מקבילים קרובים מתמלא.
    בנוסף, טקסט שהמודל המקומי קרא (text_boxes, בפורמט x0, y0, x1, y1) לא נכנס למסכה. מוחקים רק רכיבי דיו
    שרובם בתוך קופסת טקסט, ולא את כל הקופסה: קיר שעובר ליד תווית לא נחתך.
    """
    s = px_per_m
    thr = min(otsu(g), 200)  # הסף נקבע לפני מחיקת הטקסט: מחיקה של הרבה דיו מזיזה את Otsu ומוסיפה אפור למסכה
    if text_boxes:
        g = erase_text(g, text_boxes)
    ink = g < thr
    keep_out = np.zeros(g.shape, bool)
    for x0, x1, y0, y1 in exclude or []:
        keep_out[max(0, y0 - 3) : y1 + 4, max(0, x0 - 3) : x1 + 4] = True
    ink &= ~keep_out
    if drop_lines:
        ink = remove_thin_lines(ink, s)
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    stone = np.zeros(n + 1, bool)
    dt_ink = ndi.distance_transform_edt(ink)
    thick_px = max(2.0, 0.06 * s)  # קו של יותר מ-12 ס"מ הוא מילוי, לא קו ציור
    min_cell = min_cell_m2 * s * s  # תא סגור קטן מזה הוא טסרה או אות, לא אבן
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        comp = lab[sl] == i
        a = comp.sum()
        filled = ndi.binary_fill_holes(comp).sum()
        ring = (filled - a) / max(filled, 1)
        thick = dt_ink[sl][comp].max() >= thick_px
        if (thick or (ring >= 0.25 and filled >= min_cell)) and not (
            texture_filter and _is_texture(comp, s, max_wall_m)
        ):
            keep[i] = True
            stone[i] = filled <= 1.5 * s * s
    m = keep[lab]
    if fill_gray and 0.5 * min_wall_m * s >= 1.5:  # בתוכנית אתר גסה קיר הוא 1-2 פיקסלים, ואפור הוא בעיקר טשטוש וטקסט
        gray = (g < gray_thr) & ~keep_out
        m |= _open_r(gray, 0.5 * min_wall_m * s)
    if stone.any():
        stones = ndi.binary_fill_holes(stone[lab])
        m |= _close_r(stones, stone_bridge_m * s)
    if style == "two_parallel_lines":
        L = max(5, int(0.6 * s))
        Lp = max(3, int(pair_max_m * s))
        h = ndi.binary_opening(ink, structure=np.ones((1, L), bool))
        v = ndi.binary_opening(ink, structure=np.ones((L, 1), bool))
        m |= ndi.binary_closing(h, structure=np.ones((Lp, 1), bool)) | ndi.binary_closing(
            v, structure=np.ones((1, Lp), bool)
        )
    m = _fill_small_holes(m, r_max=max_wall_m * s / 2)
    m = _close_r(m, bridge_m * s)
    m = _fill_small_holes(m, r_max=max_wall_m * s / 2)
    m = _open_r(m, min_wall_m * s / 2)
    if max_band_m:
        # אזור רחב מכל קיר, ובגודל של חדר: פסיפס, מילוי של רצפה, מקרא. צומת של קירות קטן מזה.
        wide = _open_r(m, max_band_m * s / 2)
        wl, wn = ndi.label(wide)
        if wn:
            # מסירים רק אזור רחב שיש בו דיו רב (פסיפס, מילוי, מקרא). אזור רחב וריק הוא חדר קטן שמולא,
            # והקירות שמסביבו יימחקו יחד איתו, ולכן נשאר כפי שהוא.
            idx = np.arange(1, wn + 1)
            wa = ndi.sum(wide, wl, index=idx)
            dens = ndi.mean((g < gray_thr) & ~keep_out, wl, index=idx)
            big = np.zeros(wn + 1, bool)
            big[1:] = (np.asarray(wa) >= band_min_area_m2 * s * s) & (np.asarray(dens) >= 0.2)
            if big.any():
                # משאירים שוליים ברוחב קיר: קיר שגובל באזור הרחב לא נמחק יחד איתו
                region = big[wl]
                m &= ~(region & (ndi.distance_transform_edt(region) > band_rim_m * s))
                m = _open_r(m, min_wall_m * s / 2)
    lab2, n2 = ndi.label(m)
    if n2:
        areas = ndi.sum(m, lab2, index=np.arange(1, n2 + 1))
        ok = np.zeros(n2 + 1, bool)
        ok[1:] = np.asarray(areas) >= min_area_m2 * s * s
        m = ok[lab2]
    return StructureResult(
        m,
        s,
        {
            "version": 2,
            "style": style,
            "min_wall_m": min_wall_m,
            "max_wall_m": max_wall_m,
            "bridge_m": bridge_m,
            "stone_bridge_m": stone_bridge_m,
            "max_band_m": max_band_m,
            "min_area_m2": min_area_m2,
            "fill_gray": fill_gray,
        },
        wall_stats(m, s),
    )


def wall_stats(m: np.ndarray, s: float) -> dict:
    """עובי קיר חציוני (פעמיים המרחק מהשפה לאורך קו הרכס) ושטח בנוי, במטרים."""
    if not m.any():
        return {"built_m2": 0.0, "thickness_median_m": None, "components": 0}
    dt = ndi.distance_transform_edt(m)
    ridge = (dt >= ndi.maximum_filter(dt, size=3)) & m & (dt >= 1.5)
    th = 2 * dt[ridge] / s if ridge.any() else np.array([])
    _, n = ndi.label(m)
    return {
        "built_m2": float(m.sum() / s / s),
        "thickness_median_m": float(np.median(th)) if th.size else None,
        "thickness_p25_m": float(np.percentile(th, 25)) if th.size else None,
        "thickness_p75_m": float(np.percentile(th, 75)) if th.size else None,
        "components": int(n),
    }


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0

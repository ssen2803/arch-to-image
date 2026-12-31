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
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull


def otsu(g: np.ndarray) -> int:
    h = np.bincount(g.ravel(), minlength=256).astype(float)
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return int(np.nanargmax(s))


def binarize(g: np.ndarray, cap: int = 200) -> np.ndarray:
    """מה שכהה מהסף. בתמונה של שחור ולבן בלבד הסף יוצא על השחור עצמו, ואז השחור הוא הדיו."""
    return g < max(min(otsu(g), cap), int(g.min()) + 1)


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


def _line_fp(L: int, theta: float) -> np.ndarray:
    t = np.linspace(-(L - 1) / 2, (L - 1) / 2, 2 * L)
    xs, ys = np.round(t * np.cos(theta)).astype(int), np.round(t * np.sin(theta)).astype(int)
    fp = np.zeros((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1), bool)
    fp[ys - ys.min(), xs - xs.min()] = True
    return fp


def long_lines(
    ink: np.ndarray, s: float, length_m: float = 1.5, n_angles: int = 32, work_ppm: float = 25.0
) -> np.ndarray:
    """פיקסלי דיו שהם חלק מקו ישר ארוך מ-length_m, בכל זווית (רשת, קו חתך, גבול). צלע של אבן קצרה מזה.
    מחושב ברזולוציית עבודה של כ-25 פיקסלים למטר (מקסימום על בלוקים), כדי שיהיה מהיר."""
    H, W = ink.shape
    f = max(1, int(s // work_ppm))
    Hs, Ws = H // f, W // f
    if Hs < 3 or Ws < 3:
        return np.zeros_like(ink)
    small = ink[: Hs * f, : Ws * f].reshape(Hs, f, Ws, f).any(axis=(1, 3))
    # קו של פיקסל אחד בזווית שאינה בדיוק אחת מזוויות הבדיקה לא מכיל אף קטע ישר באורך L, ולכן מעבים בפיקסל
    small = ndi.binary_dilation(small, structure=np.ones((3, 3), bool))
    L = max(5, int(round(length_m * s / f)))
    lines = np.zeros_like(small)
    for k in range(n_angles):
        lines |= ndi.binary_opening(small, structure=_line_fp(L, np.pi * k / n_angles))
    up = np.zeros_like(ink)
    up[: Hs * f, : Ws * f] = np.repeat(np.repeat(lines, f, 0), f, 1)
    return up & ink


def parallel_fill(
    ink: np.ndarray, s: float, line_m: float = 0.6, pair_max_m: float = 1.2, n_angles: int = 12, work_ppm: float = 25.0
) -> np.ndarray:
    """קיר שמצויר כשני קווים מקבילים, בכל זווית: קטעים ישרים ארוכים מ-line_m, והרווח ביניהם (עד pair_max_m)
    בניצב לכיוון שלהם מתמלא. בגרסה 2 זה נעשה רק לקירות אופקיים ואנכיים, ותוכנית מסובבת או קיר אלכסוני
    נשארו ריקים. מחושב ברזולוציית עבודה של כ-25 פיקסלים למטר."""
    H, W = ink.shape
    f = max(1, int(s // work_ppm))
    Hs, Ws = H // f, W // f
    if Hs < 3 or Ws < 3:
        return np.zeros_like(ink)
    small = ink[: Hs * f, : Ws * f].reshape(Hs, f, Ws, f).any(axis=(1, 3))
    small = ndi.binary_dilation(small, structure=np.ones((3, 3), bool))  # קו של פיקסל בזווית לא מדויקת
    L = max(5, int(round(line_m * s / f)))
    Lp = max(3, int(round(pair_max_m * s / f)))
    pad = Lp + 1
    sp = np.pad(small, pad)
    band = np.zeros_like(sp)
    ln = np.zeros_like(sp)
    for k in range(n_angles):
        th = np.pi * k / n_angles
        lines = ndi.binary_opening(sp, structure=_line_fp(L, th))
        if lines.any():
            band |= ndi.binary_closing(lines, structure=_line_fp(Lp, th + np.pi / 2)) & ~lines
            ln |= lines
    band, ln = band[pad:-pad, pad:-pad], ln[pad:-pad, pad:-pad]
    # רק הרווח בין הקווים, והדיו של הקווים עצמם (בלי ההעבה של רזולוציית העבודה)
    up = np.zeros_like(ink)
    up[: Hs * f, : Ws * f] = np.repeat(np.repeat(band, f, 0), f, 1)
    lu = np.zeros_like(ink)
    lu[: Hs * f, : Ws * f] = np.repeat(np.repeat(ln, f, 0), f, 1)
    return up | (lu & ink)


def gap_close(m: np.ndarray, s: float, length_m: float = 0.6, n_angles: int = 12, work_ppm: float = 25.0) -> np.ndarray:
    """רציפות לאורך קיר (סבב בקרה 2): ממלא רווח קצר מ-length_m בין שני חלקים של המסכה, בכל כיוון.
    סגירה בקו ישר ממלאת נקודה רק אם הקו פוגע במסכה משני צדדיה, ולכן היא לא מתפשטת לתוך חדר
    ולא מעגלת פינות. פתח (דלת) רחב יותר נשאר פתוח. מחושב ברזולוציית עבודה של כ-25 פיקסלים למטר."""
    H, W = m.shape
    f = max(1, int(s // work_ppm))
    Hs, Ws = H // f, W // f
    L = int(round(length_m * s / f))
    if Hs < 3 or Ws < 3 or L < 3:
        return m
    small = m[: Hs * f, : Ws * f].reshape(Hs, f, Ws, f).mean(axis=(1, 3)) >= 0.5
    pad = L + 1
    sp = np.pad(small, pad)
    add = np.zeros_like(sp)
    for k in range(n_angles):
        add |= ndi.binary_closing(sp, structure=_line_fp(L, np.pi * k / n_angles))
    add = add[pad:-pad, pad:-pad] & ~small
    up = np.zeros_like(m)
    up[: Hs * f, : Ws * f] = np.repeat(np.repeat(add, f, 0), f, 1)
    return m | up


def _glyphs(objs: list, text_h: float) -> set:
    """רכיבים שנראים כמו אותיות במילה שלא נקראה: בגובה של הטקסט שכן נקרא בתוכנית (אותו גופן),
    ולצידם, באותה שורה, עוד רכיב כזה. אבנים לא נמחקות כך אלא אם הן בדיוק בגובה האותיות ובשורה."""
    G = []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if 0.7 * text_h <= h <= 1.15 * text_h and w <= 1.3 * text_h:
            G.append((sl[1].start, sl[1].stop, sl[0].start, sl[0].stop, i))
    G.sort()
    out = set()
    for a in range(len(G)):
        x0, x1, y0, y1, i = G[a]
        for b in range(a + 1, len(G)):
            u0, u1, v0, v1, j = G[b]
            if u0 - x1 > 0.7 * text_h:
                break
            if min(y1, v1) - max(y0, v0) >= 0.6 * text_h:
                out.update((i, j))
    return out


def _enclosed(closed: np.ndarray, s: float, min_area_m2: float, min_r_m: float) -> np.ndarray:
    """השטחים שקווים סגורים מקיפים, בגודל של אבן: לא זעירים, לא גדולים מ-1.5 מ"ר, ולא צרים מדי
    (רדיוס פנימי של לפחות min_r_m). הרווח בין שני קווים של קווקוו סלע צר מאבן, ולכן לא נחשב."""
    holes = ndi.binary_fill_holes(closed) & ~closed
    hl, hn = ndi.label(holes)
    if not hn:
        return np.zeros_like(closed)
    idx = np.arange(1, hn + 1)
    ha = np.bincount(hl.ravel(), minlength=hn + 1)[1:]
    hr = np.asarray(ndi.maximum(ndi.distance_transform_edt(holes), hl, idx))
    okh = np.zeros(hn + 1, bool)
    okh[1:] = (ha >= min_area_m2 * s * s) & (ha <= 1.5 * s * s) & (hr >= max(1.5, min_r_m * s))
    enc = okh[hl]
    return enc | (closed & ndi.binary_dilation(enc, iterations=2))


def open_stones(
    cand_ink: np.ndarray,
    s: float,
    max_m: float = 0.8,
    min_area_m2: float = 0.012,
    min_hull_frac: float = 0.12,
    line_m: float | None = 1.5,
    max_ends: int = 6,
    chain_close_m: float | None = 0.1,
    group_close_m: float | None = None,
    min_r_m: float = 0.04,
    chain_frac: float = 1.0,
    text_h: float | None = None,
) -> np.ndarray:
    """אבנים שקו המתאר שלהן לא נסגר (סבב בקרה 2): רכיב דיו פתוח בגודל אבן הופך לאבן מלאה - המעטפת
    הקמורה שלו. לא נחשבים: קו ישר (המעטפת שלו כמעט ריקה ביחס לאורכו בריבוע), ו"מסרק" כמו קווקוו של סלע,
    שיש לו הרבה קצוות (max_ends). אם line_m ניתן, קווים ישרים ארוכים (רשת וכו') מנותקים קודם, כדי שאבן
    שנוגעת בהם לא תהיה חלק מרכיב ענק. structure_mask לא עושה זאת כברירת מחדל: זה חתך גם אבנים בשורה. רכיב ארוך
    מאבן (כמה אבנים פתוחות שנוגעות זו בזו) נסגר ברדיוס קטן, ונשמר רק השטח שהוא סוגר בגודל אבן."""
    if line_m:
        cand_ink = cand_ink & ~long_lines(cand_ink, s, line_m)
    lab, n = ndi.label(cand_ink, structure=np.ones((3, 3)))
    out = np.zeros(lab.shape, bool)
    if not n:
        return out
    nb = ndi.convolve(cand_ink.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")
    ends = np.bincount(lab[cand_ink & (nb == 2)], minlength=n + 1)  # פיקסל קצה: שכן אחד בלבד
    objs = ndi.find_objects(lab)
    glyph = _glyphs(objs, text_h) if text_h else set()
    if glyph:
        gl = np.zeros(n + 1, bool)
        gl[list(glyph)] = True
        ends = np.where(gl, 10**6, ends)  # לא משתתפים בשום שלב
    if group_close_m:
        # כל הקווים הפתוחים יחד (לא כל רכיב לבד): סגירה ברדיוס קטן, ושטחים סגורים בגודל אבן הופכים לאבנים.
        # כך גם צלע בודדת של אבן, שלבדה היא "קו ישר", משתתפת כשהשכנות שלה סוגרות איתה שטח.
        diag = np.zeros(n + 1)
        for i, sl in enumerate(objs, 1):
            if sl is not None:
                diag[i] = np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        ok = (diag >= max(5.0, 0.06 * s)) & (ends <= max_ends)
        ok[0] = False
        G = ok[lab]
        out |= _enclosed(_close_r(G, group_close_m * s), s, min_area_m2, min_r_m)
    for i in range(1, n + 1):
        sl = objs[i - 1]
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        diag = np.hypot(h, w)
        if diag < max(5.0, 0.06 * s):
            continue
        if diag > max_m * s:
            if chain_close_m:
                pad = int(chain_close_m * s) + 2
                y0, x0 = max(0, sl[0].start - pad), max(0, sl[1].start - pad)
                comp = lab[y0 : sl[0].stop + pad, x0 : sl[1].stop + pad] == i
                enclosed = _enclosed(_close_r(comp, chain_close_m * s), s, min_area_m2, min_r_m)
                if (enclosed & ~comp).sum() >= chain_frac * comp.sum():  # הרכיב סוגר שטח ממשי, לא רק קווים
                    out[y0 : sl[0].stop + pad, x0 : sl[1].stop + pad] |= enclosed
            continue
        if ends[i] > max_ends:
            continue
        ys, xs = np.nonzero(lab[sl] == i)
        if len(ys) < 5:
            continue
        pts = np.stack([xs, ys], 1).astype(float)
        try:
            hull = ConvexHull(pts)
        except Exception:  # נקודות על קו אחד
            continue
        area = hull.volume  # בדו-ממד volume הוא השטח
        if area < min_area_m2 * s * s or area < min_hull_frac * diag * diag:
            continue
        im = Image.new("1", (w, h), 0)
        ImageDraw.Draw(im).polygon([tuple(p) for p in pts[hull.vertices]], fill=1, outline=1)
        hm = np.asarray(im, dtype=bool)
        if ndi.distance_transform_edt(np.pad(hm, 1)).max() < max(1.5, min_r_m * s):  # צר מדי לאבן (קטע של קווקוו)
            continue
        out[sl] |= hm
    return out


def prepare(
    g: np.ndarray,
    px_per_m: float,
    exclude: list[tuple] | None = None,
    text_boxes: list[tuple] | None = None,
    drop_lines: bool = True,
    text_guard: bool = True,
) -> dict:
    """העיבוד המקדים, משותף לכל הגרסאות: מחיקת הטקסט שנקרא, בינאריזציה, הסרת הסרגל, והסרת קווים דקים
    (רשת וקווקוו). ink0 הוא הדיו לפני הסרת הקווים הדקים."""
    s = px_per_m
    # גובה הטקסט שהמודל המקומי קרא: לפיו מזהים מילים שלא נקראו, כדי שאותיות לא ייחשבו לאבנים פתוחות
    text_h = (
        float(np.median([b[3] - b[1] for b in text_boxes]))
        if text_boxes and len(text_boxes) >= 3 and text_guard
        else None
    )
    thr = min(otsu(g), 200)  # הסף נקבע לפני מחיקת הטקסט: מחיקה של הרבה דיו מזיזה את Otsu ומוסיפה אפור למסכה
    if text_boxes:
        g = erase_text(g, text_boxes)
    ink = g < thr
    keep_out = np.zeros(g.shape, bool)
    for x0, x1, y0, y1 in exclude or []:
        keep_out[max(0, y0 - 3) : y1 + 4, max(0, x0 - 3) : x1 + 4] = True
    ink &= ~keep_out
    ink0 = ink.copy()
    if drop_lines:
        ink = remove_thin_lines(ink, s)
    return {"g": g, "ink": ink, "ink0": ink0, "s": s, "text_h": text_h, "keep_out": keep_out}


def finish_graph(m: np.ndarray, ctx: dict, tag: str = "graph") -> "StructureResult":
    """העיבוד הסופי של גרסה 5 עם ברירות המחדל של structure_mask: מילוי אפור, ואחריו _finish."""
    import inspect

    d = {
        k: v.default for k, v in inspect.signature(structure_mask).parameters.items() if v.default is not inspect._empty
    }
    g, s, keep_out, style = ctx["g"], ctx["s"], ctx["keep_out"], ctx.get("style")
    m = m.copy()
    if d["fill_gray"] and 0.5 * d["min_wall_m"] * s >= 1.5:
        m |= _open_r((g < d["gray_thr"]) & ~keep_out, 0.5 * d["min_wall_m"] * s)
    return _finish(
        m,
        g,
        ctx["ink"],
        s,
        style,
        keep_out,
        d["min_wall_m"],
        d["max_wall_m"],
        d["bridge_m"],
        d["max_band_m"],
        d["band_min_area_m2"],
        d["band_rim_m"],
        d["gray_thr"],
        d["min_area_m2"],
        d["pair_max_m"],
        d["gap_m"],
        d["parallel_any_angle"],
        d["parallel_line_m"],
        None,
        {"version": 5, "style": style, "graph": tag},
    )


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
    open_outlines: bool = True,
    core_m: float = 0.3,
    open_line_m: float | None = None,
    open_group_m: float | None = None,
    comb_ends: int = 6,
    core_filled: bool = False,
    open_min_m2: float = 0.012,
    open_chain_frac: float = 1.0,
    gap_m: float = 0.0,
    text_guard: bool = True,
    comb_filter: bool | None = None,
    parallel_any_angle: bool = False,
    parallel_line_m: float = 0.6,
    core_mode: str = "disk",
    graph=None,
    loci: list[dict] | None = None,
    _dbg: dict | None = None,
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

    גרסה 3, אחרי סבב הבקרה השני: "אין התאמה בין רציפות האבנים להגדרת קיר" (11 מתוך 14 תוכניות).
    מדידה מספרית הראתה שבתוכניות האמיתיות 35% מהדיו (חציון) לא מסווג כלל, ורובו קווים פתוחים בגודל אבן.
      5. אבן שקו המתאר שלה לא נסגר (open_outlines): רכיב פתוח בגודל אבן הופך למעטפת הקמורה שלו, וקווים
         פתוחים שכנים שסוגרים יחד שטח בגודל אבן נספרים גם הם (open_group_m). "מסרק" (קווקוו של סלע, הרבה
         קצוות חופשיים) לא נחשב לאבן, וגם לא אותיות בגובה של הטקסט שנקרא בתוכנית (text_guard).
      6. קיר בשתי פנים עם ליבה ריקה (core_m): אבנים מגשרות זו לזו עד 2*core_m, כך שהליבה מתמלאת.
         בקיר שהמודל זיהה כמילוי מלא רק אבנים בקו מתאר מגשרות כך, כדי שתווית או חדר צר לא ייבלעו.
    שלושה ניסיונות מגרסה 3 שנבדקו ונדחו (כבויים כברירת מחדל):
      gap_m       - סגירה בקווים ישרים לאורך הקיר: שיפרה רציפות אבל הורידה דיוק (IoU ירד בכל שלושת הסטים).
      open_line_m - ניתוק קווים ישרים ארוכים לפני זיהוי אבנים פתוחות: חתך גם את הצלעות של אבנים שעומדות
                    בשורה ישרה, ו-IoU על אבנים פתוחות ירד מ-0.52 ל-0.41.
      parallel_any_angle - מילוי בין שני קווים מקבילים בכל זווית, ולא רק אופקי ואנכי: שיפור קטן בתוכניות
                    מסובבות, ירידה בסט של סבב 1.
    גרסה 4, אחרי סבב הבקרה השלישי: "קירות" עלו מ-6 ל-8, אבל "נקי" ירד מ-13 ל-8. בסינתטי נוסף מדד "לכלוך" (מסכה רחוקה
    מכל קיר ומתקן), והוא שחזר את זה: בסגנונות שגרסה 2 כבר הצליחה בהם גרסה 3 מלוכלכת יותר. המקורות: קבוצות של קווים
    פתוחים (קווקוו של רצפה) שנסגרו יחד לשטח בגודל אבן, וגישור הליבה (core_m=0.4, עד 0.8 מ') בין אבנים שאינן
    שתי פנים של קיר.
      - open_group_m כבוי: אבן פתוחה נבנית רק מרכיב אחד, לא מקבוצת קווים שכנים.
      - core_m=0.3: גישור ליבה עד 0.6 מ' ולא 0.8 מ'.
      - נדחה: core_mode="lines" (גישור רק לאורך קו ישר בין שתי אבנים). הלכלוך שלו גבוה מגישור עגול באותו core_m,
        בשני הסטים. גם core_m קטן יותר לבדו הוריד פחות לכלוך משני השינויים יחד, ופגע ברציפות
        (results/round3_variants.json, src/round3_variants.py).
      comb_filter: מסנן המסרק נלווה ל-open_outlines. אפשר לקבוע אותו בנפרד, לפירוק בלבד.
    graph: גרסה 5 (src/plan_graph.py). אם ניתן, ההחלטה אילו רכיבים הם קיר ואילו רווחים לגשר נלקחת ממנו,
    במקום הכללים והסגירה העגולה שלמטה. העיבוד המקדים (טקסט, קווים דקים) והסופי (פתיחה, אזורים רחבים) זהים.
    loci: תוויות שנקראו בתוכנית ({"kind": "W"/"L"/None, "box": [x0, y0, x1, y1]}). רק גרסה 5 משתמשת בהן.
    """
    s = px_per_m
    ctx = prepare(g, s, exclude=exclude, text_boxes=text_boxes, drop_lines=drop_lines, text_guard=text_guard)
    ctx["style"] = style
    ctx["loci"] = loci or []
    g, ink, keep_out, text_h = ctx["g"], ctx["ink"], ctx["keep_out"], ctx["text_h"]
    if graph is not None:
        m = graph.decide(ctx)
        if fill_gray and 0.5 * min_wall_m * s >= 1.5:
            m |= _open_r((g < gray_thr) & ~keep_out, 0.5 * min_wall_m * s)
        return _finish(
            m,
            g,
            ink,
            s,
            style,
            keep_out,
            min_wall_m,
            max_wall_m,
            bridge_m,
            max_band_m,
            band_min_area_m2,
            band_rim_m,
            gray_thr,
            min_area_m2,
            pair_max_m,
            gap_m,
            parallel_any_angle,
            parallel_line_m,
            _dbg,
            {
                "version": 5,
                "style": style,
                "graph": getattr(graph, "tag", "graph"),
                "min_wall_m": min_wall_m,
                "max_wall_m": max_wall_m,
                "bridge_m": bridge_m,
                "max_band_m": max_band_m,
                "min_area_m2": min_area_m2,
                "fill_gray": fill_gray,
            },
        )
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    stone = np.zeros(n + 1, bool)
    hollow = np.zeros(n + 1, bool)  # אבן בקו מתאר (לא מילוי): רק כאלה מגשרים על פני ליבה ריקה
    openc = np.zeros(n + 1, bool)  # רכיב פתוח (בלי תא סגור): מועמד לאבן בקו מתאר שלא נסגר
    dt_ink = ndi.distance_transform_edt(ink)
    nb = ndi.convolve(ink.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")
    ends = np.bincount(lab[ink & (nb == 2)], minlength=n + 1)  # קצוות חופשיים: הרבה כאלה = מסרק (קווקוו סלע)
    thick_px = max(2.0, 0.06 * s)  # קו של יותר מ-12 ס"מ הוא מילוי, לא קו ציור
    min_cell = min_cell_m2 * s * s  # תא סגור קטן מזה הוא טסרה או אות, לא אבן
    # מסנן המסרק נלווה לאבנים הפתוחות, אלא אם נקבע אחרת (לפירוק)
    comb = open_outlines if comb_filter is None else comb_filter
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        comp = lab[sl] == i
        a = comp.sum()
        filled = ndi.binary_fill_holes(comp).sum()
        ring = (filled - a) / max(filled, 1)
        thick = dt_ink[sl][comp].max() >= thick_px
        texture = texture_filter and _is_texture(comp, s, max_wall_m)
        if (thick or (ring >= 0.25 and filled >= min_cell)) and not texture:
            keep[i] = True
            stone[i] = filled <= 1.5 * s * s and (not comb or ends[i] <= comb_ends)
            hollow[i] = stone[i] and not thick
        elif ring < 0.25 and not thick and not texture:
            openc[i] = True
    m = keep[lab]
    if fill_gray and 0.5 * min_wall_m * s >= 1.5:  # בתוכנית אתר גסה קיר הוא 1-2 פיקסלים, ואפור הוא בעיקר טשטוש וטקסט
        gray = (g < gray_thr) & ~keep_out
        m |= _open_r(gray, 0.5 * min_wall_m * s)
    stones = ndi.binary_fill_holes(stone[lab]) if stone.any() else np.zeros_like(m)
    # בקיר שהמודל המקומי זיהה כמילוי מלא אין ליבה ריקה: שם רק אבנים בקו מתאר מגשרות עליה
    solid = style == "solid_fill" and not core_filled
    hollow_st = (ndi.binary_fill_holes(hollow[lab]) if hollow.any() else np.zeros_like(m)) if solid else stones.copy()
    if open_outlines:
        op = open_stones(
            openc[lab],
            s,
            line_m=open_line_m,
            group_close_m=open_group_m,
            min_area_m2=open_min_m2,
            chain_frac=open_chain_frac,
            text_h=text_h,
        )
        stones |= op
        hollow_st |= op
    if stones.any():
        # גישור בין אבנים שכנות
        m |= _close_r(stones, stone_bridge_m * s)
        if core_m and core_mode == "lines":
            # סבב 3: רק נקודה שיש אבן משני צדדיה לאורך קו ישר קצר מ-2*core_m. סגירה בעיגול ממלאת גם כיסים
            # ופינות בין אבנים שאינן שתי פנים של אותו קיר.
            m |= gap_close(hollow_st, s, 2 * core_m)
        elif core_m:
            # ליבה ריקה בין שתי פנים של קיר (עד פעמיים core_m). בקיר מלא היא הייתה בולעת גם תווית או חדר צר.
            m |= _close_r(hollow_st, core_m * s)
    if _dbg is not None:
        _dbg["stones"] = stones.copy()
        _dbg["bridged"] = m.copy()
    return _finish(
        m,
        g,
        ink,
        s,
        style,
        keep_out,
        min_wall_m,
        max_wall_m,
        bridge_m,
        max_band_m,
        band_min_area_m2,
        band_rim_m,
        gray_thr,
        min_area_m2,
        pair_max_m,
        gap_m,
        parallel_any_angle,
        parallel_line_m,
        _dbg,
        {
            "version": 4,
            "style": style,
            "open_outlines": open_outlines,
            "core_m": core_m,
            "open_group_m": open_group_m,
            "min_wall_m": min_wall_m,
            "max_wall_m": max_wall_m,
            "bridge_m": bridge_m,
            "stone_bridge_m": stone_bridge_m,
            "max_band_m": max_band_m,
            "min_area_m2": min_area_m2,
            "fill_gray": fill_gray,
        },
    )


def _finish(
    m,
    g,
    ink,
    s,
    style,
    keep_out,
    min_wall_m,
    max_wall_m,
    bridge_m,
    max_band_m,
    band_min_area_m2,
    band_rim_m,
    gray_thr,
    min_area_m2,
    pair_max_m,
    gap_m,
    parallel_any_angle,
    parallel_line_m,
    _dbg,
    params,
) -> StructureResult:
    """העיבוד הסופי, זהה בגרסאות 4 ו-5: קירות של שני קווים, מילוי חורים, פתיחה, הסרת אזורים רחבים ורכיבים קטנים."""
    if style == "two_parallel_lines" and parallel_any_angle:
        m |= parallel_fill(ink, s, line_m=parallel_line_m, pair_max_m=pair_max_m)
    elif style == "two_parallel_lines":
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
    if gap_m:
        m = gap_close(m, s, gap_m)
    if _dbg is not None:
        _dbg["before_open"] = m.copy()
    m = _open_r(m, min_wall_m * s / 2)
    if _dbg is not None:
        _dbg["after_open"] = m.copy()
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
    if _dbg is not None:
        _dbg["after_band"] = m.copy()
    lab2, n2 = ndi.label(m)
    if n2:
        areas = ndi.sum(m, lab2, index=np.arange(1, n2 + 1))
        ok = np.zeros(n2 + 1, bool)
        ok[1:] = np.asarray(areas) >= min_area_m2 * s * s
        m = ok[lab2]
    return StructureResult(m, s, params, wall_stats(m, s))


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

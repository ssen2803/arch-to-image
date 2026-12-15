"""נתונים לפיילוט של מצפין-מפענח שלומד מבנה של פריסות (בלי שום חומר מהדו"חות האמיתיים).

שלושה חלקים:
  1. רסטור: Layout (אלמנטים בתיבות במטרים) -> רשת של 64x64 תאים, 0.25 מ' לתא (16x16 מ').
     ארבעה ערוצים בינאריים: קיר, רצפה, מתקן, בור. ערוצים חופפים: מתקן יכול לשבת על רצפה.
  2. טיפוס מבוקר ("courtyard"): מבנה חצר צעצוע - מתחם מלבני, אגפי חדרים לאורך 2-3 צלעות,
     פתחים מהחדרים אל החצר, ומתקנים ובורות בחצר. זו בקרה חיובית: נתונים שיש בהם מבנה חוזר,
     כדי לבדוק אם המודל מסוגל ללמוד טיפוס כשיש כזה. זה לא שחזור ארכיאולוגי של תקופה כלשהי.
     הפריסות עוברות את אותו מאמת של שלב 1, כמו הפריסות האקראיות של שלב 4.
  3. הסתרה: מה שהמודל רואה מול מה שהוא צריך להשלים. שני מצבים:
       dropout - חלק מהאלמנטים הוסתר (הטקסט מזכיר רק חלק). "ידוע" = 0 בכל מקום.
       window  - רק חלון מהשטח נחשף (החפירה חשפה חלק). "ידוע" = 1 בתוך החלון בלבד.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent
for p in (PROJECT / "04_cv_experiment" / "src", PROJECT / "02_layout_pipeline" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from layout_core import errors_only, validate  # noqa: E402
from synth_layouts import FLOORS, ROUND_INST, _Builder, _furnish, generate_layout  # noqa: E402

CHANNELS = ["wall", "floor", "installation", "pit"]
G = 64            # תאים בכל ציר
RES = 0.25        # מטרים לתא -> בד של 16x16 מ'
CANVAS_M = G * RES

_YY, _XX = np.mgrid[0:G, 0:G]
_XC = (_XX + 0.5) * RES                 # מרכז התא במטרים, x ימינה
_YC = (G - 1 - _YY + 0.5) * RES         # y למעלה (שורה 0 היא הצפון)


# ---------------------------------------------------------------- רסטור

def element_mask(el: dict) -> np.ndarray:
    """מסכה בינארית (G,G) של אלמנט אחד: מלבן, או אליפסה החסומה בתיבה."""
    b = el["bbox"]
    x0, y0, x1, y1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    if el.get("shape") == "ellipse":
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max(b["w"] / 2, RES / 2), max(b["h"] / 2, RES / 2)
        return ((_XC - cx) / rx) ** 2 + ((_YC - cy) / ry) ** 2 <= 1.0
    return (_XC >= x0) & (_XC < x1) & (_YC >= y0) & (_YC < y1)


def area_mask(layout: dict) -> np.ndarray:
    a = layout["area"]
    return (_XC < a["width_m"]) & (_YC < a["height_m"])


def rasterize(elements: list[dict]) -> np.ndarray:
    """(4,G,G) bool: איחוד המסכות של כל אלמנט בערוץ של המחלקה שלו."""
    out = np.zeros((len(CHANNELS), G, G), dtype=bool)
    for el in elements:
        out[CHANNELS.index(el["class"])] |= element_mask(el)
    return out


# ---------------------------------------------------------------- טיפוס מבוקר: מבנה חצר

def _wall_segment_with_door(b: _Builder, horizontal: bool, fixed: float, a0: float, a1: float, t: float,
                            door: bool):
    """קיר לאורך ציר אחד, עם פתח אחד באמצע בערך כש-door=True והאורך מאפשר."""
    rng = b.rng
    if door and a1 - a0 >= 2.0:
        d = rng.uniform(0.8, 1.0)
        c = rng.uniform(a0 + 0.5, a1 - 0.5 - d)
        segs = [(a0, c), (c + d, a1)]
    else:
        segs = [(a0, a1)]
    for s0, s1 in segs:
        if s1 - s0 < 0.3:
            continue
        if horizontal:
            b.add("wall", s0, fixed, s1, fixed + t, subtype="stone wall", phrase="stone wall")
        else:
            b.add("wall", fixed, s0, fixed + t, s1, subtype="stone wall", phrase="stone wall")


def _courtyard(b: _Builder):
    rng, S = b.rng, b.S
    t = rng.uniform(0.6, 0.9)          # קיר חיצוני
    ti = t * 0.85                      # קירות פנימיים
    W = rng.uniform(10.0, min(S + 2.0, 15.5))
    H = rng.uniform(10.0, min(S + 2.0, 15.5))
    # המתחם יכול לחרוג עד 1.5 מ' מגבול החפירה (truncated), כמו בדו"חות
    x0 = rng.uniform(-1.5, S - W + 1.5)
    y0 = rng.uniform(-1.5, S - H + 1.5)
    x1, y1 = x0 + W, y0 + H

    sides = ["S", "N", "W", "E"]
    wings = rng.sample(sides, rng.choice([2, 3]))
    entrance = rng.choice([s for s in sides if s not in wings])

    # קירות חיצוניים; הכניסה בצלע שאין בה אגף
    _wall_segment_with_door(b, True, y0, x0, x1, t, door=entrance == "S")
    _wall_segment_with_door(b, True, y1 - t, x0, x1, t, door=entrance == "N")
    _wall_segment_with_door(b, False, x0, y0 + t, y1 - t, t, door=entrance == "W")
    _wall_segment_with_door(b, False, x1 - t, y0 + t, y1 - t, t, door=entrance == "E")

    cx0, cy0, cx1, cy1 = x0 + t, y0 + t, x1 - t, y1 - t      # החצר, מצטמצמת עם כל אגף
    for side in wings:
        depth = rng.uniform(2.6, 3.6)
        if side in ("S", "N"):
            if cy1 - cy0 < depth + ti + 3.0:
                continue
            if side == "S":
                ry0, ry1, wy = cy0, cy0 + depth, cy0 + depth
                cy0 = wy + ti
            else:
                ry0, ry1, wy = cy1 - depth, cy1, cy1 - depth - ti
                cy1 = wy
            _row_of_rooms(b, horizontal=True, a0=cx0, a1=cx1, r0=ry0, r1=ry1, wall_at=wy, ti=ti)
        else:
            if cx1 - cx0 < depth + ti + 3.0:
                continue
            if side == "W":
                rx0, rx1, wx = cx0, cx0 + depth, cx0 + depth
                cx0 = wx + ti
            else:
                rx0, rx1, wx = cx1 - depth, cx1, cx1 - depth - ti
                cx1 = wx
            _row_of_rooms(b, horizontal=False, a0=cy0, a1=cy1, r0=rx0, r1=rx1, wall_at=wx, ti=ti)

    # החצר: רצפה לפעמים, מתקנים ובורות כמעט תמיד
    if rng.random() < 0.6:
        sub, phr = rng.choice([FLOORS[0], FLOORS[2]])
        b.add("floor", cx0, cy0, cx1, cy1, subtype=sub, phrase=phr)
    _furnish(b, max(cx0, 0), max(cy0, 0), min(cx1, S), min(cy1, S), n_inst=rng.randint(1, 3),
             n_pit=rng.choice([0, 1, 1, 2]))


def _row_of_rooms(b: _Builder, horizontal: bool, a0: float, a1: float, r0: float, r1: float, wall_at: float,
                  ti: float):
    """שורת חדרים בעומק r0..r1 לאורך a0..a1; מחיצות ביניהם, ופתח מכל חדר אל החצר."""
    rng = b.rng
    n = max(1, round((a1 - a0) / rng.uniform(3.0, 4.2)))
    cuts = [a0 + (a1 - a0) * k / n for k in range(n + 1)]
    for k in range(n):
        s0 = cuts[k] + (ti / 2 if k > 0 else 0.0)
        s1 = cuts[k + 1] - (ti / 2 if k < n - 1 else 0.0)
        if k > 0:   # מחיצה בין החדר הקודם לזה
            m0 = cuts[k] - ti / 2
            if horizontal:
                b.add("wall", m0, r0, m0 + ti, r1, subtype="stone wall", phrase="stone wall")
            else:
                b.add("wall", r0, m0, r1, m0 + ti, subtype="stone wall", phrase="stone wall")
        # הקיר שבין החדר לחצר, לכל רוחב החדר כולל המחיצה, עם פתח
        if horizontal:
            _wall_segment_with_door(b, True, wall_at, cuts[k], cuts[k + 1], ti, door=rng.random() < 0.9)
            rx0, ry0, rx1, ry1 = s0, min(r0, r1), s1, max(r0, r1)
        else:
            _wall_segment_with_door(b, False, wall_at, cuts[k], cuts[k + 1], ti, door=rng.random() < 0.9)
            rx0, ry0, rx1, ry1 = min(r0, r1), s0, max(r0, r1), s1
        if rng.random() < 0.8:
            sub, phr = rng.choice(FLOORS[1:])
            b.add("floor", rx0, ry0, rx1, ry1, subtype=sub, phrase=phr)
        if rng.random() < 0.3:
            _furnish(b, max(rx0, 0), max(ry0, 0), min(rx1, b.S), min(ry1, b.S), n_inst=1, n_pit=0)


def generate_courtyard(seed: int, max_tries: int = 50) -> dict:
    """Layout של מבנה חצר, תקין לפי המאמת. דטרמיניסטי לפי seed."""
    rng = random.Random(10_000_000 + seed)
    for _ in range(max_tries):
        S = rng.choice([12, 14, 16])
        b = _Builder(S, rng)
        _courtyard(b)
        if not b.elements:
            continue
        layout = {
            "schema_version": "1.1",
            "source": {"id": f"court_{seed:05d}", "language": "en", "period": "synthetic typology",
                       "context": "courtyard building (toy typology)"},
            "area": {"label": "synthetic", "width_m": S, "height_m": S, "dims_source": "stated"},
            "elements": b.elements, "relations": [], "unmapped_mentions": [],
        }
        if not errors_only(validate(layout)):
            return layout
    raise RuntimeError(f"לא נוצר מבנה חצר תקין עבור seed={seed}")


def generate(kind: str, seed: int) -> dict:
    if kind == "random":
        return generate_layout(seed)
    if kind == "courtyard":
        return generate_courtyard(seed)
    raise ValueError(kind)


# ---------------------------------------------------------------- הסתרה

@dataclass
class Sample:
    x: np.ndarray        # (6,G,G) float32: 4 ערוצים גלויים, ידוע, שטח
    target: np.ndarray   # (4,G,G) bool: הפריסה המלאה בתוך השטח
    visible: np.ndarray  # (4,G,G) bool: מה שהמודל ראה
    region: np.ndarray   # (G,G) bool: איפה מותר להשלים ואיפה מודדים (שטח, לא "ידוע")
    mode: str


def make_sample(layout: dict, mode: str, rng: np.random.Generator) -> Sample:
    area = area_mask(layout)
    els = layout["elements"]
    full = rasterize(els) & area
    if mode == "dropout":
        n = len(els)
        n_hide = int(np.clip(round(n * rng.uniform(0.3, 0.6)), 1, max(1, n - 1))) if n > 1 else 0
        hide = set(rng.choice(n, size=n_hide, replace=False).tolist()) if n_hide else set()
        visible = rasterize([e for i, e in enumerate(els) if i not in hide]) & area
        known = np.zeros((G, G), dtype=bool)
    elif mode == "window":
        a = layout["area"]
        frac = rng.uniform(0.3, 0.6)
        ww = a["width_m"] * np.sqrt(frac) * rng.uniform(0.8, 1.25)
        wh = a["width_m"] * a["height_m"] * frac / ww
        ww, wh = min(ww, a["width_m"]), min(wh, a["height_m"])
        wx = rng.uniform(0, a["width_m"] - ww)
        wy = rng.uniform(0, a["height_m"] - wh)
        known = (_XC >= wx) & (_XC < wx + ww) & (_YC >= wy) & (_YC < wy + wh) & area
        visible = full & known
    else:
        raise ValueError(mode)
    x = np.concatenate([visible, known[None], area[None]]).astype(np.float32)
    return Sample(x=x, target=full, visible=visible, region=area & ~known, mode=mode)


def dihedral(arr: np.ndarray, k: int) -> np.ndarray:
    """אחת משמונה הסימטריות של הריבוע, על שני הצירים האחרונים."""
    out = np.rot90(arr, k % 4, axes=(-2, -1))
    if k >= 4:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)

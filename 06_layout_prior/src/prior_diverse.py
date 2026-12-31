"""מחולל של פריסות מגוונות שאינן שייכות לאף טיפוס. משמש לאימון התווית "לא ידוע" בלבד.

המטרה: שהתווית "לא ידוע" תלמד "יכול להיות כל דבר, אז אל תכפה מבנה", ולא תערובת של שלושת הטיפוסים.
עד עכשיו "לא ידוע" נלמד רק מדוגמאות של courtyard, hall ו-cluster שהתווית שלהן הוסרה.

המחולל נפרד בכוונה ממחולל ה-random שמשמש לבדיקה (04_cv_experiment/src/synth_layouts.py), כדי
שהבדיקה של C3 תמדוד הכללה ולא שינון. מה שונה:
  - אין כאן שימוש ב-_rooms או ב-_open, ואין שום תבנית שלהם. משותפים רק ה-Builder (חיתוך לגבולות)
    ופונקציות הריהוט (מתקנים ובורות), שמשמשות גם את שלושת הטיפוסים.
  - השטח מלבני, עם רוחב וגובה בלתי תלויים בין 6 ל-16 מ'. ב-random השטח ריבועי, 5 עד 10 מ'.
  - חמש משפחות (ב-random שתיים):
      ruin        - שרידי קירות: קווים שבורים עם פינות, פערים של שוד אבנים, וגדמים בודדים.
      round       - מבנים עגולים, או אולם עם אפסיס: טבעת של אבנים קטנות.
      magazine    - שורה, או שתי שורות גב אל גב, של חדרי אחסון צרים וארוכים, בלי חצר ובלי מסדרון.
      palimpsest  - שתי שכבות בנייה לא קשורות באותו שטח, אחת חוצה את השנייה.
      open        - שטח פתוח בלי קירות: משטחים, קבוצות מתקנים, ושדות בורות.
  המשפחה open קרובה ברעיון לתבנית open של random ("שטח בלי אדריכלות"), אבל בנויה אחרת: אין בה אף
  קיר, המשטחים יכולים להיות אליפטיים, המתקנים באים בקבוצות, והבורות בשורות או בצברים.
  כדי לראות אם השיפור מגיע רק משם, C3 מפוצל בבדיקה לפי התבנית של random (rooms מול open).

אלה פריסות מופשטות שנכתבו לניסוי. אין בהן חומר מהדו"חות, וכל פריסה עוברת את המאמת של שלב 1.
"""

from __future__ import annotations

import math
import random

from prior_data import errors_only, validate  # puts the folder of synth_layouts on the path
from synth_layouts import FLOORS, ROUND_INST, _Builder, _furnish  # noqa: E402

FAMILIES = ["ruin", "round", "magazine", "palimpsest", "open"]
FAMILY_P = [0.25, 0.15, 0.15, 0.20, 0.25]
_OFFSET = 40_000_000  # מרחב seeds נפרד מכל המחוללים האחרים
PITS = [("pit", "round pit"), ("refuse pit", "refuse pit"), ("silo", "round storage silo pit")]


class _AreaBuilder(_Builder):
    """Builder לשטח מלבני W x H. החיתוך והסימון truncated לפי כל ציר בנפרד."""

    def __init__(self, W: float, H: float, rng: random.Random):
        super().__init__(max(W, H), rng)
        self.W, self.H = W, H

    def add(self, cls, x0, y0, x1, y1, shape="rect", subtype="", phrase="", min_size=0.3):
        W, H = self.W, self.H
        trunc = [s for s, cut in (("W", x0 < 0), ("S", y0 < 0), ("E", x1 > W), ("N", y1 > H)) if cut]
        x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < min_size or y1 - y0 < min_size:
            return None
        self.count[cls] += 1
        prefix = {"wall": "W", "floor": "F", "installation": "I", "pit": "P"}[cls]
        el = {
            "id": f"{prefix}{self.count[cls]}",
            "class": cls,
            "subtype": subtype or cls,
            "phrase": phrase or cls,
            "locus": None,
            "evidence": "attested",
            "bbox": {"x": round(x0, 3), "y": round(y0, 3), "w": round(x1 - x0, 3), "h": round(y1 - y0, 3)},
            "shape": shape,
            "dims_source": "stated",
            "position": "stated",
            "truncated": trunc,
            "source_span": "synthetic",
        }
        self.elements.append(el)
        return el


def _wall(b: _AreaBuilder, horizontal: bool, fixed: float, a0: float, a1: float, t: float):
    if horizontal:
        b.add("wall", a0, fixed, a1, fixed + t, subtype="stone wall", phrase="stone wall")
    else:
        b.add("wall", fixed, a0, fixed + t, a1, subtype="stone wall", phrase="stone wall")


def _robbed(b: _AreaBuilder, horizontal: bool, fixed: float, a0: float, a1: float, t: float, p_gap: float):
    """קיר עם פערים של שוד אבנים (רחבים מפתח): 0 עד 2 פערים של 0.5 עד 2.5 מ'."""
    rng = b.rng
    cuts = [a0, a1]
    for _ in range(2):
        if rng.random() < p_gap and a1 - a0 > 3.0:
            g = rng.uniform(0.5, 2.5)
            c = rng.uniform(a0 + 0.5, a1 - 0.5 - g)
            cuts += [c, c + g]
    cuts.sort()
    for s0, s1 in zip(cuts[0::2], cuts[1::2]):
        if s1 - s0 >= 0.4:
            _wall(b, horizontal, fixed, s0, s1, t)


# ---------------------------------------------------------------- המשפחות


def _ruin(b: _AreaBuilder):
    """קווי קיר שבורים: קו של 1 עד 4 קטעים שפונה ב-90 מעלות, עם פערים, ועוד גדמים בודדים."""
    rng, W, H = b.rng, b.W, b.H
    for _ in range(rng.choice([1, 1, 2, 3])):
        t = rng.uniform(0.4, 1.2)
        x, y = rng.uniform(-1, W + 1), rng.uniform(-1, H + 1)
        horizontal = rng.random() < 0.5
        for _seg in range(rng.randint(1, 4)):
            L = rng.uniform(1.5, 8.0) * rng.choice([-1, 1])
            if horizontal:
                _robbed(b, True, y, min(x, x + L), max(x, x + L), t, p_gap=0.4)
                x += L
            else:
                _robbed(b, False, x, min(y, y + L), max(y, y + L), t, p_gap=0.4)
                y += L
            horizontal = not horizontal
    for _ in range(rng.choice([0, 0, 1, 2, 3])):  # גדמים בודדים
        t, L = rng.uniform(0.4, 1.0), rng.uniform(0.8, 2.5)
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        if rng.random() < 0.5:
            _wall(b, True, y, x, x + L, t)
        else:
            _wall(b, False, x, y, y + L, t)
    for _ in range(rng.choice([0, 1, 1, 2])):  # שרידי משטחים
        w, h = rng.uniform(1.5, min(6.0, W)), rng.uniform(1.5, min(6.0, H))
        x, y = rng.uniform(-0.5, W - w + 0.5), rng.uniform(-0.5, H - h + 0.5)
        sub, phr = rng.choice(FLOORS)
        b.add("floor", x, y, x + w, y + h, subtype=sub, phrase=phr)
    _furnish(b, 0, 0, W, H, n_inst=rng.choice([0, 0, 1, 2]), n_pit=rng.choice([0, 1, 2, 3]))


def _ring(
    b: _AreaBuilder,
    cx: float,
    cy: float,
    r: float,
    t: float,
    a0: float = 0.0,
    a1: float = 2 * math.pi,
    door: bool = True,
):
    """טבעת (או קשת a0..a1) של אבנים ריבועיות בצד t, צפופות כך שהרסטור נותן קיר רציף."""
    rng = b.rng
    n = max(6, int(math.ceil(abs(a1 - a0) * r / (0.6 * t))))
    gap = set()
    if door:
        g0 = rng.randrange(n)
        gap = {(g0 + k) % n for k in range(max(1, int(round(1.0 / (0.6 * t)))))}
    for i in range(n + (0 if a1 - a0 >= 2 * math.pi - 1e-6 else 1)):
        if i in gap:
            continue
        a = a0 + (a1 - a0) * i / n
        x, y = cx + r * math.cos(a) - t / 2, cy + r * math.sin(a) - t / 2
        b.add("wall", x, y, x + t, y + t, subtype="stone wall", phrase="curved stone wall")


def _round(b: _AreaBuilder):
    """1 עד 3 מבנים עגולים, או אולם מלבני שמסתיים באפסיס."""
    rng, W, H = b.rng, b.W, b.H
    if rng.random() < 0.35:  # אולם עם אפסיס
        t = rng.uniform(0.5, 0.9)
        w = rng.uniform(4.0, min(9.0, max(4.5, min(W, H) - 1)))
        L = rng.uniform(4.0, 10.0)
        x0, y0 = rng.uniform(-1, W - w + 1), rng.uniform(-2, H - L)
        _wall(b, False, x0, y0, y0 + L, t)
        _wall(b, False, x0 + w - t, y0, y0 + L, t)
        _robbed(b, True, y0, x0, x0 + w, t, p_gap=0.5)  # החזית, לעתים שדודה
        r = (w - t) / 2
        _ring(b, x0 + w / 2, y0 + L, r, t, 0.0, math.pi, door=False)
        if rng.random() < 0.6:
            sub, phr = rng.choice(FLOORS)
            b.add("floor", x0 + t, y0 + t, x0 + w - t, y0 + L, subtype=sub, phrase=phr)
        return
    for _ in range(rng.choice([1, 1, 2, 3])):
        t = rng.uniform(0.4, 0.8)
        r = rng.uniform(1.5, 5.0)
        cx, cy = rng.uniform(-1, W + 1), rng.uniform(-1, H + 1)
        _ring(b, cx, cy, r, t, door=rng.random() < 0.8)
        ri = r - t / 2
        if rng.random() < 0.6 and ri > 0.8:
            sub, phr = rng.choice(FLOORS)
            b.add("floor", cx - ri * 0.7, cy - ri * 0.7, cx + ri * 0.7, cy + ri * 0.7, "ellipse", sub, phr)
        if rng.random() < 0.5 and ri > 1.2:
            d = rng.uniform(0.6, 1.0)
            sub, phr = rng.choice(ROUND_INST)
            b.add("installation", cx - d / 2, cy - d / 2, cx + d / 2, cy + d / 2, "ellipse", sub, phr)
    _furnish(b, 0, 0, W, H, n_inst=0, n_pit=rng.choice([0, 1, 2]))


def _magazine(b: _AreaBuilder):
    """שורה של 2 עד 7 חדרי אחסון צרים וארוכים, או שתי שורות גב אל גב. פתח אחד בחזית של כל חדר."""
    rng, W, H = b.rng, b.W, b.H
    horizontal = rng.random() < 0.5  # ציר השורה
    t = rng.uniform(0.5, 0.9)
    n = rng.randint(2, 7)
    cw, depth = rng.uniform(1.5, 2.5), rng.uniform(3.0, 8.0)
    rows = 2 if rng.random() < 0.35 else 1
    span = n * cw + (n + 1) * t
    along = W if horizontal else H
    across = H if horizontal else W
    a0 = rng.uniform(-span / 3, max(-span / 3, along - span * 2 / 3))
    c0 = rng.uniform(-1.5, max(-1.5, across - rows * depth - (rows + 1) * t + 1.5))

    def wall_along(fixed, s0, s1, door_at=None):
        if door_at is None:
            _wall(b, horizontal, fixed, s0, s1, t)
        else:
            d = rng.uniform(0.7, 1.0)
            _wall(b, horizontal, fixed, s0, door_at, t)
            _wall(b, horizontal, fixed, door_at + d, s1, t)

    def wall_across(fixed, s0, s1):
        _wall(b, not horizontal, fixed, s0, s1, t)

    # בציר הרוחב: חזית [c0, c0+t], חדרים, קיר אחורי משותף [back, back+t], ובשורה השנייה חדרים וחזית נוספת
    back = c0 + t + depth
    fronts = [c0] if rows == 1 else [c0, back + t + depth]
    wall_along(back, a0, a0 + span)
    for front in fronts:
        lo, hi = min(front, back), max(front, back) + t  # המחיצות, מקיר לקיר
        inner = (front + t, back) if front < back else (back + t, front)
        for k in range(n + 1):
            wall_across(a0 + k * (cw + t), lo, hi)
        for k in range(n):  # החזית, פתח לכל חדר
            s0 = a0 + k * (cw + t)
            s1 = s0 + cw + 2 * t
            door = s0 + t + rng.uniform(0.1, max(0.1, cw - 1.1)) if rng.random() < 0.85 else None
            wall_along(front, s0, s1, door)
            if rng.random() < 0.5:
                sub, phr = rng.choice(FLOORS)
                if horizontal:
                    b.add("floor", s0 + t, inner[0], s1 - t, inner[1], subtype=sub, phrase=phr)
                else:
                    b.add("floor", inner[0], s0 + t, inner[1], s1 - t, subtype=sub, phrase=phr)
    _furnish(b, 0, 0, W, H, n_inst=rng.choice([0, 0, 1]), n_pit=rng.choice([0, 0, 1, 2]))


def _palimpsest(b: _AreaBuilder):
    """שתי שכבות לא קשורות: כל אחת מ-ruin, round או magazine, בעובי קיר שונה."""
    first, second = b.rng.sample(["ruin", "round", "magazine"], 2) if b.rng.random() < 0.7 else ["ruin", "ruin"]
    _BUILD[first](b)
    _BUILD[second](b)


def _open(b: _AreaBuilder):
    """שטח פתוח בלי קירות: משטחים (מלבן או אליפסה), קבוצות מתקנים, ושדה בורות בשורה או בצבר."""
    rng, W, H = b.rng, b.W, b.H
    for _ in range(rng.randint(1, 4)):
        w, h = rng.uniform(1.0, W * 0.6), rng.uniform(1.0, H * 0.6)
        x, y = rng.uniform(-1, W - w + 1), rng.uniform(-1, H - h + 1)
        sub, phr = rng.choice(FLOORS)
        b.add("floor", x, y, x + w, y + h, "ellipse" if rng.random() < 0.4 else "rect", sub, phr)
    for _ in range(rng.choice([0, 1, 1, 2, 3])):  # קבוצת מתקנים צמודה
        cx, cy = rng.uniform(1, W - 1), rng.uniform(1, H - 1)
        _furnish(
            b, max(0, cx - 1.5), max(0, cy - 1.5), min(W, cx + 1.5), min(H, cy + 1.5), n_inst=rng.randint(1, 3), n_pit=0
        )
    kind = rng.choice(["row", "cluster", "scatter"])
    n = rng.randint(0, 8)
    x, y = rng.uniform(0.5, W - 1.5), rng.uniform(0.5, H - 1.5)
    dx, dy = (rng.uniform(1.4, 2.2), 0.0) if rng.random() < 0.5 else (0.0, rng.uniform(1.4, 2.2))
    for i in range(n):
        d = rng.uniform(0.6, 1.4)
        if kind == "row":
            px, py = x + i * dx, y + i * dy
        elif kind == "cluster":
            px, py = x + rng.gauss(0, 1.2), y + rng.gauss(0, 1.2)
        else:
            px, py = rng.uniform(0, W - d), rng.uniform(0, H - d)
        if (
            0 <= px
            and px + d <= W
            and 0 <= py
            and py + d <= H
            and not b.overlaps(px, py, px + d, py + d, ("installation", "pit"))
        ):
            sub, phr = rng.choice(PITS)
            b.add("pit", px, py, px + d, py + d, "ellipse", sub, phr)


_BUILD = {"ruin": _ruin, "round": _round, "magazine": _magazine, "palimpsest": _palimpsest, "open": _open}


def generate_diverse(seed: int, max_tries: int = 50) -> dict:
    """פריסה מגוונת אחת, תקינה לפי המאמת. דטרמיניסטית לפי seed."""
    rng = random.Random(_OFFSET + seed)
    for _ in range(max_tries):
        fam = rng.choices(FAMILIES, weights=FAMILY_P)[0]
        W, H = round(rng.uniform(6.0, 16.0) * 2) / 2, round(rng.uniform(6.0, 16.0) * 2) / 2
        b = _AreaBuilder(W, H, rng)
        _BUILD[fam](b)
        if not b.elements:
            continue
        layout = {
            "schema_version": "1.1",
            "source": {
                "id": f"diverse_{seed:05d}",
                "language": "en",
                "period": "synthetic, no typology",
                "context": f"diverse:{fam}",
            },
            "area": {"label": "synthetic", "width_m": W, "height_m": H, "dims_source": "stated"},
            "elements": b.elements,
            "relations": [],
            "unmapped_mentions": [],
        }
        if not errors_only(validate(layout)):
            return layout
    raise RuntimeError(f"לא נוצרה פריסה מגוונת תקינה עבור seed={seed}")

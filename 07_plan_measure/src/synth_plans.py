"""תוכניות חפירה סינתטיות, עם אמת ידועה, לפיתוח ולבדיקה של אלגוריתם קריאת התוכניות.

אסור לנו להסתכל על התוכניות האמיתיות בשיחה עם מודל חיצוני, ולכן האלגוריתם מפותח ונבדק
על תוכניות שמחקות את סגנון הציור הנפוץ בדו"חות חפירה:
  - קירות מאבנים מצוירות אחת-אחת: קו מתאר בלבד, מילוי אפור או מילוי שחור,
    או קיר שמצויר רק כשני קווים מקבילים;
  - רצפות בקווקוו אלכסוני או בנקודות, ומתקנים ובורות בקו דק;
  - טקסט: מספרי לוקוסים (L105, W12) וגבהים (+12.34);
  - רשת ריבועים, גבול חפירה מקווקו, סרגל קנה מידה עם מקטעים לסירוגין, וחץ צפון;
  - הקטנה, טשטוש ודחיסת JPEG.

המבנה עצמו נלקח ממחולל הפריסות של 06_layout_prior, ולכן האמת היא פריסה במטרים
ומסכת קירות בפיקסלים.
"""

from __future__ import annotations

import io
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "06_layout_prior" / "src"))
from prior_types import TYPES, generate_any  # noqa: E402

STYLES = ["outline", "gray", "solid", "double_line"]
# סגנונות שנוספו אחרי הבקרה האנושית של 14 התוכניות האמיתיות, כדי לשחזר את דפוסי הכשל שנמצאו:
#   light_gray   - קירות במילוי אפור בהיר (בהיר מסף הבינאריזציה);
#   loose_stones - אבנים בקו מתאר עם רווחים גדולים ביניהן.
QA_STYLES = ["light_gray", "loose_stones"]
ALL_STYLES = STYLES + QA_STYLES
# סבב בקרה שני: "אין התאמה בין רציפות האבנים להגדרת קיר", בכמעט כל התוכניות. מדידה מספרית על התוכניות
# האמיתיות (ink_profile) הראתה שבהן פי שניים דיו בקווים פתוחים בגודל אבן מאשר בסינתטיות. שני סגנונות:
#   open_stones - אבנים שקו המתאר שלהן לא נסגר (צלע חסרה או קצרה), ולכן אינן "תא סגור";
#   two_face    - קיר בשתי פנים של אבנים, עם ליבה ריקה (או כמה אבנים קטנות) ביניהן.
QA2_STYLES = ["open_stones", "two_face"]
ALL_STYLES2 = ALL_STYLES + QA2_STYLES
# הסגנון שהמודל המקומי אמור לזהות לכל סגנון סינתטי (רשימת הקטגוריות של read_plan_vlm)
VLM_STYLE = {
    "outline": "stone_by_stone_outline",
    "gray": "stone_by_stone_filled",
    "solid": "solid_fill",
    "double_line": "two_parallel_lines",
    "light_gray": "solid_fill",
    "loose_stones": "stone_by_stone_outline",
    "open_stones": "stone_by_stone_outline",
    "two_face": "stone_by_stone_outline",
}
_FONT_PATHS = ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def _font(size: int):
    for p in _FONT_PATHS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


@dataclass
class SynthPlan:
    image: Image.Image  # גווני אפור
    wall_mask: np.ndarray  # bool, באותו גודל כמו התמונה
    px_per_m: float  # קנה המידה האמיתי בתמונה הסופית
    bar_px: tuple  # (x0, x1, y) של הסרגל בתמונה הסופית
    bar_m: float  # אורך הסרגל במטרים
    layout: dict  # הפריסה במטרים (y צפונה)
    style: str
    meta: dict = field(default_factory=dict)


def _stone_poly(rng, x0, y0, x1, y1):
    """אבן: מלבן עם פינות קטומות באקראי, כדי שהקיר לא ייראה כמו רשת."""
    c = min(x1 - x0, y1 - y0) * 0.35
    cut = lambda: rng.random() < 0.5
    j = lambda: rng.uniform(-0.8, 0.8)
    r = lambda: rng.uniform(0.2, 1.0) * c
    pts = []
    pts += [(x0, y0 + r()), (x0 + r(), y0)] if cut() else [(x0 + j(), y0 + j())]
    pts += [(x1 - r(), y0), (x1, y0 + r())] if cut() else [(x1 + j(), y0 + j())]
    pts += [(x1, y1 - r()), (x1 - r(), y1)] if cut() else [(x1 + j(), y1 + j())]
    pts += [(x0 + r(), y1), (x0, y1 - r())] if cut() else [(x0 + j(), y1 + j())]
    return pts


def _draw_stone_wall(d, rng, rect, s, style, lw):
    x0, y0, x1, y1 = rect
    horiz = (x1 - x0) >= (y1 - y0)
    L0, L1, T0, T1 = (x0, x1, y0, y1) if horiz else (y0, y1, x0, x1)
    opn = style == "open_stones"
    two_face = style == "two_face" or (opn and rng.random() < 0.5)
    loose = style in ("loose_stones", "open_stones", "two_face")
    stone = rng.uniform(0.35, 0.6 if style == "loose_stones" else 0.45) * s
    gap = max(
        1.0, (rng.uniform(0.04, 0.09) if style == "loose_stones" else rng.uniform(0.02, 0.08) if loose else 0.03) * s
    )
    fill = {
        "outline": 255,
        "loose_stones": 255,
        "open_stones": 255,
        "two_face": 255,
        "gray": rng.randint(150, 205),
        "solid": 0,
    }[style]
    if two_face:
        # שתי פנים: שורה של אבנים לאורך כל צלע ארוכה, וליבה ריקה ביניהן (24%-44% מהעובי)
        T = T1 - T0
        fd = T * rng.uniform(0.28, 0.38)
        rows_tt = [(T0, T0 + fd), (T1 - fd, T1)]
        stone = rng.uniform(0.25, 0.5) * s
    else:
        rows = max(1, round((T1 - T0) / stone))
        rows_tt = [(T0 + (T1 - T0) * r / rows, T0 + (T1 - T0) * (r + 1) / rows) for r in range(rows)]
    for r, (t0, t1) in enumerate(rows_tt):
        a = L0 + rng.uniform(0, 0.5) * stone * (r % 2)
        if a > L0:  # חצי אבן בתחילת השורה
            _stone(d, rng, (L0, a), (t0, t1), horiz, gap, fill, lw, opn)
        while a < L1 - 1:
            b = min(L1, a + rng.uniform(0.8, 1.7) * stone)
            if not (loose and rng.random() < 0.08):  # אבן חסרה
                _stone(d, rng, (a, b), (t0, t1), horiz, gap, fill, lw, opn)
            a = b
    if two_face and rng.random() < 0.5:
        # כמה אבנים קטנות בליבה
        c0, c1 = rows_tt[0][1], rows_tt[1][0]
        for _ in range(int((L1 - L0) / (0.5 * s))):
            a = rng.uniform(L0, L1 - 0.1 * s)
            sz = rng.uniform(0.07, 0.14) * s
            tt0 = rng.uniform(c0, max(c0, c1 - sz))
            _stone(d, rng, (a, a + sz), (tt0, min(c1, tt0 + sz)), horiz, 0.5, fill, lw, opn)


def _stone(d, rng, seg, tt, horiz, gap, fill, lw, open_outline=False):
    (a, b), (t0, t1) = seg, tt
    if b - a < 2 * gap + 1:
        return
    if horiz:
        poly = _stone_poly(rng, a + gap, t0 + gap, b - gap, t1 - gap)
    else:
        poly = _stone_poly(rng, t0 + gap, a + gap, t1 - gap, b - gap)
    if not open_outline:
        d.polygon(poly, fill=fill, outline=0, width=lw)
        return
    # קו מתאר פתוח: כל צלע נקטעת באקראי, ולפחות צלע אחת חסרה או קצרה, כך שהאבן אינה תא סגור
    k = len(poly)
    broken = {rng.randrange(k)}
    for i in range(k):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % k]
        if i in broken or rng.random() < 0.25:
            t = rng.uniform(0.0, 0.5)  # מהצלע נשאר רק קטע, או כלום
            if t < 0.15:
                continue
            bx, by = ax + (bx - ax) * t, ay + (by - ay) * t
        d.line([(ax, ay), (bx, by)], fill=0, width=lw)


def _bedrock(d, rng, W, H, margin, s):
    """סלע טבעי: קו לא סדיר עם קווקוו קצר בניצב לו בצד אחד. מסיח: הרבה קווים פתוחים בגודל אבן, ואינו קיר."""
    x, y = rng.uniform(margin, W - margin), rng.uniform(margin, H - margin - 60)
    ang = rng.uniform(0, 2 * math.pi)
    L = rng.uniform(2, 5) * s
    step = rng.uniform(0.08, 0.15) * s
    tick = rng.uniform(0.1, 0.25) * s
    side = rng.choice([-1, 1])
    pts = [(x, y)]
    for _ in range(int(L / step)):
        ang += rng.uniform(-0.35, 0.35)
        x, y = x + step * math.cos(ang), y + step * math.sin(ang)
        pts.append((x, y))
        nx, ny = -math.sin(ang) * side, math.cos(ang) * side
        tl = tick * rng.uniform(0.6, 1.0)
        d.line([(x, y), (x + nx * tl, y + ny * tl)], fill=0, width=1)
    d.line(pts, fill=0, width=1)


def _hatch(d, rect, spacing, color):
    x0, y0, x1, y1 = rect
    for k in np.arange(-(y1 - y0), (x1 - x0), spacing):
        # קטע אלכסוני שנחתך לגבולות המלבן
        pa = (x0 + k, y0)
        pb = (x0 + k + (y1 - y0), y1)
        (ax, ay), (bx, by) = pa, pb
        if ax < x0:
            ay += x0 - ax
            ax = x0
        if bx > x1:
            by -= bx - x1
            bx = x1
        if ax < bx:
            d.line([(ax, ay), (bx, by)], fill=color, width=1)


def _dashed_rect(d, rect, dash, color, lw=1):
    x0, y0, x1, y1 = rect
    for (ax, ay), (bx, by) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        n = max(1, int(math.hypot(bx - ax, by - ay) / dash))
        for i in range(0, n, 2):
            t0, t1 = i / n, min(1, (i + 1) / n)
            d.line(
                [(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
                fill=color,
                width=lw,
            )


def _mosaic(d, rect, s, rng):
    """פסיפס: רשת צפופה של אבנים קטנות (טסרות) בקו דק, על חלק מרצפה."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    ax0, ay0 = x0 + rng.uniform(0, 0.3) * w, y0 + rng.uniform(0, 0.3) * h
    ax1, ay1 = ax0 + rng.uniform(0.5, 0.7) * w, ay0 + rng.uniform(0.5, 0.7) * h
    step = max(3.0, rng.uniform(0.07, 0.12) * s)
    y = ay0
    while y < ay1:
        x = ax0 + (rng.uniform(0, step) if rng.random() < 0.5 else 0)
        while x < ax1:
            d.rectangle((x, y, x + step * 0.8, y + step * 0.8), outline=0, width=1)
            x += step
        y += step


def _aside(img, xy, text, font, turn):
    """כותב מילה ברבע סיבוב, כמו מספר שכתוב לאורך קיר, סביב הנקודה xy. turn: 90 (נקרא מלמטה למעלה) או 270.
    מחזיר את התיבה שלה."""
    b = font.getbbox(text)
    t = Image.new("L", (int(b[2] - b[0]) + 4, int(b[3] - b[1]) + 4), 255)
    ImageDraw.Draw(t).text((2 - b[0], 2 - b[1]), text, fill=0, font=font)
    t = t.rotate(turn, expand=True)
    x, y = round(xy[0] - t.width / 2), round(xy[1] - t.height / 2)
    img.paste(t, (x, y))
    return [x + 2, y + 2, x + t.width - 2, y + t.height - 2]


def _serial(elements, seed):
    """מספרים כמו בחפירה אמיתית: הקירות עוקבים והלוקוסים עוקבים, עם דילוגים על מה שלא נמצא בתוכנית."""
    r = random.Random(f"serial {seed}")
    for letter, first in (("W", (10, 30, 100, 300, 500)), ("L", (100, 200, 400, 700))):
        E = [e for e in elements if e["locus"][0] == letter]
        r.shuffle(E)
        n = r.choice(first) + r.randint(0, 9)
        for e in E:
            e["locus"] = letter + str(n)
            n += r.randint(1, 3)


def make_plan(
    seed: int,
    style: str | None = None,
    kind: str | None = None,
    realism: bool | int = False,
    along: bool = False,
    serial: bool = False,
) -> SynthPlan:
    """realism=True (רמה 1) מוסיף את מה שהבקרה האנושית לימדה: פסיפס על רצפה, קירות בשני קווים עם קצוות
    פתוחים, ותוויות לוקוס שקשורות לאלמנטים (W ליד קיר, L במרכז רצפה), עם המיקום שלהן ב-meta.
    realism=2 מוסיף את מה שלימד סבב הבקרה השני: בחצי מהתוכניות כל הציור מסובב בזווית (קירות אלכסוניים),
    בחצי יש סלע טבעי עם קווקוו (מסיח של קווים פתוחים), ורק כ-80% מהטקסט נקרא ונמחק לפני המסכה
    (meta["text_boxes_read"]), כמו בקריאה האמיתית. meta["wall_ids"]: מספר הקיר בכל פיקסל, למדידת רציפות.
    along: המספר של קיר שעומד לאורך התמונה כתוב לאורכו, ברבע סיבוב (label["turn"]).
    serial: מספרים עוקבים, כמו בחפירה אמיתית, ולא מספרים אקראיים."""
    level = int(realism)
    rng = random.Random(seed)
    style = style or rng.choice(STYLES)
    kind = kind or rng.choice(TYPES)
    layout = generate_any(kind, seed)
    if realism:
        used = set()
        for e in layout["elements"]:
            n = rng.randint(10, 999)
            while n in used:
                n = rng.randint(10, 999)
            used.add(n)
            e["locus"] = ("W" if e["class"] == "wall" else "L") + str(n)
        if serial:
            _serial(layout["elements"], seed)
    W_m, H_m = layout["area"]["width_m"], layout["area"]["height_m"]
    s = rng.uniform(30, 90)  # פיקסלים למטר, לפני הקטנה
    margin = int(rng.uniform(60, 120))
    W, H = int(W_m * s) + 2 * margin, int(H_m * s) + 2 * margin + 60
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    gt = Image.new("1", (W, H), 0)
    dg = ImageDraw.Draw(gt)
    lw = rng.choice([1, 1, 2])

    def px(b):  # bbox במטרים (y צפונה) -> מלבן בפיקסלים
        return (
            margin + b["x"] * s,
            margin + (H_m - b["y"] - b["h"]) * s,
            margin + (b["x"] + b["w"]) * s,
            margin + (H_m - b["y"]) * s,
        )

    # רשת וגבול חפירה, מתחת לכל השאר
    has_grid = rng.random() < 0.5
    if has_grid:
        step = 5 * s
        col = rng.choice([0, 150])
        for gx in np.arange(margin, W - margin + 1, step):
            d.line([(gx, margin * 0.6), (gx, H - margin * 0.6 - 60)], fill=col, width=1)
        for gy in np.arange(margin, H - margin - 60 + 1, step):
            d.line([(margin * 0.6, gy), (W - margin * 0.6, gy)], fill=col, width=1)
    if rng.random() < 0.6:
        _dashed_rect(d, (margin - 0.3 * s, margin - 0.3 * s, W - margin + 0.3 * s, H - margin - 60 + 0.3 * s), 8, 0)

    els = layout["elements"]
    floors = [e for e in els if e["class"] == "floor"]
    mosaic_floor = rng.choice(floors) if realism and floors and rng.random() < 0.5 else None
    for e in els:
        r = px(e["bbox"])
        if e is mosaic_floor:
            _mosaic(d, r, s, rng)
            continue
        if e["class"] == "floor":
            k = rng.random()
            if k < 0.4:
                _hatch(d, r, rng.uniform(6, 11), rng.choice([0, 120]))
            elif k < 0.6:
                for _ in range(int((r[2] - r[0]) * (r[3] - r[1]) / 120)):
                    x, y = rng.uniform(r[0], r[2]), rng.uniform(r[1], r[3])
                    d.point((x, y), fill=0)
    if level >= 2 and rng.random() < 0.5:
        for _ in range(rng.randint(1, 3)):
            _bedrock(d, rng, W, H, margin, s)
    wid = Image.new("I", (W, H), 0)  # מספר הקיר (1..n) בכל פיקסל, למדידת רציפות לכל קיר
    dwid = ImageDraw.Draw(wid)
    oth = Image.new("1", (W, H), 0)  # מתקנים ובורות: לא קיר, אבל גם לא "לכלוך" (למדד הניקיון)
    doth = ImageDraw.Draw(oth)
    for e in els:
        r = px(e["bbox"])
        if e["class"] == "wall":
            dg.rectangle(r, fill=1)
            dwid.rectangle(r, fill=els.index(e) + 1)
            if style == "double_line" and realism and rng.random() < 0.6:
                # שני קווים לאורך הצלעות הארוכות בלבד: הקצוות פתוחים
                x0, y0, x1, y1 = r
                if (x1 - x0) >= (y1 - y0):
                    d.line([(x0, y0), (x1, y0)], fill=0, width=lw)
                    d.line([(x0, y1), (x1, y1)], fill=0, width=lw)
                else:
                    d.line([(x0, y0), (x0, y1)], fill=0, width=lw)
                    d.line([(x1, y0), (x1, y1)], fill=0, width=lw)
            elif style == "double_line":
                d.rectangle(r, fill=rng.choice([255, 255, 200]), outline=0, width=lw)
            elif style == "light_gray":
                d.rectangle(r, fill=rng.randint(200, 232), outline=0 if rng.random() < 0.5 else None, width=1)
            else:
                _draw_stone_wall(d, rng, r, s, style, lw)
    for e in els:
        r = px(e["bbox"])
        if e["class"] in ("installation", "pit"):
            if e["shape"] == "ellipse":
                d.ellipse(r, outline=0, width=lw)
                doth.ellipse(r, fill=1)
            else:
                d.rectangle(r, outline=0, width=lw)
                doth.rectangle(r, fill=1)

    tr = lambda x, y: (x, y)
    angle = 0.0
    if level >= 2 and rng.random() < 0.5:
        # כל הציור מסובב (קירות אלכסוניים לצירי התמונה). טקסט, סרגל וחץ צפון נוספים אחרי הסיבוב, ישרים.
        angle = rng.choice([-1, 1]) * rng.uniform(8, 35)
        W0, H0 = W, H
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=255)
        gt = gt.rotate(angle, resample=Image.NEAREST, expand=True, fillcolor=0)
        wid = wid.rotate(angle, resample=Image.NEAREST, expand=True, fillcolor=0)
        oth = oth.rotate(angle, resample=Image.NEAREST, expand=True, fillcolor=0)
        W, H = img.size
        c, sn = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        tr = lambda x, y: (W / 2 + (x - W0 / 2) * c + (y - H0 / 2) * sn, H / 2 - (x - W0 / 2) * sn + (y - H0 / 2) * c)
        d = ImageDraw.Draw(img)

    # טקסט: לוקוסים וגבהים
    f = _font(rng.randint(10, 16))
    labels = []
    if realism:
        for e in els:
            if e["class"] not in ("wall", "floor", "installation"):
                continue
            x0, y0, x1, y1 = px(e["bbox"])
            tb = d.textbbox((0, 0), e["locus"], font=f)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            aside = along and e["class"] == "wall" and (x1 - x0) < (y1 - y0)
            tw, th = (th, tw) if aside else (tw, th)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if e["class"] == "wall":  # ליד הקיר, בצד אקראי של הצלע הארוכה
                off = 0.25 * s
                if (x1 - x0) >= (y1 - y0):
                    cy = (y0 - off - th / 2) if rng.random() < 0.5 else (y1 + off + th / 2)
                else:
                    cx = (x0 - off - tw / 2) if rng.random() < 0.5 else (x1 + off + tw / 2)
            cx, cy = tr(cx, cy)
            if aside:
                turn = rng.choice([90, 270])
                labels.append(
                    {"text": e["locus"], "id": e["id"], "box": _aside(img, (cx, cy), e["locus"], f, turn), "turn": turn}
                )
                continue
            tx, ty = cx - tw / 2 - tb[0], cy - th / 2 - tb[1]
            d.rectangle((tx + tb[0] - 2, ty + tb[1] - 2, tx + tb[2] + 2, ty + tb[3] + 2), fill=255)
            d.text((tx, ty), e["locus"], fill=0, font=f)
            labels.append({"text": e["locus"], "id": e["id"], "box": [tx + tb[0], ty + tb[1], tx + tb[2], ty + tb[3]]})
    text_boxes = [lb["box"][:] for lb in labels]
    extras = []  # טקסט נוסף שלא שייך לאלמנט (לוקוסים וגבהים במקום אקראי), לקריאת תוויות בגרסה 5
    for _ in range(rng.randint(8, 22) // (2 if realism else 1)):
        lab = rng.choice(
            [
                f"L{rng.randint(100, 999)}",
                f"W{rng.randint(10, 999)}",
                f"+{rng.uniform(1, 400):.2f}",
                f"-{rng.uniform(0, 3):.2f}",
            ]
        )
        x, y = rng.uniform(margin * 0.5, W - margin), rng.uniform(margin * 0.5, H - margin - 40)
        d.text((x, y), lab, fill=0, font=f)
        tb = d.textbbox((x, y), lab, font=f)
        text_boxes.append(list(tb))
        extras.append({"text": lab, "box": list(tb)})

    # סרגל קנה מידה
    bar_m = next(m for m in [1, 2, 5, 10, 20] if m * s >= 70) if any(m * s >= 70 for m in [1, 2, 5, 10, 20]) else 1
    if bar_m * s > 0.6 * W:
        bar_m = 1
    nseg = rng.choice([2, 4, 5]) if bar_m in (1, 2, 5, 10, 20) else 2
    bx0 = rng.choice([margin * 0.6, W - margin * 0.6 - bar_m * s])
    by = H - 45
    bh = rng.randint(4, 8)
    for i in range(nseg):
        a, b = bx0 + bar_m * s * i / nseg, bx0 + bar_m * s * (i + 1) / nseg
        d.rectangle((a, by, b, by + bh), fill=0 if i % 2 == 0 else 255, outline=0, width=1)
    d.text((bx0 - 3, by + bh + 3), "0", fill=0, font=f)
    d.text((bx0 + bar_m * s - 6, by + bh + 3), f"{bar_m} m", fill=0, font=f)

    # חץ צפון
    ax, ay = W - margin * 0.6, margin * 0.5
    d.line([(ax, ay + 40), (ax, ay)], fill=0, width=2)
    d.polygon([(ax, ay - 6), (ax - 6, ay + 8), (ax + 6, ay + 8)], fill=0)
    d.text((ax - 4, ay + 44), "N", fill=0, font=f)

    # הידרדרות: הקטנה, טשטוש, JPEG
    scale = rng.uniform(0.55, 1.0)
    if max(W, H) * scale > 1800:
        scale = 1800 / max(W, H)
    nw, nh = max(64, int(W * scale)), max(64, int(H * scale))
    img = img.resize((nw, nh), Image.LANCZOS)
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(60, 92))
    img = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    mask = np.asarray(gt.resize((nw, nh), Image.NEAREST), dtype=bool)
    wall_ids = np.asarray(wid.resize((nw, nh), Image.NEAREST), dtype=np.int32)
    other_mask = np.asarray(oth.resize((nw, nh), Image.NEAREST), dtype=bool)
    k = nw / W
    for lb in labels + extras:
        lb["box"] = [round(v * k, 1) for v in lb["box"]]
    text_boxes = [[round(v * k, 1) for v in b] for b in text_boxes]
    meta = {
        "kind": kind,
        "seed": seed,
        "scale_down": k,
        "lw": lw,
        "labels": labels,
        "extra_texts": extras,
        "text_boxes": text_boxes,
        "mosaic": mosaic_floor is not None,
        "wall_ids": wall_ids,
        "angle": angle,
        "grid": has_grid,
        "other_mask": other_mask,
    }
    if level >= 2:  # כמו בקריאה האמיתית: חלק מהטקסט לא נקרא, ולכן לא נמחק לפני המסכה
        meta["text_boxes_read"] = [b for b in text_boxes if rng.random() < 0.8]
    return SynthPlan(
        img,
        mask,
        s * k,
        (bx0 * k, (bx0 + bar_m * s) * k, (by + bh / 2) * k * nh / nh),
        float(bar_m),
        layout,
        style,
        meta,
    )


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    out.mkdir(parents=True, exist_ok=True)
    for i, st in enumerate(STYLES):
        p = make_plan(100 + i, style=st)
        p.image.save(out / f"synth_{st}.png")
        Image.fromarray((p.wall_mask * 255).astype(np.uint8)).save(out / f"synth_{st}_gt.png")
        print(st, p.image.size, f"{p.px_per_m:.1f} px/m", "bar", p.bar_m, "m")

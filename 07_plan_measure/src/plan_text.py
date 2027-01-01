"""מציאת תוויות הטקסט בתוכנית וקריאתן: איפה כתוב W12, ואיפה L105.

הרעיון הגיע מהבקרה האנושית: "כדאי להתחשב בקשר בין הקווים לבין W או L סמוכים".
החלוקה בין האלגוריתם למודל נשארת כמו בשאר הצנרת:
  - אלגוריתם קלאסי מוצא קופסאות שנראות כמו מילה: רכיבים קשירים בגודל של אות, באותה שורה;
  - המודל המקומי רק קורא את מה שכתוב בכל קופסה. הוא מקבל דף של חיתוכים ממוספרים,
    ומחזיר לכל שורה את הטקסט, או מחרוזת ריקה כשאין בה טקסט.
התוצאה: רשימה של (טקסט, קופסה בפיקסלים). מכאן אפשר להתאים אלמנט בפריסה לתווית שלו בתוכנית.
"""

from __future__ import annotations

import base64
import io
import json
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from plan_cv import binarize, otsu
from read_plan_vlm import answer

LOCUS_RE = re.compile(r"^(?:([WLwl])\s*\.?\s*)?(\d{2,5})$")


# ---------------------------------------------------------------- מציאת קופסאות
def find_text_boxes(
    g: np.ndarray, hmin: int = 5, hmax: int = 45, max_boxes: int = 240, ink: np.ndarray | None = None
) -> list[tuple[int, int, int, int]]:
    """קופסאות (x0, y0, x1, y1) של מילים קצרות: שתי אותיות ומעלה, באותו גובה ובאותה שורה. ink: מה נחשב דיו,
    כשזה לא לפי binarize."""
    ink = binarize(g) if ink is None else ink
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    chars = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (hmin <= h <= hmax) or w > 6 * h:
            continue
        dens = (lab[sl] == i).sum() / (h * w)
        # אבן מלאה או כתם צפופים מדי. טקסט זעיר ומטושטש מתמזג לכתם צפוף, ולכן מתירים בו יותר
        if not (0.08 <= dens <= (0.97 if h <= 8 else 0.8)):
            continue
        chars.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    if not chars:
        return []
    chars.sort()
    parent = list(range(len(chars)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(chars)):
        x0, y0, x1, y1 = chars[a]
        ha, ca = y1 - y0, (y0 + y1) / 2
        for b in range(a + 1, len(chars)):
            u0, v0, u1, v1 = chars[b]
            if u0 - x1 > 0.8 * max(ha, v1 - v0):
                break
            hb, cb = v1 - v0, (v0 + v1) / 2
            hm = max(ha, hb)
            if abs(ca - cb) < 0.35 * hm and min(ha, hb) > 0.5 * hm and u0 - x1 > -0.3 * hm:
                parent[find(a)] = find(b)
    groups: dict[int, list] = {}
    for i, c in enumerate(chars):
        groups.setdefault(find(i), []).append(c)
    boxes = []
    for cs in groups.values():
        x0 = min(c[0] for c in cs)
        y0 = min(c[1] for c in cs)
        x1 = max(c[2] for c in cs)
        y1 = max(c[3] for c in cs)
        h, w = y1 - y0, x1 - x0
        if len(cs) >= 2 or w >= 1.5 * h:
            if len(cs) <= 9 and w >= 1.2 * h:
                hs = [c[3] - c[1] for c in cs]
                score = -np.std(hs) / max(1, np.mean(hs)) - abs(len(cs) - 4) * 0.05
                boxes.append((score, (int(x0), int(y0), int(x1), int(y1))))
    boxes.sort(key=lambda b: -b[0])
    return [b for _, b in boxes[:max_boxes]]


# ---------------------------------------------------------------- קריאה במודל המקומי
def wider(b) -> tuple[int, int, int, int]:
    """מה שנחתך מהתמונה סביב קופסה: הכיתוב ועוד שוליים."""
    pad = max(2, int(0.35 * (b[3] - b[1])))
    return max(0, b[0] - pad), max(0, b[1] - pad), b[2] + pad, b[3] + pad


def _sheet(g: np.ndarray, boxes: list, row_h: int = 44) -> Image.Image:
    font = ImageFont.load_default()
    crops = []
    for b in boxes:
        x0, y0, x1, y1 = wider(b)
        c = Image.fromarray(g[y0:y1, x0:x1])
        k = (row_h - 8) / max(1, c.size[1])
        crops.append(c.resize((max(8, int(c.size[0] * k)), row_h - 8), Image.LANCZOS))
    W = 70 + max(c.size[0] for c in crops) + 10
    sheet = Image.new("L", (W, row_h * len(crops)), 255)
    d = ImageDraw.Draw(sheet)
    for i, c in enumerate(crops):
        y = i * row_h
        d.rectangle((2, y + 4, 52, y + row_h - 4), fill=60)
        d.text((10, y + row_h // 2 - 6), f"{i + 1}", fill=255, font=font)
        sheet.paste(c, (64, y + 4))
        d.line((0, y + row_h - 1, W, y + row_h - 1), fill=200)
    return sheet


_SCHEMA = {
    "type": "object",
    "properties": {
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"row": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["row", "text"],
            },
        }
    },
    "required": ["rows"],
}
_PROMPT = (
    "Each row of this image has a white number on a dark box (the row number), then a small crop cut from a drawing. "
    "Transcribe exactly the characters in each crop, ignoring the row number. Typical crops: L105, W12, 1203, +12.34. "
    "If a crop has no readable text (stones, lines, hatching), give an empty string. Return one entry per row."
)
_FEW = _PROMPT.split("If a crop")[0] + (
    "Most crops here show only stones, lines or hatching: leave those rows out of the answer. Return an entry only for "
    "a row whose crop has readable letters or digits. If no row has any, return an empty list."
)


def answered(text: str) -> list[dict]:
    """שורות התשובה של המודל. כשהתשובה נחתכה באמצע, השורות השלמות נשארות."""
    try:
        return json.loads(text).get("rows", [])
    except json.JSONDecodeError:
        return [
            json.loads(m) for m in re.findall(r'\{\s*"row"\s*:\s*\d+\s*,\s*"text"\s*:\s*"(?:[^"\\]|\\.)*"\s*\}', text)
        ]


def read_boxes(
    g: np.ndarray, boxes: list, model: str = "gemma4:26b", per_sheet: int = 12, few: bool = False
) -> list[str]:
    """מה כתוב בכל קופסה, או מחרוזת ריקה. few: כמעט כולן אבנים, ולכן המודל עונה רק על מה שיש בו כיתוב."""
    return [t for k in range(0, len(boxes), per_sheet) for t in _rows(g, boxes[k : k + per_sheet], model, few)]


def _rows(g: np.ndarray, boxes: list, model: str, few: bool) -> list[str]:
    """גיליון אחד. לפעמים המודל נתקע ולא עונה עליו. אז הגיליון נחלק לשניים, וקופסה שהוא נתקע עליה לבדה נשארת
    ריקה."""
    buf = io.BytesIO()
    _sheet(g, boxes).save(buf, "PNG")
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": _SCHEMA,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024, "use_mmap": True},
        "messages": [
            {
                "role": "user",
                "content": _FEW if few else _PROMPT,
                "images": [base64.b64encode(buf.getvalue()).decode()],
            }
        ],
    }
    text, half = answer(body), len(boxes) // 2
    if text is None and half:
        return _rows(g, boxes[:half], model, few) + _rows(g, boxes[half:], model, few)
    out = [""] * len(boxes)
    for row in answered(text or ""):
        i = row.get("row", 0) - 1
        if 0 <= i < len(boxes):
            out[i] = str(row.get("text", "")).strip()
    return out


def parse_locus(text: str) -> tuple[str | None, str] | None:
    """('W', '12') / ('L', '105') / (None, '1203'); None אם זה לא מספר לוקוס (גובה, מילה, ריק)."""
    t = re.sub(r"\s+", "", text or "")
    m = LOCUS_RE.match(t)
    if not m:
        return None
    return (m.group(1).upper() if m.group(1) else None, m.group(2))


def inside(a, b) -> float:
    """איזה חלק של הקופסה a נמצא בתוך b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w * h / ((a[2] - a[0]) * (a[3] - a[1])) if w > 0 and h > 0 else 0.0


def closer(g: np.ndarray, boxes: list) -> list[tuple[int, int, int, int]]:
    """חיפוש שני, לכיתוב קטן: בתמונה מוגדלת פי 2 ובסף בהיר יותר. בסף הרגיל ספרה קטנה נשברת לשני חלקים נמוכים
    מדי, ו-L749 נחתך ל-L7. מחזיר רק קופסאות שאין כמותן ב-boxes."""
    u = np.asarray(Image.fromarray(g).resize((2 * g.shape[1], 2 * g.shape[0]), Image.LANCZOS))
    ink = u < max(min((otsu(u) + 255) / 2, 225), int(u.min()) + 1)
    B = [(x0 // 2, y0 // 2, (x1 + 1) // 2, (y1 + 1) // 2) for x0, y0, x1, y1 in find_text_boxes(u, 7, 90, ink=ink)]
    return [b for b in B if not any(inside(b, q) >= 0.85 and inside(q, b) >= 0.8 for q in boxes)]


def found(boxes: list, texts: list, loose: bool = False) -> list[dict]:
    """המספרים שבקופסאות שנקראו: [{kind, num, box}]. loose: גם מספר עם אות שנקרא יחד עם קו שלידו, כמו '-W37'."""
    tidy = lambda t: re.sub(r"^\W+(?=[WL])|(?<=\d)\W+$", "", t or "") if loose and re.search("[WL]", t or "") else t
    L = [(parse_locus(tidy(t)), b) for b, t in zip(boxes, texts)]
    return [dict(kind=p[0], num=p[1], box=[int(v) for v in b]) for p, b in L if p]


def single(L: list[dict]) -> list[dict]:
    """כששתי קריאות נמצאות באותו מקום נשאר המספר הארוך, כי הקצר נחתך ממנו. לאותו מספר מספיקה חפיפה קטנה."""
    size = lambda l: (l["box"][2] - l["box"][0]) * (l["box"][3] - l["box"][1])
    over = lambda l, k: max(inside(l["box"], k["box"]), inside(k["box"], l["box"]))
    o = []
    for l in sorted(L, key=lambda l: (-len(l["num"]) - bool(l["kind"]), size(l))):
        if not any(over(l, k) > (0.05 if l["num"] in k["num"] else 0.5) for k in o):
            o.append(l)
    return o


def once(L: list[dict]) -> list[dict]:
    """כל מספר פעם אחת. החיתוך של שורת אבנים כולל לפעמים גם מספר שכתוב לידה, או רק את סופו: '10' ליד L710. מספר
    שנקרא בשתי קופסאות שכנות נמצא בשני החיתוכים, ולכן המקום שלו הוא החלק המשותף שלהם. מספר שכתוב על התוכנית
    בשני מקומות רחוקים נשאר בשניהם."""
    size = lambda l: (l["box"][2] - l["box"][0]) * (l["box"][3] - l["box"][1])
    part = lambda l, k: k["kind"] and not l["kind"] and (k["num"].startswith(l["num"]) or k["num"].endswith(l["num"]))
    o = {}
    for i, l in sorted(enumerate(L), key=lambda p: (not p[1]["kind"], size(p[1]))):
        for k in o.values():
            same = (k["kind"], k["num"]) == (l["kind"], l["num"])
            if (same or part(l, k)) and inside(k["box"], wider(l["box"])) > 0:
                if same:
                    a, b = wider(k["box"]), wider(l["box"])
                    k["box"] = [*map(max, a[:2], b[:2]), *map(min, a[2:], b[2:])]
                break
        else:
            o[i] = dict(l)
    return [o[i] for i in sorted(o)]


def alike(boxes: list, L: list[dict]) -> list:
    """הקופסאות שהצורה שלהן כמו של מספר, והגובה שלהן כמו של המספרים שכבר נקראו (L). רוב השאר הן אבנים."""
    tall = np.median([l["box"][3] - l["box"][1] for l in L]) if L else None
    size = [(b, b[2] - b[0], b[3] - b[1]) for b in boxes]
    return [b for b, w, h in size if 1.6 * h <= w <= 6 * h and (tall is None or 0.6 * tall <= h <= 1.7 * tall)]


def numbers(g: np.ndarray, L: list[dict], boxes: list) -> list[dict]:
    """L, המספרים מהחיפוש הרגיל, ועוד מה שהחיפוש השני מוצא. boxes: הקופסאות של החיפוש הרגיל. זה לא ביישום: על
    התוכניות שאושרו זה כמעט לא הוסיף מספרים (08_reconstruction/results/loci/criteria_read_2.md)."""
    X = alike(closer(g, boxes), L)
    return single(L + found(X, read_boxes(g, X) if X else [], True))


def aside(g: np.ndarray, L: list[dict]) -> list[dict]:
    """מספרים שאולי כתובים לאורך קיר, ברבע סיבוב לכל צד. L: המספרים שכבר נקראו. מחפשים רק כיתוב שדומה להם (alike)
    ולא במקום שכבר נקרא בו מספר. מספר בלי אות לא נספר כאן: שורה של אבנים נקראת לפעמים '100'.
    אלה מועמדים: אותו מקום יכול להופיע פעמיים, כי W604 הפוך נקרא W409, וגם אבנים נקראות לפעמים כמספר. מי מהם
    באמת כתוב שם, הדו"ח אומר (loci.confirmed)."""
    if not L:
        return []
    h, w = g.shape
    put = {1: lambda b: (w - b[3], b[0], w - b[1], b[2]), 3: lambda b: (b[1], h - b[2], b[3], h - b[0])}
    o = []
    for k, back in put.items():
        r = np.ascontiguousarray(np.rot90(g, k))
        B = find_text_boxes(r)
        B += closer(r, B)
        B = [
            b
            for b in alike(B, L)
            if not any(max(inside(back(b), l["box"]), inside(l["box"], back(b))) > 0.2 for l in L)
        ]
        o += [
            dict(l, box=list(back(l["box"])), turn={1: 270, 3: 90}[k])
            for l in found(B, read_boxes(r, B, per_sheet=36, few=True) if B else [], True)
            if l["kind"]
        ]
    return o


def plan_labels(g: np.ndarray, **kw) -> list[dict]:
    boxes = find_text_boxes(g, **kw)
    return found(boxes, read_boxes(g, boxes) if boxes else [])


if __name__ == "__main__":
    # הרצה על התוכניות האמיתיות. על המסך רק ספירות. התוויות נשמרות בתיקייה המוגנת.
    import argparse
    import time
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in map(Path, a.images):
        t = time.time()
        g = np.asarray(Image.open(p).convert("L"))
        try:
            boxes = find_text_boxes(g)
            texts = read_boxes(g, boxes) if boxes else []
        except Exception as e:  # noqa: BLE001
            print(f"{p.stem}: נכשל ({type(e).__name__})", flush=True)
            continue
        labels = []
        for b, tx in zip(boxes, texts):
            q = parse_locus(tx)
            if q:
                labels.append({"kind": q[0], "num": q[1], "box": list(b)})
        text_boxes = [list(b) for b, tx in zip(boxes, texts) if tx]  # כל קופסה שנקרא בה טקסט: לא חלק מקיר
        (out / f"{p.stem}.labels.json").write_text(
            json.dumps(
                {"n_boxes": len(boxes), "n_text": len(text_boxes), "labels": labels, "text_boxes": text_boxes}, indent=1
            ),
            encoding="utf-8",
        )
        print(
            f"{p.stem}: קופסאות {len(boxes)} | עם טקסט {sum(bool(x) for x in texts)} | לוקוסים {len(labels)} "
            f"(W {sum(l['kind'] == 'W' for l in labels)}, L {sum(l['kind'] == 'L' for l in labels)}) | {time.time() - t:.0f} ש'",
            flush=True,
        )

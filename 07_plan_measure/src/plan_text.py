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
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from plan_cv import binarize

OLLAMA = "http://localhost:11434/api/chat"
LOCUS_RE = re.compile(r"^(?:([WLwl])\s*\.?\s*)?(\d{2,5})$")


# ---------------------------------------------------------------- מציאת קופסאות
def find_text_boxes(
    g: np.ndarray, hmin: int = 5, hmax: int = 45, max_boxes: int = 240
) -> list[tuple[int, int, int, int]]:
    """קופסאות (x0, y0, x1, y1) של מילים קצרות: שתי אותיות ומעלה, באותו גובה ובאותה שורה."""
    ink = binarize(g)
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
def _sheet(g: np.ndarray, boxes: list, row_h: int = 44) -> Image.Image:
    font = ImageFont.load_default()
    crops = []
    for x0, y0, x1, y1 in boxes:
        pad = max(2, int(0.35 * (y1 - y0)))
        c = Image.fromarray(g[max(0, y0 - pad) : y1 + pad, max(0, x0 - pad) : x1 + pad])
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


def answered(text: str) -> list[dict]:
    """שורות התשובה של המודל. כשהתשובה נחתכה באמצע, השורות השלמות נשארות."""
    try:
        return json.loads(text).get("rows", [])
    except json.JSONDecodeError:
        return [
            json.loads(m) for m in re.findall(r'\{\s*"row"\s*:\s*\d+\s*,\s*"text"\s*:\s*"(?:[^"\\]|\\.)*"\s*\}', text)
        ]


def read_boxes(g: np.ndarray, boxes: list, model: str = "gemma4:26b", per_sheet: int = 12) -> list[str]:
    out = [""] * len(boxes)
    for k in range(0, len(boxes), per_sheet):
        chunk = boxes[k : k + per_sheet]
        buf = io.BytesIO()
        _sheet(g, chunk).save(buf, "PNG")
        body = {
            "model": model,
            "stream": False,
            "think": False,
            "format": _SCHEMA,
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024, "use_mmap": True},
            "messages": [{"role": "user", "content": _PROMPT, "images": [base64.b64encode(buf.getvalue()).decode()]}],
        }
        req = urllib.request.Request(
            OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=900) as r:
            rows = answered(json.loads(r.read())["message"]["content"])
        for row in rows:
            i = row.get("row", 0) - 1
            if 0 <= i < len(chunk):
                out[k + i] = str(row.get("text", "")).strip()
    return out


def parse_locus(text: str) -> tuple[str | None, str] | None:
    """('W', '12') / ('L', '105') / (None, '1203'); None אם זה לא מספר לוקוס (גובה, מילה, ריק)."""
    t = re.sub(r"\s+", "", text or "")
    m = LOCUS_RE.match(t)
    if not m:
        return None
    return (m.group(1).upper() if m.group(1) else None, m.group(2))


def plan_labels(g: np.ndarray, **kw) -> list[dict]:
    boxes = find_text_boxes(g, **kw)
    texts = read_boxes(g, boxes) if boxes else []
    out = []
    for b, t in zip(boxes, texts):
        p = parse_locus(t)
        if p:
            out.append({"kind": p[0], "num": p[1], "box": list(b)})
    return out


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

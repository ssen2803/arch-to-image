"""קריאת הטקסט שבתוכנית במודל ראייה מקומי (Ollama), בלי ששום תמונה יוצאת מהמחשב.

המודל נשאל רק על מה שמודלים כאלה עושים טוב: לקרוא טקסט ולזהות סמלים.
  - אורך סרגל קנה המידה במטרים (המספר שבקצה הסרגל);
  - האם יש חץ צפון, ולאן הוא מצביע (שמונה כיוונים);
  - סגנון ציור הקירות (קטגוריה אחת מתוך רשימה סגורה);
  - האם יש באיור גם חתך;
  - מספרי הלוקוסים והקירות שכתובים על התוכנית.
את הגאומטריה עצמה (איפה הקירות, כמה פיקסלים הסרגל) מודדים באלגוריתם הקלאסי ב-plan_cv.

על המסך מודפסים רק מספרים וקטגוריות. רשימת הלוקוסים נשמרת לקובץ בתיקייה המוגנת.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

OLLAMA = "http://127.0.0.1:11434/api/chat"  # ב-Windows הכתובת localhost מוסיפה שתי שניות לכל פנייה
DIRS = ["up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left", "none"]
STYLES = ["stone_by_stone_outline", "stone_by_stone_filled", "solid_fill", "two_parallel_lines", "hatched", "other"]
SCHEMA = {
    "type": "object",
    "properties": {
        "scale_bar_present": {"type": "boolean"},
        "scale_bar_total_m": {"type": ["number", "null"]},
        "north_arrow_present": {"type": "boolean"},
        "north_arrow_direction": {"type": "string", "enum": DIRS},
        "wall_drawing_style": {"type": "string", "enum": STYLES},
        "contains_section_drawing": {"type": "boolean"},
        "loci_labels": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "scale_bar_present",
        "scale_bar_total_m",
        "north_arrow_present",
        "north_arrow_direction",
        "wall_drawing_style",
        "contains_section_drawing",
        "loci_labels",
    ],
}
PROMPT = """This image is an archaeological excavation plan (top view drawing).
Answer only from what is visible in the image.

1. scale_bar_present: is there a graphic scale bar (a bar with tick marks or alternating black and white segments)?
2. scale_bar_total_m: the total length of the scale bar in metres, i.e. the number written at its far end (for "0 1 2 3 m" answer 3). null if there is no scale bar or you cannot read it.
3. north_arrow_present and north_arrow_direction: the direction the north arrow points to in the image (up, up-right, ..., none).
4. wall_drawing_style: how most walls are drawn:
   stone_by_stone_outline = individual stones drawn as outlines;
   stone_by_stone_filled = individual stones filled grey or black;
   solid_fill = walls as solid filled bands;
   two_parallel_lines = walls as two parallel lines with empty inside;
   hatched = walls filled with hatching; other.
5. contains_section_drawing: does the figure also contain a vertical section / elevation drawing (not only the top view)?
6. loci_labels: every locus or wall number written on the plan, exactly as written (for example L105, W12, 1203). Do not include elevations such as +12.34 or grid letters.
"""


def _b64(path: Path, max_side: int = 1600) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        k = max_side / max(im.size)
        im = im.resize((int(im.size[0] * k), int(im.size[1] * k)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def answer(body: dict, timeout: int = 900) -> str | None:
    """מה שמודל השפה ענה. None כשהוא חזר על אותה אות בלי סוף: השרת מפסיק אותו בשגיאה, ואותה בקשה תיתקע שוב."""
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["message"]["content"]
    except urllib.error.HTTPError as e:
        if b"repeat limit" in e.read():
            return None
        raise


def parsed(text: str) -> dict:
    """התשובה כמילון. ברשימה ארוכה של מספרים התשובה נחתכת באמצע, ואז נשארים המספרים שנקראו בשלמותם, בלי חזרות.
    רשימת המספרים היא השדה האחרון, ולכן כל השאר כבר נכתב."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        i = text.find("[", text.find('"loci_labels"'))
        if '"loci_labels"' not in text or i < 0:
            raise
        labels = re.findall(r'"((?:[^"\\]|\\.)*)"\s*(?=[,\]])', text[i:])
        return json.loads(text[:i] + json.dumps(list(dict.fromkeys(labels))) + "}")


def read_plan(path: Path, model: str = "gemma4:26b", timeout: int = 900) -> dict:
    """מה שכתוב ומסומן על התוכנית. מודל שנתקע נשאל שוב, עם מעט אקראיות."""
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 1024, "use_mmap": True},
        "messages": [{"role": "user", "content": PROMPT, "images": [_b64(path)]}],
    }
    t = time.time()
    for k in range(3):
        text = answer(dict(body, options=dict(body["options"], temperature=0.3, seed=k)) if k else body, timeout)
        if text is not None:
            break
    else:
        raise OSError("the model repeats itself")
    out = parsed(text)
    out["_seconds"] = round(time.time() - t, 1)
    return out


def summary(d: dict) -> str:
    """שורה בלי טקסט מהתוכנית: מספרים, קטגוריות, וכמה לוקוסים נקראו."""
    return (
        f"סרגל {d['scale_bar_present']} ({d['scale_bar_total_m']} מ') | צפון {d['north_arrow_direction']} | "
        f"קירות {d['wall_drawing_style']} | חתך {d['contains_section_drawing']} | לוקוסים {len(d['loci_labels'])} | "
        f"{d['_seconds']} ש'"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="gemma4:26b")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in map(Path, a.images):
        try:
            d = read_plan(p, a.model)
            (out / f"{p.stem}.vlm.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{p.stem}: {summary(d)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{p.stem}: נכשל ({type(e).__name__})", flush=True)

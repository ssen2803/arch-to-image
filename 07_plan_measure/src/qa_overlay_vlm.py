"""בקרת איכות אוטומטית לשכבות הבקרה, במודל הראייה המקומי.

המודל רואה את התוכנית עם המסכה באדום ואת הסרגל שזוהה בתיבה כחולה, ועונה בקטגוריות:
  - האם התיבה הכחולה היא סרגל קנה המידה;
  - כמה מהקירות האדום מכסה;
  - כמה אדום יש על דברים שאינם קירות (טקסט, רשת, קווקוו, חתכים).
זו בקרה גסה ולא אמת: היא מאפשרת לכוונן את האלגוריתם בלי להסתכל על התוכניות בשיחה.
את הבקרה הסופית עושה אדם, על אותן שכבות.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from read_plan_vlm import OLLAMA, _b64  # noqa: E402

SCHEMA = {
    "type": "object",
    "properties": {
        "blue_box_is_scale_bar": {"type": "string", "enum": ["yes", "partly", "no", "no_blue_box"]},
        "red_covers_walls": {"type": "string", "enum": ["almost_all", "most", "about_half", "few", "none"]},
        "red_on_non_walls": {"type": "string", "enum": ["none", "little", "much"]},
        "red_on_what": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "text",
                    "grid_lines",
                    "hatching",
                    "section_drawing",
                    "installations",
                    "pits",
                    "scale_or_north_arrow",
                    "other",
                ],
            },
        },
    },
    "required": ["blue_box_is_scale_bar", "red_covers_walls", "red_on_non_walls", "red_on_what"],
}
PROMPT = """This is an archaeological excavation plan. An algorithm painted in RED the areas it thinks are walls,
and drew a BLUE rectangle around what it thinks is the graphic scale bar.
Judge the algorithm:
1. blue_box_is_scale_bar: is the blue rectangle around the scale bar?
2. red_covers_walls: of all the walls drawn on the plan, how many are painted red?
3. red_on_non_walls: how much red is on things that are not walls?
4. red_on_what: which non-wall things are painted red (empty list if none).
"""


def judge(path: Path, model: str = "gemma4:26b") -> dict:
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 256, "use_mmap": True},
        "messages": [{"role": "user", "content": PROMPT, "images": [_b64(path)]}],
    }
    req = urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(json.loads(r.read())["message"]["content"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("overlays", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for p in map(Path, a.overlays):
        try:
            d = judge(p)
        except Exception as e:  # noqa: BLE001
            d = {"error": type(e).__name__}
        res[p.name.replace(".overlay.png", "")] = d
        print(p.name.replace(".overlay.png", ""), json.dumps(d), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")

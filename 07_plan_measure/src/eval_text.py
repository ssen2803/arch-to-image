"""כמה מתוויות הלוקוס שעל התוכנית נמצאות ונקראות נכון? הערכה על תוכניות סינתטיות שהאמת בהן ידועה.

לכל תווית אמת (W או L עם מספר, ומיקום) בודקים שיש קריאה עם אותו מספר, שמרכזה בתוך הקופסה
של התווית (עם שוליים של 3 פיקסלים). את ההפך (קריאה של לוקוס במקום שאין בו טקסט) בודקים מול כל
הטקסט שצויר, כולל טקסט מסיח, כי המחולל לא שומר את התוכן של הטקסט המסיח.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_text import find_text_boxes, parse_locus, read_boxes  # noqa: E402
from synth_plans import ALL_STYLES, make_plan  # noqa: E402


def _inside(pt, box, pad=3):
    return box[0] - pad <= pt[0] <= box[2] + pad and box[1] - pad <= pt[1] <= box[3] + pad


def run(n: int, seed0: int = 5000) -> dict:
    per, tot = [], {"gt": 0, "found": 0, "read_ok": 0, "read_loci": 0, "on_text": 0, "letter_ok": 0, "letter_n": 0}
    t0 = time.time()
    for i in range(n):
        st = ALL_STYLES[i % len(ALL_STYLES)]
        p = make_plan(seed0 + i, style=st, realism=True)
        g = np.asarray(p.image)
        boxes = find_text_boxes(g)
        texts = read_boxes(g, boxes) if boxes else []
        reads = [(b, parse_locus(t)) for b, t in zip(boxes, texts)]
        gt = p.meta["labels"]
        found = read_ok = letter_ok = letter_n = 0
        for lb in gt:
            hit = [(b, q) for b, q in reads if _inside(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), lb["box"])]
            if hit:
                found += 1
            ok = [(b, q) for b, q in hit if q and q[1] == lb["text"][1:]]
            if ok:
                read_ok += 1
                if ok[0][1][0]:
                    letter_n += 1
                    letter_ok += ok[0][1][0] == lb["text"][0]
        loci = [(b, q) for b, q in reads if q]
        on_text = sum(
            any(_inside(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), tb) for tb in p.meta["text_boxes"]) for b, _ in loci
        )
        row = {
            "style": st,
            "gt": len(gt),
            "found": found,
            "read_ok": read_ok,
            "read_loci": len(loci),
            "on_text": on_text,
        }
        per.append(row)
        for k, v in (
            ("gt", len(gt)),
            ("found", found),
            ("read_ok", read_ok),
            ("read_loci", len(loci)),
            ("on_text", on_text),
            ("letter_ok", letter_ok),
            ("letter_n", letter_n),
        ):
            tot[k] += v
        print(f"{i + 1}/{n} {st}: {read_ok}/{len(gt)} נקראו נכון, {on_text}/{len(loci)} קריאות על טקסט", flush=True)
    return {
        "n_plans": n,
        "per_plan": per,
        "recall_found": tot["found"] / max(1, tot["gt"]),
        "recall_read_correct": tot["read_ok"] / max(1, tot["gt"]),
        "letter_correct_share": tot["letter_ok"] / max(1, tot["letter_n"]),
        "read_loci_on_drawn_text_share": tot["on_text"] / max(1, tot["read_loci"]),
        "totals": tot,
        "seconds": round(time.time() - t0),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="07_plan_measure/results/eval_text.json")
    a = ap.parse_args()
    r = run(a.n)
    print({k: v for k, v in r.items() if k != "per_plan"})
    Path(a.out).write_text(
        json.dumps({"what": "קריאת תוויות לוקוס על תוכניות סינתטיות", **r}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

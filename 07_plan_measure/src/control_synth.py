"""ביקורת חיובית להשוואה הגאומטרית, על תוכניות סינתטיות שהאמת בהן ידועה.

בתוכניות האמיתיות הפריסה שחולצה לא ניצחה את הערבוב. לפני שמסיקים מזה משהו,
צריך לוודא שהמבחן בכלל מסוגל לזהות סידור נכון כשהוא קיים, גם עם מעט אלמנטים
(בפריסות שחולצו יש 1 עד 8 אלמנטים בנויים).

לכל תוכנית סינתטית: סרגל (אלגוריתם) + אורכו האמיתי במטרים (במקום המודל המקומי) -> מסכה,
ואז אותה השוואה בדיוק כמו בתוכניות האמיתיות, בתנאים האלה:
  all        - כל האלמנטים הבנויים, במקום הנכון;
  k6         - שישה אלמנטים אקראיים, במקום הנכון;
  k3         - שלושה אלמנטים אקראיים, במקום הנכון;
  k3_jit1    - אותם שלושה, כל אחד מוזז באקראי בסטיית תקן של מטר;
  k3_jit3    - אותם שלושה, בסטיית תקן של שלושה מטרים;
  mismatch   - שלושה אלמנטים מתוכנית אחרת.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_to_plans import BUILT, best_overlap, rasterize, shuffled  # noqa: E402
from plan_cv import binarize, find_scale_bars, structure_mask  # noqa: E402
from synth_plans import STYLES, make_plan  # noqa: E402


def jitter(els, sd, W_m, H_m, rng):
    out = []
    for e in els:
        b = e["bbox"]
        x = float(np.clip(b["x"] + rng.normal(0, sd), 0, max(0.0, W_m - b["w"])))
        y = float(np.clip(b["y"] + rng.normal(0, sd), 0, max(0.0, H_m - b["h"])))
        out.append({**e, "bbox": {**b, "x": x, "y": y}})
    return out


def score(P, els, W_m, H_m, s, rng, shuffles):
    E = rasterize(els, W_m, H_m, s)
    m = best_overlap(P, E, [0])
    sh = [
        best_overlap(P, rasterize(shuffled(els, W_m, H_m, rng), W_m, H_m, s), [0])["precision"] for _ in range(shuffles)
    ]
    sh = [v for v in sh if v is not None]
    return {
        "precision": m["precision"],
        "shuffle_mean": float(np.mean(sh)),
        "rank": float(np.mean([m["precision"] > v for v in sh])),
    }


def run(n: int, shuffles: int = 20, seed0: int = 5000) -> dict:
    rng = np.random.default_rng(0)
    plans = []
    for i in range(n):
        p = make_plan(seed0 + i, style=STYLES[i % len(STYLES)])
        g = np.asarray(p.image)
        bars = find_scale_bars(binarize(g))
        if not bars:
            continue
        b = bars[0]
        s = b.length_px / p.bar_m
        P = structure_mask(g, s, exclude=[(b.x0, b.x1, b.y0, b.y1)]).mask
        els = [e for e in p.layout["elements"] if e["class"] in BUILT]
        if len(els) < 3:
            continue
        plans.append({"P": P, "s": s, "els": els, "W": p.layout["area"]["width_m"], "H": p.layout["area"]["height_m"]})
    res = {c: [] for c in ["all", "k6", "k3", "k3_jit1", "k3_jit3", "mismatch"]}
    for i, x in enumerate(plans):
        W, H, s, P = x["W"], x["H"], x["s"], x["P"]
        pick = [x["els"][j] for j in rng.choice(len(x["els"]), 3, replace=False)]
        y = plans[(i + 1) % len(plans)]
        other = [y["els"][j] for j in rng.choice(len(y["els"]), 3, replace=False)]
        res["all"].append(score(P, x["els"], W, H, s, rng, shuffles))
        if len(x["els"]) >= 6:
            res["k6"].append(
                score(P, [x["els"][j] for j in rng.choice(len(x["els"]), 6, replace=False)], W, H, s, rng, shuffles)
            )
        res["k3"].append(score(P, pick, W, H, s, rng, shuffles))
        res["k3_jit1"].append(score(P, jitter(pick, 1.0, W, H, rng), W, H, s, rng, shuffles))
        res["k3_jit3"].append(score(P, jitter(pick, 3.0, W, H, rng), W, H, s, rng, shuffles))
        res["mismatch"].append(score(P, other, y["W"], y["H"], s, rng, shuffles))
    out = {"n_plans": len(plans), "shuffles": shuffles}
    for c, rows in res.items():
        if not rows:
            continue
        out[c] = {
            "n": len(rows),
            "precision": round(float(np.mean([r["precision"] for r in rows])), 3),
            "shuffle_mean": round(float(np.mean([r["shuffle_mean"] for r in rows])), 3),
            "rank": round(float(np.mean([r["rank"] for r in rows])), 3),
            "beats_95pct": round(float(np.mean([r["rank"] >= 0.95 for r in rows])), 3),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--shuffles", type=int, default=20)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t = time.time()
    r = run(a.n, a.shuffles)
    for k, v in r.items():
        print(k, v)
    print(f"{time.time() - t:.0f} ש'")
    if a.out:
        Path(a.out).write_text(
            json.dumps({"what": "ביקורת חיובית סינתטית להשוואה הגאומטרית", **r}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

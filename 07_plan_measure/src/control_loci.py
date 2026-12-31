"""ביקורת חיובית למבחן הלוקוסים, על תוכניות סינתטיות שהאמת בהן ידועה.

התוויות כאן הן התוויות האמיתיות של המחולל (מיקום ותוכן), כדי לבדוק את המבחן עצמו.
את דיוק הקריאה של התוויות בודקים בנפרד (find_text_boxes + read_boxes מול אותן תוויות).
תנאים: הפריסה הנכונה; אותה פריסה עם כל אלמנט מוזז בסטיית תקן של 1 או 3 מטרים;
ומיקומים אקראיים בתוך השטח, כמו אלמנט שהטקסט לא אומר איפה הוא.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_loci import analyze, summarize_walls  # noqa: E402
from plan_cv import structure_mask  # noqa: E402
from synth_plans import ALL_STYLES, VLM_STYLE, make_plan  # noqa: E402


def perturb(layout, rng, sd=None, shuffle=False, k=None):
    L = copy.deepcopy(layout)
    W, H = L["area"]["width_m"], L["area"]["height_m"]
    for e in L["elements"]:
        b = e["bbox"]
        if shuffle:
            b["x"], b["y"] = rng.uniform(0, max(0, W - b["w"])), rng.uniform(0, max(0, H - b["h"]))
        elif sd:
            b["x"] = float(np.clip(b["x"] + rng.normal(0, sd), 0, max(0, W - b["w"])))
            b["y"] = float(np.clip(b["y"] + rng.normal(0, sd), 0, max(0, H - b["h"])))
    if k:  # רק k אלמנטים עם לוקוס, כמו בפריסות שחולצו
        idx = [i for i, e in enumerate(L["elements"]) if e.get("locus")]
        keep = set(rng.choice(idx, min(k, len(idx)), replace=False).tolist())
        for i, e in enumerate(L["elements"]):
            if i not in keep:
                e["locus"] = None
    return L


def run(n=12, seed0=3000):
    rng = np.random.default_rng(0)
    conds = {
        "correct": {},
        "jitter_1m": {"sd": 1.0},
        "jitter_3m": {"sd": 3.0},
        "random_positions": {"shuffle": True},
        "correct_6": {"k": 6},
        "random_6": {"shuffle": True, "k": 6},
        "correct_4": {"k": 4},
        "jitter_1m_4": {"sd": 1.0, "k": 4},
        "jitter_3m_4": {"sd": 3.0, "k": 4},
        "random_4": {"shuffle": True, "k": 4},
    }
    res = {c: [] for c in conds}
    walls = []
    for i in range(n):
        st = ALL_STYLES[i % len(ALL_STYLES)]
        p = make_plan(seed0 + i, style=st, realism=True)
        g = np.asarray(p.image)
        x0, x1, y = p.bar_px
        m = structure_mask(
            g,
            p.px_per_m,
            exclude=[(int(x0), int(x1), int(y - 8), int(y + 8))],
            style=VLM_STYLE[st],
            text_boxes=p.meta["text_boxes"],
        ).mask
        labels = [{"kind": lb["text"][0], "num": lb["text"][1:], "box": lb["box"]} for lb in p.meta["labels"]]
        for c, kw in conds.items():
            r = analyze(perturb(p.layout, rng, **kw), labels, m, p.px_per_m, rng=rng)
            res[c].append(r)
            if c == "correct":
                walls.append(r)
    out = {"n_plans": n}
    for c, rows in res.items():
        A = [r["arrangement"] for r in rows if r["arrangement"]]
        out[c] = {
            "n": len(A),
            "matched_median": float(np.median([r["n_matched"] for r in rows])),
            "rmse_median_m": float(np.median([a["rmse_m"] for a in A])),
            "perm_rmse_median_m": float(np.median([a["perm_rmse_median_m"] for a in A])),
            "share_p_below_0.05": float(np.mean([a["p_value"] < 0.05 for a in A])),
        }
    out["walls_true_thickness_vs_mask"] = summarize_walls(walls)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = run(a.n)
    for k, v in r.items():
        print(k, v)
    if a.out:
        Path(a.out).write_text(
            json.dumps({"what": "ביקורת חיובית סינתטית למבחן הלוקוסים", **r}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

"""בחירת הספים של גרסה 5, לפי הכלל שנקבע מראש (results/v5_criteria.md).

רק על הסטים של סבב 2 (זרעים 1000 ו-20000). לכל תוכנית בונים את הגרף פעם אחת, ומנסים את כל הספים.
הכלל: ה-IoU הממוצע (על שני הסטים) הגבוה ביותר, מבין הצירופים שהלכלוך שלהם (חציון במ"ר) לא עולה על זה של
גרסה 4 באף אחד משני הסטים. בשוויון: הרציפות הגבוהה יותר. הספים נשמרים בקובץ המודל.

  python 07_plan_measure/src/tune_v5.py      # results/v5_tuning.json, ומעדכן את models/plan_graph_v5.pkl
המודל בונה את הגרף שלו (model.build: שכנות KNN או Delaunay) ומצייר בצורת הגישור שלו (model.bridge), ולכן אותו
סקריפט מכוונן גם את גרסה 6 (ב-6ב: הספים של שלב 2, כששלב 1 קבוע בתוך המודל).
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"
GRID_N = [0.3, 0.4, 0.5, 0.6, 0.7]
GRID_E = [0.3, 0.5, 0.7]
SETS = {
    "round2": (1000, "eval_synth_realism2_v4.json"),
    "round2_new_seeds": (20000, "eval_synth_realism2_holdout_v4.json"),
}


def _plan(job):
    seed, style, model_path, grid_e = job
    import plan_cv
    import plan_graph as pg
    from eval_synth import continuity, stray
    from synth_plans import VLM_STYLE, make_plan

    p = make_plan(seed, style=style, realism=2)
    g = np.asarray(p.image)
    tb = p.meta["text_boxes_read"]
    bars = plan_cv.find_scale_bars(plan_cv.binarize(g))
    excl = [(b.x0, b.x1, b.y0, b.y1) for b in bars[:1]]
    ctx = plan_cv.prepare(g, p.px_per_m, exclude=excl, text_boxes=tb)
    ctx["style"] = VLM_STYLE[style]
    ctx["loci"] = pg.read_loci(p.meta, tb)
    model = pg.GraphModel.load(Path(model_path))
    G = model.build(ctx)
    pn, pe = model.predict(G)
    out = {}
    for tn in GRID_N:
        for te in grid_e:
            m = plan_cv.finish_graph(pg.render(G, pn >= tn, pe >= te, bridge=model.bridge), ctx).mask
            c = continuity(m, p.meta["wall_ids"], p.px_per_m)
            sy = stray(m, p.wall_mask, p.meta.get("other_mask"), p.px_per_m)
            out[f"{tn}:{te}"] = {
                "iou": plan_cv.iou(m, p.wall_mask),
                "cont": c["continuous_share"],
                "stray_m2": sy["stray_m2"],
                "dirty": sy["dirty"],
                "precision": float((m & p.wall_mask).sum() / max(1, m.sum())),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--model", default=str(HERE.parent / "models" / "plan_graph_v5.pkl"))
    ap.add_argument("--out", default=str(RES / "v5_tuning.json"))
    ap.add_argument("--grid-e", default=None, help="ספי הקשת, מופרדים בפסיקים (ברירת מחדל 0.3,0.5,0.7)")
    ap.add_argument("--no-save", action="store_true", help="לא לכתוב את הספים שנבחרו לקובץ המודל")
    a = ap.parse_args()
    grid_e = [float(x) for x in a.grid_e.split(",")] if a.grid_e else GRID_E
    from synth_plans import ALL_STYLES2
    import plan_graph as pg

    agg = {}
    for name, (seed0, _) in SETS.items():
        jobs = [(seed0 + i * 7 + ALL_STYLES2.index(stl), stl, a.model, grid_e) for i in range(8) for stl in ALL_STYLES2]
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            rows = list(ex.map(_plan, jobs))
        for key in rows[0]:
            R = [r[key] for r in rows]
            agg.setdefault(key, {})[name] = {
                "iou": round(st.mean(r["iou"] for r in R), 4),
                "cont": round(st.mean(r["cont"] for r in R if r["cont"] is not None), 4),
                "stray_m2": round(st.median(r["stray_m2"] for r in R), 4),
                "dirty": round(sum(r["dirty"] for r in R) / len(R), 4),
                "precision": round(st.mean(r["precision"] for r in R), 4),
            }
    v4 = {name: json.loads((RES / f).read_text(encoding="utf-8"))["all"] for name, (_, f) in SETS.items()}
    ok = [k for k, v in agg.items() if all(v[n]["stray_m2"] <= v4[n]["stray_m2_median"] for n in SETS)]
    score = lambda k: (st.mean(agg[k][n]["iou"] for n in SETS), st.mean(agg[k][n]["cont"] for n in SETS))
    choice = max(ok, key=score) if ok else None
    rep = {
        "what": "v5 threshold grid on the round-2 synthetic sets (tuning only; the test sets are 40000 and 80000).",
        "rule": "max mean IoU over both sets, among combos whose clutter (median m2) is <= v4 on both sets; tie: continuity",
        "v4": {
            n: {
                "iou": round(v4[n]["iou_true_scale_mean"], 4),
                "cont": round(v4[n]["walls_continuous_share_mean"], 4),
                "stray_m2": round(v4[n]["stray_m2_median"], 4),
                "dirty": round(v4[n]["dirty_rate"], 4),
            }
            for n in SETS
        },
        "grid": agg,
        "eligible": ok,
        "choice": choice,
    }
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k in sorted(agg, key=lambda k: -score(k)[0]):
        print(k, "eligible" if k in ok else "        ", {n: agg[k][n] for n in SETS})
    print("v4", rep["v4"])
    print("choice", choice)
    if choice and not a.no_save:
        tn, te = map(float, choice.split(":"))
        m = pg.GraphModel.load(Path(a.model))
        m.t_node, m.t_edge = tn, te
        m.save(Path(a.model))


if __name__ == "__main__":
    main()

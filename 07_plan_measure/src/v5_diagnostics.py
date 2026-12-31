"""בדיקות האבחון של גרסה 5, במקום אחד: כל מספר ב-README שלא בא מהערכה רגילה מגיע מכאן.

סינתטי בלבד, על סט הכוונון (זרעים 1000, רמה 2, שתי תוכניות לכל סגנון = 16):
  - התקרה: התוויות האמיתיות במקום המסווגים, מול גרסה 4;
  - גרסה 5.1 (חיתוך לפי מרחק): כמה פיקסלים היא משנה במסכה הסופית;
  - גרסה 5.3 (תווית לפי הגישור המצויר): כמה קשתות מחליפות תווית, ומה עושה התקרה;
  - קשתות שהמסווג מגשר והאמת לא (סף 0.7 מול 0.9);
  - שני האיורים: results/v5_examples.png (אמת, גרסה 4, גרסה 5) ו-results/v5_errors.png (נכון, מיותר, חסר).
עם --real: גם מספרים מצרפיים מהתוכניות האמיתיות (W ו-L לתוכנית, ושינוי השטח בלי גישורים). שום תמונה לא נפתחת.

  python 07_plan_measure/src/v5_diagnostics.py [--real]      # results/v5_diagnostics.json
"""

from __future__ import annotations

import argparse
import json
import statistics as stt
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE.parent / "results"
ROOT = HERE.parents[1]
A = ROOT / "data" / "restricted" / "approved"


def _setup(seed, style):
    import plan_cv
    import plan_graph as pg
    from synth_plans import VLM_STYLE, make_plan

    p = make_plan(seed, style=style, realism=2)
    g = np.asarray(p.image)
    tb = p.meta["text_boxes_read"]
    bars = plan_cv.find_scale_bars(plan_cv.binarize(g))
    ctx = plan_cv.prepare(g, p.px_per_m, exclude=[(b.x0, b.x1, b.y0, b.y1) for b in bars[:1]], text_boxes=tb)
    ctx["style"] = VLM_STYLE[style]
    ctx["loci"] = pg.read_loci(p.meta, tb)
    return p, g, tb, ctx


def _plan(job):
    seed, style = job
    import plan_cv
    import plan_graph as pg
    from synth_plans import VLM_STYLE

    p, g, tb, ctx = _setup(seed, style)
    M = pg.GraphModel.load(pg.MODEL_PATH)
    G = pg.build(ctx)
    pn, pe = M.predict(G)
    other = p.meta.get("other_mask")
    yN, yS = pg.labels(G, p.wall_mask, other)
    _, yD = pg.labels(G, p.wall_mask, other, "drawn")
    fin = lambda m: plan_cv.finish_graph(m, ctx).mask
    T = p.wall_mask
    iou = lambda m: plan_cv.iou(m, T)
    v4 = plan_cv.structure_mask(g, p.px_per_m, style=VLM_STYLE[style], text_boxes=tb).mask
    pos, epos = pn >= M.t_node, pe >= M.t_edge
    hull, clip = fin(pg.render(G, pos, epos)), fin(pg.render(G, pos, epos, bridge="clip"))
    both = (yN[G.E[:, 0]] == 1) & (yN[G.E[:, 1]] == 1) if len(G.E) else np.zeros(0, bool)
    fp = {}
    for te in (0.7, 0.9):
        sel = (pe >= te) & pos[G.E[:, 0]] & pos[G.E[:, 1]] if len(G.E) else np.zeros(0, bool)
        fp[str(te)] = {"bridged": int(sel.sum()), "label_0": int((sel & (yS == 0)).sum())}
    return {
        "seed": seed,
        "style": style,
        "v4": iou(v4),
        "v5": iou(hull),
        "oracle_segment": iou(fin(pg.render(G, yN == 1, yS == 1))),
        "oracle_drawn": iou(fin(pg.render(G, yN == 1, yD == 1))),
        "clip_diff_px": int((hull ^ clip).sum()),
        "edges_both_wall": int(both.sum()),
        "pos_segment": int((yS == 1).sum()),
        "flip_1_to_0": int(((yS == 1) & (yD == 0)).sum()),
        "flip_0_to_1": int(((yS == 0) & (yD == 1)).sum()),
        "fp_edges": fp,
    }


def figures():
    import plan_cv
    import plan_graph as pg
    from synth_plans import ALL_STYLES2, VLM_STYLE

    M = pg.GraphModel.load(pg.MODEL_PATH).with_thresholds(0.5, 0.7, "between")
    over = lambda g, layers: _blend(g, layers)
    tiles, err = [], []
    for st in ("open_stones", "two_face", "outline", "loose_stones"):
        p, g, tb, _ = _setup(1000 + 2 * 7 + ALL_STYLES2.index(st), st)
        kw = dict(style=VLM_STYLE[st], text_boxes=tb)
        m4 = plan_cv.structure_mask(g, p.px_per_m, **kw).mask
        m5 = plan_cv.structure_mask(g, p.px_per_m, graph=M, loci=pg.read_loci(p.meta, tb), **kw).mask
        tiles.append(np.concatenate([over(g, [(m, (230, 40, 40))]) for m in (p.wall_mask, m4, m5)], 1))
        if st in ("loose_stones", "open_stones"):
            T = p.wall_mask
            err.append(over(g, [(m5 & T, (150, 150, 150)), (m5 & ~T, (230, 40, 40)), (T & ~m5, (30, 120, 230))]))
    _save(tiles, RES / "v5_examples.png", 1500, stack=0)
    _save(err[::-1], RES / "v5_errors.png", 1600, stack=1)


def _blend(g, layers):
    rgb = np.stack([g] * 3, -1).astype(float)
    for m, col in layers:
        rgb[m] = rgb[m] * 0.4 + np.array(col) * 0.6
    return rgb.astype(np.uint8)


def _save(tiles, path, width, stack):
    from PIL import Image

    if stack == 1:
        h = min(t.shape[0] for t in tiles)
        im = Image.fromarray(np.concatenate([t[:h] for t in tiles], 1))
        im.resize((width, int(im.height * width / im.width))).save(path)
        return
    tiles = [np.asarray(Image.fromarray(t).resize((width, int(t.shape[0] * width / t.shape[1])))) for t in tiles]
    Image.fromarray(np.concatenate(tiles, 0)).save(path)


def real():
    """מספרים מצרפיים בלבד מהתוכניות האמיתיות. שום תמונה לא מוצגת ושום שם תוכנית לא נכתב."""
    from PIL import Image
    import plan_cv
    import plan_graph as pg

    M = pg.GraphModel.load(pg.MODEL_PATH)
    W, L, nob = [], [], []
    for lp in sorted((A / "plan_labels").glob("*.labels.json")):
        lj = json.loads(lp.read_text(encoding="utf-8"))
        W.append(sum(l.get("kind") == "W" for l in lj.get("labels", [])))
        L.append(sum(l.get("kind") == "L" for l in lj.get("labels", [])))
    for pj in sorted((A / "plan_masks_v5").glob("*.plan.json")):
        rec = json.loads(pj.read_text(encoding="utf-8"))
        st = pj.name[: -len(".plan.json")]
        if rec.get("status") != "ok" or rec["px_per_m"] < 10:
            continue
        g = np.asarray(Image.open(A / "plans" / f"{st}.jpg").convert("L"))
        vlm = json.loads((A / "plan_reading" / f"{st}.vlm.json").read_text(encoding="utf-8"))
        lp = A / "plan_labels" / f"{st}.labels.json"
        lj = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
        ctx = plan_cv.prepare(g, rec["px_per_m"], exclude=[tuple(rec["bar_px"])], text_boxes=lj.get("text_boxes", []))
        ctx["style"] = vlm.get("wall_drawing_style")
        ctx["loci"] = [{"kind": l.get("kind"), "box": l["box"]} for l in lj.get("labels", [])]
        G = pg.build(ctx)
        pn, pe = M.predict(G)
        m = plan_cv.finish_graph(pg.render(G, pn >= M.t_node, np.zeros(len(pe), bool)), ctx).mask
        m4 = np.asarray(Image.open(A / "plan_masks" / f"{st}.mask.png")) > 127
        nob.append(float(m.sum() / max(1, m4.sum()) - 1))
    return {
        "plans_with_labels": len(W),
        "W_per_plan_min_max": [min(W), max(W)],
        "W_per_plan_median": stt.median(W),
        "L_per_plan_median": stt.median(L),
        "no_bridges_vs_v4_median_area_change_fine": round(stt.median(nob), 3),
        "fine_plans": len(nob),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--real", action="store_true")
    a = ap.parse_args()
    from synth_plans import ALL_STYLES2

    jobs = [(1000 + i * 7 + ALL_STYLES2.index(st), st) for i in range(2) for st in ALL_STYLES2]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        rows = list(ex.map(_plan, jobs))
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 4)
    tot = lambda k: int(sum(r[k] for r in rows))
    out = {
        "what": "v5 diagnostics on the tuning set (realism 2, seed0 1000, 2 plans per style = 16); see src/v5_diagnostics.py",
        "oracle": {
            "v4_iou_mean": mean("v4"),
            "v5_iou_mean": mean("v5"),
            "oracle_segment_iou_mean": mean("oracle_segment"),
            "oracle_drawn_iou_mean": mean("oracle_drawn"),
        },
        "v51_clip": {
            "final_mask_diff_px_total": tot("clip_diff_px"),
            "final_mask_diff_px_max": max(r["clip_diff_px"] for r in rows),
        },
        "v53_drawn_labels": {
            "positive_edges_segment": tot("pos_segment"),
            "flip_1_to_0": tot("flip_1_to_0"),
            "flip_0_to_1": tot("flip_0_to_1"),
        },
        "false_positive_edges": {
            te: {k: int(sum(r["fp_edges"][te][k] for r in rows)) for k in ("bridged", "label_0")}
            for te in ("0.7", "0.9")
        },
        "per_plan": rows,
    }
    if a.real:
        out["real"] = real()
    (RES / "v5_diagnostics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    figures()
    print(json.dumps({k: v for k, v in out.items() if k != "per_plan"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

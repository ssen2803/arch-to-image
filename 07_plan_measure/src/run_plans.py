"""הרצת קריאת התוכניות על התוכניות האמיתיות.

לכל תוכנית: סרגל (אלגוריתם) + אורכו במטרים (מודל מקומי) -> קנה מידה -> מסכת מבנה,
ועובי קיר חציוני. הפלט נשמר בתיקייה המוגנת:
  <stem>.mask.png      - המסכה
  <stem>.overlay.png   - שכבת בקרה: המסכה באדום מעל התוכנית, הסרגל שזוהה בכחול
  <stem>.plan.json     - קנה מידה, סרגל, סטטיסטיקות ודגלי סבירות
על המסך מודפסים רק מספרים.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_cv import binarize, find_scale_bars, structure_mask  # noqa: E402

PLAUSIBLE_THICKNESS = (0.35, 1.6)  # מטרים: קירות מהתקופה הביזנטית


def process(img_path: Path, vlm_dir: Path, out_dir: Path, graph=None) -> dict:
    g = np.asarray(Image.open(img_path).convert("L"))
    vlm_p = vlm_dir / f"{img_path.stem}.vlm.json"
    vlm = json.loads(vlm_p.read_text(encoding="utf-8")) if vlm_p.exists() else {}
    metres = vlm.get("scale_bar_total_m")
    bars = find_scale_bars(binarize(g))
    rec = {
        "image": img_path.name,
        "size": list(g.shape[::-1]),
        "bar_candidates": len(bars),
        "bar_m": metres,
        "north": vlm.get("north_arrow_direction"),
        "style": vlm.get("wall_drawing_style"),
        "has_section": vlm.get("contains_section_drawing"),
        "n_loci_read": len(vlm.get("loci_labels", [])),
    }
    if not bars or not metres or metres <= 0:
        rec["status"] = "no_scale"
        return rec
    b = bars[0]
    s = b.length_px / metres
    lab_p = out_dir.parent / "plan_labels" / f"{img_path.stem}.labels.json"
    labd = json.loads(lab_p.read_text(encoding="utf-8")) if lab_p.exists() else {}
    tb = labd.get("text_boxes", [])
    loci = [{"kind": l.get("kind"), "box": l["box"]} for l in labd.get("labels", [])]  # W/L שנקראו (גרסה 5)
    n_text = len(tb)  # טקסט שהמודל המקומי קרא הוא לא קיר (הבקרה האנושית: אדום על טקסט)
    r = structure_mask(
        g,
        s,
        exclude=[(b.x0, b.x1, b.y0, b.y1)],
        style=vlm.get("wall_drawing_style"),
        text_boxes=tb,
        graph=graph,
        loci=loci,
    )
    rec["text_boxes_excluded"] = n_text
    rec["coarse"] = s < 10  # תוכנית אתר: קיר של חצי מטר הוא פחות מ-5 פיקסלים
    rec.update(
        {
            "status": "ok",
            "bar_px": [b.x0, b.x1, b.y0, b.y1],
            "bar_len_px": b.length_px,
            "bar_segments": b.segments,
            "bar_score": round(b.score, 2),
            "px_per_m": round(s, 3),
            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.stats.items()},
        }
    )
    th = r.stats.get("thickness_median_m")
    rec["plausible_thickness"] = th is not None and PLAUSIBLE_THICKNESS[0] <= th <= PLAUSIBLE_THICKNESS[1]
    rec["extent_m"] = [round(g.shape[1] / s, 1), round(g.shape[0] / s, 1)]
    Image.fromarray((r.mask * 255).astype(np.uint8)).save(out_dir / f"{img_path.stem}.mask.png")
    rgb = np.stack([g] * 3, -1).astype(float)
    rgb[r.mask] = rgb[r.mask] * 0.45 + np.array([230, 40, 40]) * 0.55
    im = Image.fromarray(rgb.astype(np.uint8))
    d = ImageDraw.Draw(im)
    d.rectangle((b.x0 - 2, b.y0 - 2, b.x1 + 2, b.y1 + 2), outline=(0, 90, 255), width=3)
    im.save(out_dir / f"{img_path.stem}.overlay.png")
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", default="data/restricted/approved/plans")
    ap.add_argument("--vlm", default="data/restricted/approved/plan_reading")
    ap.add_argument("--out", default="data/restricted/approved/plan_masks")
    ap.add_argument("--graph", default=None, help="גרסה 5: נתיב למודל (models/plan_graph_v5.pkl). בלי זה: גרסה 4")
    ap.add_argument("--bridge", default=None, help="צורת הגישור בגרסה 5: hull (ברירת המחדל), clip, between")
    ap.add_argument(
        "--thresholds", default=None, help="ספים לגרסה 5, '<צמתים>:<קשתות>'. בלי זה: הספים ששמורים בקובץ המודל"
    )
    a = ap.parse_args()
    graph = None
    if a.graph:
        from plan_graph import GraphModel

        graph = GraphModel.load(Path(a.graph))
        tn, te = map(float, a.thresholds.split(":")) if a.thresholds else (graph.t_node, graph.t_edge)
        graph = graph.with_thresholds(tn, te, a.bridge)
        print(
            f"גרסה 5: {graph.tag}, ספים {graph.t_node}:{graph.t_edge}, גישור {graph.bridge}, תוויות W/L {graph.use_loci}"
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for p in sorted(Path(a.plans).glob("BYZ-*.jpg")):
        rec = process(p, Path(a.vlm), out, graph)
        recs.append(rec)
        (out / f"{p.stem}.plan.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        if rec["status"] == "ok":
            print(
                f"{p.stem}: {rec['px_per_m']:.1f} פיקס'/מ' (סרגל {rec['bar_m']} מ', {rec['bar_len_px']} פיקס', מקטעים {rec['bar_segments']}) | "
                f"היקף {rec['extent_m'][0]}x{rec['extent_m'][1]} מ' | בנוי {rec['built_m2']:.1f} מ\"ר | "
                f"עובי {rec['thickness_median_m']} מ' | סביר {rec['plausible_thickness']} | רכיבים {rec['components']}"
            )
        else:
            print(f"{p.stem}: אין קנה מידה (מועמדים לסרגל {rec['bar_candidates']}, מטרים {rec['bar_m']})")
    ok = [r for r in recs if r["status"] == "ok"]
    print(f'סה"כ {len(recs)} | עם קנה מידה {len(ok)} | עובי סביר {sum(r["plausible_thickness"] for r in ok)}')

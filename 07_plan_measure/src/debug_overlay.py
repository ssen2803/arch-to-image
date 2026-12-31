"""שכבת דיבוג לתוכנית סינתטית: ירוק = אמת בלבד, אדום = חיזוי בלבד, צהוב = שניהם, כחול = הסרגל שזוהה."""

import sys
import numpy as np
from PIL import Image, ImageDraw
from plan_cv import binarize, find_scale_bars, iou, structure_mask
from synth_plans import make_plan


def overlay(seed, style, out):
    p = make_plan(seed, style=style)
    g = np.asarray(p.image)
    bars = find_scale_bars(binarize(g))
    r = structure_mask(g, p.px_per_m, exclude=[(b.x0, b.x1, b.y0, b.y1) for b in bars[:1]])
    rgb = np.stack([g] * 3, -1).astype(float) * 0.55 + 255 * 0.45
    gt, m = p.wall_mask, r.mask
    rgb[gt & ~m] = [60, 200, 60]
    rgb[m & ~gt] = [230, 50, 50]
    rgb[m & gt] = [240, 200, 40]
    im = Image.fromarray(rgb.astype(np.uint8))
    d = ImageDraw.Draw(im)
    gx0, gx1, gy = p.bar_px
    d.line([(gx0, gy + 8), (gx1, gy + 8)], fill=(0, 160, 0), width=2)
    for b in bars[:1]:
        d.rectangle((b.x0, b.y0, b.x1, b.y1), outline=(0, 0, 255), width=2)
    im.save(out)
    print(
        style,
        seed,
        "iou",
        round(iou(m, gt), 3),
        "bars",
        [(b.x0, b.x1, b.segments, round(b.score, 1)) for b in bars[:3]],
        "true",
        (round(gx0), round(gx1)),
    )


if __name__ == "__main__":
    out = sys.argv[1]
    for i, (seed, style) in enumerate(
        [(1000, "outline"), (1003, "double_line"), (1007, "outline"), (1010, "double_line")]
    ):
        overlay(seed, style, f"{out}/dbg_{i}_{style}.png")

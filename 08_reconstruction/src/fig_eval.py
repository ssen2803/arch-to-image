"""האם גלאי חיצוני רואה אדם או כבשה במקום שבו הסצנה שמה אותם. קריטריונים: results/figures/criteria.md (סבב 1)
ו-criteria_2.md (סבב 2).

python src/fig_eval.py results_2.json demo_farm site_20261228_153902
"""

import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

R = Path(__file__).resolve().parents[1]
S = R.parent / "data/restricted/app_sites"
ID = "IDEA-Research/grounding-dino-tiny"
proc = AutoProcessor.from_pretrained(ID, local_files_only=True)
net = AutoModelForZeroShotObjectDetection.from_pretrained(ID, local_files_only=True).to("cuda").eval()


@torch.no_grad()
def seen(im, w, text, thr=0.35):
    c = im.crop(w).resize((480, 480), Image.LANCZOS)
    q = proc(images=c, text=text, return_tensors="pt").to("cuda")
    o = net(**q)
    d = proc.post_process_grounded_object_detection(
        o, q.input_ids, threshold=thr, text_threshold=0.25, target_sizes=[(480, 480)]
    )[0]
    return any(
        120 < (b[0] + b[2]) / 2 < 360 and 120 < (b[1] + b[3]) / 2 < 360 and (b[2] - b[0]) < 430
        for b in d["boxes"].tolist()
    )


def main(sites, out):
    rows = []
    r = np.random.default_rng(0)
    for n in sites:
        for f in sorted((S / n).glob("win_*.json")):
            k = f.stem[4:]
            if k.endswith(("_court", "_house", "_front", "_land")):
                continue  # רק המבט לכל האתר, כמו שנרשם
            W = json.loads(f.read_text(encoding="utf-8"))
            a, b = (Image.open(S / n / f"{t}_{k}.png").convert("RGB") for t in ("base", "paint"))
            full = [w for _, _, w, _ in W]
            for kind, m, w, _ in W:
                if kind not in ("person", "sheep"):
                    continue
                t = "a person." if kind == "person" else "a sheep. a goat."
                e = None
                for _ in range(400):  # ביקורת: חלון באותו גודל על קרקע ריקה, בלי דמות ובלי מבנה (בסבב 1 רק לאנשים)
                    s = w[2] - w[0]
                    x, y = int(r.integers(0, 1536 - s)), int(r.integers(0, 1024 - s))
                    v = (x, y, x + s, y + s)
                    if (
                        all(v[2] < q[0] or q[2] < v[0] or v[3] < q[1] or q[3] < v[1] for q in full)
                        and np.ptp(np.asarray(a.crop(v).convert("L")).astype(int)) < 90
                    ):
                        e = seen(b, v, t)
                        break
                rows.append(dict(site=n, period=k, kind=kind, n=m, before=seen(a, w, t), after=seen(b, w, t), empty=e))
    g = lambda kind, key: [q[key] for q in rows if q["kind"] == kind and q[key] is not None]
    m = lambda v: round(float(np.mean(v)), 3) if v else None
    o = {
        k: dict(n=len(g(k, "after")), before=m(g(k, "before")), after=m(g(k, "after")), empty=m(g(k, "empty")))
        for k in ("person", "sheep")
    }
    p, s = o["person"], o["sheep"]
    o["pass"] = dict(
        D1=(p["after"] or 0) >= 0.7, D2=(s["after"] or 0) >= 0.7, D3=max(p["empty"] or 0, s["empty"] or 0) <= 0.1
    )
    out.write_text(json.dumps(dict(summary=o, rows=rows), indent=1), encoding="utf-8")
    print("RESULT", o)


if __name__ == "__main__":
    main(sys.argv[2:], R / "results/figures" / sys.argv[1])

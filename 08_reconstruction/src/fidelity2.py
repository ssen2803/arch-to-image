"""נאמנות הציור באריחים. קריטריונים: results/fidelity/criteria_2.md."""

import json
import numpy as np
from PIL import Image
from fidelity import O, V, VIEWS, score, structure

T = {}
for v in VIEWS:
    e, _ = structure(dict(np.load(V / f"{v}.npz")))
    g = lambda p: score(e, Image.open(p))["score"]
    q = [g(V / f"{v}_A{t}.png") for t in ("", "_s1", "_s2")]
    T[v] = dict(
        render=g(V / f"{v}_rgb.png"),
        tiles=float(np.mean(q)),
        each=q,
        text=float(np.mean([g(V / f"fid/{v}_text_{s}.png") for s in range(3)])),
    )
keep = float(np.mean([t["tiles"] / t["render"] for t in T.values()]))
r = dict(views=T, keep=keep, FA2=keep >= 0.7, FB2=all(t["tiles"] - t["text"] >= 0.2 for t in T.values()))
(O / "results_2.json").write_text(json.dumps(r, indent=1))
print(json.dumps(r, indent=1))

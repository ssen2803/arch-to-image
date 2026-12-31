"""מבטים קבועים על היישוב כולו (town.py): צבע, עומק ומקור של כל חלק. לבדיקה בעין.

python src/town.py ואחריו python src/views.py 768x512x2 south north      רוחב x גובה x עידון, ושמות מבטים
"""

import sys, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from render3d import Render, depth_image, orbit, source_image
from town import OUT, VIEWS, load, target

S, T, up = load()
R = Render(S)
w, h, ss = (int(v) for v in sys.argv[1].split("x"))
for k in sys.argv[2:]:
    t = time.time()
    c = target(S, k)
    _, d, az, el, fov = VIEWS[k]
    o = R.shoot(orbit(c, d, az, el), c, fov, (w, h), ss)
    p = OUT / "views"
    p.mkdir(exist_ok=True)
    Image.fromarray(o["rgb"]).save(p / f"{k}_rgb.png")
    depth_image(o["depth"]).save(p / f"{k}_depth.png")
    source_image(o).save(p / f"{k}_src.png")
    np.savez_compressed(p / f"{k}.npz", **{q: o[q] for q in ("depth", "mat", "src", "normal")})
    print(k, round(time.time() - t, 1), "s")

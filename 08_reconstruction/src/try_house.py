"""הבית הראשון שנבנה בתלת-ממד: בית משבטה מארבעה כיוונים, עם עומק ועם מקור של כל חלק. לבדיקה בעין.

python src/try_house.py 3 20 200      מספר הבית, ואחריו זוויות המבט במעלות (לפחות שתיים)
"""

import sys, time, numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from PIL import Image
import scene as sc
from render3d import Render, depth_image, orbit, source_image

O = Path(__file__).parents[1] / "out/house"
O.mkdir(parents=True, exist_ok=True)
w, r, c, M = sc.shivta(int(sys.argv[1]))
S = sc.Scene(80, 80)
H, W = np.array(w.shape) * 0.25
print(M["short_m"], M["long_m"], c, sc.house(S, w, r, 40 - W / 2, 40 - H / 2, c))
R = Render(S)
for az in map(int, sys.argv[2:]):
    t = time.time()
    o = R.shoot(orbit((40, 40, 1), 48, az, 34), (40, 40, 1), 35, (768, 512))
    Image.fromarray(o["rgb"]).save(O / f"rgb{az}.png")
    depth_image(o["depth"]).save(O / f"depth{az}.png")
    source_image(o).save(O / f"src{az}.png")
    print(az, round(time.time() - t, 1), "s")
Z = Image.new("RGB", (1536, 1024))
[
    Z.paste(Image.open(O / f), (x * 768, y * 512))
    for x, y, f in (
        (0, 0, f"rgb{sys.argv[2]}.png"),
        (1, 0, f"rgb{sys.argv[3]}.png"),
        (0, 1, f"depth{sys.argv[2]}.png"),
        (1, 1, f"src{sys.argv[2]}.png"),
    )
]
Z.save(O / "sheet.png")

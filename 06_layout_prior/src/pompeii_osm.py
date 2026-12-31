"""קירות אמיתיים מפומפיי (OpenStreetMap, רישיון ODbL) -> קווים במטרים, ותמונת בדיקה.

רומי מוקדם, איטליה. זו גאומטריה של בתים אמיתיים, ולא דוגמה לבנייה בארץ בתקופה כלשהי.
"""

import json, math, sys
from pathlib import Path
import numpy as np

SRC = Path(__file__).resolve().parents[2] / "data/external/pompeii_osm/pompeii_walls.osm.json"
LAT0, LON0 = 40.7505, 14.4875


def load_walls(path=SRC):
    """רשימת מערכי (N,2) במטרים: x מזרחה, y צפונה."""
    kx, ky = 111320 * math.cos(math.radians(LAT0)), 111132
    e = json.loads(Path(path).read_text(encoding="utf-8"))["elements"]
    return [
        np.array([((p["lon"] - LON0) * kx, (p["lat"] - LAT0) * ky) for p in w["geometry"]])
        for w in e
        if w.get("tags", {}).get("barrier") == "wall"
    ]


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W = load_walls()
    print("walls", len(W), "km", round(sum(np.hypot(*np.diff(w, axis=0).T).sum() for w in W) / 1000, 1))
    P = np.concatenate(W)
    H, xe, ye = np.histogram2d(P[:, 0], P[:, 1], bins=[np.arange(-900, 901, 32)] * 2)
    dens = sorted(((int(H[i, j]), i, j) for i in range(H.shape[0]) for j in range(H.shape[1])), reverse=True)
    print("32m tiles with >=20 vertices:", sum(d[0] >= 20 for d in dens))
    f, a = plt.subplots(1, 4, figsize=(20, 5.5))
    for w in W:
        a[0].plot(*w.T, "k-", lw=0.3)
    a[0].set_aspect("equal")
    for ax, (n, i, j) in zip(a[1:], [dens[0], dens[20], dens[60]]):
        for w in W:
            ax.plot(*w.T, "k-", lw=2)
        ax.set_xlim(xe[i], xe[i] + 32)
        ax.set_ylim(ye[j], ye[j] + 32)
        ax.set_aspect("equal")
        ax.set_title(f"32x32 m, {n} pts")
    f.tight_layout()
    f.savefig(sys.argv[1], dpi=60)

"""קריאת קירות מ-20 תוכניות סרוקות של Butler (1913), מול ההמרה שנבדקה ביד בשלב 06. קריטריונים:
results/read_scans/criteria.md

python src/read_scans.py [before|after]        שומר results/read_scans/NAME.json ותמונת השוואה ב-out/read_scans/NAME.png
"""

import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import butler_plans as B, from_plan as fp, lines

O = R / "results/read_scans"
P = R / "out/read_scans"


def one(k):
    """(ציון, דיוק, כיסוי, אמת, קריאה) של תוכנית אחת, ברשת של 0.25 מ'."""
    e = B.extract(k)
    s = e["ppm"]
    T = fp.grid(np.logical_or(*B.layers(e)), s)
    f = B.ROOT / f"crops/{k}.png"
    W = fp.walls(f, dict(width_m=e["g"].shape[1] / s))
    G = fp.grid(W["mask"], s)
    h, w = (max(a, b) for a, b in zip(T.shape, G.shape))
    full = lambda m: np.pad(m, ((0, h - m.shape[0]), (0, w - m.shape[1])))
    T, G = full(T), full(G)
    q = lines.f1(G, T, np.ones_like(T)) or (0.0, 0.0, 0.0)
    return q, T, G, e


def show(rows, name, S=300):
    """כחול: נקרא נכון. אדום: נקרא ואינו קיר. אפור: קיר שהוחמץ."""
    im = Image.new("RGB", (5 * (S + 8), 4 * (S + 34)), "white")
    d = ImageDraw.Draw(im)
    for i, (k, q, T, G) in enumerate(rows):
        a = np.full((*T.shape, 3), 255, np.uint8)
        a[T] = (170, 175, 180)
        a[G & ~T] = (215, 60, 50)
        a[G & T] = (40, 90, 170)
        z = Image.fromarray(a)
        z = z.resize((round(z.width * (r := min(S / z.width, S / z.height))), round(z.height * r)), 0)
        x, y = i % 5 * (S + 8), i // 5 * (S + 34)
        im.paste(z, (x, y + 26))
        d.text((x + 4, y + 5), f"{k}  {q[0]:.2f}  p {q[1]:.2f}  r {q[2]:.2f}", (20, 30, 40))
    P.mkdir(parents=True, exist_ok=True)
    im.save(P / f"{name}.png")


def main(name="before"):
    t = time.time()
    rows = []
    for k in B.P:
        q, T, G, e = one(k)
        rows.append((k, q, T, G))
        print(k, *(f"{v:.3f}" for v in q[:3]), f"{time.time() - t:.0f}s", flush=True)
    f = np.array([r[1][0] for r in rows])
    J = dict(
        median=round(float(np.median(f)), 3),
        mean=round(float(f.mean()), 3),
        above=int((f >= 0.75).sum()),
        n=len(f),
        each={r[0]: [round(float(v), 3) for v in r[1][:3]] for r in rows},
    )
    J["pass"] = {"R-1": J["median"] >= 0.9, "R-2": J["above"] >= 16}
    O.mkdir(parents=True, exist_ok=True)
    (O / f"{name}.json").write_text(json.dumps(J, indent=1), encoding="utf-8")
    show(rows, name)
    print(json.dumps({k: v for k, v in J.items() if k != "each"}))


if __name__ == "__main__":
    main(*sys.argv[1:])

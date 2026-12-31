"""פער בין תוכניות אמיתיות לפריסות סינתטיות. מדפיס סיכומים מצרפיים בלבד. הרצה מתיקיית הפרויקט."""

import sys, json, glob, os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
sys.path.insert(0, "06_layout_prior/src")
from scipy import ndimage as ni
from prior_data import rasterize, area_mask, generate
import prior_types, prior_diverse

R = 0.25


def stats(w):  # bool wall grid at .25m, cropped to extent
    ys, xs = np.where(w)
    if len(ys) < 8:
        return None
    w = w[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if min(w.shape) < 3:
        return None
    lab, n = ni.label(w, np.ones((3, 3)))
    big = np.bincount(lab.ravel())[1:].max() / w.sum()
    pad = np.pad(w, 1)
    l2, _ = ni.label(~pad)
    enc = [c for c in np.bincount(l2[(~pad) & (l2 != l2[0, 0])]) if c * R * R >= 2]
    # orientation concentration: gradient angle doubled x4
    g = ni.gaussian_filter(w.astype(float), 1)
    gy, gx = np.gradient(g)
    m = np.hypot(gx, gy)
    a = np.arctan2(gy, gx)
    th = np.angle((m * np.exp(4j * a)).sum()) / 4
    axis = abs((m * np.exp(4j * a)).sum()) / m.sum()
    return dict(
        ext_long=max(w.shape) * R,
        ext_short=min(w.shape) * R,
        occ=w.mean(),
        wall_m2=w.sum() * R * R,
        parts=n,
        biggest=big,
        closed_rooms=len(enc),
        ortho=axis,
        tilt=abs(np.degrees(th)),
    )


def show(name, S):
    S = [s for s in S if s]
    print(
        f"{name:10s} n={len(S):3d} "
        + " ".join(
            f"{k}={np.median([s[k] for s in S]):.2f}[{np.percentile([s[k] for s in S], 10):.2f}-{np.percentile([s[k] for s in S], 90):.2f}]"
            for k in S[0]
        )
    )


real = []
clean = []
qa = json.load(open("data/restricted/approved/plan_masks_v52/qa_human_round4.json", encoding="utf-8"))
for f in sorted(glob.glob("data/restricted/approved/plan_masks_v52/*.mask.png")):
    k = os.path.basename(f)[:-9]
    p = json.load(open(f.replace(".mask.png", ".plan.json"), encoding="utf-8"))["px_per_m"]
    m = np.array(Image.open(f)) > 0
    c = p * R
    h, w = int(m.shape[0] / c), int(m.shape[1] / c)
    yi = np.minimum((np.arange(m.shape[0]) / c).astype(int), h)
    xi = np.minimum((np.arange(m.shape[1]) / c).astype(int), w)
    s = np.zeros((h + 1, w + 1))
    t = s.copy()
    Y = np.repeat(yi, m.shape[1])
    X = np.tile(xi, m.shape[0])
    np.add.at(s, (Y, X), m.ravel())
    np.add.at(t, (Y, X), 1)
    g = s / np.maximum(t, 1) >= 0.4
    st = stats(g)
    real.append(st)
    if all(v.lower() in ("yes", "כן") for q, v in qa.get(k, {}).items() if q != "note"):
        clean.append(st)
print({k: sorted({v[k] for v in qa.values()}) for k in ("bar", "walls", "clean", "continuous")})
show("REAL all", real)
show("REAL clean", clean)
print("fits 16x16:", sum(s["ext_long"] <= 16 for s in real if s), "of", sum(s is not None for s in real))
W = lambda l: (rasterize(l["elements"]) & area_mask(l))[0]
print([n for n in dir(prior_types) if "gen" in n.lower()])
gen = prior_types.generate_any
N = 150
show("courtyard", [stats(W(generate("courtyard", 900000 + i))) for i in range(N)])
show("random", [stats(W(generate("random", 900000 + i))) for i in range(N)])
if gen:
    for t in ("hall", "cluster"):
        show(t, [stats(W(gen(t, 900000 + i))) for i in range(N)])
show("diverse", [stats(W(prior_diverse.generate_diverse(900000 + i))) for i in range(N)])

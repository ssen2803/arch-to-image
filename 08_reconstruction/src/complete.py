"""חפירה חלקית -> השלמה של המודל -> תלת-ממד. האמת ידועה, כי הבית של שבטה מוסתר בכוונה.

העובדות דלות כמו בדו"ח: מספר חללים, חצר, וחדר אחד עם מידות, ועוד הערכת גודל בטעות של עד 20%.
מוצגת הדגימה שהכי קרובה להסכמה בין שמונה הדגימות, והאמת לא משתתפת בבחירה.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import scene as sc
from render3d import Render, orbit, source_image

O = R / "out/complete"


def pick(D):
    """הדגימה שהקירות שלה הכי דומים לשאר, בסובלנות של 0.5 מ'."""
    w = D[:, 0]
    d = [ni.binary_dilation(x, iterations=2) for x in w]
    f = lambda a, b: 2 * (w[a] & d[b]).sum() / max(1, w[a].sum() + w[b].sum())
    return int(np.argmax([np.mean([f(a, b) + f(b, a) for b in range(len(w)) if b != a]) for a in range(len(w))]))


def complete(ids, frac=0.35, k=8, seed=5):
    import torch, facts2_data as F, train_period as tp
    from facts2_model import net
    from facts_model import Bound
    from facts_sparse import bare, estimate
    from period_data import mask, shivta

    X, names = shivta(True)
    I = [names.index(i) for i in ids]
    C, Q, T = [], [], []
    for n, i in enumerate(I):
        r = np.random.default_rng([seed, i])
        vis, known = mask(X[i], "window", r)
        f, _ = F.facts(X[i], None, vis)
        q = F.quant(f)
        o = np.zeros_like(q)
        o[1] = q[1]
        if q[2, 0]:
            o[2] = q[2]
            bare(o, 2)
        s = sorted((j for j in range(F.RO, F.M) if q[j, 0]), key=lambda j: -f[j, 7])[:1]
        for j in s:
            o[j] = q[j]
        o[0] = estimate(f, r)[0]
        o[:, 7] = 0
        C.append(np.stack([vis, known]))
        Q.append(o)
        T.append(X[i])
    m = net(False)
    m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
    m.eval()
    D = tp.sample(Bound(m, np.stack(Q), k), np.stack(C), k, 77)
    return X[I], np.stack(C), Q, D, F, tp


def court_of(t):
    y, x = np.where(t[2])
    return (x.mean() * 0.25, y.mean() * 0.25) if len(y) > 60 else None


def scene_of(wall, inside, known, court):
    S = sc.Scene(56, 56)
    i = sc.house(S, wall, inside, 12, 12, court, known=known)
    return S, i


if __name__ == "__main__":
    O.mkdir(parents=True, exist_ok=True)
    ids = sys.argv[1:]
    X, C, Q, D, F, tp = complete(ids)
    for n, i in enumerate(ids):
        j = pick(D[n])
        d = D[n][j]
        free = ~(C[n][0] | C[n][1])
        f1 = [tp.f1(x[0], X[n][0], free)[0] for x in D[n]]
        full = ni.binary_fill_holes(d[0] | d[1] | X[n][0] & C[n][0])
        L, nn = ni.label(full)
        full = L == (np.argmax(np.bincount(L.ravel())[1:]) + 1)
        w = (d[0] | C[n][0]) & full
        S, info = scene_of(w, full, C[n][0], court_of(d))
        G, gi = scene_of(X[n][0], X[n][1], None, court_of(X[n]))
        agree = D[n][:, 0].mean(0)
        y, x = np.where(X[n][1])
        c = (12 + x.mean() * 0.25, 12 + y.mean() * 0.25, 1)
        im = []
        for s in (S, G):
            r = Render(s)
            o = r.shoot(orbit(c, 52, 200, 40), c, 34, (768, 512))
            im += [o]
        a = np.full((128, 128, 3), 255, np.uint8)
        a[C[n][1]] = (235, 240, 250)
        a[w] = (235, 130, 30)
        a[C[n][0]] = (40, 90, 170)
        t = np.full((128, 128, 3), 255, np.uint8)
        t[X[n][0]] = 0
        Z = Image.new("RGB", (1536, 1024), "white")
        Z.paste(Image.fromarray(a).resize((512, 512), 0), (0, 0))
        Z.paste(Image.fromarray(t).resize((512, 512), 0), (512, 0))
        g = (255 - agree * 255).astype(np.uint8)
        Z.paste(Image.fromarray(g).convert("RGB").resize((512, 512), 0), (1024, 0))
        Z.paste(source_image(im[0]), (0, 512))
        Z.paste(Image.fromarray(im[1]["rgb"]), (768, 512))
        Z.save(O / f"{i}.png")
        Image.fromarray(im[0]["rgb"]).save(O / f"{i}_rgb.png")
        np.savez_compressed(
            O / f"{i}.npz",
            depth=im[0]["depth"],
            src=im[0]["src"],
            mat=im[0]["mat"],
            normal=im[0]["normal"],
            wall=w,
            known=C[n][0],
            agree=agree,
            truth=X[n],
        )
        print(i, "f1 picked", round(f1[j], 3), "mean", round(float(np.mean(f1)), 3), info, F.say(Q[n]), flush=True)

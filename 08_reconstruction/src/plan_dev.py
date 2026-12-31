"""בחירת ההגדרה של "ידוע שאין קיר" בתוכנית חפירה, על בתי שבטה שאינם במבחן (20 בתים). קירות גלויים אמיתיים, בלי
ציור ובלי קריאה.

floors  סביב תוויות רצפה ובחדרים סגורים שיש בהם תווית
hull    כל המצולע הקמור של מה שנחפר
none    שום דבר: רק הקירות שנמצאו
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import from_plan as fp


def facts_poor(x, vis, r):
    """עובדות דלות כמו בדו"ח: מספר חדרים, יש חצר, הערכת גודל בטעות של עד 20%, וחדר אחד שנחפר עם מידות."""
    import facts2_data as F
    from facts_sparse import bare, estimate

    f, _ = F.facts(x, None, vis)
    q = F.quant(f)
    o = np.zeros_like(q)
    o[1] = q[1]
    if q[2, 0]:
        o[2] = q[2]
        bare(o, 2)
    for j in sorted((j for j in range(F.RO, F.M) if q[j, 0]), key=lambda j: -f[j, 7])[:1]:
        o[j] = q[j]
    o[0] = estimate(f, r)[0]
    o[:, 7] = 0
    return o


def dug(x, r):
    """חלון חפירה: (קירות גלויים, החלון, חלקי החדרים שנחפרו)."""
    from period_data import mask

    v, k = mask(x, "window", r)
    L, n = ni.label(x[1] & ~x[0])
    return v, k, [(L == i) & k for i in range(1, n + 1) if ((L == i) & k).sum() >= 20]


def spot(q):
    return np.unravel_index(ni.distance_transform_edt(q).argmax(), q.shape)


def tags(rooms, r, read=0.8):
    """תוויות רצפה בפיקסלים של תא אחד, 80% נקראו."""
    return [dict(kind="L", num="1", box=[x, y, x + 1, y + 1]) for q in rooms for y, x in [spot(q)] if r.random() < read]


def box(v):
    y, x = np.where(v)
    return y.min(), y.max() + 1, x.min(), x.max() + 1


def score(o, x, seen, at, shape, rooms):
    """F1 של הקירות באזור שלא נחפר, של הנבחרת ושל הממוצע, והחלק מהרצפה שנחפרה שהמודל שם עליו קיר."""
    import train_period as tp

    T = fp.local(x[0], at, shape)
    fr = ~fp.local(seen, at, shape)
    fl = fp.local(np.any(rooms, 0) if rooms else np.zeros_like(seen), at, shape)
    W = [fp.local(t[0], s, shape) for _, t, _, s in o]
    f = [tp.f1(w, T, fr)[0] for w in W]
    return f[0], float(np.mean(f)), float(np.mean([(w & fl).sum() / max(1, fl.sum()) for w in W]))


def model():
    import torch, train_period as tp
    from facts2_model import net

    m = net(False)
    m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
    return m.eval()


if __name__ == "__main__":
    from period_data import shivta

    X, N = shivta(False)
    m = model()
    out = {}
    t0 = time.time()
    for i in range(len(X)):
        r = np.random.default_rng([21, i])
        v, k, rooms = dug(X[i], r)
        F = facts_poor(X[i], v, r)
        L = tags(rooms, r)
        fl = fp.floors(v, L, 1 / fp.RES)
        H = fp.hull_of(v | fl) & ~v
        for arm, free in dict(none=np.zeros_like(v), floors=fl, hull=H).items():
            b = box(v | free)
            cut = np.s_[b[0] : b[1], b[2] : b[3]]
            o = fp.complete(m, v[cut], free[cut], F, 8, 2, seed=i)
            out.setdefault(arm, []).append(score(o, X[i], v | k, (b[0], b[2]), v[cut].shape, rooms))
        print(N[i], {a: np.round(q[-1], 3).tolist() for a, q in out.items()}, f"{time.time() - t0:.0f}s", flush=True)
    S = {
        a: dict(zip(("picked", "mean", "walls_on_dug_floor"), np.mean(q, 0).round(3).tolist())) for a, q in out.items()
    }
    print("DEV", S)
    (R / "results/plan_input").mkdir(exist_ok=True)
    (R / "results/plan_input/dev_known.json").write_text(
        json.dumps(dict(summary=S, names=N, rows=out), indent=1), encoding="utf-8"
    )

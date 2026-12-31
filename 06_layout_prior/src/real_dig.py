"""מבחן על חפירות אמיתיות, בלי תיוג: מסתירים חלק מהקירות שנמצאו ובודקים אם השיטה מנחשת אותם. קריטריונים:
results/dig_v3/criteria.md, מבחן ב

הקלט הוא המסכות שמדד שלב 07 מ-14 התוכניות המאושרות. למסך ולקבצים יוצאים מספרים מצרפיים בלבד, בלי שמות ובלי תמונות.
  python src/real_dig.py dev                    # בחירת כלל ההמשכה על בתי שבטה של הפיתוח
  python src/real_dig.py run nearest extend     # זרועות בלי כרטיס מסך
  python src/real_dig.py run regress diffusion before
  python src/real_dig.py run joint              # שתי הרשתות יחד. לתיאור בלבד, בלי פסיקה (criteria_joint.md)
  python src/real_dig.py score
"""

import glob, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "08_reconstruction/src")]
import lines, train_period as tp

ROOT = HERE.parent
O = ROOT / "results/dig_v3"
A = ROOT.parent / "data/restricted/approved/plan_masks_v52"
P = ROOT.parent / "data/restricted/approved/real_dig"
Image.MAX_IMAGE_PIXELS = None
N = 128
K = 8
WIN = 4


def hull(m):
    from from_plan import hull_of

    return hull_of(m) if m.sum() > 9 else np.zeros_like(m)


def plans():
    """[(עבר את כל שאלות הבקרה, קירות ברשת של 0.25 מ')]. בלי שמות."""
    qa = json.loads((A / "qa_human_round4.json").read_text(encoding="utf-8"))
    o = []
    for f in sorted(glob.glob(str(A / "*.mask.png"))):
        k = Path(f).name[:-9]
        c = json.loads(Path(f.replace(".mask.png", ".plan.json")).read_text(encoding="utf-8"))["px_per_m"] * 0.25
        m = np.array(Image.open(f)) > 0
        h, w = int(m.shape[0] / c), int(m.shape[1] / c)
        yi, xi = (np.minimum((np.arange(n) / c).astype(int), q) for n, q in zip(m.shape, (h, w)))
        s = np.zeros((h + 1, w + 1))
        t = s.copy()
        np.add.at(s, (np.repeat(yi, m.shape[1]), np.tile(xi, m.shape[0])), m.ravel())
        np.add.at(t, (np.repeat(yi, m.shape[1]), np.tile(xi, m.shape[0])), 1)
        o.append(
            (
                all(v.lower() in ("yes", "כן") for q, v in qa.get(k, {}).items() if q != "note"),
                s / np.maximum(t, 1) >= 0.4,
            )
        )
    return o


def reports():
    """מאיזה דו"ח באה כל תוכנית, כמספר סידורי, באותו סדר כמו plans(). בלי שמות."""
    n = [Path(f).name.split("_fig")[0] for f in sorted(glob.glob(str(A / "*.mask.png")))]
    return np.array([sorted(set(n)).index(k) for k in n])


def gap(a, b, rep, seed=0, n=5000):
    """ההפרש בין שתי שיטות, מספר אחד לכל תוכנית. כל תוכנית נחשבת אותו דבר. הרווח (90%) הוא bootstrap על
    דו"חות: שתי תוכניות מאותו דו"ח יכולות להראות אותו מבנה, ולכן הן נבחרות יחד."""
    d = np.asarray(a, float) - np.asarray(b, float)
    s = np.isfinite(d)
    d = d[s]
    u, g = np.unique(np.asarray(rep)[s], return_inverse=True)
    if not len(d):
        return dict(diff=None, lo=np.nan, hi=np.nan, wins=0, plans=0, reports=0)
    w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), n)[:, g]
    e = w @ d / w.sum(1)
    return dict(
        diff=round(float(d.mean()), 3),
        lo=round(float(np.quantile(e, 0.05)), 3),
        hi=round(float(np.quantile(e, 0.95)), 3),
        wins=int((d > 0).sum()),
        plans=len(d),
        reports=len(u),
    )


def tiles(w, most=3, side=112):
    """עד שלושה ריבועים של 28 מ' בלי חפיפה, אלה עם הכי הרבה קיר, במרכז רשת של 32 מ'."""
    if w.sum() < 120:
        return []  # אין בתוכנית די קיר מדוד
    w = np.pad(w, N)
    y, x = np.where(w)
    w = w[y.min() - 8 : y.max() + 9, x.min() - 8 : x.max() + 9]
    h = [max(side, s) for s in w.shape]
    w = np.pad(w, [(0, h[0] - w.shape[0]), (0, h[1] - w.shape[1])])
    left = w.astype(np.float32)
    o = []
    full = w.sum()
    for _ in range(most):
        c = ni.uniform_filter(left, side, mode="constant")[
            side // 2 : left.shape[0] - side // 2 + 1, side // 2 : left.shape[1] - side // 2 + 1
        ]
        i, j = np.unravel_index(c.argmax(), c.shape)
        q = w[i : i + side, j : j + side] & (left[i : i + side, j : j + side] > 0)
        if q.sum() < max(120, 0.15 * full):
            break
        left[i : i + side, j : j + side] = 0
        y, x = np.where(q)
        q = q[y.min() : y.max() + 1, x.min() : x.max() + 1]
        t = np.zeros((N, N), bool)
        a, b = (N - q.shape[0]) // 2, (N - q.shape[1]) // 2
        t[a : a + q.shape[0], b : b + q.shape[1]] = q
        o.append(t)
    return o


def hide(t, seed):
    """מלבן מסובב שמסתיר 25% עד 50% מהקירות. מחזיר (קלט, האזור שנמדד). מחוץ לחלון, בתוך מה שנחפר: ידוע מה קיר ומה לא."""
    r = np.random.default_rng(seed)
    ys, xs = np.where(t)
    yy, xx = np.mgrid[:N, :N]
    H = hull(t)
    best = None
    for _ in range(60):
        th, k = r.uniform(0, np.pi), r.integers(len(ys))
        f = r.uniform(0.25, 0.5)
        q = r.uniform(0.6, 1.6)
        u = (xx - xs[k]) * np.cos(th) + (yy - ys[k]) * np.sin(th)
        v = -(xx - xs[k]) * np.sin(th) + (yy - ys[k]) * np.cos(th)
        d = np.maximum(np.abs(u) * q, np.abs(v))
        win = d <= np.quantile(d[t], f)
        vis = t & ~win
        s = 1 - vis.sum() / t.sum()
        e = abs(s - f) + (vis.sum() < 60)
        if best is None or e < best[0]:
            best = e, win, vis
        if e < 0.03:
            break
    _, win, vis = best
    kn = hull(vis) & ~win
    c = np.zeros((2, N, N), bool)
    c[0], c[1] = vis, kn | vis
    return c, win & H


def axis(w):
    """כיוון הקירות השולט, במעלות (0 עד 90)."""
    g = ni.gaussian_filter(w.astype(float), 1)
    gy, gx = np.gradient(g)
    m = np.hypot(gx, gy)
    return np.degrees(np.angle((m * np.exp(4j * np.arctan2(gy, gx))).sum()) / 4)


def extend(c, reach=24, one=8):
    """מה ששרטט היה עושה ביד: קירות שפונים זה לזה משני צדי האזור החסר מתחברים בקו ישר (עד reach תאים), וקיר
    שנקטע ממשיך עוד one תאים."""
    w = c[0]
    un = ~(c[0] | c[1])
    a = axis(w)
    turn = lambda m, d: ni.rotate(np.pad(m, 32).astype(float), d, reshape=False, order=1) > 0.4
    W, U = turn(w, a), turn(un, a)
    o = np.zeros_like(W)
    for T in (False, True):
        w_, u_ = (W.T, U.T) if T else (W, U)
        z = np.zeros_like(w_)
        run = (
            ni.uniform_filter1d(w_.astype(float), 7, axis=1, mode="constant") > 0.85
        )  # תא שהוא חלק מקיר שנמשך בכיוון הזה, ולא חתך של קיר ניצב
        for y in range(len(w_)):
            x = np.where(w_[y])[0]
            for p, q in zip(x, [*x[1:], None]):
                near = lambda i: run[max(0, y - 1) : y + 2, max(0, i - 4) : i + 5].any()
                if q is not None and 1 < q - p <= reach and u_[y, p + 1 : q].mean() > 0.8 and near(p) and near(q):
                    z[y, p:q] = True
                elif near(p) and u_[y, p + 1 : p + 3].all():
                    z[y, p : p + one] |= u_[y, p : p + one]
            for q in x:
                if near(q) and q > 2 and u_[y, q - 2 : q].all():
                    z[y, max(0, q - one) : q] |= u_[y, max(0, q - one) : q]
        o |= z.T if T else z
    return (turn_back(o, -a) & un) | w


def turn_back(m, d):
    return (ni.rotate(m.astype(float), d, reshape=False, order=1) > 0.4)[32:-32, 32:-32]


def cases():
    """[(מספר תוכנית, עברה בקרה, קלט, אזור נמדד, אמת)]"""
    o = []
    for i, (ok, w) in enumerate(plans()):
        for j, t in enumerate(tiles(w)):
            o += [(i, ok, *hide(t, [41, i, j, s]), t) for s in range(WIN)]
    return o


def f1(p, t, m):
    return (lines.f1(p, t, m) or [None])[0]  # קווי הקיר, עד 0.5 מ'


def alike(W):
    d = np.stack([ni.distance_transform_edt(~w) <= 2 for w in W]).reshape(len(W), -1).astype(np.float32)
    w = W.reshape(len(W), -1).astype(np.float32)
    p = w @ d.T / np.maximum(1, w.sum(1))[:, None]
    f = 2 * p * p.T / np.maximum(1e-9, p + p.T)
    np.fill_diagonal(f, 0)
    return f.sum(1)


def run(*arms):
    Q = cases()
    C = np.stack([q[2] for q in Q])
    P.mkdir(parents=True, exist_ok=True)
    print("plans", len({q[0] for q in Q}), "cases", len(Q), flush=True)
    Z = np.zeros((len(Q), 22, 8), np.float32)
    for a in arms:
        t = time.time()
        if a == "extend":
            one = json.loads((O / "dev_hole.json").read_text())["choice"]
            W = np.stack([extend(c, 24, one) for c in C])[:, None]
        elif a == "nearest":
            import eval_dig as E

            W = E.Nearest()(C, Z)[:, None, 0]
        else:
            import eval_dig as E, torch

            if a == "joint":
                import mean_start as H

                W = H.sample(H.load(E.joint()), C, Z, K, 77)[:, :, 0]
                np.savez_compressed(P / f"{a}.npz", W=np.packbits(W, axis=-1))
                print(a, f"{time.time() - t:.0f}s", flush=True)
                continue
            from facts2_model import net
            from facts_model import Bound

            m = net(False)
            m.load_state_dict(
                torch.load(
                    ROOT / "runs" / dict(regress="regress_s0.pt", diffusion=E.best(), before="facts_v2_s0.pt")[a],
                    map_location=tp.dev,
                    weights_only=True,
                )
            )
            m.eval()
            if a == "regress":
                th = float(np.load(ROOT / "runs/dig_v3/regress_shivta.npz")["th"])
                W = (E.prob(m, C, Z)[:, 0] > th)[:, None]
            else:
                W = tp.sample(Bound(m, Z, K, 50), C, K, 77, 50)[:, :, 0]
        np.savez_compressed(P / f"{a}.npz", W=np.packbits(W, axis=-1))
        print(a, f"{time.time() - t:.0f}s", flush=True)


def score():
    Q = cases()
    arms = [a for a in ("extend", "nearest", "regress", "before", "diffusion", "joint") if (P / f"{a}.npz").exists()]
    W = {a: np.unpackbits(np.load(P / f"{a}.npz")["W"], axis=-1).astype(bool) for a in arms}
    R = {}
    cal = np.zeros((K, 2))
    pid = np.array([q[0] for q in Q])
    ok = np.array([q[1] for q in Q])
    rep = reports()
    for j, (_, _, c, m, t) in enumerate(Q):
        for a in arms:
            f = [f1(w | c[0], t, m) for w in W[a][j]]
            R.setdefault(a, []).append(np.mean(f) if f[0] is not None else np.nan)
            if len(W[a][j]) > 1:
                R.setdefault(a + " pick", []).append(f[int(np.argmax(alike(W[a][j])))] if f[0] is not None else np.nan)
        if "diffusion" in arms:
            q = W["diffusion"][j].mean(0)
            near = ni.distance_transform_edt(~t) <= 2
            far = m & (ni.distance_transform_edt(~c[0]) > 3)
            for k in range(1, K + 1):
                e = far & (q == k / K)
                cal[k - 1] += e.sum(), (e & near).sum()
    by = lambda a, S: np.array([np.nanmean(np.array(R[a])[(pid == i)]) for i in sorted(set(pid[S]))])
    r = np.random.default_rng(0)
    out = {}
    for name, S in (("passed QA", ok), ("all", np.ones(len(Q), bool))):
        V = {a: by(a, S) for a in R}
        n = len(next(iter(V.values())))
        B = r.integers(n, size=(5000, n))
        d = lambda a, b: dict(
            diff=round(float((V[a] - V[b]).mean()), 3),
            lo=round(float(np.quantile((V[a] - V[b])[B].mean(1), 0.05)), 3),
            hi=round(float(np.quantile((V[a] - V[b])[B].mean(1), 0.95)), 3),
            wins=int((V[a] > V[b]).sum()),
        )
        out[name] = dict(
            plans=n,
            cases=int(S.sum()),
            f1={a: round(float(v.mean()), 3) for a, v in V.items()},
            **(
                {
                    "D-1": d("diffusion pick", "nearest"),
                    "D-2": d("diffusion pick", "extend"),
                    "by report": {
                        k: gap(V["diffusion pick"], V[b], rep[sorted(set(pid[S]))])
                        for k, b in (("D-1", "nearest"), ("D-2", "extend"))
                    },
                }
                if "diffusion" in arms
                else {}
            ),
        )  # by report: לתיאור, נוסף ב-29.12 אחרי הפסיקה. הרווח שנרשם סופר תוכניות מאותו דו"ח כבלתי תלויות
    if "diffusion" in arms:
        s = cal[-2:].sum(0)
        out["agree 7 of 8"] = dict(cells=int(s[0]), right=round(float(s[1] / max(1, s[0])), 3))
        out["by agreement"] = [round(float(b / max(1, a)), 3) for a, b in cal]
    print(json.dumps(out, indent=1))
    (O / "real_dig.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def dev():
    """אורך ההמשכה לאזור חסר בתוך חפירה, נבחר על 20 בתי שבטה של הפיתוח, באותה הסתרה ובאותו מדד."""
    from period_data import shivta

    X, _ = shivta(False)
    Q = [(*hide(x[0], [40, i, s]), x[0]) for i, x in enumerate(X) for s in range(2)]
    S = {
        one: round(float(np.nanmean([f1(extend(c, 24, one), t, m) or 0 for c, m, t in Q])), 3)
        for one in (8, 12, 18, 24, 36, 48)
    }
    b = max(S, key=S.get)
    (O / "dev_hole.json").write_text(json.dumps(dict(choice=b, table=S)))
    print(b, S)


if __name__ == "__main__":
    import speed

    speed.fast()
    dict(dev=dev, run=run, score=score)[sys.argv[1]](*sys.argv[2:])

"""תיאור אמיתי -> תוכנית -> השוואה לשרטוט של אותו ארכאולוג. קריטריונים: results/real_text/criteria.md.

  python src/real_text.py read dev|test      # מודל השפה המקומי, נשמר במטמון
  python src/real_text.py plan dev|test      # סקיצות והשלמה
  python src/real_text.py score dev|test     # טבלת קרבה מול כל השרטוטים
שתי שיטות: הישנה (מלבן מלא, sketch.py) נשמרת ב-old.npz, והחדשה (מה ליד מה, relate.py) ב-plan.npz. בלי יחסים
בטקסט החדשה חוזרת לישנה.
"""

import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import report as rp, relate as rl
from from_report import facts_of

O = R / "out/real_text"
GEO = R.parent / "data/external"
DEV = dict(ummeljimal_xix="XIX", ummeljimal_iii="III", serjilla_vii="b1920_serjilla_VII")
TEST = dict(
    serjilla_ii="b1920_serjilla_II",
    serjilla_ix="b1920_serjilla_IX",
    serjilla_x="b1920_serjilla_X",
    dalloza_i="b1920_dalloza_I",
    dalloza_ii="b1920_dalloza_II",
    dalloza_iii="b1920_dalloza_III",
    kokaba="b1920_kokaba",
    khirbit_hass_i="b1903_p149_13",
    ruweha_small="b1903_p149_14",
    ruweha_villa_i="b1903_p151_15",
    der_sambil="b1903_p288_62",
)
ALL = {**DEV, **TEST}


def truths():
    """{שם: קירות בגודל מלא, 0.25 מ' לתא}."""
    from period_data import jimal

    J, ids = jimal()
    z = np.load(GEO / "period_sources/geometry/syria.npz")
    return {k: J[ids.index(v)][0] > 0 if v in ids else z[v][0] > 0 for k, v in ALL.items()}


def box(w):
    y, x = np.where(w)
    return w[y.min() : y.max() + 1, x.min() : x.max() + 1]


def near(p, t, tol=2):
    """F1 של קירות אחרי סיבוב ב-90 מעלות, קנה מידה והזזה. p, t: קירות. הכול על רשת שבה p בגודלו."""
    p = box(p)
    t = box(t)
    n = 200
    s0 = (np.prod(p.shape) / np.prod(t.shape)) ** 0.5
    P = np.zeros((n, n), bool)
    a, b = (n - p.shape[0]) // 2, (n - p.shape[1]) // 2
    P[a : a + p.shape[0], b : b + p.shape[1]] = p
    dp = ni.distance_transform_edt(~P) <= tol
    o = 0.0
    for k in range(4):
        q0 = np.rot90(t, k)
        for f in (0.8, 0.9, 1.0, 1.1, 1.25):
            h, w = (max(4, int(round(v * s0 * f))) for v in q0.shape)
            if max(h, w) > n - 12:
                continue
            q = np.asarray(Image.fromarray((q0 * 255).astype(np.uint8)).resize((w, h), Image.BOX)) > 100
            T = np.zeros((n, n), bool)
            T[(n - h) // 2 : (n - h) // 2 + h, (n - w) // 2 : (n - w) // 2 + w] = q
            dt = ni.distance_transform_edt(~T) <= tol
            np_, nt = P.sum(), T.sum()
            fp, ft = np.fft.rfft2(P), np.fft.rfft2(T)
            c = lambda x, y: np.fft.irfft2(x * np.conj(y), (n, n))
            pr = c(fp, np.fft.rfft2(dt)) / np_
            rc = c(np.fft.rfft2(dp), ft) / nt
            g = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
            m = np.r_[0:13, n - 12 : n]
            o = max(o, float(g[np.ix_(m, m)].max()))  # כל ההזזות עד 3 מ' בבת אחת
    return o


def relations(k, d):
    """היחסים שנקראו מהטקסט, אחרי אימות. מודל השפה רץ פעם אחת והתשובה הגולמית נשמרת."""
    t = (R / f"reports/butler/{k}.txt").read_text(encoding="utf-8")
    c = d / "rel.json"
    if not c.exists():
        c.write_text(json.dumps(rl.read(t), ensure_ascii=False, indent=1), encoding="utf-8")
    return rl.checked(json.loads(c.read_text(encoding="utf-8")), t)


def main(step, which):
    S = DEV if which == "dev" else TEST
    O.mkdir(parents=True, exist_ok=True)
    if step == "plan":
        from sketch import propose
        import torch, train_period as tp
        from facts2_model import net
        from from_report import clean

        m = net(False)
        m.load_state_dict(torch.load(tp.ROOT / "runs/facts_v2_s0.pt", map_location=tp.dev, weights_only=True))
        m.eval()
    for k in S:
        d = O / k
        d.mkdir(exist_ok=True)
        if step == "read":
            try:
                facts_of([R / f"reports/butler/{k}.txt"], d)
                L, bad = relations(k, d)
                print(k, "spaces", len(L), "dropped", bad, flush=True)
            except json.JSONDecodeError as e:
                print(k, "READ FAILED", e, flush=True)  # נספר ככישלון, לא נעלם
        if step == "plan" and (d / "facts_1.json").exists() and (d / "rel.json").exists():
            t = time.time()
            U, _ = facts_of([R / f"reports/butler/{k}.txt"], d)
            F = rp.rows(U)
            soft = rp.guessed(U, F)
            L, _ = relations(k, d)
            [f.unlink() for f in (d / "old.npz", d / "plan.npz") if f.exists()]
            if F[0, 0] or F[:, 5].any() or len(soft) > 1:
                P, E, _ = propose(m, F, 16, 2, 1.0, 3, soft=soft)
                np.savez_compressed(d / "old.npz", plan=np.stack([clean(q) for q in P[:8]]))
            if rl.linked(L):
                N = rl.propose(m, F, L, 16, 2, 1.0, 3)
                np.savez_compressed(
                    d / "plan.npz",
                    plan=np.stack([q[1] for q in N[:8]]),
                    fence=np.stack([q[2] for q in N[:8]]),
                    how="relate",
                )
                how = f"relate bad {int(N[0][0] // 100)}"
            elif (d / "old.npz").exists():
                np.savez_compressed(d / "plan.npz", plan=np.load(d / "old.npz")["plan"], how="sketch")
                how = "sketch"
            else:
                how = "NO SPACES"
            print(k, how, "spaces", sum(e["n"] for e in L), f"{time.time() - t:.0f}s", flush=True)
    if step == "score":
        [score(S, which, f) for f in ("old", "plan")]


def score(S, which, f):
    T = truths()
    keys = [k for k in ALL if (O / k / f"{f}.npz").exists()]
    M = {k: {j: round(near(np.load(O / k / f"{f}.npz")["plan"][0][0] > 0, T[j]), 3) for j in T} for k in keys}
    rows = []
    for k in S:
        if k not in M:
            rows.append(dict(name=k, own=None, pct=0.0, better=False))
            continue
        own = M[k][k]
        oth = [M[k][j] for j in T if j != k]
        col = [M[j][k] for j in M if j != k]
        rows.append(
            dict(
                name=k,
                own=own,
                others=round(float(np.mean(oth)), 3),
                pct=round(float(np.mean([own > v for v in oth])), 3),
                rank=1 + sum(v >= own for v in oth),
                better=bool(own > np.median(col)),
                other_texts=round(float(np.median(col)), 3),
            )
        )
    for q in rows:
        print(q)
    r = dict(
        which=which,
        method=f,
        pct=round(float(np.mean([q["pct"] for q in rows])), 3),
        better=sum(bool(q["better"]) for q in rows),
        n=len(rows),
        own=round(float(np.mean([q["own"] or 0 for q in rows])), 3),
    )
    r["pass"] = dict(R1=r["pct"] >= 0.7, R2=r["better"] >= 9) if which == "test" else None
    print("RESULT", r)
    (R / f"results/real_text/{which}{'_old' if f == 'old' else ''}.json").write_text(
        json.dumps(dict(summary=r, rows=rows, matrix=M), indent=1), encoding="utf-8"
    )
    Z = Image.new("RGB", (len(S) * 200, 420), "white")
    g = ImageDraw.Draw(Z)
    for i, k in enumerate(S):
        for y, w in (
            (14, T[k]),
            (216, np.load(O / k / f"{f}.npz")["plan"][0][0] > 0 if k in M else np.ones((9, 9), bool)),
        ):
            b = Image.fromarray(np.where(np.pad(box(w), 3), 0, 255).astype(np.uint8))
            b.thumbnail((190, 190))
            Z.paste(b, (200 * i + 4, y))
        g.text((200 * i + 4, 1), k, fill=(200, 0, 0))
    Z.save(O / f"{which}_{f}.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])

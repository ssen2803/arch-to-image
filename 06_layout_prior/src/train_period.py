"""ניסוי התקופה: אותו מודל, אותן דקות, אותן מסכות. ההבדל היחיד הוא מחולל הבתים (period / generic).
המבחן: בתים אמיתיים משבטה (גושים שמורים) ומאום אל-ג'ימאל. קריטריונים: results/period_v1/criteria.md
"""

import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from diffusion_pilot import DiffUNet, T_STEPS, cosine_alpha_bar, d4
from diffusion_v2 import keep_awake, min_snr_weight, save_state
from period_data import N, fixed_masks, jimal, mask, shivta, tiles

ROOT = Path(__file__).resolve().parents[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"


class FoldUNet(DiffUNet):
    """128x128 נכנס ויוצא; בפנים 64x64 עם 2x2 תאים מקופלים לערוצים. פי 3 מהיר יותר, באותה רזולוציית פלט."""

    def __init__(self, base=32):
        super().__init__(cin=20, cout=12, base=base)

    def forward(self, x, t, c):
        f = torch.nn.functional.pixel_unshuffle
        return torch.nn.functional.pixel_shuffle(super().forward(f(x, 2), t, f(c, 2)), 2)


net = lambda: FoldUNet().to(dev).to(memory_format=torch.channels_last)


def pins(c):
    """קיר: מוצמד במה שגלוי ובכל החלון. בתוך/חצר: תמיד נחזים."""
    vis, known = c[:, :1] > 0.5, c[:, 1:2] > 0.5
    f = torch.zeros_like(vis)
    return torch.cat([vis | known, f, f], 1), torch.cat([vis, f, f], 1).float() * 2 - 1


@torch.no_grad()
def sample(m, C, k, seed, steps=50, bs=64):
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=dev)
    ts = np.linspace(T_STEPS - 1, 0, steps).round().astype(int)
    out = np.zeros((len(C), k, 3, N, N), bool)
    F = [(i, j) for i in range(len(C)) for j in range(k)]
    for b in range(0, len(F), bs):
        q = F[b : b + bs]
        c = torch.from_numpy(C[[i for i, _ in q]]).to(dev).float()
        z = torch.stack(
            [torch.randn(3, N, N, generator=torch.Generator().manual_seed(seed + 1000 * i + j)) for i, j in q]
        ).to(dev)
        pin, val = pins(c)
        x = z.clone()
        for n, t in enumerate(ts):
            a = ab[t]
            p = ab[ts[n + 1]] if n + 1 < steps else torch.tensor(1.0, device=dev)
            x = torch.where(pin, a.sqrt() * val + (1 - a).sqrt() * z, x)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                e = m(x, torch.full((len(x),), float(t), device=dev), c).float()
            x0 = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(-1, 1)
            e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = p.sqrt() * x0 + (1 - p).sqrt() * e
        for (i, j), v in zip(q, torch.where(pin, val, x).cpu().numpy()):
            out[i, j] = v > 0
    return out


def f1(pred, true, free, tol=2):
    """F1 של קירות באזור הלא ידוע, בסובלנות של 0.5 מ' (2 תאים). מחזיר גם דיוק וכיסוי."""
    p, t = pred & free, true & free
    if not t.any():
        return None
    P = (p & (ni.distance_transform_edt(~t) <= tol)).sum() / max(1, p.sum()) if p.any() else 0.0
    R = (t & (ni.distance_transform_edt(~p) <= tol)).sum() / t.sum() if p.any() else 0.0
    return 2 * P * R / max(P + R, 1e-9), P, R


def evaluate(m, T, ids, per, k, seed=77, court=True):
    M = fixed_masks(T, per, 5)
    C = np.array([np.stack([v, kn]) for _, _, v, kn in M])
    D = sample(m, C, k, seed)
    rows = []
    for (i, mode, v, kn), d in zip(M, D):
        free = ~(v | kn)
        t = T[i]
        vote = d[:, 0].mean(0) >= 0.5
        s = [f1(x[0], t[0], free) for x in d]
        b = f1(vote, t[0], free)
        r = dict(
            id=ids[i],
            mode=mode,
            f1=float(np.mean([x[0] for x in s])),
            prec=float(np.mean([x[1] for x in s])),
            rec=float(np.mean([x[2] for x in s])),
            vote_f1=float(b[0]),
        )
        ag = d[:, 0].all(0) & free
        r["agree_prec"] = float((ag & (ni.distance_transform_edt(~t[0]) <= 2)).sum() / ag.sum()) if ag.any() else None
        if court and t[2].any():
            c = d[:, 2].mean(0) >= 0.5
            r["court_iou"] = float((c & t[2]).sum() / (c | t[2]).sum())
        rows.append(r)
    return rows


def summary(rows):
    o = {}
    for mode in ("window", "dropout"):
        for key in ("f1", "prec", "rec", "vote_f1", "agree_prec", "court_iou"):
            v = [r[key] for r in rows if r["mode"] == mode and r.get(key) is not None]
            o[f"{mode}_{key}"] = round(float(np.mean(v)), 4) if v else None
    return o


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--arm", choices=["period", "generic"], required=True)
    A("--minutes", type=float, default=150)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=20000)
    A("--lr", type=float, default=2e-4)
    A("--out", default=str(ROOT / "results/period_v1"))
    A("--resume", action="store_true")
    A("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    ck = ROOT / "runs" / f"period_v1_{a.arm}{'_smoke' if a.smoke else ''}.pt"
    st = Path(str(ck) + ".state")
    lf = open(out / "train.log", "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    t0 = time.time()
    X = tiles(a.arm, 400 if a.smoke else a.n)
    V = tiles(a.arm, 8 if a.smoke else 24, seed=9)
    log(f"{a.arm}: {len(X)} houses {time.time() - t0:.0f}s")
    torch.backends.cudnn.benchmark = True
    m, ema = net(), net()
    ema.load_state_dict(m.state_dict())
    ema.eval().requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.0, fused=dev == "cuda")
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=dev)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    step, sec, L = 0, 0.0, []
    if a.resume and st.exists():
        s = torch.load(st, map_location=dev, weights_only=False)
        m.load_state_dict(s["m"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step, sec = s["step"], s["sec"]
        rng.bit_generator.state = s["rng"]
        log(f"resume {step} {sec / 60:.1f} min")
    from concurrent.futures import ThreadPoolExecutor

    def batch(s):
        r = np.random.default_rng([s, 1])
        I = r.integers(len(X), size=a.bs)
        return np.stack([X[i] for i in I]), np.stack(
            [np.stack(mask(X[i], "window" if r.random() < 0.5 else "dropout", r)) for i in I]
        )

    ex = ThreadPoolExecutor(4)
    q = [ex.submit(batch, step + i) for i in range(8)]
    keep_awake(True)
    snap = lambda sc: save_state(
        st, m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, sec=sc, rng=rng.bit_generator.state
    )
    t1 = time.time()
    while sec + time.time() - t1 < a.minutes * 60:
        y, c = q.pop(0).result()
        q.append(ex.submit(batch, step + 8))
        k = int(rng.integers(8))
        y = d4(torch.from_numpy(y).to(dev).float(), k) * 2 - 1
        c = d4(torch.from_numpy(c).to(dev).float(), k)
        t = torch.randint(0, T_STEPS, (a.bs,), device=dev)
        e = torch.randn_like(y)
        w = ab[t][:, None, None, None]
        x = (w.sqrt() * y + (1 - w).sqrt() * e).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            p = m(x, t.float(), c)
        fr = (~pins(c)[0]).float()
        loss = (min_snr_weight(ab[t], 5.0)[:, None, None, None] * fr * (p.float() - e) ** 2).sum() / fr.sum()
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, (step + 1) / 500)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        dc = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - dc)
        L.append(loss.detach())
        step += 1
        if step % (100 if a.smoke else 1000) == 0:
            log(
                f"step {step} loss {torch.stack(L[-1000:]).mean().item():.4f} ({(sec + time.time() - t1) / 60:.1f} min)"
            )
            L = L[-1000:]
        if step % 5000 == 0:
            snap(sec + time.time() - t1)
    sec += time.time() - t1
    snap(sec)
    torch.save(ema.state_dict(), ck)
    log(
        f"done {step} steps {sec / 60:.1f} min, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB"
        if dev == "cuda"
        else "done"
    )
    R = {"val_own": evaluate(ema, V, [f"v{i}" for i in range(len(V))], 1, 2 if a.smoke else 4)}
    if a.smoke:
        log(f"smoke, own val only: {summary(R['val_own'])}")
        keep_awake(False)
        return  # בדיקת עשן לא נוגעת במבחן
    S, si = shivta(True)
    J, ji = jimal()
    R["shivta_hold"] = evaluate(ema, S, si, 4, 8)
    R["umm_el_jimal"] = evaluate(ema, J, ji, 4, 8, court=False)
    for n, r in R.items():
        log(f"{n}: {summary(r)}")
    (out / "results.json").write_text(
        json.dumps(
            dict(arm=a.arm, steps=step, minutes=sec / 60, rows=R, summary={n: summary(r) for n, r in R.items()}),
            indent=1,
        ),
        encoding="utf-8",
    )
    keep_awake(False)


if __name__ == "__main__":
    main()

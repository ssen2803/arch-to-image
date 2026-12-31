"""אימון המשך לטקסט בלבד. קריטריונים: results/text_v1/criteria.md. נקטע וממשיך."""

import argparse, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import facts2_data as D, train_period as tp
from diffusion_pilot import T_STEPS, cosine_alpha_bar
from diffusion_v2 import keep_awake, min_snr_weight, save_state
from facts2_model import net
from groups_data import mask
from train_facts import d4np

R = tp.ROOT
dev = tp.dev


def said(f, r):
    """מה שדו"ח היה כותב: בלי הסטת מידות. 10% בלי כלום."""
    f = f.copy()
    u = r.random()
    if u < 0.1:
        return np.zeros_like(f)
    keep = r.random(len(f)) < 0.85
    k = int(r.integers(0, 9))
    keep[D.RO :] = (np.arange(D.M - D.RO) < k) if r.random() < 0.5 else r.random(D.M - D.RO) < k / 8
    f = D.quant(f)
    f[~keep] = 0
    o = np.isin(f[:, 0], D.OBJ)
    nv = o & (r.random(len(f)) < 0.15)
    f[nv, 1:3] = 0
    f[nv, 5] = 0
    nd = o & (r.random(len(f)) < 0.15)
    f[nd, 3:5] = 0
    f[nd, 6] = 0
    f[:, 7] = 0
    return f


def example(x, f, r):
    k = int(r.integers(8))
    x = d4np(x, k)
    return (
        x,
        np.zeros((2, 128, 128), bool)
        if r.random() < 0.8
        else np.stack(mask(x, "window" if r.random() < 0.5 else "dropout", r)),
        said(D.turn(f, k), r),
    )


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--minutes", type=float, default=60)
    P.add_argument("--bs", type=int, default=32)
    P.add_argument("--smoke", action="store_true")
    a = P.parse_args()
    ck = R / f"runs/text_v1_{'smoke' if a.smoke else 's0'}.pt"
    st = Path(str(ck) + ".state")
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    if ck.exists() and not a.smoke:
        return log("checkpoint exists")
    X, F, _ = D.pool(100 if a.smoke else 8000, 20)
    q4 = len(X) // 4
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    w0 = torch.load(R / "runs/facts_v2_s0.pt", map_location=dev, weights_only=True)
    m, ema = net(False), net(False)
    m.load_state_dict(w0)
    ema.load_state_dict(w0)
    ema.eval().requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.0, fused=dev == "cuda")
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=dev)
    step, sec, L = 0, 0.0, []
    if st.exists() and not a.smoke:
        s = torch.load(st, map_location=dev, weights_only=False)
        m.load_state_dict(s["m"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step, sec = s["step"], s["sec"]
        log(f"resume {step}")

    def batch(s):
        r = np.random.default_rng([s, 9])
        I = np.concatenate([r.integers(q4, size=a.bs // 4) + k * q4 for k in range(4)])
        return [np.stack(v) for v in zip(*[example(X[i], F[i], r) for i in I])]

    ex = ThreadPoolExecutor(4)
    q = [ex.submit(batch, step + i) for i in range(8)]
    t1 = time.time()
    while sec + time.time() - t1 < a.minutes * 60:
        y, c, f = (torch.from_numpy(v).to(dev).float() for v in q.pop(0).result())
        q.append(ex.submit(batch, step + 8))
        y = y * 2 - 1
        t = torch.randint(0, T_STEPS, (a.bs,), device=dev)
        e = torch.randn_like(y)
        w = ab[t][:, None, None, None]
        x = (w.sqrt() * y + (1 - w).sqrt() * e).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            p = m(x, t.float(), c, f)
        fr = (~tp.pins(c)[0]).float()
        loss = (min_snr_weight(ab[t], 5.0)[:, None, None, None] * fr * (p.float() - e) ** 2).sum() / fr.sum()
        opt.param_groups[0]["lr"] = 1e-4 * min(1.0, (step + 1) / 300)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(m.parameters()), 1 - min(0.9995, (1 + step) / (10 + step))
            )
        L.append(loss.detach())
        step += 1
        if step % (20 if a.smoke else 500) == 0:
            log(f"step {step} loss {torch.stack(L[-500:]).mean():.4f} ({(sec + time.time() - t1) / 60:.1f} min)")
            keep_awake(True)
        if step % 3000 == 0:
            save_state(
                st, m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, sec=sec + time.time() - t1
            )
    torch.save(ema.state_dict(), ck)
    log(f"done {step} steps")


if __name__ == "__main__":
    main()

"""facts_v3: אותו מודל כמו facts_v2, ממשיך ממנו, אבל לומד להשלים חפירות: תעלה, חור באמצע, ריבועים של 5 מ',
ורעש של קריאת תוכנית (dig_masks.py).
קריטריונים: results/dig_v3/criteria.md. נקטע וממשיך. כל שעה נשמר עותק לבחירה על בתי הפיתוח (dev_dig.py).

  python src/train_facts3.py --minutes 240        python src/train_facts3.py --smoke
  python src/train_facts3.py --regress            # הבסיס להשוואה: הכול זהה, אבל ניחוש אחד (BCE) במקום דגימה מרעש
"""

import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from torch.nn import functional as Fn

sys.path.insert(0, str(Path(__file__).parent))
import dig_masks as M, facts2_data as D, speed, train_period as tp
from diffusion_pilot import T_STEPS, cosine_alpha_bar
from diffusion_v2 import keep_awake, min_snr_weight, save_state
from facts2_model import NEW, ground_loss, net
from train_facts import d4np
from train_facts2 import LAM

ROOT = tp.ROOT
dev = tp.dev
O = ROOT / "results/dig_v3"
KEEP = 60


def example(x, f, z, r):
    k = int(r.integers(8))
    x = d4np(x, k)
    f = D.drop(D.turn(f, k), r)
    return x, M.train_mask(x, r), f, d4np(z, k)


POOL = {}


def load_pool(path):
    speed.fast(True)
    z = np.load(path)
    POOL.update({k: z[k] for k in "XFZ"})  # כל תהליך מחזיק את המאגר דחוס (240MB)


def batch(s, bs, seed):
    """אצווה אחת: כמות שווה מכל קבוצה. נוצרת בתהליך נפרד, כי הכנת המסכות (150 אלפיות השנייה לאצווה) האטה את
    כרטיס המסך."""
    r = np.random.default_rng([s, 6, seed])
    q = len(POOL["X"]) // 4
    I = np.concatenate([r.integers(q, size=bs // 4) + k * q for k in range(4)])
    u = lambda a: np.unpackbits(a, axis=-1).astype(bool)
    X, Z = u(POOL["X"][I]), u(POOL["Z"][I])
    return [np.stack(v) for v in zip(*[example(x, f, z, r) for x, f, z in zip(X, POOL["F"][I], Z)])]


def start(base):
    m = net(False)
    m.load_state_dict(torch.load(ROOT / f"runs/{base}.pt", map_location=dev, weights_only=True))
    return m


def guess(m, c, f, heat=False):
    """הבסיס: מעבר אחד ברשת בלי רעש. לוגיט לכל תא ולכל ערוץ."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        return m(
            torch.zeros(len(c), 3, *c.shape[-2:], device=dev).contiguous(memory_format=torch.channels_last),
            torch.full((len(c),), float(T_STEPS - 1), device=dev),
            c,
            f,
            heat,
        )


def train(a, log):
    name = ("regress" if a.regress else "facts_v3") + ("_smoke" if a.smoke else f"_s{a.seed}")
    ck = ROOT / f"runs/{name}.pt"
    st = Path(str(ck) + ".state")
    if ck.exists() and not a.smoke:
        log("checkpoint exists, skip training")
        return
    n = 100 if a.smoke else a.n
    D.pool(n, 20)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    m, ema = start(a.base), start(a.base)
    ema.eval().requires_grad_(False)
    new = [p for n, p in m.named_parameters() if n.split(".")[0] in NEW]
    ids = {id(p) for p in new}
    opt = torch.optim.AdamW(
        [dict(params=[p for p in m.parameters() if id(p) not in ids], base=1e-4), dict(params=new, base=1e-4)],
        weight_decay=0.0,
        fused=dev == "cuda",
    )
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=dev)
    step, sec, L = 0, 0.0, []
    if st.exists() and not a.smoke:
        s = torch.load(st, map_location=dev, weights_only=False)
        m.load_state_dict(s["m"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step, sec = s["step"], s["sec"]
        log(f"resume {step} {sec / 60:.1f} min")
    ex = ProcessPoolExecutor(4, initializer=load_pool, initargs=(str(ROOT / f"runs/facts2_pool_{n}_20.npz"),))
    q = [ex.submit(batch, step + i, a.bs, a.seed) for i in range(12)]
    q[0].result()
    snap = lambda sc: save_state(st, m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, sec=sc)
    t1 = time.time()
    hour = int(sec // (KEEP * 60))
    end = a.minutes * 60
    while (now := sec + time.time() - t1) < end:
        y, c, f, z = (torch.from_numpy(v).to(dev).float() for v in q.pop(0).result())
        q.append(ex.submit(batch, step + 12, a.bs, a.seed))
        on = ((f[..., 0] > 0) & z.flatten(2).any(-1)).float()
        fr = (~tp.pins(c)[0]).float()
        if a.regress:
            p, K = guess(m, c, f, True)
            d = (Fn.binary_cross_entropy_with_logits(p.float(), y, reduction="none") * fr).sum() / fr.sum()
        else:
            y = y * 2 - 1
            t = torch.randint(0, T_STEPS, (a.bs,), device=dev)
            e = torch.randn_like(y)
            w = ab[t][:, None, None, None]
            x = (w.sqrt() * y + (1 - w).sqrt() * e).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                p, K = m(x, t.float(), c, f, True)
            d = (min_snr_weight(ab[t], 5.0)[:, None, None, None] * fr * (p.float() - e) ** 2).sum() / fr.sum()
        g = ground_loss(K, z, on)
        loss = d + LAM * g
        for h in opt.param_groups:
            h["lr"] = (
                h["base"] * min(1.0, (step + 1) / 500) * min(1.0, max(0.1, (end - now) / (0.25 * end)))
            )  # ברבע האחרון קצב הלמידה יורד, כדי שהמשקולות יתייצבו
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        dc = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - dc)
        L.append(torch.stack([d.detach(), g.detach()]))
        step += 1
        if step % (10 if a.smoke else 1000) == 0:
            v = torch.stack(L[-1000:]).mean(0).tolist()
            log(f"step {step} loss {v[0]:.4f} place {v[1]:.3f} ({(sec + time.time() - t1) / 60:.1f} min)")
            L = L[-1000:]
        if step % 5000 == 0 and not a.smoke:
            snap(sec + time.time() - t1)
        if (k := int((sec + time.time() - t1) // (KEEP * 60))) > hour and not a.smoke:
            hour = k
            torch.save(ema.state_dict(), ROOT / f"runs/{name}_h{k}.pt")
            log(f"kept hour {k}")
    sec += time.time() - t1
    torch.save(ema.state_dict(), ck)
    log(f"done {step} steps {sec / 60:.1f} min")
    ex.shutdown(cancel_futures=True)


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    A = P.add_argument
    A("--minutes", type=float, default=240)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=8000)
    A("--seed", type=int, default=0)
    A("--base", default="facts_v2_s0")
    A("--smoke", action="store_true")
    A("--regress", action="store_true")
    a = P.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    a.minutes = 1.0 if a.smoke else a.minutes
    lf = open(
        O / ("smoke.log" if a.smoke else "train_regress.log" if a.regress else "train.log"), "a", encoding="utf-8"
    )

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    speed.fast()
    keep_awake(True)
    train(a, log)
    keep_awake(False)

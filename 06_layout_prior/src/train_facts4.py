"""אימונים על מה שהיישום רואה באמת (app_view.py): קירות בלבד, בלי לדעת מה נחפר ואיפה המבנה יושב, ברשת של 40 מ'.
קריטריונים: results/app_v4/criteria_2.md, criteria_3.md. נקטע וממשיך. עותקים נשמרים בדרך לבחירה על מבני הפיתוח
(app_test.py).

  python src/train_facts4.py --regress --minutes 120     # plain_v4: ניחוש אחד לכל המבנה (BCE), ממשיך מ-regress_s0
  python src/train_facts4.py --regress --minutes 120 --view worn --base plain_v4_s0
      # plain_v5: אותו דבר, והקירות שנמצאו שבורים ועבים כמו בחפירות אמיתיות (worn_view.py)
  python src/train_facts4.py --minutes 180 --view worn --base facts_v3_s0 --guess plain_v5_s0_h4
      # facts_v5: הדיפוזיה, על אותו קלט, והיא רואה גם את הניחוש של הרשת הרגילה (mean_start.py)
"""

import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import app_view as A, facts2_data as D, speed, train_period as tp, worn_view
from diffusion_pilot import T_STEPS, cosine_alpha_bar
from diffusion_v2 import keep_awake, min_snr_weight, save_state
from facts2_model import NEW, ground_loss, read, wider
from torch.nn import functional as Fn
from train_facts3 import guess
from train_facts2 import LAM
from wide import widen

ROOT, dev = tp.ROOT, tp.dev
O = ROOT / "results/app_v4"
POOL = {}
HIDE = 0.1  # באיזה חלק מהדוגמאות הדיפוזיה לא רואה את הניחוש


def load_pool(path):
    speed.fast(True)
    z = np.load(path)
    POOL.update({k: z[k] for k in "XFZ"})


def batch(s, bs, seed, view="app", stream=None):
    r = np.random.default_rng([s, stream or (8 if view == "worn" else 7), seed])
    V = worn_view if view == "worn" else A
    q = len(POOL["X"]) // 4
    I = np.concatenate([r.integers(q, size=bs // 4) + k * q for k in range(4)])
    u = lambda a: np.unpackbits(a, axis=-1).astype(bool)
    X, Z = u(POOL["X"][I]), u(POOL["Z"][I])
    return [np.stack(v) for v in zip(*[V.example(x, f, z, r) for x, f, z in zip(X, POOL["F"][I], Z)])]


def start(base, more=False):
    m = read(ROOT / f"runs/{base}.pt")
    return widen(wider(m) if more and m.inc.in_channels == 20 else m, A.N)


@torch.no_grad()
def seen(first, c, f):
    """מה שהדיפוזיה רואה: הקירות, מה שידוע, והניחוש של הרשת הרגילה (בין 1- ל-1). מדי פעם הניחוש מוסתר."""
    return torch.cat(
        [c, (guess(first, c, f).float().sigmoid() * 2 - 1) * (torch.rand(len(c), 1, 1, 1, device=c.device) >= HIDE)], 1
    )


def train(a, log):
    name = (
        ("plain" if a.regress else "facts")
        + ("_v5" if a.view == "worn" else "_v4")
        + ("_smoke" if a.smoke else f"_s{a.seed}")
    )
    ck = ROOT / f"runs/{name}.pt"
    st = Path(str(ck) + ".state")
    if ck.exists() and not a.smoke:
        log("checkpoint exists, skip training")
        return
    D.pool(a.n, 20)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    m, ema = start(a.base, bool(a.guess)), start(a.base, bool(a.guess))
    ema.eval().requires_grad_(False)
    first = start(a.guess).eval().requires_grad_(False) if a.guess else None
    go = (a.bs, a.seed, a.view, 9 if a.guess else None)  # 9: דוגמאות שהרשת הרגילה לא ראתה באימון שלה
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
    ex = ProcessPoolExecutor(a.workers, initializer=load_pool, initargs=(str(ROOT / f"runs/facts2_pool_{a.n}_20.npz"),))
    q = [ex.submit(batch, step + i, *go) for i in range(12)]
    q[0].result()
    snap = lambda sc: save_state(st, m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, sec=sc)
    t1 = time.time()
    part = int(sec // (a.keep * 60))
    end = a.minutes * 60
    log(f"start {name} from {a.base} N={A.N} bs={a.bs} top={a.top}" + (f" guess={a.guess}" if a.guess else ""))
    while (now := sec + time.time() - t1) < end:
        y, c, f, z = (torch.from_numpy(v).to(dev).float() for v in q.pop(0).result())
        q.append(ex.submit(batch, step + 12, *go))
        on = ((f[..., 0] > 0) & z.flatten(2).any(-1)).float()
        fr = (~tp.pins(c)[0]).float()
        if a.regress:
            p, K = guess(m, c, f, True)
            d = (Fn.binary_cross_entropy_with_logits(p.float(), y, reduction="none") * fr).sum() / fr.sum()
        else:
            y = y * 2 - 1
            t = torch.randint(0, a.top, (a.bs,), device=dev)
            e = torch.randn_like(y)
            w = ab[t][:, None, None, None]
            x = (w.sqrt() * y + (1 - w).sqrt() * e).contiguous(memory_format=torch.channels_last)
            s = c if first is None else seen(first, c, f)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                p, K = m(x, t.float(), s, f, True)
            d = (min_snr_weight(ab[t], 5.0)[:, None, None, None] * fr * (p.float() - e) ** 2).sum() / fr.sum()
        g = ground_loss(K, z, on)
        loss = d + LAM * g
        for h in opt.param_groups:
            h["lr"] = h["base"] * min(1.0, (step + 1) / 500) * min(1.0, max(0.1, (end - now) / (0.25 * end)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        dc = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - dc)
        L.append(torch.stack([d.detach(), g.detach()]))
        step += 1
        if step % (2 if a.smoke else 1000) == 0:
            v = torch.stack(L[-1000:]).mean(0).tolist()
            log(f"step {step} loss {v[0]:.4f} place {v[1]:.3f} ({(sec + time.time() - t1) / 60:.1f} min)")
            L = L[-1000:]
        if step % 5000 == 0 and not a.smoke:
            snap(sec + time.time() - t1)
        if (k := int((sec + time.time() - t1) // (a.keep * 60))) > part and not a.smoke:
            part = k
            torch.save(ema.state_dict(), ROOT / f"runs/{name}_h{k}.pt")
            log(f"kept part {k}")
    sec += time.time() - t1
    torch.save(ema.state_dict(), ck)
    log(f"done {step} steps {sec / 60:.1f} min")
    ex.shutdown(cancel_futures=True)


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    X = P.add_argument
    X("--minutes", type=float, default=240)
    X("--bs", type=int, default=32)
    X("--n", type=int, default=8000)
    X("--seed", type=int, default=0)
    X("--base")
    X("--smoke", action="store_true")
    X("--workers", type=int, default=4)
    X("--regress", action="store_true")
    X("--top", type=int, default=T_STEPS)
    X("--keep", type=float, default=60)
    X("--view", choices=["app", "worn"], default="app")
    X("--guess", help="הרשת הרגילה שהדיפוזיה רואה את הניחוש שלה")
    a = P.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        a.minutes, a.n, a.workers = 0.7, 100, 1
    if not a.base and a.regress:
        a.base = "regress_s0"
    if not a.base:
        f = ROOT / "results/dig_v3/choice.json"
        a.base = json.loads(f.read_text())["name"] if f.exists() else "facts_v2_s0"
    lf = open(
        O
        / (
            "smoke.log"
            if a.smoke
            else ("train_worn.log" if a.view == "worn" else "train_plain.log")
            if a.regress
            else "train.log"
        ),
        "a",
        encoding="utf-8",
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

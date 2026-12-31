"""מודל רב-תקופתי: אותה רשת ואותו זמן כמו period_v1, עם תווית תקופה. בלי הצהרה בטקסט התווית היא UNK.
קריטריונים: results/multi_v1/criteria.md. שלבים: אימון (--train), הערכה מול period ו-generic (--eval).
"""

import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import train_period as tp
from diffusion_pilot import T_STEPS, cosine_alpha_bar, d4
from diffusion_v2 import keep_awake, min_snr_weight, save_state
from multi_data import BYZ, ISL, NAMES, ROM, UNK, levant_islamic, pool, roman, split_pompeii
from period_data import jimal, mask, shivta

ROOT = tp.ROOT
dev = tp.dev
O = ROOT / "results/multi_v1"


class LabelUNet(tp.FoldUNet):
    def __init__(self):
        super().__init__()
        self.lab = torch.nn.Embedding(len(NAMES), 128)
        torch.nn.init.normal_(self.lab.weight, std=0.02)

    def forward(self, x, t, c, lab):
        f, g = torch.nn.functional.pixel_unshuffle, torch.nn.functional.pixel_shuffle
        return g(super(tp.FoldUNet, self).forward(f(x, 2), t, f(c, 2), te_extra=self.lab(lab)), 2)


class Fixed:  # עוטף מודל בתווית קבועה, כדי להשתמש באותה הערכה בדיוק
    def __init__(self, m, lab):
        self.m, self.lab = m, lab

    def __call__(self, x, t, c):
        return self.m(x, t, c, torch.full((len(x),), self.lab, device=x.device))


net = lambda: LabelUNet().to(dev).to(memory_format=torch.channels_last)


def train(a, log):
    O.mkdir(parents=True, exist_ok=True)
    tag = "smoke" if a.smoke else f"s{a.seed}"
    ck = ROOT / f"runs/multi_v1_{tag}.pt"
    st = Path(str(ck) + ".state")
    if ck.exists() and not a.smoke:
        log("checkpoint exists, skip training")
        return
    t0 = time.time()
    X, Y, C = pool(60 if a.smoke else a.n, a.seed)
    log(f"pool {len(X)} {time.time() - t0:.0f}s")
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    m, ema = net(), net()
    ema.load_state_dict(m.state_dict())
    ema.eval().requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.0, fused=dev == "cuda")
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=dev)
    step, sec, L = 0, 0.0, []
    if st.exists() and not a.smoke:
        s = torch.load(st, map_location=dev, weights_only=False)
        m.load_state_dict(s["m"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step, sec = s["step"], s["sec"]
        log(f"resume {step} {sec / 60:.1f} min")

    def batch(s):
        r = np.random.default_rng([s, 2, a.seed])
        q = len(X) // 4
        I = np.concatenate([r.integers(q, size=a.bs // 4) + k * q for k in range(4)])  # רבע מכל מקור
        lab = np.where(r.random(a.bs) < a.p_unk, UNK, Y[I])
        return (
            X[I],
            np.stack([np.stack(mask(X[i], "window" if r.random() < 0.5 else "dropout", r)) for i in I]),
            lab,
            C[I],
            int(r.integers(8)),
        )

    ex = ThreadPoolExecutor(4)
    q = [ex.submit(batch, step + i) for i in range(8)]
    snap = lambda sc: save_state(st, m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, sec=sc)
    t1 = time.time()
    while sec + time.time() - t1 < a.minutes * 60:
        y, c, lab, known, k = q.pop(0).result()
        q.append(ex.submit(batch, step + 8))
        y = d4(torch.from_numpy(y).to(dev).float(), k) * 2 - 1
        c = d4(torch.from_numpy(c).to(dev).float(), k)
        lab = torch.from_numpy(lab).long().to(dev)
        t = torch.randint(0, T_STEPS, (a.bs,), device=dev)
        e = torch.randn_like(y)
        w = ab[t][:, None, None, None]
        x = (w.sqrt() * y + (1 - w).sqrt() * e).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            p = m(x, t.float(), c, lab)
        fr = (~tp.pins(c)[0]).float()
        fr[:, 2] *= torch.from_numpy(known).to(dev).float()[:, None, None]
        loss = (
            min_snr_weight(ab[t], 5.0)[:, None, None, None] * fr * (p.float() - e) ** 2
        ).sum() / fr.sum()  # חצר לא מתועדת = לא נמדדת
        for g in opt.param_groups:
            g["lr"] = 2e-4 * min(1.0, (step + 1) / 500)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        dc = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - dc)
        L.append(loss.detach())
        step += 1
        if step % (50 if a.smoke else 1000) == 0:
            log(
                f"step {step} loss {torch.stack(L[-1000:]).mean().item():.4f} ({(sec + time.time() - t1) / 60:.1f} min)"
            )
            L = L[-1000:]
        if step % 5000 == 0:
            snap(sec + time.time() - t1)
    sec += time.time() - t1
    snap(sec)
    torch.save(ema.state_dict(), ck)
    log(f"done {step} steps {sec / 60:.1f} min")


def boot(d):
    d = np.array(d)
    b = d[np.random.default_rng(0).integers(len(d), size=(10000, len(d)))].mean(1)
    return dict(
        diff=float(d.mean()),
        lo=float(np.quantile(b, 0.05)),
        hi=float(np.quantile(b, 0.95)),
        n=len(d),
        wins=int((d > 0).sum()),
    )


def evaluate(a, log):
    import random

    S, si = shivta(True)
    J, ji = jimal()
    I = levant_islamic()
    _, te = split_pompeii()
    R = np.stack([roman(b, random.Random(0), True) for b in te])
    T = {
        "shivta_hold": (S, si, BYZ),
        "umm_el_jimal": (J, ji, BYZ),
        "levant_islamic": (np.stack(list(I.values())), list(I), ISL),
        "pompeii_hold": (R, [str(b[2]) for b in te], ROM),
    }

    def ld(f, m):
        m.load_state_dict(torch.load(ROOT / "runs" / f, map_location=dev, weights_only=True))
        return m.eval()

    mm = ld(f"multi_v1_s{a.seed}.pt", net())
    models = {
        "byz_only": ld("period_v1_period.pt", tp.net()),
        "generic": ld("period_v1_generic.pt", tp.net()),
        **{f"multi_{n}": Fixed(mm, i) for i, n in enumerate(NAMES)},
    }
    F = {}
    for t, (X, ids, _) in T.items():
        for k, m in models.items():
            rows = tp.evaluate(m, X, ids, 4, 8, court=False)
            F.setdefault(t, {})[k] = {i: float(np.mean([r["f1"] for r in rows if r["id"] == i])) for i in ids}
            log(f"{t} {k} F1 {np.mean(list(F[t][k].values())):.4f}")
    d = lambda t, x, y: [F[t][x][i] - F[t][y][i] for i in F[t][x]]
    v = dict(
        M1=boot(d("levant_islamic", "multi_unknown", "byz_only") + d("pompeii_hold", "multi_unknown", "byz_only")),
        M2=boot(d("shivta_hold", "multi_byzantine", "byz_only")),
        M3=boot(d("shivta_hold", "multi_unknown", "multi_byzantine")),
        M4=boot(d("levant_islamic", "multi_unknown", "byz_only")),
    )
    v["M1"]["ok"] = v["M1"]["diff"] > 0 and v["M1"]["lo"] > 0
    v["M2"]["ok"] = v["M2"]["diff"] >= -0.03
    v["M3"]["ok"] = v["M3"]["diff"] >= -0.05
    v["M4"]["ok"] = v["M4"]["diff"] > 0
    v["VERDICT"] = v["M1"]["ok"] and v["M2"]["ok"] and v["M3"]["ok"]
    (O / f"results_s{a.seed}.json").write_text(json.dumps(dict(f1=F, verdict=v), indent=1), encoding="utf-8")
    log("verdict " + json.dumps(v))


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    A = P.add_argument
    A("--train", action="store_true")
    A("--eval", action="store_true")
    A("--smoke", action="store_true")
    A("--minutes", type=float, default=150)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=5000)
    A("--seed", type=int, default=0)
    A("--p-unk", type=float, default=0.5)
    a = P.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    lf = open(O / ("smoke.log" if a.smoke else f"train_s{a.seed}.log"), "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    keep_awake(True)
    if a.train:
        train(a, log)
    if a.eval:
        evaluate(a, log)
    keep_awake(False)

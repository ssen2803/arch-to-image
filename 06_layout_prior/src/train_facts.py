"""אימון והערכה של מודל העובדות. קריטריונים: results/facts_v1/criteria.md. נקטע וממשיך מהמצב השמור."""

import argparse, csv, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import train_period as tp
from diffusion_pilot import T_STEPS, cosine_alpha_bar
from diffusion_v2 import keep_awake, min_snr_weight, save_state
from facts_data import ROOM, book, drop, facts, facts_all, level, turn
from facts_model import Bound, net
from period_data import D as SH, fixed_masks, jimal, mask, shivta, tiles
from train_multi import boot

ROOT = tp.ROOT
dev = tp.dev
O = ROOT / "results/facts_v1"


def d4np(a, k):
    a = np.rot90(a, k % 4, axes=(-2, -1))
    return (a[..., ::-1] if k >= 4 else a).copy()


def data(n, seed, log):
    p = ROOT / f"runs/facts_pool_{n}_{seed}.npz"
    if p.exists():
        z = np.load(p)
        return np.unpackbits(z["X"], axis=-1).astype(bool), z["F"]
    t = time.time()
    X = tiles("period", n, seed)
    log(f"tiles {time.time() - t:.0f}s")
    F = facts_all(X)
    np.savez(p, X=np.packbits(X, axis=-1), F=F)
    log(f"facts {time.time() - t:.0f}s")
    return X, F


def example(x, f, r):
    k = int(r.integers(8))
    x = d4np(x, k)
    return x, np.stack(mask(x, "window" if r.random() < 0.5 else "dropout", r)), drop(turn(f, k), r)


def train(a, log):
    tag = "smoke" if a.smoke else f"s{a.seed}"
    ck = ROOT / f"runs/facts_v1_{tag}.pt"
    st = Path(str(ck) + ".state")
    if ck.exists() and not a.smoke:
        log("checkpoint exists, skip training")
        return
    X, F = data(400 if a.smoke else a.n, a.seed, log)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    m, ema = net(), net()
    ema.load_state_dict(m.state_dict())
    ema.eval().requires_grad_(False)
    new = [p for n, p in m.named_parameters() if n.split(".")[0] in ("reader", "ld", "lu", "lm")]
    ids = {id(p) for p in new}
    old = [p for p in m.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW(
        [dict(params=old, base=1e-4), dict(params=new, base=2e-4)], weight_decay=0.0, fused=dev == "cuda"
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

    def batch(s):
        r = np.random.default_rng([s, 3, a.seed])
        return [np.stack(v) for v in zip(*[example(X[i], F[i], r) for i in r.integers(len(X), size=a.bs)])]

    ex = ThreadPoolExecutor(4)
    q = [ex.submit(batch, step + i) for i in range(8)]
    snap = lambda sc: save_state(st, m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, sec=sc)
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
        for g in opt.param_groups:
            g["lr"] = g["base"] * min(1.0, (step + 1) / 500)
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
                f"step {step} loss {torch.stack(L[-1000:]).mean().item():.5f} ({(sec + time.time() - t1) / 60:.1f} min)"
            )
            L = L[-1000:]
        if step % 5000 == 0:
            snap(sec + time.time() - t1)
    sec += time.time() - t1
    snap(sec)
    torch.save(ema.state_dict(), ck)
    log(f"done {step} steps {sec / 60:.1f} min, peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


def gap(d, g):
    """מרחק בין דגימה לעובדות basic: מידות, מספר חדרים, חצר."""
    f = facts(d)
    s = 0.0
    for i in range(3):
        if g[i, 0] and g[i, 5]:
            s += np.abs(np.log((f[i, 1:3] + 1) / (g[i, 1:3] + 1))).sum() if f[i, 0] else 3.0
    return s


def score(D, MM, T, ids, G=None):
    """F1 ממוצע לכל בית. אם יש G (עובדות basic): גם F1 של הדגימה שהבודק בוחר, וגם טעות במספר החדרים."""
    r = {}
    for j, ((i, _, v, kn), d) in enumerate(zip(MM, D)):
        free = ~(v | kn)
        s = [tp.f1(x[0], T[i][0], free)[0] for x in d]
        b = r.setdefault(ids[i], dict(f1=[], pick=[]))
        b["f1"].append(np.mean(s))
        if G is not None:
            b["pick"].append(s[int(np.argmin([gap(x, G[j]) for x in d]))])
    return {k: {q: float(np.mean(v)) for q, v in b.items() if v} for k, b in r.items()}


def evaluate(a, log):
    per, k = (1, 2) if a.smoke else (4, 8)
    steps = 50
    m = net(False)
    m.load_state_dict(
        torch.load(
            ROOT / f"runs/facts_v1_{'smoke' if a.smoke else f's{a.seed}'}.pt", map_location=dev, weights_only=True
        )
    )
    m.eval()
    base = tp.net()
    base.load_state_dict(torch.load(ROOT / "runs/period_v1_period.pt", map_location=dev, weights_only=True))
    base.eval()
    V = tiles("period", 4 if a.smoke else 16, 9)
    sets = {"val_own": (V, [f"v{i}" for i in range(len(V))], 1, ("none", "basic"))}
    if not a.smoke:  # בדיקת עשן לא נוגעת במבחן
        S, si = shivta(True)
        J, ji = jimal()
        link = {
            r["plan_id"]: r
            for r in json.loads((SH / "link.json").read_text(encoding="utf-8"))
            if r["plan_id"] is not None
        }
        txt = {
            (r["block"], r["unit"]): r
            for r in csv.DictReader(open(ROOT.parent / "data/period_catalog/shivta_units.csv", encoding="utf-8-sig"))
        }
        sets.update(
            shivta_hold=(S, si, per, ("none", "basic", "shuffled", "excavated", "full", "book")),
            umm_el_jimal=(J, ji, per, ("none", "basic", "shuffled")),
        )
    R = {}
    for t, (T, ids, p, levels) in sets.items():
        MM = fixed_masks(T, p, 5)
        C = np.array([np.stack([v, kn]) for _, _, v, kn in MM])
        FF = [facts(T[i], v) for i, _, v, _ in MM]
        B = np.stack([level(f, "basic") for f in FF])
        n = len(T)
        first = {i: j for j, (i, *_) in reversed(list(enumerate(MM)))}
        R[t] = {"byz_only": score(tp.sample(base, C, k, 77, steps), MM, T, ids, B)}
        for l in levels:
            if l == "shuffled":
                G = np.stack([B[first[(i + max(1, n // 3)) % n]] for i, *_ in MM])
            elif l == "book":
                rec = [link[int(ids[i].split("_")[1])] for i in range(n)]
                X = [txt[(str(r["block"]), r["text_unit"])] for r in rec]
                G = np.stack([book(int(X[i]["rooms"]), int(X[i]["courts"])) for i, *_ in MM])
            else:
                G = np.stack([level(f, l) for f in FF])
            R[t][l] = score(
                tp.sample(Bound(m, G, k, steps), C, k, 77, steps), MM, T, ids, B if l in ("none", "basic") else None
            )
            log(f"{t} {l} F1 {np.mean([v['f1'] for v in R[t][l].values()]):.4f}")
            if l == "excavated":
                log(
                    f"excavated: rooms stated per mask {np.mean((G[:, :, 0] == ROOM).sum(1)):.1f}, no facts in {np.mean(~G[:, :, 0].any(1)):.2f}"
                )
        for l in ("byz_only", "none", "basic"):
            log(
                f"{t} {l} F1 {np.mean([v['f1'] for v in R[t][l].values()]):.4f}, checker pick {np.mean([v['pick'] for v in R[t][l].values()]):.4f}"
            )
    d = lambda t, x, y, q="f1", q2="f1": boot([R[t][x][i][q] - R[t][y][i][q2] for i in R[t][x]])
    if a.smoke:
        log("smoke eval ok")
        return
    s = "shivta_hold"
    v = dict(
        K1=d(s, "basic", "none"),
        K2=d(s, "basic", "shuffled"),
        K3=d(s, "none", "byz_only"),
        K4=d(s, "basic", "byz_only"),
    )
    v["K1"]["ok"] = v["K1"]["diff"] >= 0.03 and v["K1"]["lo"] > 0
    v["K2"]["ok"] = v["K2"]["lo"] > 0
    v["K3"]["ok"] = v["K3"]["diff"] >= -0.03
    v["K4"]["ok"] = v["K4"]["lo"] > 0
    v["VERDICT"] = all(v[x]["ok"] for x in ("K1", "K2", "K3", "K4"))
    e = {
        **{f"{x}-none": d(s, x, "none") for x in ("excavated", "full", "book")},
        "checker_byz_only": d(s, "byz_only", "byz_only", "pick"),
        "checker_basic": d(s, "basic", "basic", "pick"),
        "basic_checker-byz_checker": d(s, "basic", "byz_only", "pick", "pick"),
        "jimal basic-none": d("umm_el_jimal", "basic", "none"),
        "jimal basic-shuffled": d("umm_el_jimal", "basic", "shuffled"),
    }
    (O / f"results_s{a.seed}.json").write_text(json.dumps(dict(verdict=v, extra=e, rows=R), indent=1), encoding="utf-8")
    log("verdict " + json.dumps(v))
    log("extra " + json.dumps(e))


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    A = P.add_argument
    A("--smoke", action="store_true")
    A("--minutes", type=float, default=150)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=20000)
    A("--seed", type=int, default=0)
    A("--prepare", action="store_true")
    a = P.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    lf = open(O / ("smoke.log" if a.smoke else f"train_s{a.seed}.log"), "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    if a.prepare:
        data(a.n, a.seed, log)
        sys.exit()
    keep_awake(True)
    train(a, log)
    evaluate(a, log)
    keep_awake(False)

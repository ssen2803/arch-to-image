"""facts2: מודל שמקבל את מה שהדו"ח מתאר, ומצביע לכל עובדה על מקומה בתוכנית. קריטריונים:
results/facts_v2/criteria.md. נקטע וממשיך."""

import argparse, csv, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import facts2_data as D, train_groups as G, train_multi as T, train_period as tp
from diffusion_pilot import T_STEPS, cosine_alpha_bar
from diffusion_v2 import keep_awake, min_snr_weight, save_state
from eval_mau import crops
from facts2_model import NEW, ground_loss, net
from facts_model import Bound
from groups_data import EXT, NAMES, ROM, make, mask, real
from period_data import D as SH
from train_facts import d4np

ROOT = tp.ROOT
dev = tp.dev
O = ROOT / "results/facts_v2"
SITES = G.SITES
LAM = 0.002


def example(x, f, z, r):
    k = int(r.integers(8))
    x = d4np(x, k)
    f = D.drop(D.turn(f, k), r)
    return x, np.stack(mask(x, "window" if r.random() < 0.5 else "dropout", r)), f, d4np(z, k)


def ckpt(a):
    return ROOT / f"runs/facts_v2_{'smoke' if a.smoke else f's{a.seed}'}.pt"


def train(a, log):
    ck = ckpt(a)
    st = Path(str(ck) + ".state")
    if ck.exists() and not a.smoke:
        log("checkpoint exists, skip training")
        return
    X, F, Z = D.pool(100 if a.smoke else a.n, 20)
    q4 = len(X) // 4
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    m, ema = net(), net()
    ema.load_state_dict(m.state_dict())
    ema.eval().requires_grad_(False)
    new = [p for n, p in m.named_parameters() if n.split(".")[0] in NEW]
    ids = {id(p) for p in new}
    opt = torch.optim.AdamW(
        [dict(params=[p for p in m.parameters() if id(p) not in ids], base=1e-4), dict(params=new, base=2e-4)],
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

    def batch(s):
        r = np.random.default_rng([s, 4, a.seed])
        I = np.concatenate([r.integers(q4, size=a.bs // 4) + k * q4 for k in range(4)])
        return [np.stack(v) for v in zip(*[example(X[i], F[i], Z[i], r) for i in I])]

    ex = ThreadPoolExecutor(4)
    q = [ex.submit(batch, step + i) for i in range(8)]
    snap = lambda sc: save_state(st, m=m.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, sec=sc)
    t1 = time.time()
    while sec + time.time() - t1 < a.minutes * 60:
        y, c, f, z = (torch.from_numpy(v).to(dev).float() for v in q.pop(0).result())
        q.append(ex.submit(batch, step + 8))
        y = y * 2 - 1
        t = torch.randint(0, T_STEPS, (a.bs,), device=dev)
        e = torch.randn_like(y)
        w = ab[t][:, None, None, None]
        x = (w.sqrt() * y + (1 - w).sqrt() * e).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            p, K = m(x, t.float(), c, f, True)
        on = ((f[..., 0] > 0) & z.flatten(2).any(-1)).float()
        fr = (~tp.pins(c)[0]).float()
        d = (min_snr_weight(ab[t], 5.0)[:, None, None, None] * fr * (p.float() - e) ** 2).sum() / fr.sum()
        g = ground_loss(K, z, on)
        loss = d + LAM * g
        for h in opt.param_groups:
            h["lr"] = h["base"] * min(1.0, (step + 1) / 500)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        dc = min(0.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - dc)
        L.append(torch.stack([d.detach(), g.detach()]))
        step += 1
        if step % (50 if a.smoke else 1000) == 0:
            v = torch.stack(L[-1000:]).mean(0).tolist()
            log(f"step {step} loss {v[0]:.4f} place {v[1]:.3f} ({(sec + time.time() - t1) / 60:.1f} min)")
            L = L[-1000:]
        if step % 5000 == 0:
            snap(sec + time.time() - t1)
    sec += time.time() - t1
    snap(sec)
    torch.save(ema.state_dict(), ck)
    log(f"done {step} steps {sec / 60:.1f} min")


@torch.no_grad()
def point(m, M, F, Z):
    """ההצבעה: מהקירות הגלויים והעובדות בלבד (רעש מלא), האם התא הכי סביר נמצא בחפץ. בסיס להשוואה: נקודה קבועה
    בכיוון שהעובדה אומרת, בתוך מה שגלוי."""
    r = []
    for (i, c), f, z in zip(M, F, Z):
        on = [k for k in range(D.M) if f[k, 0] in D.OBJ and f[k, 6] and z[k].any()]
        if not on:
            r.append(None)
            continue
        C = torch.from_numpy(c[None]).to(dev).float()
        e = torch.randn(8, 3, 128, 128, generator=torch.Generator().manual_seed(5)).to(dev)
        K = m(
            e,
            torch.full((8,), float(T_STEPS - 1), device=dev),
            C.expand(8, -1, -1, -1),
            torch.from_numpy(f[None]).to(dev).float().expand(8, -1, -1),
            True,
        )[1]
        h = torch.stack([k.float() for k in K if k.shape[-1] == D.G]).mean((0, 1)).cpu().numpy()
        ys, xs = np.where(c[0] > 0)
        my, mx = (ys.max() + ys.min()) / 2, (xs.max() + xs.min()) / 2
        hy, hx = max(8, np.ptp(ys) / 2), max(8, np.ptp(xs) / 2)
        a = []
        for k in on:
            y, x = np.unravel_index(h[k].argmax(), h[k].shape)
            by, bx = (
                int(np.clip((u + 0.6 * s * v) // 8, 0, D.G - 1)) for u, s, v in ((my, f[k, 4], hy), (mx, f[k, 3], hx))
            )
            a.append((float(z[k, y, x]), float(z[k, by, bx])))
        r.append(np.mean(a, 0))
    return r


def evaluate(a, log, k=8):
    m = net(False)
    m.load_state_dict(torch.load(ckpt(a), map_location=dev, weights_only=True))
    m.eval()
    steps = 50
    run = lambda f, M, F=None: tp.sample(
        f if F is None else Bound(f, F, k, steps), np.array([c for _, c in M]), k, 77, steps
    )
    if a.smoke:
        k = 2
        X = make(2, 2, 902)
        M = G.cases(X, 2, (0.05, 0.3), 1)
        fz = [D.facts(X[i], None, c[0]) for i, c in M]
        F = np.stack([D.level(f, "report") for f, _ in fz])
        G.grade(run(m, M, F), M, X)
        point(m, M, F, [z for _, z in fz])
        log("smoke eval ok")
        return
    T.NAMES = NAMES
    o = T.LabelUNet().to(dev)
    o.load_state_dict(torch.load(ROOT / "runs/multi_v1_s20.pt", map_location=dev, weights_only=True))
    o.eval()
    old = T.Fixed(o, 0)
    R, cal, cov = {}, {}, {}
    av = lambda M, p, n: [
        None if not (q := [v for (i, _), v in zip(M, p) if i == j and v is not None]) else np.mean(q, 0).tolist()
        for j in range(n)
    ]

    def prep(X, ids, g, vis):
        M = G.cases(X, g, vis)
        return M, [D.facts(X[i], D.arcs_of(ids[i]), c[0]) for i, c in M]

    for s, (g, X, ids) in real().items():
        if s != "uej_churches":
            ids = [f"{s}:{i}" for i in ids]
        X = np.stack(X)
        n = len(X)
        r = R[s] = dict(group=g, ids=ids, low={}, high={}, say=[])
        for v, rng in (("low", (0.05, 0.3)), ("high", (0.3, 0.6))):
            M, fz = prep(X, ids, g, rng)
            L = {q: np.stack([D.level(f, q) for f, _ in fz]) for q in ("none", "report", "excavated")}
            first = {i: j for j, (i, _) in reversed(list(enumerate(M)))}
            L["shuffled"] = np.stack([L["report"][first[(i + max(1, n // 2)) % n]] for i, _ in M])
            r["say"] = [D.say(L["report"][first[i]]) for i in range(n)]
            for q in ("none", "report", "shuffled", "excavated") if v == "low" else ("none", "report"):
                d = run(m, M, L[q])
                r[v][q], c, w = G.grade(d, M, X)
                if v == "low" and q in ("none", "report"):
                    cal[s, q], cov[s, q] = c, [(M[j][0], *x) for j, x in enumerate(w)]
            d = run(old, M)
            r[v]["old"], c, w = G.grade(d, M, X)
            if v == "low":
                cal[s, "old"], cov[s, "old"] = c, [(M[j][0], *x) for j, x in enumerate(w)]
                r["point"] = av(M, point(m, M, L["report"], [z for _, z in fz]), n)
            if v == "low" and s == "shivta":  # מה שהספר של Röhl כותב: מספר חדרים וחצר
                link = {
                    q["plan_id"]: q
                    for q in json.loads((SH / "link.json").read_text(encoding="utf-8"))
                    if q["plan_id"] is not None
                }
                tx = {
                    (q["block"], q["unit"]): q
                    for q in csv.DictReader(
                        open(ROOT.parent / "data/period_catalog/shivta_units.csv", encoding="utf-8-sig")
                    )
                }
                B = np.zeros((len(M), D.M, D.W), np.float32)
                for j, (i, _) in enumerate(M):
                    q = link[int(ids[i].split("_")[1])]
                    q = tx[(str(q["block"]), q["text_unit"])]
                    B[j, 1] = [D.ROOMS, int(q["rooms"]), 0, 0, 0, 1, 0, 0]
                    if int(q["courts"]):
                        B[j, 2, 0] = D.COURT
                r["low"]["text"] = G.grade(run(m, M, B), M, X)[0]
        log(
            f"{s} low "
            + " ".join(f"{q} {np.mean(v):.3f}" for q, v in r["low"].items())
            + " | high "
            + " ".join(f"{q} {np.mean(v):.3f}" for q, v in r["high"].items())
            + " | point "
            + str(np.round(np.mean([v for v in r["point"] if v], 0), 3).tolist() if any(r["point"]) else "-")
        )
    zf = np.load(EXT / "period_sources/geometry/pompeii_mau.npz")
    Q = [(h, *c) for h in zf.files for c in crops(zf[h], at_=True)]
    X = np.stack([q[1] for q in Q])
    M = G.cases(X, ROM, (0.05, 0.3))
    fz = [D.facts(X[i], None, c[0]) for i, c in M]
    mm = {}  # Mau: 12 בתים, מהטקסט עצמו
    TX = np.stack([D.mau_text(Q[i][0], zf[Q[i][0]].shape[1:], Q[i][2], X[i]) for i, _ in M])
    hs = list(dict.fromkeys(q[0] for q in Q))
    for q, F in (
        ("none", np.zeros_like(TX)),
        ("text", TX),
        ("report", np.stack([D.level(f, "report") for f, _ in fz])),
    ):
        f = G.grade(run(m, M, F), M, X)[0]
        mm[q] = {h: float(np.mean([v for v, u in zip(f, Q) if u[0] == h])) for h in hs}
        log(f"mau {q} {np.mean(list(mm[q].values())):.3f}")
    by = lambda f: [[x for s in SITES if R[s]["group"] == g for x in f(s)] for g in range(1, 5)]
    A = lambda s, q, v="low": np.array(R[s][v][q])
    cv = lambda s, q: np.array(
        [
            (lambda b: b[:, 1].sum() / max(1, b[:, 2].sum()))(np.array([x for x in cov[s, q] if x[0] == i]))
            for i in range(len(R[s]["ids"]))
        ]
    )
    tot = {q: sum(np.sum(cal[s, q], 0) for s in SITES)[-2:].sum(0) for q in ("none", "report", "old")}
    prec = {q: float(b / max(1, n)) for q, (n, b) in tot.items()}
    v = dict(
        P1=G.strat(by(lambda s: A(s, "report") - A(s, "none"))),
        P2=G.strat(by(lambda s: A(s, "report") - A(s, "shuffled"))),
        P3=G.strat(by(lambda s: A(s, "none") - A(s, "old"))),
        P4=G.strat(by(lambda s: [p[0] - p[1] for p in R[s]["point"] if p])),
        P5=dict(
            G.strat(by(lambda s: cv(s, "report") - cv(s, "old"))),
            precision=prec,
            coverage={q: G.strat(by(lambda s: cv(s, q)))["diff"] for q in prec},
        ),
    )
    v["P1"]["ok"] = v["P1"]["diff"] >= 0.03 and v["P1"]["lo"] > 0
    v["P2"]["ok"] = v["P2"]["lo"] > 0
    v["P3"]["ok"] = v["P3"]["diff"] >= -0.02
    v["P4"]["ok"] = v["P4"]["lo"] > 0
    v["P5"]["ok"] = v["P5"]["lo"] > 0 and prec["report"] >= 0.85
    v["VERDICT"] = all(v[f"P{i}"]["ok"] for i in range(1, 6))
    e = {
        "high report-none": G.strat(by(lambda s: A(s, "report", "high") - A(s, "none", "high"))),
        "excavated-none": G.strat(by(lambda s: A(s, "excavated") - A(s, "none"))),
        "shivta text-none": T.boot(A("shivta", "text") - A("shivta", "none")),
        "mau text-none": T.boot([mm["text"][h] - mm["none"][h] for h in hs]),
        "mau report-none": T.boot([mm["report"][h] - mm["none"][h] for h in hs]),
    }
    (O / "results.json").write_text(
        json.dumps(dict(verdict=v, extra=e, rows=R, mau=mm), indent=1, ensure_ascii=False), encoding="utf-8"
    )
    log("verdict " + json.dumps(v))
    log("extra " + json.dumps(e))


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    A = P.add_argument
    A("--minutes", type=float, default=300)
    A("--bs", type=int, default=32)
    A("--n", type=int, default=8000)
    A("--seed", type=int, default=0)
    A("--smoke", action="store_true")
    A("--prepare", action="store_true")
    a = P.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    lf = open(O / ("smoke.log" if a.smoke else "train.log"), "a", encoding="utf-8")

    def log(s):
        s = f"{time.strftime('%H:%M:%S')} {s}"
        print(s, flush=True)
        lf.write(s + "\n")
        lf.flush()

    if a.prepare:
        t = time.time()
        X, F, Z = D.pool(a.n, 20)
        log(
            f"pool {X.shape} {time.time() - t:.0f}s "
            + str({D.WORDS[i]: round(float((F[:, :, 0] == i).any(1).mean()), 2) for i in range(1, 7)})
        )
        sys.exit()
    keep_awake(True)
    train(a, log)
    evaluate(a, log)
    keep_awake(False)

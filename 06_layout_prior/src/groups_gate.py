"""מבחן סף לפני האימון: האם סימני ההיכר של המחולל קיימים במבנים אמיתיים?

רשת קטנה לומדת לזהות את הקבוצה מהמחולל בלבד (קירות בלבד, עם רעש סריקה), ונבחנת על תוכניות אמיתיות. ניחוש = 0.25.
"""

import json, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from groups_data import NAMES, ROOT, make, real, side

dev = "cuda" if torch.cuda.is_available() else "cpu"
O = ROOT / "results/groups_v1"


def net():
    b = lambda i, o: nn.Sequential(
        nn.Conv2d(i, o, 3, 2, 1), nn.GroupNorm(8, o), nn.SiLU(), nn.Conv2d(o, o, 3, 1, 1), nn.GroupNorm(8, o), nn.SiLU()
    )
    return nn.Sequential(
        b(1, 24),
        b(24, 48),
        b(48, 96),
        b(96, 128),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.3),
        nn.Linear(128, 4),
    )


def noise(x, g):
    """כתמי קיר חסרים, קיר מעובה או דק, חיתוך: מה שמבדיל סריקה ממחולל."""
    n = len(x)
    u = lambda *s: torch.rand(*s, device=x.device, generator=g)
    F = nn.functional
    hole = F.interpolate(u(n, 1, 32, 32), size=128, mode="bilinear") > 0.22 + 0.5 * (u(n, 1, 1, 1) < 0.4)
    x = x * hole
    th = F.max_pool2d(x, 3, 1, 1)
    x = torch.where(u(n, 1, 1, 1) < 0.4, th, x)
    sh = [int(v) for v in torch.randint(-14, 15, (2,), device=x.device, generator=g)]
    return torch.roll(x, sh, (2, 3))


def fit(seed, X, Y, steps=500):
    torch.manual_seed(seed)
    g = torch.Generator(dev).manual_seed(seed)
    m = net().to(dev)
    o = torch.optim.AdamW(m.parameters(), 1.5e-3, weight_decay=0.02)
    sc = torch.optim.lr_scheduler.OneCycleLR(o, 1.5e-3, steps)
    for _ in range(steps):
        i = torch.randint(len(X), (96,), device=dev, generator=g)
        x = noise(X[i].float(), g)
        k = int(torch.randint(8, (1,), device=dev, generator=g))
        x = torch.rot90(x, k % 4, (2, 3))
        x = x.flip(3) if k > 3 else x
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            l = nn.functional.cross_entropy(m(x).float(), Y[i], label_smoothing=0.05)
        o.zero_grad()
        l.backward()
        o.step()
        sc.step()
    return m.eval()


@torch.no_grad()
def prob(ms, T):
    x = torch.from_numpy(np.stack([t[0] for t in T])[:, None]).to(dev).float()
    return torch.stack([m(torch.rot90(x, k, (2, 3))).softmax(1) for m in ms for k in range(4)]).mean(0).cpu().numpy()


if __name__ == "__main__":
    t0 = time.time()
    q = [make(g, 3000, 40) for g in (1, 2, 3, 4)]
    X = torch.from_numpy(np.concatenate(q)[:, :1]).to(dev)
    Y = torch.arange(4, device=dev).repeat_interleave(3000)
    print("data", round(time.time() - t0), flush=True)
    ms = [fit(s, X, Y) for s in range(3 if "--test" in sys.argv else 1)]
    print("fit", round(time.time() - t0), flush=True)
    out = {}
    V = [make(g, 100, 41) for g in (1, 2, 3, 4)]
    print("generator val acc", np.mean([(prob(ms, v).argmax(1) == i).mean() for i, v in enumerate(V)]).round(3))
    for s, (g, T, ids) in (real() if "--test" in sys.argv else side()).items():
        p = prob(ms, T)
        h = [0, 1, 3]
        hs = p[:, h].argmax(1)
        out[s] = dict(
            group=NAMES[g],
            n=len(T),
            acc=float((p.argmax(1) == g - 1).mean()),
            acc_houses=None if g == 3 else float((np.array(h)[hs] == g - 1).mean()),
            said=np.bincount(p.argmax(1), minlength=4).tolist(),
            prob_true=float(p[:, g - 1].mean()),
            ids={i: [round(float(v), 2) for v in r] for i, r in zip(ids, p)},
        )
        print(
            f"{s:16}{NAMES[g]:18} n={len(T):3} acc {out[s]['acc']:.2f}  among houses {out[s]['acc_houses']}  said rom/byz/church/isl {out[s]['said']}"
        )
    (O / ("gate.json" if "--test" in sys.argv else "gate_side.json")).write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
    torch.save([m.state_dict() for m in ms], ROOT / "runs/groups_gate.pt")
    print(round(time.time() - t0), "s")

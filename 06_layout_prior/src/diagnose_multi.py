"""למה multi_v1 נכשל: שינון או חוסר אימון? אותו מדד על דוגמאות מהאימון, על דוגמאות חדשות מאותו מקור, ועל מבנים אמיתיים.
פער גדול בין אימון לחדש = שינון. ציון נמוך בשניהם = חוסר אימון. אבחון בלבד, לא קריטריון. פלט:
results/multi_v1/diagnosis.json"""

import json, random, sys, time
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
import train_period as tp, train_multi as tm
from multi_data import BYZ, ISL, ROM, UNK, islamic, pool, roman, split_pompeii
from period_data import shivta, tiles

O = tm.O
n = 24


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def ld(f, m):
    m.load_state_dict(torch.load(tm.ROOT / "runs" / f, map_location=tm.dev, weights_only=True))
    return m.eval()


X, Y, _ = pool(5000, 0)
g = np.random.default_rng(3)
pick = lambda y: X[g.choice(np.where(Y == y)[0], n, replace=False)]
rng = random.Random(999)
tr, te = split_pompeii()
isl = []
while len(isl) < n:
    z = islamic(rng)
    if z is not None:
        isl.append(z)
T = {
    "byz_train": (pick(BYZ), BYZ),
    "byz_new": (tiles("period", n, 9), BYZ),
    "isl_train": (pick(ISL), ISL),
    "isl_new": (np.stack(isl), ISL),
    "gen_train": (pick(UNK), UNK),
    "gen_new": (tiles("generic", n, 9), UNK),
    "rom_train": (pick(ROM), ROM),
    "rom_same_buildings_new_pose": (np.stack([roman(tr[i], rng) for i in range(n)]), ROM),
    "rom_new_buildings": (np.stack([roman(te[i % len(te)], rng) for i in range(n)]), ROM),
    "shivta_real": (shivta(True)[0], BYZ),
}
mm = ld("multi_v1_s0.pt", tm.net())
byz, gen = ld("period_v1_period.pt", tp.net()), ld("period_v1_generic.pt", tp.net())
R = {}
for t, (A, lab) in T.items():
    ids = [str(i) for i in range(len(A))]
    for k, m in {"byz_only": byz, "generic": gen, "multi": tm.Fixed(mm, lab)}.items():
        q = tp.evaluate(m, A, ids, 1, 4, court=False)
        f = lambda key: round(float(np.mean([r[key] for r in q if r[key] is not None])), 3)
        R.setdefault(t, {})[k] = {z: f(z) for z in ("f1", "prec", "rec", "vote_f1", "agree_prec")}
    log(t + " " + "  ".join(f"{k} {v['f1']} (p{v['prec']} r{v['rec']})" for k, v in R[t].items()))
    (O / "diagnosis.json").write_text(json.dumps(R, indent=1), encoding="utf-8")

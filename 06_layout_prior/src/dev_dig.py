"""מדד פיתוח להשלמת חפירות: אותם בתים ואותן חפירות לכל המודלים. אף מבנה כאן אינו בפסיקה של מבחן כלשהו, ואף אחד
לא באימון.

python src/dev_dig.py facts_v2_s0 [facts_v3_s0 ...]      F1 של קווי הקיר באזור שלא נחפר, 4 דגימות לכל מקרה
python src/dev_dig.py choose                             בוחר את העותק של facts_v3 וכותב choice.json, לפני המבחן
"""

import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import dig_masks as M, facts2_data as D, lines, real_dig as R, train_period as tp
from groups_data import make, side

ROOT = tp.ROOT
O = ROOT / "results/dig_v3"
K = 4


def sets(small=False):
    S = side()
    r = {
        "synthetic": np.concatenate([make(g, 6, 900 + g) for g in range(1, 5)]),
        "shivta": np.stack(S["shivta_side"][1]),
        "pompeii": np.stack(S["pompeii_side"][1][:16]),
        "fustat": np.stack(S["fustat"][1]),
    }
    return {k: v[:4] if small else v for k, v in r.items()}


def cases(S):
    """[(סט, סוג חפירה, קלט, אמת, עובדות)]. חצי מהמקרים עם רעש של קריאת תוכנית."""
    o = []
    for s, X in S.items():
        for i, t in enumerate(X):
            for j, k in enumerate(M.KINDS):
                r = np.random.default_rng([61, i, j])
                c = np.stack(M.dig(t, k, r, f=float(r.uniform(0.3, 0.65)), noise=bool((i + j) % 2)))
                o.append((s, k, c, t, D.level(D.facts(t, None, c[0])[0], "report")))
    return o


def grade(P, Q):
    """לכל מקרה: ממוצע הדגימות, הדגימה שהכי דומה לאחרות, והטובה ביותר. נמדד בכל מה שלא נחפר, גם מחוץ לבניין:
    קיר שהומצא שם הוא טעות."""
    o = []
    for p, (_, _, c, t, _) in zip(P, Q):
        m = ~c[1]
        f = [(lines.f1(w | c[0], t[0], m) or [np.nan])[0] for w in p]
        o.append((np.mean(f), f[int(np.argmax(R.alike(p)))] if len(p) > 1 else f[0], np.max(f)))
    return np.array(o)


def load(name):
    import torch
    from facts2_model import net

    m = net(False)
    m.load_state_dict(torch.load(ROOT / f"runs/{name}.pt", map_location=tp.dev, weights_only=True))
    return m.eval()


def table(G, Q):
    s = np.array([str(q[0]) for q in Q])
    k = np.array([q[1] for q in Q])
    f = lambda i: G[i][~np.isnan(G[i][:, 0])].mean(0).round(3).tolist()
    return {
        **{str(a): f(s == a) for a in dict.fromkeys(s)},
        **{b: f((k == b) & (s != "synthetic")) for b in M.KINDS},
        "real": f(s != "synthetic"),
    }


def main(names):
    from facts_model import Bound

    S = sets()
    Q = cases(S)
    C = np.stack([q[2] for q in Q])
    F = np.stack([q[4] for q in Q])
    O.mkdir(parents=True, exist_ok=True)
    f = O / "dev.json"
    J = json.loads(f.read_text()) if f.exists() else {}
    print("cases", len(Q), {k: len(v) for k, v in S.items()}, flush=True)
    if "extend" not in J:
        for one in (4, 8, 12, 18, 24, 36, 48):
            J[f"extend {one}"] = table(grade([R.extend(c, 24, one)[None] for c in C], Q), Q)
        b = max((k for k in J if k.startswith("extend ")), key=lambda k: J[k]["real"][0])
        J["extend"] = dict(J[b], choice=int(b.split()[1]))
        print({k: v["real"][0] for k, v in J.items() if k.startswith("extend ")}, "extend", J["extend"], flush=True)
    f.write_text(json.dumps(J, indent=1), encoding="utf-8")
    for n in names:
        if f"{n} facts" in J:
            print(n, "done before")
            continue
        m = load(n)
        for a, G in (("bare", np.zeros_like(F)), ("facts", F)):
            t = time.time()
            P = tp.sample(Bound(m, G, K, 50), C, K, 77, 50)
            np.savez_compressed(ROOT / f"runs/dev_dig_{n}_{a}.npz", P=np.packbits(P, axis=-1))
            J[f"{n} {a}"] = table(grade(P[:, :, 0], Q), Q)
            print(n, a, J[f"{n} {a}"], f"{time.time() - t:.0f}s", flush=True)
        f.write_text(json.dumps(J, indent=1), encoding="utf-8")
    f.write_text(json.dumps(J, indent=1), encoding="utf-8")


def choose():
    """הציון: ממוצע הדגימות על מבני הפיתוח האמיתיים, ממוצע של בלי עובדות ועם עובדות. נקבע ב-criteria.md לפני האימון."""
    J = json.loads((O / "dev.json").read_text())
    if "facts_v2_s0 facts" not in J:
        sys.exit("ההשוואה היא לסבב 1. קודם להריץ: python src/dev_dig.py facts_v2_s0")
    S = {
        k[:-5]: round((J[k]["real"][0] + J[k[:-5] + " facts"]["real"][0]) / 2, 4)
        for k in J
        if k.startswith("facts_v3") and k.endswith(" bare")
    }
    b = max(S, key=S.get)
    (O / "choice.json").write_text(
        json.dumps(
            dict(
                name=b,
                scores=S,
                before=round((J["facts_v2_s0 bare"]["real"][0] + J["facts_v2_s0 facts"]["real"][0]) / 2, 4),
            ),
            indent=1,
        )
    )
    print("CHOICE", b, S)


if __name__ == "__main__":
    import speed

    speed.fast()
    choose() if sys.argv[1:] == ["choose"] else main(sys.argv[1:])

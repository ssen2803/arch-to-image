"""האם יש בנתונים חתימה של תקופה, או רק חתימה של אתר ומקור?

א. מדדי בית (גודל, חדרים, חלל מרכזי, צדדים) -> הפרדה בין זוגות אתרים. אם אתרים מאותה תקופה נפרדים כמו אתרים
מתקופות שונות,
   ההבדל אינו עדות לתקופה. רק בתים; כנסיות ומצודות לא משתתפות.
ב. (--model) כמה התווית משנה את הדגימות, לפי שיעור הקיר הגלוי. בלי F1 ובלי פסיקה: אבחון.
"""

import argparse, itertools, json, random, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from house_stats import stats
from multi_data import EXT, fustat, levant_islamic, pompeii, roman
from period_data import jimal, place, shivta

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "results/period_signature"
PERIOD = dict(
    pompeii="roman",
    shivta="byzantine",
    syria="byzantine",
    jimal="byzantine",
    fustat="early_islamic",
    levant="early_islamic",
)
KEYS = ["log_area", "aspect", "rooms", "court_frac", "sides", "room_short", "room_long", "wall_frac"]


def sites():
    z = np.load(EXT / "period_sources/geometry/syria.npz")
    J = json.loads((EXT / "period_sources/geometry/syria.json").read_text(encoding="utf-8"))
    sy = [place(*z[k]) for k, v in J.items() if v["kind"] == "house" and v["period"] == "byzantine"]
    return dict(
        pompeii=[roman(b, random.Random(0), True) for b in pompeii()],
        shivta=list(shivta(True)[0]) + list(shivta(False)[0]),
        syria=[t for t in sy if t is not None],
        jimal=list(jimal()[0]),
        fustat=list(fustat().values()),
        levant=list(levant_islamic().values()),
    )


def feat(t):
    s = stats(t[0], t[1])
    if not s:
        return None
    return [
        np.log(s["area"]),
        s["long"] / s["short"],
        np.log1p(s["rooms"]),
        s["court_frac"],
        s["sides"],
        np.median(s["room_short"]),
        np.median(s["room_long"]),
        s["wall_frac"],
    ]


def auc(A, B, reg=1.0):
    """הפרדה ב-leave-one-out: רגרסיית רכס לינארית מאוזנת. 0.5 = אין הפרדה."""
    X = np.r_[A, B]
    y = np.r_[np.ones(len(A)), -np.ones(len(B))]
    s = np.empty(len(X))
    for i in range(len(X)):
        k = np.arange(len(X)) != i
        m, d = X[k].mean(0), X[k].std(0) + 1e-9
        Z = np.c_[(X[k] - m) / d, np.ones(k.sum())]
        w = np.where(y[k] > 0, 0.5 / (y[k] > 0).sum(), 0.5 / (y[k] < 0).sum()) * k.sum()
        b = np.linalg.solve((Z * w[:, None]).T @ Z + reg * np.eye(Z.shape[1]), (Z * w[:, None]).T @ y[k])
        s[i] = np.r_[(X[i] - m) / d, 1] @ b
    p, n = s[y > 0], s[y < 0]
    return float(((p[:, None] > n).mean() + 0.5 * (p[:, None] == n).mean()))


def part_a():
    F = {k: np.array([f for f in map(feat, v) if f]) for k, v in sites().items()}
    out = dict(
        n={k: len(v) for k, v in F.items()},
        median={k: dict(zip(KEYS, np.round(np.median(v, 0), 2).tolist())) for k, v in F.items()},
        pairs=[],
    )
    for a, b in itertools.combinations(F, 2):
        out["pairs"].append(
            dict(
                a=a, b=b, same=PERIOD[a] == PERIOD[b], auc=auc(F[a], F[b]), auc_no_wall=auc(F[a][:, :-1], F[b][:, :-1])
            )
        )
    return out


def part_b():
    import torch, train_multi as tm, train_period as tp
    from scipy import ndimage as ni

    m = tm.net()
    m.load_state_dict(torch.load(ROOT / "runs/multi_v1_s2.pt", map_location=tm.dev, weights_only=True))
    m.eval()
    S = sites()
    T = [S["pompeii"][i] for i in range(4)] + list(shivta(True)[0][:4]) + S["levant"]
    out = []
    yy, xx = np.mgrid[:128, :128]
    for vis in (0.5, 0.3, 0.15, 0.05):
        C = []
        for i, t in enumerate(T):
            r = np.random.default_rng(i)
            ys, xs = np.where(t[0])
            k = r.integers(len(ys))
            d = np.maximum(abs(yy - ys[k]), abs(xx - xs[k]))
            q = d <= np.quantile(d[t[0]], vis)
            C.append(np.stack([t[0] & q, q]))
        D = {n: tp.sample(tm.Fixed(m, i), np.array(C), 8, 77) for i, n in enumerate(tm.NAMES) if i}
        D2 = tp.sample(tm.Fixed(m, 2), np.array(C), 8, 990077)
        free = ~np.array([c[1] for c in C])
        P = lambda d: d[:, :, 0].mean(1)
        g = lambda a, b: float(
            np.mean(
                [
                    np.abs(ni.gaussian_filter(x, 2) - ni.gaussian_filter(y, 2))[f].mean()
                    for x, y, f in zip(P(a), P(b), free)
                ]
            )
        )
        st = {n: np.array([f for d in v for x in d if (f := feat(x))]) for n, v in D.items()}
        out.append(
            dict(
                visible=vis,
                label_effect=float(np.mean([g(D[a], D[b]) for a, b in itertools.combinations(D, 2)])),
                noise_effect=g(D["byzantine"], D2),
                median={n: dict(zip(KEYS, np.round(np.median(v, 0), 2).tolist())) for n, v in st.items()},
            )
        )
        print(json.dumps(out[-1]), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="store_true")
    a = p.parse_args()
    O.mkdir(parents=True, exist_ok=True)
    f, r = ("model.json", part_b()) if a.model else ("data.json", part_a())
    (O / f).write_text(json.dumps(r, indent=1), encoding="utf-8")
    if not a.model:
        print(r["n"])
        [print(k, v) for k, v in r["median"].items()]
        [
            print(
                f"{q['a']:8}{q['b']:8} {'same period' if q['same'] else 'different  '} AUC {q['auc']:.2f}  without walls {q['auc_no_wall']:.2f}"
            )
            for q in r["pairs"]
        ]

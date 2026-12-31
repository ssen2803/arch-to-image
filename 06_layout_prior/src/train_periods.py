"""ניסוי תווית "תקופה" על שלושה טיפוסי צעצוע (בלי שום חומר מהדו"חות האמיתיים).

השאלה: אם נותנים למודל את התקופה כקלט, ומאפשרים גם "לא ידוע", האם הוא:
  1. משלים טוב יותר כשהתווית נכונה (תועלת התווית);
  2. כופה טיפוס כשהתווית שגויה, ובכמה (נזק התווית). המדד העיקרי הוא המצאת קירות;
  3. נשען פחות על התווית ככל שרואים יותר מהתוכנית (ראיה מול הנחה);
  4. כמה דוגמאות מטיפוס צריך כדי שהתווית שלו תעזור, ומתי מתחילה התאמת יתר (עקומת למידה).

הטיפוסים (prior_types.py) הם אנלוגיה בלבד: courtyard כתקופת היעד, hall כתקופה סמוכה
(אותם רכיבים בסידור אחר), cluster כתקופה רחוקה.

הקלט: 6 הערוצים של הפיילוט, ועוד 3 ערוצים קבועים של התווית (one-hot). "לא ידוע" הוא שלושה אפסים.
באימון התווית מוסתרת ב-30% מהדגימות. אין בחירת נקודת שמירה: משתמשים באפוק האחרון.

הרצה:  .venv/Scripts/python.exe -X utf8 06_layout_prior/src/train_periods.py
בדיקה מהירה: ... train_periods.py --n 200 --epochs 2 --seeds 0 --curve-n 0 5 --curve-seeds 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prior_data import G, area_mask, dihedral, make_sample, rasterize  # noqa: E402
from prior_eval import CompletionScore  # noqa: E402
from prior_model import PriorNet, n_params  # noqa: E402
from prior_types import TYPES, generate_any  # noqa: E402
from train_prior import MODES, SEL, fixed_samples, loss_fn, score  # noqa: E402

K = len(TYPES)
UNK = -1
CIN = 6 + K


def label_planes(lab: int) -> np.ndarray:
    p = np.zeros((K, G, G), np.float32)
    if lab >= 0:
        p[lab] = 1.0
    return p


# ---------------------------------------------------------------- נתונים


def load(n: int) -> dict:
    D = {}
    for ti, k in enumerate(TYPES):
        lays = [generate_any(k, s) for s in range(n)]
        n_tr, n_va = int(n * 0.8), int(n * 0.1)
        D[k] = {
            "train": lays[:n_tr],
            "val": fixed_samples(lays[n_tr : n_tr + n_va], 1_000_000 + 100_000 * ti),
            "test": fixed_samples(lays[n_tr + n_va :], 2_000_000 + 100_000 * ti),
        }
    return D


def pos_weight(items) -> np.ndarray:
    full = np.stack([rasterize(l["elements"]) & area_mask(l) for l, _ in items])
    area = np.stack([area_mask(l) for l, _ in items])
    occ = full.sum((0, 2, 3)) / area.sum()
    return np.clip(np.sqrt((1 - occ) / np.maximum(occ, 1e-4)), 1.0, 10.0)


def epoch_arrays(items, rng, p_unk):
    n = len(items)
    X = np.empty((n, CIN, G, G), np.float32)
    T = np.empty((n, 4, G, G), np.float32)
    for i, (lay, ti) in enumerate(items):
        s = make_sample(lay, MODES[int(rng.integers(2))], rng)
        k = int(rng.integers(8))
        X[i, :6], T[i] = dihedral(s.x, k), dihedral(s.target, k)
        X[i, 6:] = label_planes(ti if rng.random() >= p_unk else UNK)
    return X, T


@torch.no_grad()
def predict(model, samples, lab, device, bs=256):
    model.eval()
    lp = label_planes(lab)
    out = []
    for i in range(0, len(samples), bs):
        X = np.stack([np.concatenate([s.x, lp]) for s in samples[i : i + bs]])
        out.append((model(torch.from_numpy(X).to(device)) > 0).cpu().numpy())
    return np.concatenate(out)


def mean_iou(table) -> float:
    return float(np.mean([table[m][c]["iou"] or 0.0 for m in MODES for c in SEL]))


# ---------------------------------------------------------------- אימון


def train_run(items, val, device, epochs, bs, lr, seed, pw, p_unk, log, tag):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PriorNet(cin=CIN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(items)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(n / bs))
    pwt = torch.tensor(pw, dtype=torch.float32, device=device)
    curve, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        X, T = epoch_arrays(items, rng, p_unk)
        perm, tot = rng.permutation(n), 0.0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            x, t = torch.from_numpy(X[idx]).to(device), torch.from_numpy(T[idx]).to(device)
            loss = loss_fn(model(x), t, x[:, 5], pwt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        if ep % 5 == 0 or ep == epochs:
            v = {k: mean_iou(score(predict(model, val[k], TYPES.index(k), device), val[k])) for k in val}
            curve.append({"epoch": ep, "loss": tot / n, "val_iou_correct_label": v})
            log(
                f"  [{tag}] ep {ep:3d} loss {tot / n:.4f} val "
                + " ".join(f"{k} {x:.3f}" for k, x in v.items())
                + f" ({time.time() - t0:.0f} ש')"
            )
    return model, {"curve": curve, "seconds": time.time() - t0}


# ---------------------------------------------------------------- הערכה


def conditions(ti: int) -> dict:
    out = {"correct": ti, "unknown": UNK}
    for j, k in enumerate(TYPES):
        if j != ti:
            out[f"wrong:{k}"] = j
    return out


def eval_labels(model, D, device) -> dict:
    """לכל טיפוס בדיקה ולכל תנאי תווית: טבלת המדדים לכל מצב ומחלקה."""
    res = {}
    for ti, k in enumerate(TYPES):
        res[k] = {
            c: score(predict(model, D[k]["test"], lab, device), D[k]["test"]) for c, lab in conditions(ti).items()
        }
    return res


def evidence_bins(model, D, device, edges) -> dict:
    """המצאת קירות ו-IoU קיר לפי כמה מהתוכנית גלוי (שלישונים), בתווית נכונה, לא ידועה ושגויה."""
    out = {}
    for ti, k in enumerate(TYPES):
        samples = D[k]["test"]
        share = np.array([s.visible.sum() / max(1, s.target.sum()) for s in samples])
        b = np.digitize(share, edges)
        out[k] = {}
        for c, lab in conditions(ti).items():
            preds = predict(model, samples, lab, device)
            rows = []
            for bi in range(3):
                sc = CompletionScore()
                for p, s, bb in zip(preds, samples, b):
                    if bb == bi:
                        sc.add(p, s.target, s.visible, s.region)
                w = sc.table()["wall"]
                rows.append({"iou": w["iou"], "invented": w["invented"], "n": int((b == bi).sum())})
            out[k][c] = rows
    return out


def agg(tables: list):
    """ממוצע וסטיית תקן בין זרעים, על כל עץ של מילונים שבקצותיו מספרים."""
    t0 = tables[0]
    if isinstance(t0, dict):
        return {key: agg([t[key] for t in tables]) for key in t0}
    if isinstance(t0, list):
        return [agg([t[i] for t in tables]) for i in range(len(t0))]
    v = [t for t in tables if t is not None]
    if not v:
        return None
    if all(isinstance(t, int) for t in v):  # ספירות (hidden_px, n): זהות בין זרעים
        return v[0]
    return [float(np.mean(v)), float(np.std(v))]


def wall_floor(table, mode, key):
    return float(np.mean([(table[mode][c][key] or [0.0])[0] for c in SEL]))


# ---------------------------------------------------------------- איור


def figure(path, model, D, device):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pal = np.array([[0.70, 0.15, 0.15], [0.85, 0.78, 0.55], [0.15, 0.45, 0.85], [0.15, 0.60, 0.25]])

    def img(ch, s, show_known=False):
        area, known = s.x[5].astype(bool), s.x[4].astype(bool)
        im = np.ones((G, G, 3)) * 0.97
        im[~area] = 0.55
        if show_known:
            im[known] = 0.88
        for c in (1, 0, 2, 3):
            im[ch[c] & area] = pal[c]
        return im

    labs = [(f"label={k}", j) for j, k in enumerate(TYPES)] + [("label=unknown", UNK)]
    names = ["input"] + [n for n, _ in labs] + ["truth"]
    fig, axes = plt.subplots(K, len(names), figsize=(2.2 * len(names), 2.3 * K))
    for r, k in enumerate(TYPES):
        s = next(x for x in D[k]["test"] if x.mode == "dropout")
        preds = [predict(model, [s], lab, device)[0] for _, lab in labs]
        panels = [img(s.visible, s, True)] + [img(p, s) for p in preds] + [img(s.target, s)]
        for c, (ax, im) in enumerate(zip(axes[r], panels)):
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(names[c], fontsize=9)
        axes[r, 0].set_ylabel(f"{k} (dropout)", fontsize=9)
    fig.suptitle("Same input, different period label (toy types)", fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="פריסות לכל טיפוס (80/10/10)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--p-unk", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--curve-n", type=int, nargs="+", default=[0, 5, 20, 80, 320])
    ap.add_argument("--curve-seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--curve-epochs", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, runs = Path(args.out), ROOT / "runs"
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(exist_ok=True)
    logf = open(runs / "periods.log", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    log(f"device={device} params={n_params(PriorNet(cin=CIN))} args={vars(args)}")
    D = load(args.n)
    val = {k: D[k]["val"] for k in TYPES}
    log(f"נתונים: {time.time() - t0:.0f} ש'")

    all_items = [(l, ti) for ti, k in enumerate(TYPES) for l in D[k]["train"]]
    pw = pos_weight(all_items)
    shares = np.array([s.visible.sum() / max(1, s.target.sum()) for k in TYPES for s in D[k]["test"]])
    edges = np.quantile(shares, [1 / 3, 2 / 3])

    # --- ניסוי 1: שלושת הטיפוסים במלואם, 3 זרעים
    lab_tabs, ev_tabs = [], []
    for seed in args.seeds:
        model, info = train_run(
            all_items, val, device, args.epochs, args.bs, args.lr, seed, pw, args.p_unk, log, f"main s{seed}"
        )
        torch.save(model.state_dict(), runs / f"periods_main_s{seed}.pt")
        lab_tabs.append(eval_labels(model, D, device))
        ev_tabs.append(evidence_bins(model, D, device, edges))
        if seed == args.seeds[0]:
            figure(out / "period_label_examples.png", model, D, device)
    main_res = agg(lab_tabs)
    ev_res = agg(ev_tabs)

    log(f"\nניסוי 1 - IoU קיר+רצפה / המצאת קיר, לפי תווית (ממוצע {len(args.seeds)} זרעים):")
    for k in TYPES:
        for mode in MODES:
            row = [f"{k:>9} {mode:<7}"]
            for c in main_res[k]:
                row.append(
                    f"{c}: {wall_floor(main_res[k][c], mode, 'iou'):.2f}/"
                    f"{np.mean([(main_res[k][c][mode]['wall']['invented'] or [0])[0]]):.3f}"
                )
            log(" | ".join(row))

    # --- ניסוי 2: עקומת למידה - courtyard ו-hall בשפע, cluster במחסור
    curve = {}
    ab = [(l, 0) for l in D["courtyard"]["train"][:1200]] + [(l, 1) for l in D["hall"]["train"][:1200]]
    for n_c in args.curve_n:
        tabs = []
        for seed in args.curve_seeds:
            sc_lays = D["cluster"]["train"][:n_c]
            rep = math.ceil(400 / n_c) if n_c else 0
            items = ab + [(l, 2) for l in sc_lays] * rep
            model, _ = train_run(
                items,
                val,
                device,
                args.curve_epochs,
                args.bs,
                args.lr,
                seed,
                pw,
                args.p_unk,
                log,
                f"curve n={n_c} s{seed}",
            )
            r = {
                "test": {
                    c: score(predict(model, D["cluster"]["test"], lab, device), D["cluster"]["test"])
                    for c, lab in (("correct", 2), ("unknown", UNK))
                },
                "courtyard_with_cluster_label": score(
                    predict(model, D["courtyard"]["test"], 2, device), D["courtyard"]["test"]
                ),
                "courtyard_unknown": score(predict(model, D["courtyard"]["test"], UNK, device), D["courtyard"]["test"]),
            }
            if n_c:
                tr = fixed_samples(sc_lays, 3_000_000)
                r["train_seen"] = score(predict(model, tr, 2, device), tr)
            tabs.append(r)
        curve[str(n_c)] = agg(tabs)
        c = curve[str(n_c)]
        msg = (
            f"n={n_c:4d}: cluster IoU נכונה {wall_floor(c['test']['correct'], 'dropout', 'iou'):.2f} "
            f"לא-ידוע {wall_floor(c['test']['unknown'], 'dropout', 'iou'):.2f}"
        )
        if "train_seen" in c:
            msg += f" | על דוגמאות האימון {wall_floor(c['train_seen'], 'dropout', 'iou'):.2f}"
        log(msg)

    meta = {
        "what": 'ניסוי סינתטי: תווית "תקופה" על שלושה טיפוסי צעצוע. אין בו שום חומר מהדו"חות האמיתיים.',
        "types": TYPES,
        "args": vars(args),
        "device": device,
        "params": n_params(PriorNet(cin=CIN)),
        "visible_share_edges": edges.tolist(),
        "notes": "תאי מדדים הם [ממוצע, סטיית תקן] בין זרעים. בעקומה: אחרי 1200 courtyard ו-1200 hall, "
        "ודוגמאות cluster שחוזרות עד כ-400 בכל אפוק. train_seen = אותן דוגמאות cluster שראה באימון, "
        "עם מסכות חדשות.",
        "seconds_total": time.time() - t0,
    }
    with open(out / "period_label.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "main": main_res, "evidence": ev_res, "curve": curve}, f, ensure_ascii=False, indent=1)
    log(f"נשמר: {out / 'period_label.json'} ({time.time() - t0:.0f} ש')")


if __name__ == "__main__":
    main()

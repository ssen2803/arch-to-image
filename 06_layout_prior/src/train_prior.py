"""אימון והערכה של PriorNet על פריסות סינתטיות בלבד (בלי שום חומר מהדו"חות האמיתיים).

השאלה: האם מצפין-מפענח לומד מבנה של טיפוס בניין כשיש כזה, ומשלים טוב יותר מאשר שליפה
של התוכנית הדומה ביותר מסט האימון?

ניסוי 2x2: מאמנים על random (בלי טיפוס) או על courtyard (טיפוס מבוקר), ובודקים על שניהם.
  - courtyard -> courtyard: האם נלמד הטיפוס (בקרה חיובית).
  - random    -> random:    אין מה ללמוד, ההשלמה אמורה להיות חלשה (בקרה שלילית).
  - courtyard -> random:    האם המודל כופה טיפוס שלא קיים (המצאה).
  - random    -> courtyard: מה מקבלים בלי לדעת את הטיפוס.

שיטות: none (בלי השלמה), nearest (שליפה מסט האימון, 8 סימטריות), model (סף 0.5).

הרצה:  .venv/Scripts/python.exe -X utf8 06_layout_prior/src/train_prior.py
בדיקה מהירה: ... train_prior.py --n 300 --epochs 4 --seeds 0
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
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prior_data import CHANNELS, G, area_mask, dihedral, generate, make_sample, rasterize  # noqa: E402
from prior_eval import CompletionScore, NearestPlan  # noqa: E402
from prior_model import PriorNet, n_params  # noqa: E402

KINDS = ("random", "courtyard")
MODES = ("window", "dropout")
SEL = ("wall", "floor")  # המחלקות שלפיהן בוחרים נקודת שמירה


# ---------------------------------------------------------------- נתונים


def fixed_samples(layouts: list[dict], base: int) -> list:
    """מסכות קבועות להערכה: כל פריסה בשני המצבים, rng לפי אינדקס (זהה בין הרצות)."""
    return [
        make_sample(lay, mode, np.random.default_rng(base + 2 * i + j))
        for i, lay in enumerate(layouts)
        for j, mode in enumerate(MODES)
    ]


def epoch_arrays(layouts: list[dict], rng: np.random.Generator):
    """דגימה אחת לכל פריסה: מצב אקראי, מסכה אקראית, וסימטריה אקראית."""
    n = len(layouts)
    X = np.empty((n, 6, G, G), np.float32)
    T = np.empty((n, 4, G, G), np.float32)
    for i, lay in enumerate(layouts):
        s = make_sample(lay, MODES[int(rng.integers(2))], rng)
        k = int(rng.integers(8))
        X[i], T[i] = dihedral(s.x, k), dihedral(s.target, k)
    return X, T


def load_kind(kind: str, n: int) -> dict:
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    lays = [generate(kind, s) for s in range(n)]
    train, val, test = lays[:n_tr], lays[n_tr : n_tr + n_va], lays[n_tr + n_va :]
    full = np.stack([rasterize(l["elements"]) & area_mask(l) for l in train])
    area = np.stack([area_mask(l) for l in train])
    occ = full.sum((0, 2, 3)) / max(1, area.sum())  # שכיחות כל מחלקה בתוך השטח
    pw = np.clip(np.sqrt((1 - occ) / np.maximum(occ, 1e-4)), 1.0, 10.0)
    return {
        "train": train,
        "val": fixed_samples(val, 1_000_000),
        "test": fixed_samples(test, 2_000_000),
        "train_full": full,
        "train_area": area,
        "occupancy": occ,
        "pos_weight": pw,
    }


# ---------------------------------------------------------------- אימון


def loss_fn(logits, target, area, pos_weight):
    """BCE (עם משקל לחיוביים) + Dice רך, שניהם רק על פיקסלים שבתוך השטח."""
    m = area[:, None]
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight.view(1, -1, 1, 1), reduction="none")
    bce = (bce * m).sum() / (m.sum() * logits.shape[1] + 1e-6)
    p = torch.sigmoid(logits) * m
    inter = (p * target).sum((0, 2, 3))
    dice = 1 - ((2 * inter + 1) / (p.sum((0, 2, 3)) + target.sum((0, 2, 3)) + 1)).mean()
    return bce + dice


@torch.no_grad()
def predict(model, samples, device, bs: int = 256) -> np.ndarray:
    model.eval()
    X = np.stack([s.x for s in samples])
    out = [(model(torch.from_numpy(X[i : i + bs]).to(device)) > 0).cpu().numpy() for i in range(0, len(X), bs)]
    return np.concatenate(out)


def score(preds, samples) -> dict:
    res = {}
    for mode in MODES:
        sc = CompletionScore()
        for p, s in zip(preds, samples):
            if s.mode == mode:
                sc.add(p, s.target, s.visible, s.region)
        res[mode] = sc.table()
    return res


def sel_metric(table: dict) -> float:
    return float(np.mean([table[m][c]["iou"] or 0.0 for m in MODES for c in SEL]))


def train_one(kind, seed, data, device, epochs, bs, lr, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = PriorNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(data["train"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * math.ceil(n / bs))
    pw = torch.tensor(data["pos_weight"], dtype=torch.float32, device=device)
    best, curve = (-1.0, None, 0), []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        X, T = epoch_arrays(data["train"], rng)
        perm, tot = rng.permutation(n), 0.0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            x, t = torch.from_numpy(X[idx]).to(device), torch.from_numpy(T[idx]).to(device)
            loss = loss_fn(model(x), t, x[:, 5], pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        if ep % 2 == 0 or ep == epochs:
            m = sel_metric(score(predict(model, data["val"], device), data["val"]))
            curve.append({"epoch": ep, "loss": tot / n, "val_iou_wall_floor": m})
            if m > best[0]:
                best = (m, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
            log(
                f"  [{kind} s{seed}] ep {ep:3d} loss {tot / n:.4f} val IoU(קיר,רצפה) {m:.3f} "
                f"({time.time() - t0:.0f} ש')"
            )
    model.load_state_dict(best[1])
    return model, {"best_epoch": best[2], "best_val": best[0], "curve": curve, "seconds": time.time() - t0}


# ---------------------------------------------------------------- סיכום


def mean_sd(tables: list[dict]) -> dict:
    """ממוצע וסטיית תקן בין זרעים, לכל מצב/מחלקה/מדד."""
    out = {}
    for mode in MODES:
        out[mode] = {}
        for c in CHANNELS:
            out[mode][c] = {}
            for k in ("recall", "precision", "iou", "invented"):
                v = [t[mode][c][k] for t in tables if t[mode][c][k] is not None]
                out[mode][c][k] = [float(np.mean(v)), float(np.std(v))] if v else None
            out[mode][c]["hidden_px"] = tables[0][mode][c]["hidden_px"]
    return out


def as_single(table: dict) -> dict:
    return {
        m: {c: {k: ([v, 0.0] if isinstance(v, float) else v) for k, v in d.items()} for c, d in table[m].items()}
        for m in table
    }


def headline(res: dict) -> list[str]:
    lines = []
    for tr in KINDS:
        for te in KINDS:
            for mode in MODES:
                row = [f"{tr:>9} -> {te:<9} {mode:<7}"]
                for meth in ("none", "nearest", "model"):
                    t = res[tr][te][meth][mode]
                    iou = np.mean([(t[c]["iou"] or [0.0])[0] for c in SEL])
                    inv = np.mean([(t[c]["invented"] or [0.0])[0] for c in SEL])
                    row.append(f"{meth}: IoU {iou:.2f} המצאה {inv:.3f}")
                lines.append(" | ".join(row))
    return lines


# ---------------------------------------------------------------- איור


def figure(path: Path, samples, cols: dict, n_rows: int = 4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pal = np.array([[0.70, 0.15, 0.15], [0.85, 0.78, 0.55], [0.15, 0.45, 0.85], [0.15, 0.60, 0.25]])
    pick = [i for i, s in enumerate(samples) if s.mode == "window"][: n_rows // 2] + [
        i for i, s in enumerate(samples) if s.mode == "dropout"
    ][: n_rows - n_rows // 2]

    def img(ch, s, show_known):
        area, known = s.x[5].astype(bool), s.x[4].astype(bool)
        im = np.ones((G, G, 3)) * 0.97
        im[~area] = 0.55
        if show_known:
            im[known] = 0.88
        for c in (1, 0, 2, 3):
            im[ch[c] & area] = pal[c]
        return im

    names = ["input (grey = known window)"] + list(cols) + ["truth"]
    fig, axes = plt.subplots(len(pick), len(names), figsize=(2.3 * len(names), 2.4 * len(pick)))
    for r, i in enumerate(pick):
        s = samples[i]
        panels = [img(s.visible, s, True)] + [img(cols[k][i], s, False) for k in cols] + [img(s.target, s, False)]
        for c, (ax, im) in enumerate(zip(axes[r], panels)):
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(names[c], fontsize=9)
        axes[r, 0].set_ylabel(s.mode, fontsize=9)
    fig.suptitle("courtyard test: input | baselines | models | truth", fontsize=10)
    plt.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="פריסות לכל סוג (80/10/10)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, runs = Path(args.out), ROOT / "runs"
    out.mkdir(parents=True, exist_ok=True)
    runs.mkdir(exist_ok=True)
    logf = open(runs / "train.log", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"device={device} torch={torch.__version__} params={n_params(PriorNet())} args={vars(args)}")
    t0 = time.time()
    data = {k: load_kind(k, args.n) for k in KINDS}
    for k in KINDS:
        log(
            f"{k}: train {len(data[k]['train'])} val {len(data[k]['val'])} test {len(data[k]['test'])} "
            f"occupancy {dict(zip(CHANNELS, data[k]['occupancy'].round(3)))} "
            f"pos_weight {data[k]['pos_weight'].round(2).tolist()}"
        )
    log(f"יצירת נתונים: {time.time() - t0:.0f} ש'")

    res = {tr: {te: {} for te in KINDS} for tr in KINDS}
    runs_info, fig_cols = {}, {}
    fig_test = data["courtyard"]["test"]
    for te in KINDS:
        none = score([s.visible for s in data[te]["test"]], data[te]["test"])
        for tr in KINDS:
            res[tr][te]["none"] = as_single(none)
    for tr in KINDS:
        nn_ = NearestPlan(data[tr]["train_full"], data[tr]["train_area"], device=device)
        for te in KINDS:
            preds = [nn_(s.visible, s.x[4].astype(bool), s.x[5].astype(bool), s.mode) for s in data[te]["test"]]
            res[tr][te]["nearest"] = as_single(score(preds, data[te]["test"]))
            if te == "courtyard":
                fig_cols[f"nearest ({tr})"] = preds
        del nn_
        torch.cuda.empty_cache() if device == "cuda" else None
        log(f"nearest מ-{tr}: הושלם ({time.time() - t0:.0f} ש')")

    for tr in KINDS:
        per_te = {te: [] for te in KINDS}
        runs_info[tr] = []
        for seed in args.seeds:
            model, info = train_one(tr, seed, data[tr], device, args.epochs, args.bs, args.lr, log)
            torch.save(model.state_dict(), runs / f"prior_{tr}_s{seed}.pt")
            runs_info[tr].append({"seed": seed, **info})
            for te in KINDS:
                preds = predict(model, data[te]["test"], device)
                per_te[te].append(score(preds, data[te]["test"]))
                if te == "courtyard" and seed == args.seeds[0]:
                    fig_cols[f"model ({tr})"] = preds
        for te in KINDS:
            res[tr][te]["model"] = mean_sd(per_te[te])

    lines = headline(res)
    log("\nסיכום (ממוצע קיר ורצפה, על שכבת ההשלמה בלבד):")
    for ln in lines:
        log(ln)

    meta = {
        "what": 'פיילוט סינתטי: השלמת פריסה חלקית. אין בו שום חומר מהדו"חות האמיתיים.',
        "grid": {"cells": G, "m_per_cell": 0.25, "channels": CHANNELS},
        "split": {
            k: {
                "train": len(data[k]["train"]),
                "val_samples": len(data[k]["val"]),
                "test_samples": len(data[k]["test"]),
            }
            for k in KINDS
        },
        "args": vars(args),
        "device": device,
        "torch": torch.__version__,
        "params": n_params(PriorNet()),
        "metrics_note": "micro על פיקסלי שכבת ההשלמה (שטח, לא ידוע, לא גלוי). [ממוצע, סטיית תקן] בין זרעים; "
        "none ו-nearest דטרמיניסטיים ולכן סטיית התקן 0.",
        "seconds_total": time.time() - t0,
    }
    with open(out / "layout_prior.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": res, "runs": runs_info, "headline": lines}, f, ensure_ascii=False, indent=1)
    figure(out / "examples.png", fig_test, fig_cols)
    log(f"נשמר: {out / 'layout_prior.json'}, {out / 'examples.png'} ({time.time() - t0:.0f} ש')")


if __name__ == "__main__":
    main()

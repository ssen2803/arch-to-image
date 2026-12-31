"""גרסה 2 של דיפוזיית הפריסה (שלב 4). נתונים סינתטיים בלבד.
ה-loss כבר מקבל מסכת פיקוח (sup) לתוכניות אמיתיות שבהן יש אמת רק לקירות; הכוונון עצמו עוד לא מומש.

מה השתנה מול הפיילוט (diffusion_pilot.py), ולמה:
  1. שלושה טיפוסים במקום אחד (courtyard, hall, cluster), עם תווית טיפוס, ו-20% מהזמן התווית "לא ידוע".
     הפיילוט למד רק חצרות וכפה קירות חצר על מבנים אחרים. התווית "לא ידוע" היא מה שישמש כשאין
     תיארוך בדו"ח. הטיפוס random לא נכנס לאימון, ונשאר מבחן לכפיית טיפוס.
  2. ה-loss נמדד רק בפיקסלים החופשיים. מה שמוצמד (מחוץ לשטח, החלון שנחפר, מה שנראה) מוחלף באמת
     בכל צעד דגימה, ולכן ניבוי שם הוא קיבולת מבוזבזת.
  3. משקל לפיקסלים חיוביים של מחלקות נדירות (מתקן, בור), לפי שכיחותן. בפיילוט הם כמעט לא נלמדו.
  4. Min-SNR-gamma (Hang et al. 2023): משקל לכל צעד רעש, להתכנסות מהירה יותר. הפיילוט עוד ירד ב-loss
     כשהאימון נעצר.
  5. מצב "רק קירות" (25% מהאימון): המודל רואה רק את ערוץ הקירות, ודגל מסמן זאת. כך הקלט נראה כמו
     תוכנית אמיתית אחרי קריאה אוטומטית (שלב 2 מוציא קירות בלבד). במצב הזה הערוצים האחרים לא מוצמדים.

מבחנים (קבועים מראש ב-results/diffusion_v2/criteria.md): אותם סטים של הפיילוט ל-courtyard ול-random,
ובנוסף hall ו-cluster, תווית נכונה מול "לא ידוע" מול תווית שגויה, best-of-K, וקלט של קירות בלבד.

הרצה:        .venv/Scripts/python.exe -X utf8 06_layout_prior/src/diffusion_v2.py --minutes 150
בדיקה מהירה: ... diffusion_v2.py --n 40 --minutes 0.3 --k 2 --n-test 8 --eval-steps 4 --out <tmp> --ckpt <tmp>/m.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from diffusion_pilot import (
    T_STEPS,
    DiffUNet,
    cosine_alpha_bar,
    d4,
    diversity_and_calibration,  # noqa: E402
    novelty,
    score_draws,
    score_preds,
)
from prior_data import G, area_mask, generate, make_sample, rasterize  # noqa: E402
from prior_diverse import generate_diverse  # noqa: E402
from prior_eval import CompletionScore, NearestPlan  # noqa: E402
from prior_model import n_params  # noqa: E402
from prior_types import TYPES  # noqa: E402
from train_periods import load as load_types  # noqa: E402
from train_prior import MODES, fixed_samples, load_kind  # noqa: E402

K = len(TYPES)
UNK = K  # אינדקס התווית "לא ידוע"
NCOND = 7  # 4 גלויים, ידוע, שטח, דגל "רק קירות"


# ---------------------------------------------------------------- הרשת


class CondUNet(DiffUNet):
    """ה-U-Net של הפיילוט, עם תנאי של 7 ערוצים ועם הטמעת תווית שמתווספת להטמעת הזמן."""

    def __init__(self, base: int = 32, **kw):
        super().__init__(cin=4 + NCOND, base=base, **kw)
        self.lab = nn.Embedding(K + 1, base * 4)
        nn.init.normal_(self.lab.weight, std=0.02)

    def forward(self, x, t, cond, lab):
        return super().forward(x, t, cond, te_extra=self.lab(lab))


# ---------------------------------------------------------------- הצמדה ומשקלים


def pins_v2(cond: torch.Tensor):
    """מה מוצמד, לכל ערוץ. במצב "רק קירות" הערוצים 1-3 מוצמדים רק מחוץ לשטח."""
    vis = cond[:, :4] > 0.5
    known, area, wo = cond[:, 4:5] > 0.5, cond[:, 5:6] > 0.5, cond[:, 6:7] > 0.5
    pin = (~area) | known | vis
    other = (~area) | ((known | vis[:, 1:]) & ~wo)
    pin = torch.cat([pin[:, :1], other], 1)
    return pin, vis.float() * 2 - 1


def walls_only(cond: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """flag (B,) בוליאני: מאפס את הערוצים הגלויים 1-3 ומדליק את הדגל."""
    c = cond.clone()
    f = flag[:, None, None, None].float()
    c[:, 1:4] = c[:, 1:4] * (1 - f)
    c[:, 6:7] = f
    return c


def class_weights(occ: np.ndarray, cap: float = 10.0) -> np.ndarray:
    """משקל לפיקסל חיובי בכל ערוץ: sqrt((1-p)/p), חסום ב-[1, cap]. כמו pos_weight של PriorNet."""
    return np.clip(np.sqrt((1 - occ) / np.maximum(occ, 1e-4)), 1.0, cap)


def min_snr_weight(ab_t: torch.Tensor, gamma: float) -> torch.Tensor:
    """ניבוי eps: המשקל הוא min(SNR, gamma)/SNR, כש-SNR = ab/(1-ab)."""
    snr = ab_t / (1 - ab_t)
    return torch.clamp(snr, max=gamma) / snr


def v2_loss(pred, eps, x0, cond, ab_t, cw: torch.Tensor, gamma: float, sup=None):
    """MSE משוקלל על הפיקסלים החופשיים. sup (B,4,G,G) אופציונלי: איפה יש אמת (אמיתי: רק קירות)."""
    pin, _ = pins_v2(cond)
    free = (~pin).float()
    if sup is not None:
        free = free * sup
    pos = (x0 > 0).float()
    w = free * (1 + (cw[None, :, None, None] - 1) * pos)
    wt = min_snr_weight(ab_t, gamma)[:, None, None, None] if gamma > 0 else 1.0
    return (wt * w * (pred - eps) ** 2).sum() / w.sum().clamp(min=1.0)


# ---------------------------------------------------------------- נתונים


def build_pool(D: dict, per: int, seed: int):
    """per מסכות לכל פריסת אימון בכל טיפוס. תנאי (6), מטרה (4), תווית."""
    rng = np.random.default_rng(seed)
    lays = [(lay, ti) for ti, k in enumerate(TYPES) for lay in D[k]["train"]]
    n = len(lays) * per
    X = np.empty((n, 6, G, G), bool)
    Y = np.empty((n, 4, G, G), bool)
    L = np.empty(n, np.int64)
    i = 0
    for lay, ti in lays:
        for _ in range(per):
            s = make_sample(lay, MODES[int(rng.integers(2))], rng)
            X[i], Y[i], L[i] = s.x.astype(bool), s.target, ti
            i += 1
    return X, Y, L


def build_pool_list(lays: list, per: int, seed: int):
    """per מסכות לכל פריסה מרשימה אחת (הפריסות המגוונות). תנאי (6) ומטרה (4); התווית תמיד 'לא ידוע'."""
    rng = np.random.default_rng(seed)
    n = len(lays) * per
    X = np.empty((n, 6, G, G), bool)
    Y = np.empty((n, 4, G, G), bool)
    for i in range(n):
        s = make_sample(lays[i // per], MODES[int(rng.integers(2))], rng)
        X[i], Y[i] = s.x.astype(bool), s.target
    return X, Y


def mix_batch(rng: np.random.Generator, n_main: int, n_div: int, bs: int, p_div: float):
    """אינדקסים לאצווה: bs-nd מהמאגר של הטיפוסים ו-nd מהמגוון, nd = round(bs * p_div).
    כש-p_div = 0 (או אין מאגר מגוון) זו בדיוק ההגרלה של הריצות הקודמות."""
    nd = int(round(bs * p_div)) if n_div else 0
    idx = rng.integers(0, n_main, bs - nd)
    idv = rng.integers(0, n_div, nd) if nd else np.empty(0, np.int64)
    return idx, idv


def random_templates(n: int, split: str, count: int) -> list[str]:
    """התבנית (rooms או open) של כל קלט random בסט האימות או הבדיקה. שתי מסכות לכל פריסה, לפי הסדר."""
    n_tr, n_va = int(n * 0.8), int(n * 0.1)
    base = n_tr if split == "val" else n_tr + n_va
    return [
        "open" if generate("random", base + i // 2)["source"]["context"].startswith("open") else "rooms"
        for i in range(count)
    ]


def occupancy(D: dict) -> np.ndarray:
    full = np.concatenate([np.stack([rasterize(l["elements"]) & area_mask(l) for l in D[k]["train"]]) for k in TYPES])
    area = np.concatenate([np.stack([area_mask(l) for l in D[k]["train"]]) for k in TYPES])
    return full.sum((0, 2, 3)) / max(1, area.sum())


# ---------------------------------------------------------------- דגימה


class SamplerV2:
    def __init__(self, model: nn.Module, device: str, steps: int = 50, guidance: float = 1.0):
        self.model, self.device, self.w = model, device, guidance
        self.ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=device)
        self.ts = np.linspace(T_STEPS - 1, 0, steps).round().astype(int)

    def _eps(self, x, tt, cond, lab):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            e = self.model(x, tt, cond, lab).float()
            if self.w != 1.0:
                eu = self.model(x, tt, cond, torch.full_like(lab, UNK)).float()
                e = eu + self.w * (e - eu)
        return e

    @torch.no_grad()
    def __call__(self, cond: torch.Tensor, lab: torch.Tensor, xT: torch.Tensor) -> np.ndarray:
        pin, val = pins_v2(cond)
        x = xT.clone()
        for i, t in enumerate(self.ts):
            ab_t = self.ab[t]
            ab_prev = self.ab[self.ts[i + 1]] if i + 1 < len(self.ts) else torch.tensor(1.0, device=self.device)
            x = torch.where(pin, ab_t.sqrt() * val + (1 - ab_t).sqrt() * xT, x)
            eps = self._eps(x, torch.full((len(x),), float(t), device=self.device), cond, lab)
            x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return torch.where(pin, val, x).cpu().numpy()


def cond7(samples, wo: bool = False) -> np.ndarray:
    c = np.zeros((len(samples), NCOND, G, G), np.float32)
    c[:, :6] = np.stack([s.x for s in samples])
    if wo:
        c[:, 1:4] = 0
        c[:, 6] = 1
    return c


def draw(sampler: SamplerV2, samples, lab: int, k: int, seed: int, wo: bool = False, bs: int = 384):
    """k דגימות לכל קלט -> (N,k,4,G,G) bool. אותו רעש לאותו (seed, אינדקס, דגימה) בכל תווית."""
    C = cond7(samples, wo)
    out = np.empty((len(samples), k, 4, G, G), bool)
    flat = [(i, j) for i in range(len(samples)) for j in range(k)]
    for b in range(0, len(flat), bs):
        chunk = flat[b : b + bs]
        cond = torch.from_numpy(C[[i for i, _ in chunk]]).to(sampler.device)
        labs = torch.full((len(chunk),), lab, dtype=torch.long, device=sampler.device)
        xT = torch.stack(
            [torch.randn(4, G, G, generator=torch.Generator().manual_seed(seed + 1000 * i + j)) for i, j in chunk]
        ).to(sampler.device)
        for (i, j), v in zip(chunk, sampler(cond, labs, xT)):
            out[i, j] = v > 0
    return out


# ---------------------------------------------------------------- מדדים נוספים


def score_best(D: np.ndarray, samples) -> dict:
    """best-of-K: לכל קלט, הדגימה עם IoU הקירות הגבוה ביותר. חסם עליון: האם האמת בין האפשרויות."""
    res = {}
    for mode in MODES:
        sc = CompletionScore()
        for d, s in zip(D, samples):
            if s.mode != mode:
                continue
            r = s.region & ~s.visible[0]
            t = s.target[0] & r
            ious = [((p[0] & r & t).sum() / max(1, ((p[0] & r) | t).sum())) for p in d]
            sc.add(d[int(np.argmax(ious))], s.target, s.visible, s.region)
        res[mode] = sc.table()
    return res


def wall_iou(table: dict, mode: str, key: str = "iou") -> float:
    return float(table[mode]["wall"][key] or 0.0)


def block(D, samples) -> dict:
    """כל המדדים לקבוצת דגימות אחת."""
    return {
        "single": score_draws(D, samples),
        "consensus": score_preds(list(D.mean(1) > 0.5), samples),
        "best_of_k": score_best(D, samples),
        "extra": diversity_and_calibration(D, samples),
    }


def headline(tag: str, b: dict) -> str:
    s, c = b["single"], b["consensus"]
    return (
        f"{tag:34s} wall IoU w {wall_iou(s, 'window'):.3f} d {wall_iou(s, 'dropout'):.3f} | "
        f"vote w {wall_iou(c, 'window'):.3f} | best w {wall_iou(b['best_of_k'], 'window'):.3f} | "
        f"inv w {wall_iou(s, 'window', 'invented'):.3f} | inst {s['window']['installation']['iou'] or 0:.3f} "
        f"pit {s['window']['pit']['iou'] or 0:.3f}"
    )


def check_criteria(res: dict, pilot: dict | None) -> list[dict]:
    """הקריטריונים כפי שנקבעו מראש (criteria.md). מחזיר רשימה של (שם, ערך, סף, עבר)."""
    cy = res["courtyard"]["label"]
    out = []

    def add(name, value, thr, ok):
        out.append({"criterion": name, "value": round(float(value), 4), "threshold": thr, "pass": bool(ok)})

    inst = cy["single"]["window"]["installation"]["iou"] or 0.0
    pit = cy["single"]["window"]["pit"]["iou"] or 0.0
    add("C1 installation IoU (courtyard, window, single)", inst, ">= 0.05", inst >= 0.05)
    add("C1 pit IoU (courtyard, window, single)", pit, ">= 0.05", pit >= 0.05)
    ww, wd = wall_iou(cy["single"], "window"), wall_iou(cy["single"], "dropout")
    add("C2 wall IoU window (courtyard, single)", ww, ">= 0.33", ww >= 0.33)
    add("C2 wall IoU dropout (courtyard, single)", wd, ">= 0.45", wd >= 0.45)
    inv = wall_iou(res["random"]["unknown"]["single"], "window", "invented")
    add("C3 invented walls, random, label unknown (window, single)", inv, "<= 0.14", inv <= 0.14)
    cal = cy["extra"]["window"]["calibration_wall"][-1]["true_wall_rate"] or 0.0
    add("C4 walls drawn by all K are real (courtyard, window)", cal, ">= 0.90", cal >= 0.90)
    lab = np.mean([wall_iou(res[k]["label"]["single"], "window") for k in TYPES])
    unk = np.mean([wall_iou(res[k]["unknown"]["single"], "window") for k in TYPES])
    add("C5 mean wall IoU, correct label minus unknown (window)", lab - unk, ">= 0", lab >= unk)
    return out


# ---------------------------------------------------------------- ריצה ארוכה: אימות לאורך הדרך, שמירת מצב, ערות


def val_eval(sampler: SamplerV2, V: dict, k: int, bs: int) -> dict:
    """מדדי אימות קבועים לאורך הריצה: אותם קלטים ואותו רעש בכל נקודה, כדי שההשוואה תהיה מזווגת."""
    m = {}
    for ti, name in enumerate(TYPES):
        S = V[name]
        D = draw(sampler, S, ti, k, seed=40_000, bs=bs)
        sd = score_draws(D, S)
        m[f"{name}_wall_iou_window"] = wall_iou(sd, "window")
        m[f"{name}_wall_iou_dropout"] = wall_iou(sd, "dropout")
        if name == "courtyard":
            m["courtyard_inst_iou_window"] = float(sd["window"]["installation"]["iou"] or 0.0)
            m["courtyard_pit_iou_window"] = float(sd["window"]["pit"]["iou"] or 0.0)
            m["courtyard_invented_window"] = wall_iou(sd, "window", "invented")
            cal = diversity_and_calibration(D, S)["window"]
            m["courtyard_all_agree_true"] = float(cal["calibration_wall"][-1]["true_wall_rate"] or 0.0)
            m["courtyard_diversity_window"] = float(cal["diversity_wall"] or 0.0)
    D = draw(sampler, V["random"], UNK, k, seed=50_000, bs=bs)
    sd = score_draws(D, V["random"])
    m["random_invented_window"] = wall_iou(sd, "window", "invented")
    m["random_wall_iou_window"] = wall_iou(sd, "window")
    m.update(by_template(D, V["random"], V.get("random_tpl")))
    if V.get("diverse"):
        D = draw(sampler, V["diverse"], UNK, k, seed=60_000, bs=bs)
        sd = score_draws(D, V["diverse"])
        m["diverse_invented_window"] = wall_iou(sd, "window", "invented")
        m["diverse_wall_iou_window"] = wall_iou(sd, "window")
    return m


def by_template(D: np.ndarray, samples: list, tpl: list | None) -> dict:
    """קירות מומצאים ו-IoU ב-random, בנפרד לתבנית rooms ולתבנית open (אבחון, לא קריטריון)."""
    out = {}
    if not tpl:
        return out
    for name in ("rooms", "open"):
        idx = [i for i, t in enumerate(tpl[: len(samples)]) if t == name]
        if not idx:
            continue
        sd = score_draws(D[idx], [samples[i] for i in idx])
        out[f"random_invented_window_{name}"] = wall_iou(sd, "window", "invented")
        out[f"random_wall_iou_window_{name}"] = wall_iou(sd, "window")
    return out


def val_line(m: dict) -> str:
    return (
        f"אימות @ {m['minutes']:.0f} דק' (צעד {m['step']}): קירות חצר w {m['courtyard_wall_iou_window']:.3f} "
        f"d {m['courtyard_wall_iou_dropout']:.3f} | אולם w {m['hall_wall_iou_window']:.3f} | "
        f"אשכול w {m['cluster_wall_iou_window']:.3f} | מתקן {m['courtyard_inst_iou_window']:.3f} "
        f"בור {m['courtyard_pit_iou_window']:.3f} | המצאה random {m['random_invented_window']:.3f} | "
        f"כולן מסכימות {m['courtyard_all_agree_true']:.3f} ({m['eval_sec']} ש', שיא זיכרון {m.get('gpu_peak_mb', 0)}MB)"
    )


def check_long(vc: list, ref_min: float = 150.0) -> list:
    """הקריטריונים של הריצה הארוכה (results/diffusion_v2_long/criteria.md): סוף האימון מול נקודת 150 הדקות."""
    ref = min(vc, key=lambda e: abs(e["minutes"] - ref_min))
    end = vc[-1]
    out = []

    def add(name, value, thr, ok):
        out.append({"criterion": name, "value": round(float(value), 4), "threshold": thr, "pass": bool(ok)})

    d = end["courtyard_wall_iou_window"] - ref["courtyard_wall_iou_window"]
    add(f"L1 courtyard wall IoU window, end minus {ref['minutes']:.0f} min (val)", d, ">= +0.01", d >= 0.01)
    add(
        "L2 installation IoU at end (val, courtyard, window)",
        end["courtyard_inst_iou_window"],
        ">= 0.05",
        end["courtyard_inst_iou_window"] >= 0.05,
    )
    add(
        "L2 pit IoU at end (val, courtyard, window)",
        end["courtyard_pit_iou_window"],
        ">= 0.05",
        end["courtyard_pit_iou_window"] >= 0.05,
    )
    d = end["random_invented_window"] - ref["random_invented_window"]
    add("L3 random invented walls, end minus ref (val)", d, "<= +0.01", d <= 0.01)
    d = end["courtyard_all_agree_true"] - ref["courtyard_all_agree_true"]
    add("L3 all-agree true-wall rate, end minus ref (val)", d, ">= -0.02", d >= -0.02)
    l1 = out[0]["pass"]
    l2 = out[1]["pass"] and out[2]["pass"]
    l3 = out[3]["pass"] and out[4]["pass"]
    out.append(
        {
            "criterion": "VERDICT more training helps: (L1 or L2) and L3",
            "value": None,
            "threshold": None,
            "pass": bool((l1 or l2) and l3),
        }
    )
    return out


def check_unk(end: dict, ref: dict, ctrl: dict | None = None) -> list:
    """הקריטריונים של אימון 'לא ידוע' על פריסות מגוונות (results/diffusion_v2_unk/criteria.md).
    end: נקודת האימות האחרונה של הריצה. ref: הסוף של הריצה הארוכה (420 דק'), אותם קלטים ואותו רעש.
    ctrl: הסוף של ריצת הביקורת (אותו המשך, בלי פריסות מגוונות). בלעדיו אין עדיין פסיקה סופית."""
    out = []

    def add(name, value, thr, ok):
        out.append({"criterion": name, "value": round(float(value), 4), "threshold": thr, "pass": bool(ok)})

    d = end["random_invented_window"] - ref["random_invented_window"]
    add("U1 random invented walls, end minus long-run end (val)", d, "<= -0.03", d <= -0.03)
    d = end["courtyard_wall_iou_window"] - ref["courtyard_wall_iou_window"]
    add("U2 courtyard wall IoU window, end minus ref (val)", d, ">= -0.01", d >= -0.01)
    d = end["courtyard_wall_iou_dropout"] - ref["courtyard_wall_iou_dropout"]
    add("U2 courtyard wall IoU dropout, end minus ref (val)", d, ">= -0.02", d >= -0.02)
    d = end["random_wall_iou_window"] - ref["random_wall_iou_window"]
    add("U3 random wall IoU window, end minus ref (val)", d, ">= -0.02", d >= -0.02)
    d = end["courtyard_all_agree_true"] - ref["courtyard_all_agree_true"]
    add("U4 all-agree true-wall rate, end minus ref (val)", d, ">= -0.02", d >= -0.02)
    ok = all(c["pass"] for c in out)
    if ctrl is None:
        out.append(
            {"criterion": "VERDICT pending: needs the control run (A)", "value": None, "threshold": None, "pass": False}
        )
        return out
    d = ctrl["random_invented_window"] - end["random_invented_window"]
    add("A random invented walls, control end minus run end (val)", d, ">= 0.02", d >= 0.02)
    out.append(
        {
            "criterion": "VERDICT diverse 'unknown' training works: U1-U4 and A",
            "value": None,
            "threshold": None,
            "pass": bool(ok and out[-1]["pass"]),
        }
    )
    return out


def save_state(path: Path, **st):
    tmp = Path(str(path) + ".tmp")
    torch.save(st, tmp)
    os.replace(tmp, path)


def keep_awake(on: bool):
    """Windows: מבקש מהמערכת לא להירדם כל עוד התהליך רץ. לא משנה הגדרות; הבקשה נעלמת כשהתהליך נגמר."""
    if os.name != "nt":
        return
    import ctypes

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="פריסות לכל טיפוס (80/10/10)")
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--max-steps", type=int, default=200000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pool", type=int, default=10)
    ap.add_argument("--p-unk", type=float, default=0.2, help="שיעור התווית 'לא ידוע' באימון")
    ap.add_argument("--p-walls", type=float, default=0.25, help="שיעור מצב 'רק קירות' באימון")
    ap.add_argument("--gamma", type=float, default=5.0, help="Min-SNR gamma; 0 = בלי")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--cw-rare-only", action="store_true", help="משקל רק למתקן ולבור; קיר ורצפה במשקל 1")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--k-small", type=int, default=4)
    ap.add_argument("--n-test", type=int, default=0, help="0 = 600 ל-courtyard ול-random, 300 לשאר")
    ap.add_argument("--eval-steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "diffusion_v2"))
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "diffusion_v2_ema.pt"))
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-at", default="", help="דקות אימון לאימות ביניים, למשל 75,150,225")
    ap.add_argument("--val-n", type=int, default=300, help="קלטי אימות ל-courtyard ול-random; חצי לשאר")
    ap.add_argument("--val-k", type=int, default=4)
    ap.add_argument("--val-bs", type=int, default=128)
    ap.add_argument("--state-every", type=int, default=5000, help="שמירת מצב מלא כל כמה צעדים")
    ap.add_argument("--resume", action="store_true", help="ממשיך מקובץ המצב אם קיים")
    ap.add_argument("--init-state", default="", help="מתחיל ממצב מלא של ריצה אחרת (רשת, EMA, אופטימייזר, צעד)")
    ap.add_argument("--diverse-n", type=int, default=0, help="פריסות מגוונות (80/10/10); גם לאימות כשאין אימון")
    ap.add_argument("--p-diverse", type=float, default=0.0, help="חלק האצווה מהפריסות המגוונות, תמיד 'לא ידוע'")
    ap.add_argument("--unk-ref", default="", help="val_curve.json של ריצת הייחוס; מפעיל את הקריטריונים U")
    ap.add_argument("--skip-test", action="store_true", help="בלי הערכה על סט הבדיקה (ריצת ביקורת)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logf = open(out / "train.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    D = load_types(args.n)
    occ = occupancy(D)
    cw_np = np.ones(4) if args.no_class_weights else class_weights(occ)
    if args.cw_rare_only:
        cw_np[:2] = 1.0
    log(
        f"טיפוסים {TYPES}: אימון {sum(len(D[k]['train']) for k in TYPES)} פריסות; "
        f"שכיחות {np.round(occ, 4).tolist()}, משקלים {np.round(cw_np, 2).tolist()} ({time.time() - t0:.0f} ש')"
    )

    model = CondUNet().to(device).to(memory_format=torch.channels_last)
    ema = CondUNet().to(device).to(memory_format=torch.channels_last)
    ema.load_state_dict(model.state_dict())
    ema.eval().requires_grad_(False)
    log(f"CondUNet: {n_params(model) / 1e6:.2f}M פרמטרים, מכשיר {device}")
    setup = {
        "types": TYPES,
        "n_per_type": args.n,
        "pool": args.pool,
        "p_unk": args.p_unk,
        "p_walls": args.p_walls,
        "gamma": args.gamma,
        "cw_rare_only": args.cw_rare_only,
        "class_weights": cw_np.round(3).tolist(),
        "occupancy": occ.round(5).tolist(),
        "batch": args.bs,
        "lr": args.lr,
        "params_M": round(n_params(model) / 1e6, 2),
    }

    rnd_all = load_kind("random", args.n)
    vn = args.val_n
    V = {k: D[k]["val"][: vn if k == "courtyard" else vn // 2] for k in TYPES}
    V["random"] = rnd_all["val"][:vn]
    V["random_tpl"] = random_templates(args.n, "val", len(V["random"]))
    div_train = []
    if args.diverse_n:
        div = [generate_diverse(s) for s in range(args.diverse_n)]
        n_tr, n_va = int(args.diverse_n * 0.8), int(args.diverse_n * 0.1)
        div_train = div[:n_tr]
        V["diverse"] = fixed_samples(div[n_tr : n_tr + n_va], 3_000_000)[:vn]
        log(
            f"פריסות מגוונות: {len(div_train)} לאימון, {len(V['diverse'])} קלטי אימות; "
            f"חלק באצווה {args.p_diverse} ({time.time() - t0:.0f} ש')"
        )
    setup.update({"init_state": args.init_state, "diverse_n": args.diverse_n, "p_diverse": args.p_diverse})
    eval_at = sorted(float(x) for x in args.eval_at.split(",") if x.strip())
    val_curve: list = []
    state_path = Path(args.ckpt + ".state.pt")
    stem = str(Path(args.ckpt).with_suffix(""))

    def run_val(minutes: float, step: int):
        torch.save(ema.state_dict(), f"{stem}_t{int(round(minutes))}.pt")
        torch.cuda.empty_cache() if device == "cuda" else None
        tv = time.time()
        met = val_eval(SamplerV2(ema, device, steps=args.eval_steps), V, args.val_k, args.val_bs)
        met.update(
            {
                "minutes": round(minutes, 1),
                "step": step,
                "eval_sec": round(time.time() - tv),
                "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else 0,
            }
        )
        val_curve.append(met)
        (out / "val_curve.json").write_text(json.dumps(val_curve, ensure_ascii=False, indent=1), encoding="utf-8")
        log(val_line(met))
        torch.cuda.empty_cache() if device == "cuda" else None

    if not args.eval_only:
        PX, PY, PL = build_pool(D, args.pool, args.seed)
        DX = DY = None
        if div_train and args.p_diverse > 0:
            DX, DY = build_pool_list(div_train, args.pool, args.seed + 1)
        log(f"מאגר מסכות: {len(PX)} טיפוסים, {0 if DX is None else len(DX)} מגוונות ({time.time() - t0:.0f} ש')")
        torch.backends.cudnn.benchmark = True
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, fused=device == "cuda")
        ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=device)
        cw = torch.tensor(cw_np, dtype=torch.float32, device=device)
        step, train_sec, losses, curve, done = 0, 0.0, [], [], []
        if args.resume and state_path.exists():
            st = torch.load(state_path, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            ema.load_state_dict(st["ema"])
            opt.load_state_dict(st["opt"])
            step, train_sec, curve, done = st["step"], st["train_sec"], st["curve"], st["done"]
            val_curve.extend(st["val_curve"])
            rng.bit_generator.state = st["np_rng"]
            torch.set_rng_state(st["torch_rng"].cpu())
            if device == "cuda":
                torch.cuda.set_rng_state_all([r.cpu() for r in st["cuda_rng"]])
            log(f"ממשיך מצעד {step} ({train_sec / 60:.1f} דק' אימון, {len(val_curve)} נקודות אימות)")
        elif args.init_state:
            st = torch.load(args.init_state, map_location=device, weights_only=False)
            model.load_state_dict(st["model"])
            ema.load_state_dict(st["ema"])
            opt.load_state_dict(st["opt"])
            step = st["step"]  # ממשיכים את מונה הצעדים: בלי חימום, ודעיכת EMA כמו קודם
            setup["init_step"] = step
            log(f"מתחיל מהמצב של {args.init_state} (צעד {step}); הדקות נספרות מכאן")

        def snapshot():
            save_state(
                state_path,
                model=model.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                step=step,
                train_sec=train_sec + time.time() - t_seg,
                curve=curve,
                done=done,
                val_curve=val_curve,
                np_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device == "cuda" else [],
            )

        keep_awake(True)
        t_seg = time.time()
        cl = torch.channels_last
        while step < args.max_steps and (train_sec + time.time() - t_seg) < args.minutes * 60:
            model.train()
            idx, idv = mix_batch(rng, len(PX), 0 if DX is None else len(DX), args.bs, args.p_diverse)
            k = int(rng.integers(8))
            xb, yb = PX[idx], PY[idx]
            if len(idv):
                xb, yb = np.concatenate([xb, DX[idv]]), np.concatenate([yb, DY[idv]])
            c6 = d4(torch.from_numpy(xb).to(device).float(), k)
            cond = torch.cat([c6, torch.zeros_like(c6[:, :1])], 1)
            cond = walls_only(cond, torch.from_numpy(rng.random(args.bs) < args.p_walls).to(device))
            cond = cond.contiguous(memory_format=cl)
            x0 = (d4(torch.from_numpy(yb).to(device).float(), k) * 2 - 1).contiguous(memory_format=cl)
            lab_np = np.where(rng.random(len(idx)) < args.p_unk, UNK, PL[idx])
            if len(idv):
                lab_np = np.concatenate([lab_np, np.full(len(idv), UNK, np.int64)])
            lab = torch.from_numpy(lab_np).to(device)
            t = torch.randint(0, T_STEPS, (args.bs,), device=device)
            eps = torch.randn_like(x0)
            a = ab[t]
            xt = a.sqrt()[:, None, None, None] * x0 + (1 - a).sqrt()[:, None, None, None] * eps
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                pred = model(xt, t.float(), cond, lab)
            loss = v2_loss(pred.float(), eps, x0, cond, a, cw, args.gamma)
            for g in opt.param_groups:
                g["lr"] = args.lr * min(1.0, (step + 1) / 500)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                dec = min(0.9995, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(dec).add_(pm.detach(), alpha=1 - dec)
            losses.append(loss.item())
            step += 1
            tmin = (train_sec + time.time() - t_seg) / 60
            if step % 1000 == 0:
                m = float(np.mean(losses[-1000:]))
                losses = losses[-1000:]
                curve.append({"step": step, "loss": m, "minutes": round(tmin, 2)})
                log(f"  צעד {step:6d} loss {m:.4f} ({tmin:.1f} דק')")
            if step % 10000 == 0:
                torch.save(ema.state_dict(), args.ckpt)
            pending = [e for e in eval_at if e not in done and tmin >= e]
            if pending:
                train_sec += time.time() - t_seg
                done.extend(pending)
                run_val(train_sec / 60, step)
                t_seg = time.time()
                snapshot()
            elif step % args.state_every == 0:
                snapshot()
        train_sec += time.time() - t_seg
        t_seg = time.time()
        train_min = train_sec / 60
        torch.save(ema.state_dict(), args.ckpt)
        snapshot()
        setup.update({"steps": step, "train_minutes": round(train_min, 1), "loss_curve": curve})
        log(f"אימון הסתיים: {step} צעדים ב-{train_min:.1f} דק'")
        if eval_at:
            run_val(train_min, step)
        keep_awake(False)
        del opt, model, PX, PY, PL, DX, DY
        torch.cuda.empty_cache() if device == "cuda" else None
    else:
        ema.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))

    def criteria_from_curve() -> list:
        if not val_curve:
            return []
        if args.unk_ref:
            ref = json.loads(Path(args.unk_ref).read_text(encoding="utf-8"))[-1]
            return check_unk(val_curve[-1], ref)
        return check_long(val_curve)

    def log_criteria(crit):
        for c in crit:
            tail = "" if c["value"] is None else f": {c['value']} ({c['threshold']})"
            log(f"  {'PASS' if c['pass'] else 'FAIL'} {c['criterion']}{tail}")

    if args.skip_test:
        crit = criteria_from_curve()
        log_criteria(crit)
        res = {"setup": setup, "val_curve": val_curve, "run_criteria": crit}
        (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"בלי סט הבדיקה (--skip-test). נשמר {out / 'results.json'}. סה\"כ {(time.time() - t0) / 60:.1f} דק'")
        return

    # ---- הערכה
    sampler = SamplerV2(ema, device, steps=args.eval_steps, guidance=args.guidance)
    n_big = args.n_test or 600
    n_small = args.n_test or 300
    tests = {k: D[k]["test"][: n_big if k == "courtyard" else n_small] for k in TYPES}
    rnd = rnd_all["test"][:n_big]
    res = {"setup": setup}
    t1 = time.time()
    for ti, k in enumerate(TYPES):
        res[k] = {
            "label": block(draw(sampler, tests[k], ti, args.k, seed=10_000), tests[k]),
            "unknown": block(draw(sampler, tests[k][:n_small], UNK, args.k_small, seed=10_000), tests[k][:n_small]),
        }
        log(headline(f"{k} label", res[k]["label"]))
        log(headline(f"{k} unknown", res[k]["unknown"]))
    wrong = TYPES.index("hall")
    cy_small = tests["courtyard"][:n_small]
    res["courtyard"]["wrong_label_hall"] = block(draw(sampler, cy_small, wrong, args.k_small, seed=10_000), cy_small)
    res["courtyard"]["walls_only_input"] = block(
        draw(sampler, cy_small, 0, args.k_small, seed=10_000, wo=True), cy_small
    )
    log(headline("courtyard wrong label (hall)", res["courtyard"]["wrong_label_hall"]))
    log(headline("courtyard walls-only input", res["courtyard"]["walls_only_input"]))
    Dr = draw(sampler, rnd, UNK, args.k_small, seed=20_000)
    Drc = draw(sampler, rnd, 0, args.k_small, seed=20_000)
    tpl = random_templates(args.n, "test", len(rnd))
    res["random"] = {
        "unknown": block(Dr, rnd),
        "label_courtyard": block(Drc, rnd),
        "none": score_preds([s.visible for s in rnd], rnd),
        "by_template": {
            "unknown": by_template(Dr, rnd, tpl),
            "label_courtyard": by_template(Drc, rnd, tpl),
            "n": {t: tpl.count(t) for t in ("rooms", "open")},
        },
    }
    del Dr, Drc
    log(headline("random unknown", res["random"]["unknown"]))
    log(headline("random label courtyard", res["random"]["label_courtyard"]))
    log(f"דגימה הסתיימה ({(time.time() - t1) / 60:.1f} דק')")

    # בסיסים: בלי השלמה ושליפה מכל שלושת הטיפוסים
    full = np.concatenate([np.stack([rasterize(l["elements"]) & area_mask(l) for l in D[k]["train"]]) for k in TYPES])
    area = np.concatenate([np.stack([area_mask(l) for l in D[k]["train"]]) for k in TYPES])
    nn_ = NearestPlan(full, area, device=device)
    for k in TYPES:
        res[k]["none"] = score_preds([s.visible for s in tests[k]], tests[k])
        res[k]["nearest"] = score_preds(
            [nn_(s.visible, s.x[4].astype(bool), s.x[5].astype(bool), s.mode) for s in tests[k]], tests[k]
        )
    del nn_
    torch.cuda.empty_cache() if device == "cuda" else None
    Dc = draw(sampler, tests["courtyard"][:n_small], 0, 1, seed=30_000)
    areas = np.stack([s.x[5].astype(bool) for s in tests["courtyard"][:n_small]])
    nov = novelty(Dc[:, 0, 0], areas, full, area, device)
    res["novelty"] = {
        "what": "max wall IoU against any training layout of the 3 types (8 symmetries)",
        "draw_median": float(np.median(nov)),
        "draw_share_over_0.9": float((nov > 0.9).mean()),
    }

    pilot_path = ROOT / "results" / "diffusion_pilot" / "pilot.json"
    pilot = json.loads(pilot_path.read_text(encoding="utf-8")) if pilot_path.exists() else None
    res["criteria"] = check_criteria(res, pilot)
    if val_curve:
        res["val_curve"] = val_curve
        res["unk_criteria" if args.unk_ref else "long_criteria"] = crit = criteria_from_curve()
        res["criteria"] = res["criteria"] + crit
    log_criteria(res["criteria"])
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"נשמר {out / 'results.json'}. סה\"כ {(time.time() - t0) / 60:.1f} דק'")


if __name__ == "__main__":
    main()

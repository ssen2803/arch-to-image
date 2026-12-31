"""פיילוט: דיפוזיה מותנית (DDPM) על רשת הפריסה. נתונים סינתטיים בלבד.

השאלה: האם מודל יוצר, שלמד את מבנה בנייני החצר, משלים חלון חפירה בכמה דרכים סבירות
ושונות, ולא בניחוש ממוצע אחד כמו PriorNet? וכשהדגימות מסכימות, האם ההסכמה מנבאת נכונות?

אין כאן שום חומר מהדו"חות האמיתיים. מבנה החצר הוא טיפוס צעצוע (ראו prior_data.py).

התהליך:
  קדימה (קבוע, בלי למידה): x_t = sqrt(ab_t)*x0 + sqrt(1-ab_t)*eps, כש-x0 ב-{-1,+1}^(4x64x64).
  אימון: הרשת רואה את x_t, את t ואת התנאי (6 ערוצים: מה שנחשף, החלון הידוע, השטח),
         ומנבאת את eps. ה-loss הוא MSE.
  דגימה (DDIM, eta=0): מתחילים מרעש x_T, ובכל צעד מורידים את הרעש שנובא.
         מה שידוע מוצמד בכל צעד, ונשאר "as is": החלון שנחפר, הפיקסלים הגלויים, והשטח שמחוץ
         לאתר. במקומות האלה x_t מוחלף באמת, מורעשת לאותו t באותו רעש x_T.
  K דגימות לכל קלט, מ-K רעשים שונים. ההסכמה ביניהן היא מפת ביטחון.

השוואה, על אותן מסכות בדיקה כמו בפיילוט 06: בלי השלמה, שליפת התוכנית הדומה ביותר,
PriorNet (runs/prior_courtyard_s0.pt), דגימה בודדת, והסכמת רוב של K דגימות.
בנוסף: גיוון בין הדגימות, כיול ההסכמה, חידוש (כמה כל דגימה קרובה לפריסה מסט האימון),
ובדיקה על פריסות random (כפיית טיפוס).

הרצה:        .venv/Scripts/python.exe -X utf8 06_layout_prior/src/diffusion_pilot.py --minutes 90
בדיקה מהירה: ... diffusion_pilot.py --n 60 --minutes 0.3 --k 2 --n-test 8 --eval-steps 5 --out <tmp>
רק איורים:   ... diffusion_pilot.py --figures-only --out 06_layout_prior/results/diffusion_pilot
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
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from prior_data import CHANNELS, G, make_sample  # noqa: E402
from prior_eval import CompletionScore, NearestPlan  # noqa: E402
from prior_model import PriorNet, n_params  # noqa: E402
from train_prior import MODES, load_kind, predict  # noqa: E402

T_STEPS = 1000


# ---------------------------------------------------------------- לוח רעש


def cosine_alpha_bar(T: int = T_STEPS, s: float = 0.008) -> np.ndarray:
    """ab_t לכל t=0..T-1 (Nichol & Dhariwal 2021)."""
    t = np.arange(T + 1) / T
    f = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    ab = f / f[0]
    betas = np.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
    return np.cumprod(1 - betas)


# ---------------------------------------------------------------- הרשת


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(32, c // 4), c)


class TimeEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim * 4))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], 1))


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int, drop: float = 0.1):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(drop)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(te))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class Attn(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        self.n, self.qkv, self.proj, self.h = _gn(c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, C // self.h, H * W).unbind(1)
        o = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(o.transpose(-1, -2).reshape(B, C, H, W))


class DiffUNet(nn.Module):
    """U-Net של DDPM (6.7M פרמטרים): ערוצים 32/64/128/128 ברמות 64/32/16/8, שני בלוקים לרמה, קשב ב-16 וב-8,
    זמן בכל בלוק.

    הקלט: x_t (4 ערוצים) משורשר לתנאי (6 ערוצים). הפלט: הרעש המנובא (4 ערוצים).
    """

    def __init__(self, cin: int = 10, cout: int = 4, base: int = 32, mults=(1, 2, 4, 4), attn_res=(16, 8), nres=2):
        super().__init__()
        tdim = base * 4
        self.temb = TimeEmb(base)
        self.inc = nn.Conv2d(cin, base, 3, padding=1)
        chans, c, res = [base], base, G
        self.down = nn.ModuleList()
        for i, m in enumerate(mults):
            for _ in range(nres):
                blk = nn.ModuleList([ResBlock(c, base * m, tdim)])
                c = base * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.down.append(blk)
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.ModuleList([nn.Conv2d(c, c, 3, stride=2, padding=1)]))
                chans.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, tdim), Attn(c), ResBlock(c, c, tdim)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(nres + 1):
                blk = nn.ModuleList([ResBlock(c + chans.pop(), base * m, tdim)])
                c = base * m
                if res in attn_res:
                    blk.append(Attn(c))
                self.up.append(blk)
            if i > 0:
                self.up.append(
                    nn.ModuleList([nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, c, 3, padding=1)])
                )
                res *= 2
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, cout, 3, padding=1))

    def forward(self, x, t, cond, te_extra=None):
        te = self.temb(t)
        if te_extra is not None:  # גרסה 2: תווית הטיפוס מתווספת לזמן
            te = te + te_extra
        h = self.inc(torch.cat([x, cond], 1))
        hs = [h]
        for blk in self.down:
            if isinstance(blk[0], ResBlock):
                h = blk[0](h, te)
                for a in blk[1:]:
                    h = a(h)
            else:
                h = blk[0](h)
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, te)), te)
        for blk in self.up:
            if isinstance(blk[0], ResBlock):
                h = blk[0](torch.cat([h, hs.pop()], 1), te)
                for a in blk[1:]:
                    h = a(h)
            else:
                h = blk[1](blk[0](h))
        return self.out(h)


# ---------------------------------------------------------------- נתונים


def build_pool(layouts: list[dict], per: int, seed: int):
    """per מסכות לכל פריסת אימון (מצב אקראי). תנאי (6) ומטרה (4), בוליאני."""
    rng = np.random.default_rng(seed)
    n = len(layouts) * per
    X = np.empty((n, 6, G, G), bool)
    Y = np.empty((n, 4, G, G), bool)
    i = 0
    for lay in layouts:
        for _ in range(per):
            s = make_sample(lay, MODES[int(rng.integers(2))], rng)
            X[i], Y[i] = s.x.astype(bool), s.target
            i += 1
    return X, Y


def d4(t: torch.Tensor, k: int) -> torch.Tensor:
    out = torch.rot90(t, k % 4, dims=(-2, -1))
    return torch.flip(out, dims=(-1,)) if k >= 4 else out


def pins(cond: torch.Tensor):
    """מה מוצמד: מחוץ לשטח, החלון הידוע, והפיקסלים הגלויים. ערכי היעד שם: הגלוי (±1)."""
    vis, known, area = cond[:, :4] > 0.5, cond[:, 4:5] > 0.5, cond[:, 5:6] > 0.5
    pin = (~area) | known | vis
    return pin, vis.float() * 2 - 1


# ---------------------------------------------------------------- דגימה


class Sampler:
    def __init__(self, model: nn.Module, device: str, steps: int = 50):
        self.model, self.device = model, device
        self.ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=device)
        self.ts = np.linspace(T_STEPS - 1, 0, steps).round().astype(int)

    @torch.no_grad()
    def __call__(self, cond: torch.Tensor, xT: torch.Tensor, keep: tuple = ()):
        """DDIM (eta=0). מחזיר x0 סופי (רציף) ותחזיות x0 בצעדים שב-keep."""
        pin, val = pins(cond)
        x, traj = xT.clone(), {}
        for i, t in enumerate(self.ts):
            ab_t = self.ab[t]
            ab_prev = self.ab[self.ts[i + 1]] if i + 1 < len(self.ts) else torch.tensor(1.0, device=self.device)
            x = torch.where(pin, ab_t.sqrt() * val + (1 - ab_t).sqrt() * xT, x)  # "as is" מוצמד
            tt = torch.full((len(x),), float(t), device=self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                eps = self.model(x, tt, cond).float()
            x0 = ((x - (1 - ab_t).sqrt() * eps) / ab_t.sqrt()).clamp(-1, 1)
            eps = (x - ab_t.sqrt() * x0) / (1 - ab_t).sqrt()
            if i in keep:
                traj[i] = torch.where(pin, val, x0).cpu().numpy()
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return torch.where(pin, val, x).cpu().numpy(), traj


def draw(sampler: Sampler, samples, k: int, seed: int, bs: int = 384) -> np.ndarray:
    """k דגימות לכל קלט -> (N,k,4,G,G) bool. הרעש נקבע לפי seed, אינדקס ודגימה."""
    cond_all = np.stack([s.x for s in samples])
    out = np.empty((len(samples), k, 4, G, G), bool)
    flat = [(i, j) for i in range(len(samples)) for j in range(k)]
    for b in range(0, len(flat), bs):
        chunk = flat[b : b + bs]
        cond = torch.from_numpy(cond_all[[i for i, _ in chunk]]).to(sampler.device)
        xT = torch.stack(
            [torch.randn(4, G, G, generator=torch.Generator().manual_seed(seed + 1000 * i + j)) for i, j in chunk]
        ).to(sampler.device)
        x0, _ = sampler(cond, xT)
        for (i, j), v in zip(chunk, x0):
            out[i, j] = v > 0
    return out


# ---------------------------------------------------------------- מדדים


def score_preds(preds, samples) -> dict:
    res = {}
    for mode in MODES:
        sc = CompletionScore()
        for p, s in zip(preds, samples):
            if s.mode == mode:
                sc.add(p, s.target, s.visible, s.region)
        res[mode] = sc.table()
    return res


def score_draws(D: np.ndarray, samples) -> dict:
    """כל דגימה נספרת לחוד (micro על כל הדגימות): האיכות הצפויה של דגימה אחת."""
    res = {}
    for mode in MODES:
        sc = CompletionScore()
        for d, s in zip(D, samples):
            if s.mode == mode:
                for p in d:
                    sc.add(p, s.target, s.visible, s.region)
        res[mode] = sc.table()
    return res


def diversity_and_calibration(D: np.ndarray, samples) -> dict:
    """גיוון: 1-IoU ממוצע בין זוגות דגימות (קירות, בשטח החבוי). כיול: שיעור קיר אמיתי לפי הסכמה."""
    k = D.shape[1]
    out = {}
    for mode in MODES:
        div, hits, cnt = [], np.zeros(k + 1), np.zeros(k + 1)
        for d, s in zip(D, samples):
            if s.mode != mode:
                continue
            r = s.region & ~s.visible[0]
            w = d[:, 0] & r  # (k,G,G)
            pair = []
            for a in range(k):
                for b in range(a + 1, k):
                    u = (w[a] | w[b]).sum()
                    if u:
                        pair.append(1 - (w[a] & w[b]).sum() / u)
            if pair:
                div.append(float(np.mean(pair)))
            votes = w.sum(0)[r]
            truth = s.target[0][r]
            np.add.at(cnt, votes, 1)
            np.add.at(hits, votes, truth)
        out[mode] = {
            "diversity_wall": float(np.mean(div)) if div else None,
            "calibration_wall": [
                {
                    "votes": v,
                    "of": k,
                    "cells": int(cnt[v]),
                    "true_wall_rate": float(hits[v] / cnt[v]) if cnt[v] else None,
                }
                for v in range(k + 1)
            ],
        }
    return out


@torch.no_grad()
def novelty(walls: np.ndarray, area: np.ndarray, train_full: np.ndarray, train_area: np.ndarray, device: str):
    """לכל פריסה: IoU הקירות הגבוה ביותר מול פריסת אימון כלשהי (8 סימטריות). קרוב ל-1 = העתקה."""
    from prior_data import dihedral

    cw = np.concatenate([dihedral(train_full[:, 0], k) for k in range(8)]).reshape(-1, G * G)
    C = torch.from_numpy(cw.astype(np.float16)).to(device)
    csum = C.float().sum(1)
    best = []
    for w, a in zip(walls, area):
        v = torch.from_numpy((w & a).reshape(-1).astype(np.float16)).to(device)
        inter = (C @ v).float()
        iou = inter / (csum + v.float().sum() - inter + 1e-6)
        best.append(float(iou.max()))
    del C
    return np.array(best)


# ---------------------------------------------------------------- איורים

PAL = {
    "bg": (255, 250, 240),
    "out": (226, 232, 240),
    "known": (255, 236, 179),
    "wall": (107, 62, 38),
    "floor": (242, 217, 166),
    "installation": (59, 130, 196),
    "pit": (76, 154, 91),
    "frame": (230, 120, 30),
}
ORDER = (1, 0, 2, 3)  # רצפה מתחת, קיר מעליה, אחר כך מתקן ובור


def render(ch: np.ndarray, area: np.ndarray, known=None, scale: int = 8, cont: bool = False, frame=None):
    """ch: (4,G,G) בוליאני, או רציף ב-[-1,1] כש-cont. מחזיר תמונת PIL."""
    from PIL import Image, ImageDraw

    im = np.empty((G, G, 3), np.float32)
    im[:] = PAL["bg"]
    im[~area] = PAL["out"]
    if known is not None:
        im[known & area] = PAL["known"]
    for c in ORDER:
        col = np.array(PAL[CHANNELS[c]], np.float32)
        a = np.clip((ch[c] + 1) / 2, 0, 1)[..., None] if cont else (ch[c] & area)[..., None].astype(np.float32)
        im = im * (1 - a) + col * a
    img = Image.fromarray(im.clip(0, 255).astype(np.uint8)).resize((G * scale, G * scale), Image.NEAREST)
    if frame is not None and frame.any():
        ys, xs = np.where(frame)
        ImageDraw.Draw(img).rectangle(
            [xs.min() * scale, ys.min() * scale, (xs.max() + 1) * scale - 1, (ys.max() + 1) * scale - 1],
            outline=PAL["frame"],
            width=max(2, scale // 2),
        )
    return img


def render_agree(votes: np.ndarray, k: int, region: np.ndarray, base: np.ndarray, area, known, scale: int = 8):
    """הסכמה על קיר בשטח החבוי: לבן = אף דגימה, חום מלא = כל הדגימות. השאר כמו הקלט."""
    from PIL import Image

    img = np.asarray(render(base, area, known, scale=1)).astype(np.float32)
    f = (votes / k)[..., None]
    col = np.array(PAL["wall"], np.float32)
    hid = np.array(PAL["bg"], np.float32) * (1 - f) + col * f
    img = np.where(region[..., None], hid, img)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize((G * scale, G * scale), Image.NEAREST)


def make_figures(out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = np.load(out / "examples.npz")
    pdir = out / "panels"
    pdir.mkdir(exist_ok=True)
    k = z["draws"].shape[1]
    # 1. הרעש קדימה
    for j, t in enumerate(z["noise_t"]):
        render(z["noise_x"][j], z["noise_area"], cont=True).save(pdir / f"noise_{j}_t{int(t)}.png")
    # 2. דוגמאות: קלט, דגימות, הסכמה, אמת, בסיסים
    rows = []
    for e in range(len(z["vis"])):
        vis, known, area, tgt = z["vis"][e], z["known"][e], z["area"][e], z["target"][e]
        region = area & ~known
        panels = {
            "input": render(vis, area, known, frame=known),
            "truth": render(tgt, area, known, frame=known),
            "priornet": render(z["priornet"][e], area, known, frame=known),
            "nearest": render(z["nearest"][e], area, known, frame=known),
            "agree": render_agree((z["draws"][e][:, 0] & region).sum(0), k, region & ~vis[0], vis, area, known),
        }
        for j in range(k):
            panels[f"draw{j}"] = render(z["draws"][e][j], area, known, frame=known)
        for name, im in panels.items():
            im.save(pdir / f"ex{e}_{name}.png")
        rows.append(panels)
    # 3. התהליך ההפוך ומעבר במרחב הרעש (דוגמה 0)
    for j, x in enumerate(z["traj"]):
        render(x, z["area"][0], z["known"][0], cont=True, frame=z["known"][0]).save(pdir / f"reverse_{j}.png")
    for j, x in enumerate(z["walk"]):
        render(x, z["area"][0], z["known"][0], frame=z["known"][0]).save(pdir / f"walk_{j}.png")
    # סיכום אחד ל-README
    cols = ["input", "nearest", "priornet"] + [f"draw{j}" for j in range(min(4, k))] + ["agree", "truth"]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.9 * len(cols), 2.0 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, panels in enumerate(rows):
        for c, name in enumerate(cols):
            axes[r, c].imshow(panels[name])
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(name, fontsize=9)
    plt.tight_layout()
    fig.savefig(out / "samples.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="פריסות לכל סוג (80/10/10), כמו בפיילוט 06")
    ap.add_argument("--minutes", type=float, default=90, help="תקציב זמן לאימון (ב-3050: כ-0.29 ש' לצעד)")
    ap.add_argument("--max-steps", type=int, default=60000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--pool", type=int, default=10, help="מסכות לכל פריסת אימון")
    ap.add_argument("--k", type=int, default=8, help="דגימות לכל קלט בהערכה")
    ap.add_argument("--k-random", type=int, default=4)
    ap.add_argument("--eval-steps", type=int, default=50, help="צעדי DDIM")
    ap.add_argument("--n-test", type=int, default=0, help="0 = כל סט הבדיקה")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "results" / "diffusion_pilot"))
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "diffusion_pilot_ema.pt"))
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        make_figures(out)
        return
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
    data = load_kind("courtyard", args.n)
    test = data["test"][: args.n_test] if args.n_test else data["test"]
    log(f"פריסות courtyard: אימון {len(data['train'])}, בדיקה {len(test)} קלטים ({time.time() - t0:.0f} ש')")
    PX, PY = build_pool(data["train"], args.pool, args.seed)
    log(f"מאגר מסכות: {len(PX)} ({time.time() - t0:.0f} ש')")

    torch.backends.cudnn.benchmark = True
    model = DiffUNet().to(device).to(memory_format=torch.channels_last)
    ema = DiffUNet().to(device).to(memory_format=torch.channels_last)
    ema.load_state_dict(model.state_dict())
    ema.eval().requires_grad_(False)
    log(f"DiffUNet: {n_params(model) / 1e6:.2f}M פרמטרים, מכשיר {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=device)

    # ---- אימון
    step, t_train, losses, curve = 0, time.time(), [], []
    while step < args.max_steps and (time.time() - t_train) < args.minutes * 60:
        model.train()
        idx = rng.integers(0, len(PX), args.bs)
        k = int(rng.integers(8))
        cl = torch.channels_last
        cond = d4(torch.from_numpy(PX[idx]).to(device).float(), k).contiguous(memory_format=cl)
        x0 = (d4(torch.from_numpy(PY[idx]).to(device).float(), k) * 2 - 1).contiguous(memory_format=cl)
        t = torch.randint(0, T_STEPS, (args.bs,), device=device)
        eps = torch.randn_like(x0)
        a = ab[t][:, None, None, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(xt, t.float(), cond)
        loss = F.mse_loss(pred.float(), eps)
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
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        losses.append(loss.item())
        step += 1
        if step % 1000 == 0:
            m = float(np.mean(losses[-1000:]))
            curve.append({"step": step, "loss": m, "minutes": (time.time() - t_train) / 60})
            log(f"  צעד {step:6d} loss {m:.4f} ({(time.time() - t_train) / 60:.1f} דק')")
        if step % 10000 == 0:
            torch.save(ema.state_dict(), args.ckpt)
    train_min = (time.time() - t_train) / 60
    torch.save(ema.state_dict(), args.ckpt)
    log(f"אימון הסתיים: {step} צעדים ב-{train_min:.1f} דק'")
    del opt, model
    torch.cuda.empty_cache() if device == "cuda" else None

    # ---- הערכה
    sampler = Sampler(ema, device, steps=args.eval_steps)
    t1 = time.time()
    D = draw(sampler, test, args.k, seed=10_000)
    log(f"{args.k} דגימות ל-{len(test)} קלטים ({time.time() - t1:.0f} ש')")
    res = {
        "setup": {
            "n_layouts": args.n,
            "train_layouts": len(data["train"]),
            "test_inputs": len(test),
            "pool_per_layout": args.pool,
            "steps": step,
            "train_minutes": round(train_min, 1),
            "batch": args.bs,
            "lr": args.lr,
            "k": args.k,
            "ddim_steps": args.eval_steps,
            "params_M": round(sum(p.numel() for p in ema.parameters()) / 1e6, 2),
            "schedule": "cosine, T=1000, eps-prediction, EMA 0.9995",
            "loss_curve": curve,
        }
    }
    res["none"] = score_preds([s.visible for s in test], test)
    res["diffusion_single"] = score_draws(D, test)
    res["diffusion_consensus"] = score_preds(list(D.mean(1) > 0.5), test)
    res["diffusion_extra"] = diversity_and_calibration(D, test)

    prior = PriorNet().to(device)
    prior.load_state_dict(torch.load(ROOT / "runs" / "prior_courtyard_s0.pt", map_location=device, weights_only=True))
    P = predict(prior, test, device)
    res["priornet_s0"] = score_preds(list(P), test)
    nn_ = NearestPlan(data["train_full"], data["train_area"], device=device)
    NP = [nn_(s.visible, s.x[4].astype(bool), s.x[5].astype(bool), s.mode) for s in test]
    res["nearest"] = score_preds(NP, test)
    del nn_
    torch.cuda.empty_cache() if device == "cuda" else None

    areas = np.stack([s.x[5].astype(bool) for s in test])
    nov_d = novelty(D[:, 0, 0], areas, data["train_full"], data["train_area"], device)
    nov_t = novelty(np.stack([s.target[0] for s in test]), areas, data["train_full"], data["train_area"], device)
    res["novelty"] = {
        "what": "max wall IoU of a whole layout against any training layout (8 symmetries)",
        "diffusion_draw_median": float(np.median(nov_d)),
        "truth_median": float(np.median(nov_t)),
        "diffusion_share_over_0.9": float((nov_d > 0.9).mean()),
        "truth_share_over_0.9": float((nov_t > 0.9).mean()),
    }
    log(f"חידוש: דגימה {res['novelty']['diffusion_draw_median']:.3f}, אמת {res['novelty']['truth_median']:.3f}")

    # ---- כפיית טיפוס: פריסות random
    rnd = load_kind("random", args.n)["test"]
    rnd = rnd[: args.n_test] if args.n_test else rnd
    DR = draw(sampler, rnd, args.k_random, seed=20_000)
    res["random_test"] = {
        "diffusion_single": score_draws(DR, rnd),
        "priornet_s0": score_preds(list(predict(prior, rnd, device)), rnd),
        "none": score_preds([s.visible for s in rnd], rnd),
    }

    for name in ("none", "nearest", "priornet_s0", "diffusion_single", "diffusion_consensus"):
        w = [res[name][m]["wall"] for m in MODES]
        log(
            f"  {name:20s} wall IoU window {w[0]['iou'] or 0:.3f} dropout {w[1]['iou'] or 0:.3f} | "
            f"invented {w[0]['invented'] or 0:.3f} / {w[1]['invented'] or 0:.3f}"
        )
    (out / "pilot.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- דוגמאות לאיורים: 3 חלונות ו-1 dropout
    pick = [i for i, s in enumerate(test) if s.mode == "window"][:3] + [
        i for i, s in enumerate(test) if s.mode == "dropout"
    ][:1]
    s0 = test[pick[0]]
    keep = tuple(int(v) for v in np.linspace(0, args.eval_steps - 1, 6).round())
    cond0 = torch.from_numpy(s0.x[None]).to(device)
    xa = torch.randn(1, 4, G, G, generator=torch.Generator().manual_seed(10_000 + 1000 * pick[0])).to(device)
    _, traj = sampler(cond0, xa, keep=keep)
    xb = torch.randn(1, 4, G, G, generator=torch.Generator().manual_seed(777)).to(device)
    walk = []
    for a in np.linspace(0, 1, 7):  # slerp בין שני רעשים
        om = torch.acos((xa * xb).sum() / (xa.norm() * xb.norm()))
        xs = (torch.sin((1 - a) * om) * xa + torch.sin(a * om) * xb) / torch.sin(om)
        walk.append(sampler(cond0, xs)[0][0] > 0)
    noise_t = np.array([0, 100, 250, 450, 700, 999])
    lay0 = data["train"][0]
    from prior_data import area_mask, rasterize

    x00 = (rasterize(lay0["elements"]) & area_mask(lay0)).astype(np.float32) * 2 - 1
    e0 = np.random.default_rng(5).standard_normal(x00.shape).astype(np.float32)
    abn = cosine_alpha_bar()
    noise_x = np.stack([np.sqrt(abn[t]) * x00 + np.sqrt(1 - abn[t]) * e0 for t in noise_t])
    np.savez_compressed(
        out / "examples.npz",
        vis=np.stack([test[i].visible for i in pick]),
        known=np.stack([test[i].x[4].astype(bool) for i in pick]),
        area=np.stack([test[i].x[5].astype(bool) for i in pick]),
        target=np.stack([test[i].target for i in pick]),
        draws=D[pick],
        priornet=P[pick],
        nearest=np.stack([NP[i] for i in pick]),
        traj=np.stack([traj[j][0] for j in keep]),
        walk=np.stack(walk),
        noise_t=noise_t,
        noise_x=noise_x,
        noise_area=area_mask(lay0),
    )
    make_figures(out)
    log(f"איורים נשמרו ב-{out}. סה\"כ {(time.time() - t0) / 60:.1f} דק'")


if __name__ == "__main__":
    main()

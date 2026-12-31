"""השכבה שמזהה כתב בציורים (writing.py). לוקחת קטעים מציורים שלנו, מדביקה על חצי מהם מילה דהויה, ולומדת
להבדיל. שום כתב שהצייר המציא באמת לא נכנס לאימון: הוא נשמר לבדיקה.
python src/writing_fit.py ציורים... [--yes אריחים-עם-כתב...] [--no אריחים-נקיים...]"""

import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ni
from writing import LAYER, SIDE, Eye, cut

FONTS = [
    f
    for f in (
        f"C:/Windows/Fonts/{n}.ttf"
        for n in (
            "arial",
            "arialbd",
            "georgia",
            "times",
            "verdana",
            "comic",
            "segoesc",
            "trebuc",
            "calibri",
            "gabriola",
            "impact",
            "tahoma",
            "segoeprb",
            "consola",
        )
    )
    if Path(f).exists()
]
WORDS = (
    "dreamstime",
    "shutterstock",
    "alamy",
    "iStock",
    "depositphotos",
    "gettyimages",
    "123RF",
    "adobe stock",
    "\u00a9",
)
LETTERS = list("abcdeghiklmnoprstuvwyABCDEFGHIKLMNOPRSTU")


def write(a, r):
    """מילה אחת על קטע: מלאה או בקו מתאר, בהירה או כהה, מעט עקומה ומטושטשת, ולפעמים עם סמל עגול."""
    h, w = a.shape[:2]
    s = WORDS[r.integers(len(WORDS))] if r.random() < 0.5 else "".join(r.choice(LETTERS, r.integers(3, 9)))
    n = int(r.integers(20, 58))
    f = ImageFont.truetype(FONTS[r.integers(len(FONTS))], n) if FONTS else ImageFont.load_default(n)
    m = Image.new("L", (w, h))
    d = ImageDraw.Draw(m)
    b = d.textbbox((0, 0), s, font=f)
    x = int(r.integers(min(0, w - b[2] - 4), max(1, w - b[2] // 2)))
    y = int(np.clip(r.integers(0, h), -b[1], max(0, h - b[3] - 2)))
    line = int(r.integers(0, 3))
    d.text((x, y), s, font=f, fill=0 if line else 255, stroke_width=line, stroke_fill=255)
    if r.random() < 0.3:
        R = int(r.integers(8, 20))
        u, v = int(np.clip(x + b[2] * r.random(), R, w - R)), int(np.clip(y - R, R, h - R))
        d.ellipse((u - R, v - R, u + R, v + R), outline=255, width=2)
        d.arc((u - R // 2, v - R // 2, u + R // 2, v + R // 2), 20, 300, fill=255, width=2)
    g = [ni.gaussian_filter(r.standard_normal((h, w)), 14) for _ in range(2)]
    Y, X = np.mgrid[:h, :w]
    k = r.uniform(0, 3.5)
    q = ni.gaussian_filter(
        ni.map_coordinates(np.asarray(m, float) / 255, [Y + k * g[0] / g[0].std(), X + k * g[1] / g[1].std()], order=1),
        r.uniform(0.5, 1.3),
    ) * r.uniform(0.15, 0.6)
    c = np.clip(a.mean((0, 1)) + (1 if r.random() < 0.75 else -1) * r.uniform(60, 130), 0, 255)
    return (a * (1 - q[..., None]) + c * q[..., None]).clip(0, 255).astype(np.uint8)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    a = argparse.ArgumentParser()
    a.add_argument("paintings", nargs="+", type=Path)
    a.add_argument("--yes", nargs="*", type=Path, default=[])
    a.add_argument("--no", nargs="*", type=Path, default=[])
    a.add_argument("--n", type=int, default=60)
    a = a.parse_args()
    r = np.random.default_rng(0)
    eye = Eye()
    X, G, t = [], [], time.time()
    for f in a.paintings:
        p = np.asarray(Image.open(f).convert("RGB"))
        c = [
            p[y : y + SIDE, x : x + SIDE]
            for x, y in zip(r.integers(0, p.shape[1] - SIDE + 1, a.n), r.integers(0, p.shape[0] - SIDE + 1, a.n))
        ]
        X.append(eye(c + [write(q, r) for q in c]))
        G += [f.parent.name] * 2 * a.n
    X = np.concatenate(X)
    Y = np.tile(np.repeat([0, 1], a.n), len(a.paintings))
    fit = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
    G = np.array(G)
    p = cross_val_predict(fit(), X, Y, groups=G, cv=GroupKFold(min(5, len(set(G)))), method="decision_function")
    keep = (Y == 1) | (p < 2)
    m = fit().fit(X[keep], Y[keep])
    s, l = m[0], m[1]
    w = l.coef_[0] / s.scale_
    b = float(l.intercept_[0] - (w * s.mean_).sum())
    top = lambda F: np.array(
        [float((eye(cut(Image.open(f))) @ w + b).max()) for f in F]
    )  # קטע "נקי" שנראה בביטחון כמו כתב הוא כנראה כתב אמיתי של הצייר, ולכן הוא לא מלמד
    yes, no = top(a.yes), top(a.no)
    print(
        len(a.paintings),
        "paintings",
        len(Y),
        "crops",
        int((~keep).sum()),
        "dropped",
        round(time.time() - t),
        "s | AUC by site",
        round(roc_auc_score(Y[keep], p[keep]), 3),
        "| with writing",
        np.sort(yes).round(1),
        "| clean",
        np.sort(no).round(1),
    )
    most = 2.2  # באמצע בין האריח עם הכתב הכי חלש (2.6) לאריח הנקי הכי גבוה: 0.6 בבית בודד, אבל 1.8 בתוך עיר צפופה
    LAYER.write_text(
        json.dumps(
            dict(
                about="linear layer over the pooled output of CLIP ViT-L/14 (the vision model of the Stable Diffusion 1.5 safety checker); src/writing_fit.py",
                paintings=len(a.paintings),
                crops=int(keep.sum()),
                auc=round(float(roc_auc_score(Y[keep], p[keep])), 3),
                real=dict(written=len(yes), found=int((yes > most).sum()), clean=len(no), wrong=int((no > most).sum())),
                most=most,
                b=round(b, 5),
                w=[float(f"{v:.5g}") for v in w],
            )
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

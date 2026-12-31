"""חידוד אחרי הציור: דמויות, עדרים וגת מצוירים שוב, כל אחד בחלון קטן ומוגדל.

בתמונה מלאה אדם הוא כ-40 פיקסלים, ו-SD 1.5 מצייר אותו כעמוד. כאן אותו חלון מצולם מחדש מהתלת-ממד ברזולוציה
מלאה, מצויר, ומוחזר למקומו.
המיקום וגודל הדמות נשארים מהסצנה, ואת הצורה שלהן נותן figures. מחוץ לחלונות התמונה לא משתנה.
"""

import numpy as np
from PIL import Image, ImageFilter
import figures, scene as sc
from figures import DRESS
from render3d import depth_image, project

OUT = 640
TALL = dict(person=1.7, sheep=0.8, cattle=1.35)
WIDE = dict(sheep=5.5, cattle=9.0)
NEAR = dict(person=1.2, sheep=6.0, cattle=5.0)
BAD = "photo, text, watermark, signature, blurry, lowres, deformed, statue, "
PEOPLE = (
    BAD
    + "wooden post, pillar, jar, vase, chimney, modern clothes, trousers, pink dress, purple, hat, crown, animal ears"
)
HERD = BAD + "rock, bird, goose, dog, blue, purple, extra legs"  # מה אסור לצייר בחלון של אנשים ובחלון של עדר


def place(kind, P, cam, size):
    """המרכז והגובה של כל דמות בתמונה, והאם היא כולה בתוך התמונה. דמות שקצה התמונה חותך לא מצוירת."""
    P = np.asarray(P, float).reshape(-1, 3)
    a, b = project(P + [0, 0, 0.1], *cam, size), project(P + [0, 0, TALL[kind]], *cam, size)
    c = (a + b) / 2
    h = np.maximum(
        np.hypot(*(a - b)[:, :2].T), 0.6 * TALL[kind] / 1.7 * size[0] / (2 * c[:, 2] * np.tan(np.radians(cam[2] / 2)))
    )
    x, y = c[:, :2].astype(int).T
    return c, h, (h < x) & (x < size[0] - h) & (h < y) & (y < size[1] - h)


def group(marks, cam, size, depth, words, extra=(), seen="seen from a high angle"):
    """דמויות שרואים -> חלונות: [(סוג, כמה, (x0, y0, x1, y1), תיאור)]. דמויות קרובות נכנסות לחלון אחד."""
    o = []
    for kind in ("sheep", "cattle", "person"):
        P = np.array([m[1:4] for m in marks if m[0] == kind], float).reshape(-1, 3)
        if not len(P):
            continue
        c, h, whole = place(kind, P, cam, size)
        left = [
            i for i in np.where(whole)[0] if depth[int(c[i, 1]), int(c[i, 0])] > c[i, 2] - 1.2
        ]  # בתוך התמונה ולא מוסתר
        while left:
            g = [left.pop(0)]
            near = NEAR[kind] * h[g[0]]
            for j in left[:]:
                if (
                    min(np.hypot(*(c[j, :2] - c[i, :2])) for i in g) < near
                    and np.ptp(c[[*g, j], 0]) < 2 * near
                    and np.ptp(c[[*g, j], 1]) < 2 * near
                ):
                    g.append(j)
                    left.remove(j)
            q = c[g, :2]
            k = h[g].max()
            s = max(
                3.0 * k
                if kind == "person"
                else WIDE[kind] * size[0] / (2 * c[g, 2].min() * np.tan(np.radians(cam[2] / 2))),
                1.25 * np.ptp(q, 0).max() + 2 * k,
                72,
            )
            s = min(s, *size)
            m = (q.max(0) + q.min(0)) / 2
            x0, y0 = (int(np.clip(v - s / 2, 0, n - s)) for v, n in zip(m, size))
            o.append((kind, len(g), (x0, y0, x0 + int(s), y0 + int(s)), describe(kind, len(g), words, seen)))
    for name, at, wide, text in extra:
        p = project([at], *cam, size)[0]
        s = wide * size[0] / (2 * p[2] * np.tan(np.radians(cam[2] / 2)))
        if s / 2 < p[0] < size[0] - s / 2 and s / 2 < p[1] < size[1] - s / 2:
            x0, y0 = int(p[0] - s / 2), int(p[1] - s / 2)
            o.insert(0, (name, 1, (x0, y0, x0 + int(s), y0 + int(s)), text))
    return o


def describe(kind, n, words, seen="seen from a high angle"):
    if kind == "sheep":
        return "a small flock of woolly sheep and goats standing on dry ground, " + seen
    if kind == "cattle":
        return ("one brown cow" if n == 1 else "a few brown cows") + " with short horns standing on dry ground, " + seen
    return (
        words.replace("villagers", "one villager" if n == 1 else f"group of {n} villagers")
        + f", standing on sandy ground, full body with head and shoulders, {seen}"
    )


def refine(p, img, T, cam, sun, windows, strength=0.5, scale=0.8, seed=0, size=None, marks=(), dress=None):
    """img: הציור. T: Render של אותה סצנה בלי הדמויות (figures.without). רק הדמויות, הצל שלהן על הקרקע וסביבתן
    הקרובה מוחלפים. קיר ליד עדר נשאר כמו שצויר."""
    from paint import paint

    size = size or img.size
    o = img.copy()
    cut = {
        j for j, m in enumerate(marks) if m[0] in TALL and not place(m[0], m[1:4], cam, size)[2][0]
    }  # בלי זה נשאר בחלון של השכנה צל בלי אדם
    for i, (kind, n, w, text) in enumerate(windows):
        r, who = figures.draw(
            T.shoot(*cam, size, 1, sun, win=w, out=(OUT, OUT)), cam, size, marks, dress or DRESS, sun, seed, w, cut
        )
        z = r["depth"]
        fig = (
            (who == 1) | (who == 2) & (r["normal"][..., 2] > 0.9)
            if kind in TALL
            else (r["src"] == sc.TEXT) | (r["src"] == sc.RULE)
        )
        k = OUT / (w[2] - w[0]) * size[0] / (2 * np.median(z) * np.tan(np.radians(cam[2] / 2)))
        soft = lambda m, a, b: (
            Image.fromarray((m * 255).astype(np.uint8))
            .filter(ImageFilter.MaxFilter(2 * int(a) + 1))
            .filter(ImageFilter.GaussianBlur(float(b)))
        )
        base = o.crop(w).resize((OUT, OUT), Image.LANCZOS)
        base.paste(Image.fromarray(r["rgb"]), (0, 0), soft(fig, 2, 3))
        q = paint(
            p,
            base,
            depth_image(z).filter(ImageFilter.GaussianBlur(4)),
            text,
            strength,
            seed + i,
            scale,
            22,
            **(
                dict(never=PEOPLE if kind == "person" else HERD)
                if kind in TALL
                else dict(avoid=", wood, wooden box, pottery, jar")
            ),
        )
        s = w[2] - w[0]
        e = np.minimum(np.arange(s) + 0.5, np.arange(s)[::-1] + 0.5) / (0.1 * s)
        e = np.clip(np.minimum.outer(e, e), 0, 1)
        near = np.asarray(soft(fig, min(0.22 * k, 40), 0.1 * k).resize((s, s), Image.BILINEAR), float) / 255
        o.paste(
            q.resize((s, s), Image.LANCZOS),
            w[:2],
            Image.fromarray((np.clip(near * 1.3, 0, 1) * e * 255).astype(np.uint8)),
        )
    return o

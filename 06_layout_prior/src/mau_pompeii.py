"""בתים רומיים מפומפיי -> תאים של 0.25 מ' (קיר, פנים). Mau, Pompeii: Its Life and Art, 1899, נחלת הכלל.

הסריקה: archive.org/details/pompeiiitslifear00mauauoft. הטקסט: Project Gutenberg 42715 (המהדורה מ-1902).
קנה המידה נקרא ביד מהסרגל שבכל תוכנית (פיקסלים בעמוד הסרוק למטר).
לא נכלל: בית הנגן בקיתרה (fig. 174), כי אין בתוכנית סרגל. TEST נשמרים למבחן ולא משתתפים בכוונון המחולל.
"""

import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from syria_geometry import tile, RES

E = Path(__file__).resolve().parents[2] / "data/external/period_sources"
B = E / "mau1899"
OUT = E / "geometry"
K = 3135 / 480
P = {  # שם: (עמוד בסריקה, איור, פיקסלים למטר, תיבה בעמוד המוקטן: x0, y0, x1, y1)
    "surgeon": (331, 127, 28.1, (15, 163, 140, 308)),
    "sallust": (335, 129, 36.0, (22, 80, 260, 303)),
    "faun": (339, 132, 16.65, (22, 192, 268, 285)),
    "porta_marina": (349, 139, 27.4, (24, 170, 184, 282)),
    "silver_wedding": (353, 141, 24.1, (22, 82, 182, 276)),
    "epidius_rufus": (361, 143, 41.75, (0, 22, 150, 417)),
    "tragic_poet": (364, 145, 35.2, (30, 160, 230, 284)),
    "vettii": (373, 151, 24.9, (33, 80, 170, 243)),
    "no_compluvium": (398, 167, 61.4, (35, 212, 226, 300)),
    "joseph2": (400, 169, 18.95, (36, 112, 97, 252)),
    "pansa": (405, 172, 23.35, (25, 148, 272, 278)),
    "diomedes": (411, 176, 20.75, (25, 65, 200, 350)),
}
# רוחב הסינון בפיקסלים; ברירת המחדל 6
THIN = dict(faun=4, pansa=4, silver_wedding=5, porta_marina=5, vettii=4, diomedes=5, joseph2=5, surgeon=5)
# רדיוס הסגירה של שטח הבית, בתאים: גדול כשיש חצר פתוחה גדולה
FILL = dict(vettii=62, pansa=46, porta_marina=46, diomedes=46, joseph2=60, silver_wedding=40)
TEST = ("surgeon", "epidius_rufus", "vettii", "pansa")


def grey(n):
    p, _, _, b = P[n]
    im = Image.open(B / f"pages/n{p}.jpg").convert("L")
    x0, y0, x1, y1 = (round(v * K) for v in b)
    return np.asarray(im.crop((x0, y0, x1, y1))).astype(float)


def ink(a, k=5):
    """קיר = שחור ברוחב k פיקסלים לפחות. קווי ציור ואותיות דקים יותר (2-4). הרוחב לפי הדפוס ולא לפי מטרים, כי
    בתוכניות הקטנות הקירות דקים."""
    d = ni.gaussian_filter(a, 1.0) < 135
    y, x = np.mgrid[:k, :k] - (k - 1) / 2
    return ni.binary_opening(np.pad(d, k), np.hypot(y, x) <= k / 2)[k:-k, k:-k]


def columns(t, w, ppm):
    """עמודים בודדים: כתם קומפקטי של 0.25 עד 1.1 מ'. tile מוחק אותם כרעש, ולכן הם מוחזרים כ-2x2 תאים."""
    L, m = ni.label(w, np.ones((3, 3)))
    q = np.zeros_like(t[0])
    for i, o in enumerate(ni.find_objects(L), 1):
        h, l = (v.stop - v.start for v in o)
        a = (L[o] == i).sum()
        if 0.25 * ppm <= min(h, l) and max(h, l) <= 1.1 * ppm and max(h, l) <= 1.6 * min(h, l) and a > 0.55 * h * l:
            y, x = (round((v.start + v.stop) / 2 / ppm / RES) for v in o)
            q[max(0, y - 1) : y + 1, max(0, x - 1) : x + 1] = True
    return np.stack([t[0] | (q & t[1]), t[1]])


def convert(n):
    ppm = P[n][2]
    w = ink(grey(n), THIN.get(n, 6))
    L, m = ni.label(w, np.ones((3, 3)))
    A = np.bincount(L.ravel())
    A[0] = 0
    w &= A[L] >= max(20, 0.05 * ppm**2)  # כתמים קטנים מעמוד
    L, m = ni.label(ni.binary_dilation(w, iterations=round(1.8 * ppm)))
    c = np.bincount(L[w], minlength=m + 1)
    w &= L == c.argmax()
    t = columns(tile(w, ppm, FILL.get(n, 34)), w, ppm)
    ys, xs = np.where(t[1])
    return t[:, ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def chapters():
    """הטקסט של כל בית, לפי כותרות הספר. מהמהדורה מ-1902, ולכן מספרי האיורים שונים מהסריקה."""
    import html, re

    h = (B / "html/pg42715-images.html").read_text(encoding="utf-8")
    f = lambda x: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()
    H = [(m.start(), f(m[2])) for m in re.finditer(r"<(h[1-6])[^>]*>(.*?)</\1>", h, re.S)]
    end = [a for a, _ in H[1:]] + [len(h)]
    T = dict(
        surgeon="HOUSE OF THE SURGEON",
        sallust="HOUSE OF SALLUST",
        faun="HOUSE OF THE FAUN",
        porta_marina="NEAR THE PORTA MARINA",
        silver_wedding="SILVER WEDDING",
        epidius_rufus="EPIDIUS RUFUS",
        tragic_poet="TRAGIC POET",
        vettii="HOUSE OF THE VETTII",
        no_compluvium="A House without a Compluvium",
        joseph2="The House of the Emperor Joseph",
        pansa="OTHER NOTEWORTHY HOUSES",
        diomedes="VILLA OF DIOMEDES",
    )
    # פנסה: הפרק עוסק גם בבתים אחרים
    return {n: f(h[a:b]) for n, k in T.items() for (a, t), b in zip(H, end) if k in t}


def build():
    O = {n: convert(n) for n in P}
    M = {
        n: dict(
            kind="house",
            period="roman",
            region="Pompeii",
            source=f"Mau 1899, fig. {P[n][1]}",
            ppm=P[n][2],
            test=int(n in TEST),
            size_m=[round(s * RES, 1) for s in O[n].shape[1:]],
        )
        for n in P
    }
    np.savez_compressed(OUT / "pompeii_mau.npz", **O)
    (OUT / "pompeii_mau.json").write_text(json.dumps(M, indent=1), encoding="utf-8")
    (B / "text_by_building.json").write_text(json.dumps(chapters(), indent=1, ensure_ascii=False), encoding="utf-8")
    return O, M


if __name__ == "__main__":
    O, M = build()
    S = Image.new("RGB", (1800, 1500), "white")
    d = ImageDraw.Draw(S)
    for i, (n, t) in enumerate(O.items()):
        x, y = i % 6 * 300, i // 6 * 750
        im = Image.fromarray(grey(n).astype("uint8"))
        im.thumbnail((290, 350))
        S.paste(im, (x, y + 14))
        a = np.full((*t.shape[1:], 3), 255, "uint8")
        a[t[1]] = (225, 235, 215)
        a[t[0]] = 0
        q = Image.fromarray(a)
        s = min(290 / q.width, 350 / q.height)
        S.paste(q.resize((int(q.width * s), int(q.height * s)), 0), (x, y + 378))
        d.text((x, y), f"{n} {M[n]['size_m']} {'TEST' if M[n]['test'] else ''}", fill="red")
    S.save(E.parent / "period_check/pompeii_mau.png")
    print({n: m["size_m"] for n, m in M.items()})

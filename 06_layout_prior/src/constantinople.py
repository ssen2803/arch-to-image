"""כנסיות קושטא -> תאים של 0.25 מ' (קיר, פנים). van Millingen 1912, Project Gutenberg 29077 (נחלת הכלל בארה"ב).

phase=original: רק המבנה המקורי. phase=mixed: גם תוספות מאוחרות, ביזנטיות או עות'מאניות, נכנסו כקירות (MIXED).
קנה המידה נקרא ביד מהסרגל שבכל תוכנית, ברגל, ונבדק מול סרגל המטרים כשהוא קריא (הפרש עד 2%).
לא נכללות: סטודיון (האפסיס חתוך) וסיגה (קווים של מבנים שכנים נכנסו).
איירנה הקדושה (fig_31) לא נכללת: לא נמצא סרגל. תוכניות משוערות (conjectural, restored) לא נכללות.
"""

import io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from syria_geometry import tile, RES

E = Path(__file__).resolve().parents[2] / "data/external/period_sources"
Z = E / "vanmillingen1912/pg29077-h.zip"
OUT = E / "geometry"
P = {  # שם: (קובץ, פיקסלים למטר, תיבה, פרק)
    "sergius_bacchus": ("fig_23_24_800", 10.7, (40, 15, 362, 460)),
    "andrew_krisei": ("fig_37", 18.57, (125, 150, 460, 650)),
    "panachrantos": ("fig_44", 16.02, (25, 112, 460, 598)),
    "pammakaristos": ("fig_50", 11.24, (55, 40, 365, 410)),
    "theodosia": ("fig_56", 16.15, (30, 80, 475, 575)),
    "diaconissa": ("fig_61", 16.15, (45, 60, 455, 655)),
    "peter_mark": ("fig_64_65", 16.46, (70, 70, 440, 385)),
    "myrelaion": ("fig_66_67", 16.2, (70, 95, 400, 318)),
    "pantepoptes": ("fig_73", 16.2, (22, 395, 490, 662)),
    "pantokrator": ("fig_77", 6.83, (10, 8, 380, 284)),
    "theodore": ("fig_84_85", 16.2, (50, 15, 488, 430)),
    "manuel_refectory": ("fig_88_89", 10.93, (85, 30, 415, 196)),
    "monastir_mesjedi": ("fig_88_89", 10.93, (244, 198, 392, 296)),
    "balaban": ("fig_90_91_92", 10.82, (70, 128, 205, 262)),
    "sanjakdar": ("fig_90_91_92", 10.82, (255, 55, 425, 250)),
    "mouchliotissa": ("fig_96", 16.5, (30, 45, 425, 372)),
    "sophia_salonica": ("fig_101", 9.57, (0, 0, 500, 485)),
    "chora": ("fig_105", 16.12, (0, 160, 497, 660)),
}


def grey(f):
    return np.asarray(Image.open(io.BytesIO(zipfile.ZipFile(Z).read(f"29077-h/images/{f}.png"))).convert("L")).astype(
        float
    )


MIXED = {
    "panachrantos",
    "pammakaristos",
    "diaconissa",
    "pantepoptes",
    "pantokrator",
    "theodore",
    "mouchliotissa",
    "chora",
}  # נבדק בעין: קווקוו צפוף של תוספות נכנס כקיר


def solid(a, ppm):
    """קירות מלאים: קווים דקים ואותיות נעלמים בפתיחה ברוחב 0.3 מ'. קווקוו צפוף לא ניתן להפרדה ברזולוציה הזאת,
    ולכן יש רשימת MIXED."""
    k = max(3, round(0.3 * ppm))
    d = ni.gaussian_filter((a < 128).astype(float), 0.7) > 0.55
    return ni.binary_opening(np.pad(d, k), np.ones((k, k)))[k:-k, k:-k]


def chapters():
    """טקסט הפרק של כל כנסייה, לפי מקום התוכנית בספר. מקומי בלבד."""
    import html, re

    h = zipfile.ZipFile(Z).read("29077-h/29077-h.htm").decode("utf-8", "ignore")
    H = [(m.start(), re.sub(r"<[^>]+>", " ", m[1])) for m in re.finditer(r"<h4[^>]*>(.*?)</h4>", h, re.S)]
    end = [a for a, _ in H[1:]] + [len(h)]
    K = dict(
        sergius_bacchus="BACCHUS",
        andrew_krisei="KRISEI",
        panachrantos="PANACHRANTOS",
        pammakaristos="PAMMAKARISTO",
        theodosia="THEODOSIA",
        diaconissa="DIACONISSA",
        peter_mark="PETER AND MARK",
        myrelaion="MYRELAION",
        pantepoptes="PANTEPOPTES",
        pantokrator="PANTOKRATOR",
        theodore="S. THEODORE",
        manuel_refectory="MONASTERY OF MANUEL",
        monastir_mesjedi="MONASTIR MESJEDI",
        balaban="BALABAN",
        sanjakdar="GASTRIA",
        mouchliotissa="MONGOLS",
        chora="CHURCH OF S. SAVIOUR IN THE CHORA",
    )
    return {
        n: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h[a:b]))).strip()
        for n, k in K.items()
        for (a, t), b in zip(H, end)
        if k in t
    }  # סופיה בסלוניקי: אין לה פרק משלה


def build():
    out, meta = {}, {}
    for n, (f, ppm, (x0, y0, x1, y1)) in P.items():
        a = grey(f)[y0:y1, x0:x1]
        w = solid(a, ppm)
        L, m = ni.label(ni.binary_dilation(w, iterations=round(1.3 * ppm)))
        c = np.bincount(L[w], minlength=m + 1)
        w &= L == c.argmax()
        t = tile(w, ppm, 26)
        ys, xs = np.where(t[1])
        t = t[:, ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        out[n] = t
        meta[n] = dict(
            kind="church" if n not in ("manuel_refectory", "balaban") else "public",
            period="byzantine",
            region="Constantinople" if n != "sophia_salonica" else "outside Constantinople",
            source=f"van Millingen 1912, {f}",
            phase="mixed" if n in MIXED else "original",
            ppm=ppm,
            size_m=[round(s * RES, 1) for s in t.shape[1:]],
        )
    np.savez_compressed(OUT / "constantinople.npz", **out)
    (OUT / "constantinople.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (Z.parent / "text_by_building.json").write_text(
        json.dumps(chapters(), indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return out, meta


if __name__ == "__main__":
    O, M = build()
    from PIL import ImageDraw

    S = Image.new("RGB", (1500, 1240), "white")
    d = ImageDraw.Draw(S)
    for i, (n, t) in enumerate(O.items()):
        x, y = i % 7 * 214, i // 7 * 410
        f, ppm, (x0, y0, x1, y1) = P[n]
        im = Image.fromarray(grey(f)[y0:y1, x0:x1].astype("uint8"))
        im.thumbnail((205, 185))
        S.paste(im, (x, y + 14))
        a = np.full((*t.shape[1:], 3), 255, "uint8")
        a[t[1]] = (225, 235, 215)
        a[t[0]] = 0
        q = Image.fromarray(a)
        s = min(205 / q.width, 190 / q.height)
        S.paste(q.resize((int(q.width * s), int(q.height * s)), 0), (x, y + 208))
        d.text((x, y), f"{n} {M[n]['size_m']}", fill="red")
    S.save(E.parent / "period_check/constantinople.png")
    print({n: m["size_m"] for n, m in M.items()})

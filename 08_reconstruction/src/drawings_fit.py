"""מאמן את השכבה של הדעה השנייה (drawings.judge): האם ציור אחד הוא תוכנית. CLIP עצמו לא משתנה.

הדוגמאות באות מספרים ישנים (נחלת הכלל) שאינם במבחן של הסיבוב השני (results/drawings/criteria_2.md):
  Butler 1913, 26 איורים, ו-de Vogüé כרך 1, 14 לוחות: כל מסגרת שמודל השפה מצא, לפי מה שיש בה באמת
  de Vogüé כרך 1: 38 לוחות בלי שום תוכנית, ו-5 תוכניות. Brünnow, Briggs: תוכניות שנחתכו
  Mau, Van Millingen: לפי הכיתוב של האיור. ועוד 48 תוכניות מלאכותיות בסגנונות של היום
החוזק של השכבה (C) נבחר בהשארת ספר שלם בחוץ.
    python src/drawings_fit.py
"""

import html, io, json, re, zipfile
import numpy as np
from PIL import Image
from scipy import ndimage as ni
import drawings as dr, drawings_test as dt

B = dt.SOURCES
D = dt.OUT
C = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
BARE = (
    184,
    188,
    192,
    196,
    198,
    204,
    206,
    210,
    214,
    218,
    224,
    226,
    228,
    232,
    234,
    236,
    238,
    240,
    242,
    244,
    246,
    248,
    252,
    258,
    260,
    262,
    264,
    266,
    268,
    270,
    272,
    274,
    276,
    278,
    282,
    290,
    292,
    294,
)  # לוחות בלי תוכנית
PLANS = {
    216: ((0.2, 0.07, 0.97, 0.47), (0.18, 0.55, 0.98, 0.88)),
    222: ((0.2, 0.13, 0.78, 0.49), (0.35, 0.5, 0.78, 0.87)),
    250: ((0.1, 0.12, 0.85, 0.87),),
}
SKIP = ("manahir", "manahir_mosque", "rukbe")  # מופיעות באיורי המבחן
NOT = r"section|elevation|view|detail|capital|cornice|painting|facade|façade|statue|bust|interior|exterior|restor|column|relief|lamp|chair|bench|street|entrance|kitchen|dining|court|peristyle"


def parts(im, grow=9, least=0.09):
    """הציורים שבלוח אחד, לפי הרווחים הלבנים שביניהם. קווי המסגרת הארוכים לא נספרים."""
    g = np.asarray(im.convert("L"), float)
    lo, hi = np.percentile(g, (1, 99))
    i = g < hi - 0.35 * (hi - lo)
    i &= ~ni.binary_opening(i, np.ones((1, 260))) & ~ni.binary_opening(i, np.ones((260, 1)))
    T, _ = ni.label(ni.binary_dilation(i, iterations=grow))
    H, W = g.shape
    for s in ni.find_objects(T):
        h, w = (v.stop - v.start for v in s)
        if h > least * H and w > least * W and h * w < 0.8 * H * W and i[s].mean() > 0.03:
            yield im.crop((s[1].start, s[0].start, s[1].stop, s[0].stop))


def plates():
    import pypdfium2 as pdf

    d = pdf.PdfDocument(str(B / "devogue1/devogue1.pdf"))

    def page(p, c=(0, 0, 1, 1)):
        im = d[p].render(scale=1500 / d[p].get_size()[1]).to_pil()
        return im.crop([round(v * s) for v, s in zip(c, im.size * 2)])

    for p in BARE:
        yield from ((im, False, "vogue1") for im in parts(page(p)))
    for p, Q in PLANS.items():
        yield from ((page(p, c), True, "vogue1") for c in Q)


def cuts():
    for b in ("brunnow2", "briggs1924"):
        yield from (
            (Image.open(f), True, b)
            for f in sorted((B / b / "crops").glob("*.png"))
            if f.stem not in SKIP and not f.stem.endswith("_full")
        )


def captions():
    for z, b in (("vanmillingen1912/pg29077-h.zip", "vanmillingen1912"), ("mau1899/pg42715-h.zip", "mau1899")):
        Z = zipfile.ZipFile(B / z)
        N = {n.split("/")[-1]: n for n in Z.namelist()}
        t = Z.read(next(n for n in Z.namelist() if n.lower().endswith((".htm", ".html"))))
        t = t.decode("utf-8", "replace") if b"utf-8" in t[:2000].lower() else t.decode("latin-1")
        for a, s in re.findall(r'<img[^>]*src="([^"]+)"[^>]*>(.{0,500})', t, re.S):
            m = re.match(
                r"(?:Fig\.? ?\d+[a-z]?\.?|PLATE [IVXL]+\.?) ?[—\-–]+ ?(.{3,160}?)(?:\.|$)",
                re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(s))).strip(),
                re.I,
            )
            f = a.split("/")[-1]
            if not m or f not in N:
                continue
            c = m[1].lower()
            y = (
                True
                if re.search(r"\bplans?\b", c) and not re.search(r"section|elevation|view|map", c)
                else False
                if re.search(NOT, c) and not re.search(r"\bplan|map|diagram", c)
                else None
            )
            if y is not None:
                yield Image.open(io.BytesIO(Z.read(N[f]))), y, b


def synthetic(n=48):
    import synth_plans as sp

    yield from (
        (sp.make_plan(7000 + i, style=sp.ALL_STYLES2[i % len(sp.ALL_STYLES2)], realism=True).image, True, "synthetic")
        for i in range(n)
    )


def boxed():
    """המסגרות שמודל השפה מצא באיורי הפיתוח. תוכנית = רוב המסגרת נמצא בתוך תוכנית שסומנה ביד, ומסגרת שיש בה
    קצת מזה וקצת מזה לא נספרת."""
    for part, b in (("dev", "butler1913"), ("test", "butler1913"), ("dev2", "vogue1")):
        L = {c["name"]: c["drawings"] for c in json.loads((D / f"{part}.json").read_text(encoding="utf-8"))["cases"]}
        for n, im, P, _ in dt.figures(part):
            P = [[v * s for v, s in zip(p, im.size * 2)] for p in ([P] if np.ndim(P) == 1 else P)]
            for d in L.get(n, []):
                x0, y0, x1, y1 = d["box"]
                c = sum(max(0, min(x1, p[2]) - max(x0, p[0])) * max(0, min(y1, p[3]) - max(y0, p[1])) for p in P) / (
                    (x1 - x0) * (y1 - y0)
                )
                if not 0.15 < c < 0.5:
                    yield (im, d["box"]), c >= 0.5, b


def fit(F, y, c):
    from sklearn.linear_model import LogisticRegression

    m, s = F.mean(0), F.std(0) + 1e-6
    q = LogisticRegression(C=c, class_weight="balanced", max_iter=4000).fit((F - m) / s, y)
    w = q.coef_[0] / s
    return w, float(q.intercept_[0] - m @ w)


def main():
    import writing

    X, y, g = [], [], []
    for S in (plates, cuts, captions, synthetic, boxed):
        for im, t, b in S():
            if not isinstance(im, tuple):
                im = im.convert("L")
                im.thumbnail((900, 900))
                im = im, (0, 0, *im.size)
            X.append(dr.alone(*im, m=0.03 if S is boxed else 0))
            y.append(t)
            g.append(b)
    e = writing.Eye()
    e.at = "cpu"
    F, y, g = e(X), np.array(y), np.array(g)
    wrong = {}
    for c in C:
        s = np.zeros(len(y))
        for b in np.unique(g):
            w, k = fit(F[g != b], y[g != b], c)
            s[g == b] = F[g == b] @ w + k
        wrong[c] = int(((s > 0) != y).sum())
        print(c, wrong[c], "of", len(y), {str(b): int(((s > 0) != y)[g == b].sum()) for b in np.unique(g)}, flush=True)
    c = next(c for c in C if wrong[c] <= min(wrong.values()) + 1)
    w, k = fit(F, y, c)
    n = {
        str(b): [int(y[g == b].sum()), int((~y[g == b]).sum())] for b in np.unique(g)
    }  # הפשוטה ביותר שטועה לכל היותר בציור אחד יותר מהטובה
    dr.LAYER.write_text(
        json.dumps(
            dict(
                what="CLIP ViT-L/14 ומעליו שכבה לינארית אחת: האם ציור הוא תוכנית (src/drawings_fit.py)",
                C=c,
                wrong_when_the_book_was_left_out={str(k): v for k, v in wrong.items()},
                plans_and_others_by_book=n,
                b=round(k, 6),
                w=[round(float(v), 6) for v in w],
            ),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("C", c, n)


if __name__ == "__main__":
    main()

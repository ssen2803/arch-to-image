"""קובץ של דו"ח (txt, docx, pdf) -> טקסט. מ-PDF גם תמונה קטנה של כל עמוד, ומ-Word התמונות שבו, כדי שהמשתמש
יבחר משם את תוכנית החפירה.

רץ כתהליך נפרד, כי הספרייה שקוראת PDF לא יכולה לרוץ בכמה תהליכונים, וקובץ פגום מפיל כך רק את התהליך הזה.
  python src/open_file.py FILE OUT_DIR              text.json, ותמונות קטנות t_1.png, t_2.png ...
  python src/open_file.py FILE OUT_DIR --page 3     העמוד ב-300 נקודות לאינץ': p_3.png
"""

import argparse, json, re, zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

THUMB, DPI, SIDE, MOST, XML = 240, 300, 5000, 80, 40_000_000  # MOST: לכמה עמודים מציירים תמונה קטנה
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def docx(p):
    """הפסקאות לפי הסדר, גם בטבלאות ובתיבות טקסט. מה שנמחק במעקב אחר שינויים לא נקרא."""
    with zipfile.ZipFile(p) as z:
        i = z.getinfo("word/document.xml")
        if i.file_size > XML:
            raise ValueError("size")
        root = ET.fromstring(z.read(i))
    out = []

    def words(e):
        for c in e:
            if c.tag == W + "p" or c.tag.endswith("}Fallback"):
                continue  # פסקה בתוך תיבת טקסט נקראת לחוד, ו-Fallback הוא עותק שלה
            if c.tag == W + "t":
                yield c.text or ""
            elif c.tag in (W + "tab", W + "br", W + "cr"):
                yield " " if c.tag == W + "tab" else "\n"
            else:
                yield from words(c)

    def walk(e):
        for c in e:
            if c.tag.endswith("}Fallback"):
                continue
            if c.tag == W + "p":
                out.append("".join(words(c)).strip())
            walk(c)

    walk(root)
    return "\n".join(t for t in out if t)


def media(p, out):
    """התמונות שבתוך קובץ Word, לפי הסדר, כמו עמודים: t_ קטנה ו-p_ גדולה. ציורים קטנים (סמלים) ותבניות שאינן
    תמונה (emf) לא נכללים."""
    import io
    from PIL import Image

    n = 0
    with zipfile.ZipFile(p) as z:
        for i in sorted(
            (i for i in z.infolist() if re.fullmatch(r"word/media/[^/]+\.(?:png|jpe?g|tiff?|bmp)", i.filename, re.I)),
            key=lambda i: int((re.findall(r"\d+", i.filename) or [0])[-1]),
        )[:200]:
            if i.file_size > XML or n == MOST:
                continue
            try:
                im = Image.open(io.BytesIO(z.read(i)), formats=("PNG", "JPEG", "TIFF", "BMP"))
            except OSError:
                continue
            if min(im.size) < 250 or im.size[0] * im.size[1] > 80_000_000:
                continue
            n += 1
            w = flat(im)
            w.thumbnail((SIDE, SIDE))
            w.save(out / f"p_{n}.png")
            w.thumbnail((THUMB, 2 * THUMB))
            w.save(out / f"t_{n}.png")
    return (
        dict(pages=n, shown=n, pictures=[[] for _ in range(n)], plan=1 if n == 1 else None, unit="picture") if n else {}
    )


def flat(im):
    """תמונה על רקע לבן: שקוף הוא נייר, ולא שחור. צילום מטלפון מסתובב לכיוון שבו צולם."""
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(im).convert("RGBA")
    w = Image.new("RGB", im.size, "white")
    w.paste(im, mask=im.getchannel("A"))
    return w


HEB = "א-ת\u0591-\u05c7׳״"


def swap(x):
    """קטע בלי אותיות: הסדר מתהפך, וכל מספר נשאר שלם (12.5, ‏2-3, ‏25%)."""
    return "".join(re.findall(r"\d+(?:[.,:/-]\d+)*%?|[\s\S]", x)[::-1])


def logical(v):
    """שורה בעברית כפי שהיא נראית, משמאל לימין -> לפי סדר הקריאה. רצף שמתחיל באות לועזית, כמו L244; 4.0 × 5.0,
    כבר כתוב משמאל לימין ונשאר כמו שהוא. את כיוון הסוגריים קובע המקום שלהם, כי הקוד שלהם ב-PDF לא אמין."""
    o = []
    for x in re.findall(f"[{HEB}]+|[^{HEB}]+", v)[::-1]:
        m = re.search(r"(?:\d[\d.,]*)?[A-Za-z](?:.*[A-Za-z0-9])?", x, re.S)
        o.append(
            x[::-1] if re.match(f"[{HEB}]", x) else swap(x[m.end() :]) + m[0] + swap(x[: m.start()]) if m else swap(x)
        )
    t = list(re.sub(r"\s+", " ", "".join(o)).strip())
    inside = False
    for i, c in enumerate(t):
        if c in "()[]":
            a, b = i == 0 or t[i - 1] in " ([", i + 1 == len(t) or t[i + 1] in " .,;:)]"
            close = b if a != b else inside
            t[i] = {"(": "()", ")": "()", "[": "[]", "]": "[]"}[c][close]
            inside = not close
    return "".join(t)


def line(q):
    """האותיות של שורה אחת, (שמאל, ימין, אות, גובה) -> השורה לפי סדר הקריאה. רווח נקבע לפי המרחק בין אותיות.
    Word משאיר רווחים שיושבים מעל אות אחרת, והם לא רווחים בשורה."""
    real = [c for c in q if not c[2].isspace()]
    q = [
        c
        for c in q
        if (c[1] - c[0] > 0.02 * c[3] or c[2].isalnum())
        and not (c[2].isspace() and any(k[0] < (c[0] + c[1]) / 2 < k[1] for k in real))
    ]
    v, end = "", None
    for l, r, u, f in sorted(q, key=lambda c: c[0] + c[1]):
        v += " " * (end is not None and l - end > 0.13 * f and not v.endswith(" ") and u != " ") + u
        end = r
    return logical(v)


# גופנים עבריים ישנים: ב-PDF כתוב àáâ והעין רואה אבג
OLD = {chr(c): bytes([c]).decode("cp1255") for c in range(224, 251)}


def hebrew(s):
    return len(re.findall("[א-ת]", s)) > len(re.findall("[A-Za-z]", s))


def hebrew_page(t, s):
    """הטקסט של עמוד שיש בו עברית. s: הטקסט כפי שהספרייה נותנת. היא משבשת בעברית מספרים וסוגריים (L244 נעשה
    244L), ולכן כל שורה בעברית מסודרת מחדש לפי מקום האותיות בעמוד. שורה באנגלית, או שורה שכתובה לאורך העמוד,
    נשארת בסדר של הספרייה."""
    import pypdfium2.raw as raw

    L = [[]]
    old = OLD if len(re.findall("[à-ú]", s)) > len(re.findall("[A-Za-zא-ת]", s)) else {}
    if not old and not re.search("[א-ת]", s):
        return s
    for i in range(t.count_chars()):
        u = chr(raw.FPDFText_GetUnicode(t.raw, i))
        u = old.get(u, u)
        if u in "\r\n":
            if L[-1]:
                L.append([])
            continue
        l, b, r, h = t.get_charbox(i, loose=True)
        L[-1].append((l, r, u, h - b, b))
    every = hebrew("".join(c[2] for q in L for c in q))
    o = []
    for q in L:
        x = "".join(c[2] for c in q)
        wide = lambda k: max(c[k] for c in q) - min(c[k] for c in q)
        o.append(
            line([c[:4] for c in q]) if re.search("[א-ת]", x) and (every or hebrew(x)) and wide(0) >= wide(4) else x
        )
    return "\n".join(o)


def clean(P):
    """עמודים -> טקסט רצוף. כותרות שחוזרות ומספרי עמודים יורדים, מילה שנחתכה בסוף שורה מתחברת, ושורות של אותה
    פסקה מתחברות."""
    P = [re.sub(r"[\x02\ufffe\xad]\s*\n?", "\x02", re.sub(r"\r\n?", "\n", t)) for t in P]
    L = [[re.sub(r"[ \t\xa0]+", " ", x).strip() for x in t.split("\n")] for t in P]
    L = [[x for x in t if x] for t in L]
    key = lambda x: re.sub(r"[\d\W_]+", "", x).lower()
    n = Counter(k for t in L for k in {key(x) for x in t[:2] + t[-2:]})
    often = {k for k, v in n.items() if v >= max(3, 0.4 * len(L))}
    L = [
        [
            x
            for i, x in enumerate(t)
            if not (
                (i < 2 or i >= len(t) - 2) and (key(x) in often or re.fullmatch(r"[\[(]?\W?\d{1,4}\*?\W?[\])]?", x))
            )
        ]
        for t in L
    ]
    flat = [x for t in L for x in t]
    if not flat:
        return ""
    full = lambda t: (lambda n: n[int(0.85 * (len(n) - 1))])(sorted(len(y) for x in t for y in x.split("\x02")))
    o, last, was = "", 0, 0  # אורך של שורה מלאה. בעמוד עם שני טורים היא קצרה יותר, ולכן נמדדת בכל עמוד לחוד
    for x, long in ((x, k) for t in L for k in [full(t if len(t) >= 12 else flat)] for x in t):
        if o.endswith("\x02"):
            o = o[:-1] + x
        elif re.search(r"[a-z]-$", o) and re.match(r"[a-z]", x):
            o = o[:-1] + x
        elif o and last >= 0.75 * was and not (re.search(r'[.!?:]["”)]?$', o) and last < 0.92 * was):
            o += " " + x
        elif re.match(r"[a-z]", x) and re.search(r"[\w,;)–-]$", o):
            o += " " + x  # טקסט צר שזורם לצד איור: המשפט ממשיך באות קטנה
        else:
            o += "\n" * bool(o) + x
        # הספרייה כבר חיברה שורות שמילה נחתכה ביניהן, ולכן נמדד רק החלק האחרון
        last, was = len(x.split("\x02")[-1]), long
    return o.replace("\x02", "")


def books(t):
    """(הטקסט בלי רשימת המקורות שבסופו, האם הוסרה)."""
    m = [
        m
        for m in re.finditer(r"(?mi)^(?:references|bibliography|works cited|הפניות|ביבליוגרפיה|מקורות)\s*$", t)
        if m.start() > 0.4 * len(t)
    ]
    return (t[: m[-1].start()].rstrip(), True) if m else (t, False)


def pictures(page):
    """תמונות שמודבקות בעמוד ותופסות לפחות 6% ממנו: [שמאל, למעלה, ימין, למטה] כחלק מהעמוד. בלחיצה אחת המשתמש
    בוחר תמונה כזאת כתוכנית."""
    import pypdfium2.raw as raw

    w, h = page.get_size()
    o = []
    if page.get_rotation():
        return o
    for q in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=1):
        l, b, r, t = q.get_bounds()
        box = [max(0.0, l / w), max(0.0, 1 - t / h), min(1.0, r / w), min(1.0, 1 - b / h)]
        if (box[2] - box[0]) * (box[3] - box[1]) >= 0.06 and box[2] > box[0]:
            o.append([round(v, 4) for v in box])
    return o


# הכיתוב יכול להישבר לשתי שורות
CAPTION = r"(?mi)^\W*(?:(?:fig(?:ure|\.)?|plan|ill(?:us|\.)?|איור|תוכנית|תכנית)\W*\d+(?:(?!\bfig)[\s\S]){0,180}?\b(?:plan|תוכנית|תכנית)\b|(?:plan|תוכנית|תכנית)\W*\d+)"


def drawn(im, box):
    """שרטוט ולא צילום: רוב השטח בהיר וכמעט אין בו צבע."""
    w, h = im.size
    c = im.crop(
        (
            round(box[0] * w),
            round(box[1] * h),
            max(round(box[2] * w), 1 + round(box[0] * w)),
            max(round(box[3] * h), 1 + round(box[1] * h)),
        )
    )
    n = c.size[0] * c.size[1]
    return (
        sum(c.convert("L").histogram()[200:]) > 0.55 * n
        and sum(c.convert("HSV").getchannel("S").histogram()[60:]) < 0.15 * n
    )


def pdf(p, out):
    """הטקסט, הגודל של כל עמוד, התמונות שבו, והעמוד שנראה כמו תוכנית החפירה: יש בו כיתוב של תוכנית וגם תמונה
    או הרבה קווים, ועדיף שרטוט על צילום."""
    import pypdfium2 as pdfium, pypdfium2.raw as raw

    d = pdfium.PdfDocument(p)
    T, S, B, best = [], [], [], (0, None)
    for i in range(len(d)):
        g = d[i]
        t = g.get_textpage()
        s = t.get_text_bounded()
        s = hebrew_page(t, s)
        T.append(s)
        S.append([round(v, 1) for v in g.get_size()])
        B.append(pictures(g) if i < MOST else [])
        if i < MOST:
            im = g.render(scale=THUMB / max(S[-1][0], 1)).to_pil().convert("RGB")
            im.save(out / f"t_{i + 1}.png")
            lines = sum(1 for _ in zip(range(400), g.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=3)))
            score = (
                2 * bool(re.search(CAPTION, s.replace("\r", "\n")))
                + bool(B[-1])
                + (lines >= 150)
                + (lines >= 150 or any(drawn(im, b) for b in B[-1]))
            )
            best = max(best, (score, -i)) if best[1] is not None else (score, -i)
        t.close()
        g.close()
    d.close()
    text, cut = books(clean(T))
    return dict(
        text=text,
        pages=len(S),
        shown=min(len(S), MOST),
        sizes=S[:MOST],
        pictures=B[:MOST],
        plan=1 - best[1] if best[0] >= 3 else None,
        scanned=len(re.findall(r"[^\W\d_]", text)) < 40 * len(S),
        cut=cut,
    )


def page(p, out, n):
    import pypdfium2 as pdfium

    d = pdfium.PdfDocument(p)
    g = d[n - 1]
    g.render(scale=min(DPI / 72, SIDE / max(g.get_size()))).to_pil().convert("RGB").save(out / f"p_{n}.png")


def plain(p):
    b = p.read_bytes()
    for e in (
        ("utf-8-sig", "utf-16")
        if b[:2] in (b"\xff\xfe", b"\xfe\xff")
        else ("utf-8-sig", "cp1255" if sum(224 <= c <= 250 for c in b) > len(b) / 4 else "cp1252")
    ):
        try:
            return b.decode(e)
        except UnicodeDecodeError:
            pass
    return b.decode("utf-8", "replace")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--page", type=int)
    a = a.parse_args()
    k = a.file.suffix.lower()
    if a.page:
        page(a.file, a.out, a.page)
        return
    q = (
        pdf(a.file, a.out)
        if k == ".pdf"
        else dict(
            zip(("text", "cut"), books(docx(a.file) if k == ".docx" else plain(a.file))),
            **(media(a.file, a.out) if k == ".docx" else {}),
        )
    )
    (a.out / "text.json").write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

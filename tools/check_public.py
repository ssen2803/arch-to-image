"""בדיקה לפני פרסום: האם בקבצים שייכנסו למאגר הציבורי יש משהו שאסור לפרסם.

  python tools/check_public.py          יוצא עם קוד 1 אם נמצאה בעיה
  python tools/check_public.py DIR      אותה בדיקה על כל הקבצים בתיקייה אחרת, למשל על שמירה ישנה שחולצה מגיט

נבדקים הקבצים שגיט היה מפרסם (כולל חדשים שלא נוספו), בכמה תהליכים במקביל. הרשימה הפרטית של הדו"חות (data/restricted/registry.csv)
נקראת מקומית, ומילים ממנה לא מודפסות אף פעם: רק שם הקובץ הציבורי, סוג ההתאמה וכמה פעמים. במחשב שאין בו הרשימה,
החלק הזה מדולג ונאמר שהוא דולג.
גם PDF, מצגות, תמונות, סרטים ומערכים של numpy נבדקים, וגם תמונות שמוטמעות בתוך דף: בקישורים ובפרטי הקובץ יכול
להישאר הנתיב של המחשב. קובץ שאי אפשר לקרוא נחשב לבעיה (unchecked), ולא מדולג בשקט. קישור במסמך לקובץ שלא יהיה במאגר
הוא גם בעיה.
"""

import base64, csv, os, re, subprocess, sys, zipfile, zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

R = Path(__file__).resolve().parents[1]
P = R / "data/restricted"
# קבצים שאינם טקסט: מחפשים בתוכם נתיבים, מפתחות ומילים מהרשימה הפרטית
INSIDE = {".pdf", ".pptx", ".docx", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".bin"}
NEVER = re.compile(r"(^|/)(restricted|external|private|runs|models)/|\.(pt|safetensors|ckpt|pkl|env)$")
FINE = re.compile(r"^07_plan_measure/results/v6_runs/|^04_cv_experiment/runs/")  # תיקיות runs שיש בהן רק תוצאות
# דוגמה מהחומר של רשות העתיקות מותרת ב-PDF וב-PowerPoint של המצגות. דף או מסמך עם הקרדיט הזה הוא טעות
CREDIT = re.compile(r"Courtesy of the Israel Antiquities Authority, from|החומרים מוצגים באדיבות רשות העתיקות, מתוך")
# תמונה בתוך דף: רצף ארוך שיש בו במקרה גם תווים שנראים כמו מפתח
PICTURE = re.compile(r"data:[\w/+.-]+;base64,([A-Za-z0-9+/=]+)")
LOOK = dict(
    email=re.compile(r"[\w.+-]+@(?!\d{3}(?:x\d+)?\.pt)[\w-]+\.[a-z]{2,}(?![\w/])"),
    home=re.compile(r"[Cc]:[\\/]+Users[\\/]+\w+|/c/Users/\w+"),
    phone=re.compile(r"\b05\d[- ]?\d{7}\b"),
    key=re.compile(
        r"sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[\w-]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY"
    ),
)


@cache
def private():
    """מילים מהרשימה הפרטית, לפי סוג. מספרי רישיון וכתובות של דו"חות חד-משמעיים; שמות אתרים ומחברים מופיעים גם
    בספרות, ולכן הם רק אזהרה."""
    f = P / "registry.csv"
    if not f.exists():
        return {}
    Q = list(csv.DictReader(open(f, encoding="utf-8-sig")))
    w = lambda k: {v.strip() for q in Q for v in re.split(r"[;,|/]", q.get(k) or "") if len(v.strip()) > 4}
    o = dict(permit=w("permit"), url={q["url"].strip() for q in Q if q.get("url")}, site=w("site"), author=w("authors"))
    g = P / "private_words.txt"
    if g.exists():
        o["contact"] = {v.strip() for v in g.read_text(encoding="utf-8").splitlines() if v.strip()}
    return {
        k: re.compile(
            ("(?<!\\w)(?:%s)(?!\\w)" if k == "permit" else "%s")
            % "|".join(sorted(map(re.escape, v), key=len, reverse=True))
        )
        for k, v in o.items()
        if v
    }  # מספר רישיון נספר רק כמילה שלמה: במזהים של קובצי Office יש רצפים מקריים כאלה


def inside(q):
    """מה שכתוב בתוך קובץ שאינו טקסט: ה-XML של Office, החלקים הדחוסים והטקסט של PDF, והבתים עצמם של תמונה או סרט."""
    e = q.suffix.lower()
    b = q.read_bytes()
    if e in (".pptx", ".docx"):
        z = zipfile.ZipFile(q)
        return " ".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist() if n.endswith((".xml", ".rels")))
    o = [b.decode("latin-1")]
    if e == ".pdf":
        for m in re.finditer(rb"stream\r?\n", b):
            try:
                o.append(zlib.decompressobj().decompress(b[m.end() :], 400_000).decode("latin-1"))
            except zlib.error:
                pass
        import pypdfium2 as P2

        d = P2.PdfDocument(b)
        o += [d[i].get_textpage().get_text_bounded() for i in range(len(d))]
    return " ".join(o)


def arrays(q):
    """השמות והטקסט שבתוך מערכים של numpy. מערך שנשמר כ-pickle לא נפתח, ואז np.load זורק שגיאה."""
    import numpy as np

    z = np.load(q, allow_pickle=False)
    A = {"": z} if isinstance(z, np.ndarray) else {k: z[k] for k in z.files}
    return " ".join([*A, *(str(v) for a in A.values() if a.dtype.kind in "US" for v in a.ravel())])


def content(q):
    """מה שיש בקובץ: הטקסט שלו, והתוכן הבינארי שלו כתווים. קובץ שאי אפשר לקרוא זורק שגיאה."""
    e = q.suffix.lower()
    if e in INSIDE:
        return "", inside(q)
    if e in (".npy", ".npz"):
        return arrays(q), ""
    s = q.read_text(encoding="utf-8")
    return PICTURE.sub("", s), " ".join(
        base64.b64decode(b + "=" * (-len(b) % 4)).decode("latin-1") for b in PICTURE.findall(s)
    )


def one(a):
    """הבדיקה של קובץ אחד: (תיקיית הבסיס, הנתיב בתוכה) ← הבעיות, והמקומות שכדאי להסתכל בהם."""
    at, p = a
    bad, warn = Counter(), Counter()
    q = Path(at) / p
    if NEVER.search(p) and not FINE.search(p):
        bad["path", p] += 1
    if not q.exists():
        return bad, warn  # נמחק, ולכן לא יתפרסם
    try:
        text, data = content(q)
    except Exception as x:  # noqa: BLE001  כל סיבה: קובץ שלא נקרא הוא בעיה, ולא קובץ נקי
        bad[f"unchecked ({type(x).__name__})", p] += 1
        return bad, warn
    for k, r in LOOK.items():
        s = (
            text if k in ("email", "phone") else f"{text} {data}"
        )  # בנתונים דחוסים יש רצפים מקריים שנראים כמו כתובת או טלפון
        if n := len(r.findall(s)):
            bad[k, p] += n
    if q.suffix.lower() in (".html", ".md") and (n := len(CREDIT.findall(text))):
        bad["example outside the PDF", p] += n
    for k, r in private().items():
        if n := len(r.findall(f"{text} {data}")):
            (warn if k in ("site", "author") else bad)[k, p] += n
    return bad, warn


def links(F):
    """קישורים במסמכים ובדפים, ורשימת הקבצים של דף הנחיתה, שמובילים לקובץ שלא יהיה במאגר."""
    S = {*F, *(q.as_posix() for f in F for q in Path(f).parents)}
    o = Counter()
    for f in F:
        if not (R / f).exists() or f.startswith("slides/src/") or not f.endswith((".md", ".html", "pages.yml")):
            continue
        s = (R / f).read_text(encoding="utf-8", errors="ignore")
        at = Path(f).parent
        L = (
            re.findall(r"\]\(([^)\s]+)\)", s)
            if f.endswith(".md")
            else re.findall(r'<a [^>]*href="([^"]+)"', s)
            if f.endswith(".html")
            else re.findall(r"\bslides/[\w.]+\.\w+", s)
        )
        at = Path(".") if f.endswith(".yml") else at
        for l in L:
            l = l.split("#")[0]
            if (
                l
                and not re.match(r"[a-z]+:|/", l)
                and not set("{'") & set(l)
                and Path(os.path.normpath(at / l)).as_posix() not in S
            ):
                o["missing", f"{f} -> {l}"] += 1
    return o


def main():
    at = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R
    if at != R:
        F = sorted(q.relative_to(at).as_posix() for q in at.rglob("*") if q.is_file())
    else:
        g = ["git", "-c", "core.quotepath=off", "ls-files", "-c", "-o", "--exclude-standard"]
        F = sorted({*subprocess.run(g, cwd=R, capture_output=True, text=True, encoding="utf-8").stdout.splitlines()})
    print("files", len(F), "| private list", "read" if private() else "NOT FOUND, skipped", flush=True)
    bad, warn = Counter(), Counter()
    big = lambda p: -(at / p).stat().st_size if (at / p).exists() else 0  # noqa: E731  הגדולים קודם, כדי שלא יישארו לסוף
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as X:
        for b, w in X.map(one, [(str(at), p) for p in sorted(F, key=big)], chunksize=4):
            bad += b
            warn += w
    if at == R:
        bad += links(F)  # בתיקייה חלקית אין טעם לחפש קישורים חסרים
    for t, c in (("PROBLEM", bad), ("LOOK", warn)):
        for (k, p), n in sorted(c.items()):
            print(t, k, n, p)
    print("problems", len(bad), "to look at", len(warn))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())

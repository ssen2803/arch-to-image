"""מסמכים בעברית שנקראים נכון ב-GitHub: טבלאות מימין לשמאל, מספרים בסדר שלהם, ופסקה שנפתחת באנגלית.

GitHub מציג כל טבלה משמאל לימין, וקובע כיוון של פסקה ושל רשימה לפי האות הראשונה. כך משפט בעברית שיש בו גם אנגלית או
מספר מתבלבל.
  python -X utf8 tools/hebrew_md.py FILES...      מתקן את הקבצים במקום. הרצה חוזרת לא משנה כלום
"""

import os
import re
import sys

OPEN, CLOSE, LTR, RTL = '<div dir="rtl">', "</div>", "&lrm;", "&rlm;"
# מה שמתהפך בטקסט מימין לשמאל: טווח בסוגריים מרובעים, מידה עם ×, מספר עם סימן לפניו ומספר שמתחיל בנקודה
NUMBER = re.compile(
    r"\[[−+\-\d.,%\s]*\d[−+\-\d.,%\s]*\](?!\()"
    r"|(?<![\w.])\d[\d.]*(?:\s?×\s?\d[\d.]*)+"
    r"|(?<![\w.\-−–/;])(?:[≤≥<>]\s?)?(?:[−+\-]\s?)?\.?\d[\d.,]*(?:/\.?\d[\d.,]*)*%?"
)
FLIPS = re.compile(r"[\[−+\-.≤≥<>]|.*×|.*/\.", re.S)
HIDDEN = re.compile(r"!\[[^\]]*\]\([^)]*\)|\]\([^)]*\)|<[^>]+>|&\w+;")  # תמונה, כתובת של קישור, תגית וסימן
ITEM = re.compile(r"(\s*)(?:[-*+]|\d+[.)])\s+")


def hebrew(text, code=False):
    """האם רוב האותיות בעברית. code: האם לספור גם קוד."""
    t = HIDDEN.sub("", text if code else re.sub(r"`[^`]*`", "", text))
    return len(re.findall("[א-ת]", t)) > len(re.findall("[A-Za-z]", t))


def cell(t):
    """תא אחד. סביב מספר שהיה מתהפך, וסביב תא באנגלית שיש בקצה שלו סימן פיסוק, נכנס סימן כיוון שלא רואים."""
    words = t.strip(" *_")
    if re.search("[A-Za-z]", words) and not re.search("[א-ת]", words) and not (words[0] + words[-1]).isalnum():
        return t if "`" in words else t.replace(t.strip(), LTR + t.strip() + LTR)
    keep = re.split(r"(`[^`]*`|\]\([^)]*\)|<[^>]+>|&\w+;)", t)
    mark = lambda m: LTR + m[0] + LTR if FLIPS.match(m[0]) else m[0]  # noqa: E731
    return "".join(q if i % 2 else NUMBER.sub(mark, q) for i, q in enumerate(keep))


def spaced(L, i):
    """האם ברשימה של שורה i יש שורה ריקה בין הסעיפים. אז GitHub קובע כיוון לכל סעיף לבד."""
    part = lambda k: 0 <= k < len(L) and (not L[k].strip() or L[k].startswith(" ") or ITEM.match(L[k]))  # noqa: E731
    a = b = i
    while part(a - 1):
        a -= 1
    while part(b + 1):
        b += 1
    k = [k for k in range(a, b + 1) if ITEM.match(L[k])]
    return any(not q.strip() for q in L[k[0] : k[-1]])


def opens(L, i):
    """הטקסטים שלפיהם GitHub קובע כיוון בשורה i: הפסקה, ובתחילת רשימה גם כל הרשימה. ריק אם השורה לא פותחת כלום."""
    before, m = L[i - 1] if i else "", ITEM.match(L[i])
    if not (m or not before.strip() or L[i].startswith("#") or before.startswith("#")):
        return []
    j = i + 1
    while j < len(L) and L[j].strip() and not L[i].startswith("#") and not L[j].startswith(("```", "|", "#")):
        j += 1
    k = next((k for k in range(i + 1, j) if ITEM.match(L[k])), j)
    b = ITEM.match(before)
    first = m and not (b and len(b[1]) >= len(m[1])) and not (before.startswith(" ") and not b)
    return ["\n".join(L[i:k])] * bool(not m or first or spaced(L, i)) + ["\n".join(L[i:j])] * bool(first)


def fix(text, every=False):
    """(הטקסט המתוקן, כמה תיקונים). טבלה שכבר בבלוק, או שרובה אנגלית, לא משתנה. every: כל טבלה שיש בה עברית."""
    nl = "\r\n" if "\r\n" in text else "\n"
    L, out, i, n, code, inside = text.replace("\r\n", "\n").split("\n"), [], 0, 0, False, False
    while i < len(L):
        fence = L[i].lstrip().startswith("```")
        code ^= fence
        inside = (inside or OPEN in L[i]) and CLOSE not in L[i]
        j, q = i + 1, L[i]
        if code or fence or inside or not q.strip():
            pass
        elif q.startswith("|"):
            while j < len(L) and L[j].startswith("|"):
                j += 1
            table = "\n".join(L[i:j])
            if re.match(r"\|[\s:|-]+\|\s*$", "".join(L[i + 1 : i + 2])) and (
                hebrew(table) or every and re.search("[א-ת]", table)
            ):
                rows = [r if k == 1 else "|".join(map(cell, re.split(r"(?<!\\)\|", r))) for k, r in enumerate(L[i:j])]
                out += [OPEN, "", *rows, "", CLOSE] + ([""] if j < len(L) and L[j].strip() else [])
                i, n = j, n + 1
                continue
        else:
            a = re.search("[A-Za-zא-ת]", HIDDEN.sub(lambda m: "א" if m[0] == RTL else "", q))
            if a and a[0].isascii() and any(hebrew(t, code=True) for t in opens(L, i)):
                k = re.match(r"\s*(?:(?:[-*+]|\d+[.)]|#{1,6}|>)\s+)*", q).end()
                L[i], n = q[:k] + RTL + q[k:], n + 1
        out += L[i:j]
        i = j
    return nl.join(out), n


if __name__ == "__main__":
    for p in sys.argv[1:]:
        with open(p, encoding="utf-8", newline="") as f:
            text, n = fix(f.read())
        if n:
            with open(p + ".new", "w", encoding="utf-8", newline="") as f:
                f.write(text)
            os.replace(p + ".new", p)
        print(n, p)

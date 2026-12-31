"""שער התקופה: תווית תקופה ניתנת למודל רק אם התקופה הוצהרה בטקסט. בכל ספק: UNK.

UNK מוחזר כש: לא הוצהרה תקופה, הוצהרה יותר מאחת, התקופה לא נלמדה, או שהמחלץ כתב תקופה שלא מופיעה בטקסט.
"""

import re

UNK = 0
WORDS = {
    1: r"\broman\b|(?<![א-ת])ה?רומי(?:ת|ים|ות)?(?![א-ת])",
    2: r"\bbyzantine\b|(?<![א-ת])ה?ביזנטי(?:ת|ים|ות)?(?![א-ת])",
    3: r"\bearly[ -]islamic\b|\bumayyad\b|\babbasid\b|(?:אסלאמי|מוסלמי)(?:ת)? ה?קדומה?|(?<![א-ת])ה?אומיי?(?:ת|ה)?(?![א-ת])|(?<![א-ת])ה?עב[אּ]?אסי(?:ת)?(?![א-ת])",
}
OTHER = r"\b(iron|bronze|persian|hellenistic|chalcolithic|neolithic|crusader|frankish|ayyubid|mamluk|ottoman|fatimid)\b"


def found(s):
    return {k for k, r in WORDS.items() if re.search(r, s or "", re.I)}


def label(period, text):
    """period: מה שהמחלץ כתב. text: הטקסט המקורי. -> (תווית, נימוק)"""
    p = found(period)
    other = re.search(OTHER, period or "", re.I)
    if not p and not other:
        return UNK, "התקופה לא הוצהרה בטקסט"
    if len(p) + bool(other) > 1:
        return UNK, f"הוצהרה יותר מתקופה אחת: {period}"
    if other:
        return UNK, f"המודל לא למד את התקופה: {period}"
    k = p.pop()
    if k not in found(text):
        return UNK, f"המחלץ כתב {period}, אבל זה לא מופיע בטקסט"
    return k, f"הוצהר בטקסט: {period}"

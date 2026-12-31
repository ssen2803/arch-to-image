"""דו"ח בעברית -> אנגלית, משפט אחר משפט, במודל המקומי. כל שאר השלבים קוראים את התרגום.

תרגום יכול לשנות מספר או כיוון בלי שמרגישים. לכן כל משפט נבדק בחוקים ולא במודל: אותם מספרים, אותן רוחות שמיים,
אותן יחידות, אותן תקופות, ושלילה שנשארה שלילה.
משפט שנכשל מתורגם שוב לבד, עם הסבר מה השתבש. נכשל שוב: הוא לא משתתף, והיישום מראה אותו למשתמש.
"""

import json, re, zlib
from pathlib import Path

MODEL = "gemma4:26b"
MANY, LONG = 12, 1800  # כמה משפטים, וכמה תווים, בבקשה אחת
PROMPT = """You translate an archaeological excavation report from Hebrew to English, sentence by sentence.
Return exactly one translation for each numbered sentence, in the same order, without its number.
- Keep every number exactly as written: a number in digits stays in digits, a number in words stays in words. Units: מ' is m, ס"מ is cm, מ"ר is sq m, ק"מ is km. Dimensions such as 5 על 4 מ' or 5 × 4 מ' become 5 × 4 m.
- Keep every compass direction, locus and wall number (L100, W12), coordinate and place name. נ"צ is map ref.
- Do not add, explain, merge or leave out anything. A negative sentence stays negative.
- Terms: קיר wall; חדר room; חצר courtyard; אולם hall; סיטרה aisle; מסדרון corridor; פרוזדור corridor; מבנה building; גרם מדרגות staircase; בור מים cistern; גת winepress; בית בד oil press; טאבון tabun; תנור oven; אורווה stable; קומה שנייה second story; קומה עליונה upper story; אפסיס apse; עמוד column; פסיפס mosaic; רעפים roof tiles; מגדל tower; בריכה pool; פתח doorway; סף threshold; אבני גוויל fieldstones; אבני גזית ashlars; אבן גיר limestone; בזלת basalt; כורכר kurkar; קירטון chalk; לבני בוץ mudbricks.
- Periods: תקופת הברזל Iron Age; הלניסטית Hellenistic; רומית קדומה Early Roman; רומית מאוחרת Late Roman; ביזנטית Byzantine; אסלאמית קדומה or מוסלמית קדומה Early Islamic; אומיית Umayyad; עבאסית Abbasid; צלבנית Crusader; ממלוכית Mamluk; עות'מאנית Ottoman.
- Dates: לפנה"ס is BCE; לסה"נ and לספירה are CE."""
plain = lambda t: (
    t.replace("״", '"')
    .replace("”", '"')
    .replace("“", '"')
    .replace("''", '"')
    .replace("׳", "'")
    .replace("’", "'")
    .replace("–", "-")
    .replace("־", "-")
)


def hebrew(t):
    return len(re.findall("[א-ת]", t)) > len(re.findall("[A-Za-z]", t))


def units(t):
    """המשפטים לפי הסדר. נקודה בתוך מספר, או אחרי קיצור כמו נ.צ., לא מסיימת משפט."""
    return [
        s.strip()
        for p in plain(t).splitlines()
        for s in re.split(r'(?<=[א-ת0-9)"\'\]][.!?])(?<!נ\.צ\.)\s+(?=[א-ת"(\[])', p)
        if s.strip()
    ]


ONES = [
    ("שני", "שתי", "שניים", "שתיים", "שנים", "שנייה", "שניה", "השני"),
    ("שלושה", "שלוש", "שלושת", "שלישי", "שלישית"),
    ("ארבעה", "ארבע", "ארבעת", "רביעי", "רביעית"),
    ("חמישה", "חמש", "חמשת", "חמישי", "חמישית"),
    ("שישה", "שש", "ששת", "שישי", "שישית", "ששה"),
    ("שבעה", "שבע", "שבעת", "שביעי", "שביעית"),
    ("שמונה", "שמונת", "שמיני", "שמינית"),
    ("תשעה", "תשע", "תשעת", "תשיעי", "תשיעית"),
    ("עשרה", "עשר", "עשרת", "עשירי", "עשירית"),
]
HE = {w: i for i, q in enumerate(ONES, 2) for w in q} | dict(אחד=1, אחת=1)
EN = {
    w: i
    for i, w in enumerate(
        "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        2,
    )
} | {
    w: i
    for i, w in enumerate(
        "second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split(),
        2,
    )
}
digits = lambda t: {float(v.replace(",", "")) for v in re.findall(r"\d+(?:,\d{3})+(?!\d)|\d+(?:\.\d+)?", t)}


def words_he(t):
    """מספרים שכתובים במילים. 'שלושה עשר' הוא 13, ובאר שבע היא שם."""
    t, o = re.sub(r"באר[ -]שבע", " ", t), set()
    a = "|".join(sorted(HE, key=len, reverse=True))
    for m in re.finditer(rf"(?<![א-ת])[ולבהמשכ]{{0,3}}?({a})(?:[ -](עשרה|עשר))?(?![א-ת])", t):
        o.add(float(HE[m[1]] + (10 if m[2] else 0)))
    return o | ({20.0} if re.search(r"(?<![א-ת])[ולבהמשכ]{0,3}עשרים(?![א-ת])", t) else set())


def words_en(t):
    return {float(EN[w]) for w in re.findall("[a-z]+", t.lower()) if w in EN}


WINDS = {"צפו[ןנ]": "north", "דרו[םמ]": "south", "מזרח": "east", "מערב": "west"}


def winds(t):
    if re.search("[א-ת]", t):
        return {e for h, e in WINDS.items() if re.search(h, t)}
    return {
        w
        for m in re.finditer(r"\b(north|south)?[- ]?(east|west)?(?:ern(?:most)?|erly|wards?)?\b", t.lower())
        for w in m.groups()
        if w
    }


ERAS = dict(
    BCE=(r'לפנה"ס|לפסה"נ|לפני ה?ספיר', r"\bB\.? ?C\.?(?: ?E\.?)?(?![A-Za-z])|before (?:the )?(?:common era|christ)"),
    CE=(
        r'לסה"נ|(?<![א-ת])לספיר',
        r"(?<![A-Za-z.])(?<!B )(?:C\. ?E\.|CE|A\. ?D\.|AD)(?![A-Za-z])|(?<!before the )(?<!before )common era|anno domini",
    ),
)
AGES = dict(
    iron=("ברזל", r"\biron"),
    bronze=(r"ברונז|(?<![א-ת])[ולבהמשכ]{0,3}ארד(?![א-ת])", "bronze"),
    Hellenistic=("הלניסט", "hellenist"),
    Persian=(r"פרסי(?!ם)", "persian"),
    Hasmonean=("חשמונא", "hasmon"),
    Herodian=("הרודי|הורדוס", "herod"),
    Roman=(r"(?<![א-ת])[ולבהמשכ]{0,3}רומ(?:י|אי)", r"\broman"),
    Nabataean=(r"נבטי(?!ם)|הנבטים", "nabat"),
    Byzantine=("ביזא?נט", "byzantin"),
    Umayyad=(r"אומיית|אומייה|(?<!ל)אומיים?(?![א-ת])|(?<!ל)אומיה(?![א-ת])", "umm?ayy?ad|omayyad"),
    Abbasid=("עבאסי|בית עבאס", "abbas"),
    Fatimid=("פא?ט'?י?מי", "fatimid"),
    Islamic=("אי?סלא?מ|מוסלמ", r"\bislam|muslim|moslem"),
    Crusader=("צלבנ", "crusader|frankish"),
    Mamluk=("ממלוכ", r"mam\w{0,2}lu[ck]"),
    Ottoman=("עו?ת'?ו?מא?נ|[תט]ור[קכ]י(?!ז)", "ottoman|turk"),
)


def named(t, k, W):
    return {n for n, q in W.items() if re.search(q[k], t, re.I)}


def wrong(he, en):
    """מה לא זהה בין המשפט לתרגום שלו, באנגלית (זה גם ההסבר למודל בניסיון השני). '' כשהכול תקין."""
    he, en = plain(he), plain(en)
    a, b, x, y = digits(he), digits(en), words_he(he), words_en(en)
    o = []
    show = lambda v: ", ".join(f"{i:g}" for i in sorted(v))
    neg = r"(?<![א-ת])ו?ש?(?:לא|אין|ללא|בלי|טרם|מעולם|נעדר\w*|חסר\w*)(?![א-ת])"
    if not en.strip() or re.search("[א-ת]", en):
        return "it must be a complete English sentence"
    if a - b - y:
        o.append("these numbers are missing: " + show(a - b - y))
    if b - a - x:
        o.append("these numbers are not in the sentence: " + show(b - a - x))
    if {i for i in y - x - a if i > 1}:
        o.append("these number words are not in the sentence: " + show(y - x - a))
    if {i for i in x - y - b if i > 2}:
        o.append("these number words are missing: " + show({i for i in x - y - b if i > 2}))
    if winds(he) != winds(en):
        o.append("the directions must be exactly: " + (", ".join(sorted(winds(he))) or "none"))
    if ('ס"מ' in he) != bool(re.search(r"\bcm\b|centimet", en.lower())):
        o.append("cm and m were confused")
    p, q = named(he, 0, ERAS), named(en, 1, ERAS)  # המספר נשאר נכון גם כשהסימון התהפך, והתקופה זזה באלפי שנים
    if p - q or "BCE" in q - p:
        o.append("the date must be " + (" and ".join(sorted(p)) or "without BCE"))
    if named(he, 0, AGES) != named(en, 1, AGES):
        o.append("the names must be exactly: " + (", ".join(sorted(named(he, 0, AGES))) or "no period"))
    if re.search(neg, he) and not re.search(
        r"\b(?:no|not|none|never|neither|nor|without|lack\w*|absen\w*|missing|devoid|only|yet|cannot|un\w+ed)\b|n't\b",
        en.lower(),
    ):
        o.append("the sentence is negative")
    return "; ".join(o)


def ask(S, chat, note=""):
    """תרגום של רשימת משפטים בבקשה אחת. תשובה שנקטעה או שיש בה מספר אחר של משפטים: מחלקים לשניים."""
    schema = dict(
        type="object",
        properties=dict(translations=dict(type="array", items=dict(type="string"), minItems=len(S), maxItems=len(S))),
        required=["translations"],
    )
    try:
        T = json.loads(
            chat(
                MODEL,
                [
                    dict(role="system", content=PROMPT),
                    dict(role="user", content="\n".join(f"{i}. {s}" for i, s in enumerate(S, 1)) + note),
                ],
                schema,
                8192,
                1800,
                4000,
            )["message"]["content"]
        )["translations"]
    except (json.JSONDecodeError, KeyError):
        T = []
    if len(T) == len(S):
        return [re.sub(r'^\s*\d+\.\s+(?=[A-Z("])', "", str(t)).strip() for t in T]
    return [""] if len(S) == 1 else ask(S[: len(S) // 2], chat) + ask(S[len(S) // 2 :], chat)


def translate(text, chat):
    """[(משפט בעברית, התרגום, האם הוא משתתף)]."""
    U, o, k = units(text), [], 0
    while k < len(U):
        n = 1
        while n < MANY and k + n < len(U) and sum(map(len, U[k : k + n + 1])) < LONG:
            n += 1
        for he, en in zip(U[k : k + n], ask(U[k : k + n], chat)):
            if why := wrong(he, en):
                en = ask(
                    [he],
                    chat,
                    f'\n\nA previous translation was wrong: "{en}". Problem: {why}. Translate the sentence again.',
                )[0]
            o.append((he, en, not wrong(he, en)))
        k += n
    return o


def path(D, i):
    return Path(D) / f"english_{i}.json"


def parts(p, D, i):
    """התרגום השמור של דו"ח i באתר D: [[עברית, אנגלית, האם משתתף]]. None כשהדו"ח באנגלית, או כשעוד לא תורגם."""
    f = path(D, i)
    if not f.exists():
        return None
    q = json.loads(f.read_text(encoding="utf-8"))
    return q["parts"] if q["of"] == zlib.crc32(Path(p).read_bytes()) else None


def text_of(p, D, i):
    """הטקסט שכל השלבים קוראים: התרגום אם יש, אחרת הדו"ח עצמו."""
    q = parts(p, D, i)
    return Path(p).read_text(encoding="utf-8") if q is None else " ".join(en for _, en, ok in q if ok)


def ready(p, D, i, chat=None):
    """כמו text_of, אבל דו"ח בעברית שעוד לא תורגם מתורגם כאן ונשמר."""
    t = Path(p).read_text(encoding="utf-8")
    if hebrew(t) and parts(p, D, i) is None:
        if chat is None:
            from extract_layout_local import chat
        path(D, i).write_text(
            json.dumps(
                dict(of=zlib.crc32(Path(p).read_bytes()), parts=translate(t, chat)), ensure_ascii=False, indent=1
            ),
            encoding="utf-8",
        )
    return text_of(p, D, i)


def origin(quote, q):
    """המשפטים בעברית שמהם בא ציטוט מהתרגום."""
    if not q:
        return ""
    n = lambda t: re.sub(r"\s+", " ", plain(t)).strip(" .").lower()
    c = n(quote)
    return " ".join(he for he, en, ok in q if ok and (c in n(en) or n(en) in c))

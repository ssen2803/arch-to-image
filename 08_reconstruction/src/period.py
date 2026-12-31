"""בחירת גיליון תקופה. רק לפי מה שהטקסט מצהיר או מה שהמשתמש בחר; בלי הצהרה אין תקופה, ואין ברירת מחדל."""

import json, re
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "periods"
NEUTRAL = dict(
    period="ancient",
    place="a rural landscape",
    region=None,
    buildings=[],
    people=[],
    plants=[],
    animals=[],
    stone=None,
    stone_word="stone",
    roof="plaster",
)
ORDER = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth".split()
NTH = rf"(?:{'|'.join(ORDER)}|\d+(?:st|nd|rd|th))"


def sheets():
    return {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(P.glob("*.json"))}


def place(text):
    """הגיליונות שהאזור שלהם כתוב בטקסט בשמו."""
    t = text.lower()
    return [k for k, s in sheets().items() if any(re.search(rf"\b{re.escape(w)}\b", t) for w in s.get("places", []))]


def declared(U, near=()):
    """שמות הגיליונות שהתקופה שלהם מוצהרת בעובדות, ושמות תקופות שאין להן גיליון. כשאין שום שם של תקופה, מאה
    שכתובה בדו"ח קובעת (dated). near: כשלתקופה יש גיליונות מכמה אזורים, נשארים אלה שהמקום שלהם כתוב בטקסט."""
    S = sheets()
    hit, miss = [], []
    names = sorted({w for s in S.values() for w in s["names"]}, key=len, reverse=True)
    for f in (f for f in U if f["kind"] == "period"):
        n, k = re.sub(r"\(.*?\)", "", f["name"].lower()), []
        for w in names:  # קודם השם הארוך: "early roman" הוא לא גם "roman"
            if re.search(rf"\b{w}\b", n):
                k += [i for i, s in S.items() if w in s["names"] and i not in k]
                n = re.sub(rf"\b{w}\b", " ", n)
        hit += [i for i in k if i not in hit]
        miss += [] if k else [f["name"]]
    if not hit and (hit := dated(U)):
        miss = []
    twin = lambda k: [i for i in hit if S[i]["period"] == S[k]["period"]]
    return [k for k in hit if k in near or not any(i in near for i in twin(k))], miss


def years(n):
    """(השנה הראשונה, השנה האחרונה) של מאה או של טווח מאות שכתובים בטקסט. None כשלא כתוב אם זה לספירה או לפניה."""
    t = n.lower()
    e = set(re.findall(r"\b(bce|bc|ce|ad)\b", t))
    C = [
        c
        for m in re.finditer(rf"\b({NTH})(?: ?[-–/] ?| to (?:the )?| and | or )?({NTH})?[- ]centur(?:y|ies)\b", t)
        for c in m.groups()
        if c
    ]
    if not C or len(e) != 1:
        return None
    k = [ORDER.index(c) + 1 if c in ORDER else int(c[:-2]) for c in C]
    return (-100 * max(k), -100 * min(k) + 99) if e & {"bce", "bc"} else (100 * min(k) - 99, 100 * max(k))


def dated(U):
    """הגיליונות לפי מאה, כשהדו"ח לא כותב שום שם של תקופה. רק מאה שכולה בתוך השנים של תקופה אחת, ולא נוגעת
    בשנים של תקופה אחרת."""
    S, hit, Y = sheets(), [], [years(f["name"]) for f in U if f["kind"] == "period"]
    for y in Y:
        k = [i for i, s in S.items() if y and s["years"][0] <= y[1] and y[0] <= s["years"][1]]
        own = [i for i in k if S[i]["years"][0] <= y[0] and y[1] <= S[i]["years"][1]]
        if len({S[i]["period"] for i in k}) != 1 or not own:
            return []
        hit += [i for i in own if i not in hit]
    return hit


STONE = dict(
    limestone=((208, 184, 146), "limestone", "אבן גיר"),
    basalt=((96, 92, 90), "basalt", "בזלת"),
    kurkar=((203, 172, 124), "sandstone", "כורכר"),
    chalk=((222, 213, 194), "white chalk", "קירטון"),
    mudbrick=((168, 132, 94), "mudbrick", "לבני בוץ"),
    granite=((172, 140, 126), "granite", "גרניט"),
)
LEAD = [142, 142, 141]  # עופרת שהתיישנה בחוץ: אפור. את הגוון הכחלחל מוסיף אור השמיים. היכרות כללית, לא מדידה


def told(s, U):
    """הגיליון, אחרי שהטקסט גובר עליו: ממה נבנו הקירות, האם הגג המשופע מכוסה עופרת ולא רעפים, והאם הרחוב או
    הכיכר מרוצפים. בקיר מטויח (rough נמוך) האבן נראית רק במשקופים ובגדרות. לבני בוץ מטויחות, והגדרות לידן
    מאבן."""
    if any(f["kind"] == "cover" for f in U):
        s = dict(s, lead=True, colors={**s.get("colors", {}), "TILE": LEAD})
    if any(f["kind"] == "paving" for f in U):
        s = dict(s, paved=True)
    m = next((f["name"] for f in U if f["kind"] == "material"), None)
    if not m or STONE[m][1] in s.get("stone_word", ""):
        return s
    c, w, he = STONE[m]
    plain = s.get("rough", 1) < 0.5
    mud = m == "mudbrick"
    swap = lambda t: re.sub(r"\b(?:limestone|basalt|sandstone|mudbrick|granite)\b(?: ashlar)?", w, t)
    bare = {} if mud else {"LINTEL": [min(255, round(v * 1.05)) for v in c], "RUBBLE": c}
    if mud and s["stone"]:
        bare = {"RUBBLE": s["stone"]}
    return dict(
        s,
        stone=s["stone"] if plain else c,
        stone_word=("stuccoed " if plain else "") + w,
        colors={**s.get("colors", {}), **bare},
        buildings=[
            dict(what=f"קירות מ{he}", prompt="", grade="documented", source='הדו"ח'),
            *[dict(q, prompt=swap(q["prompt"])) for q in s["buildings"]],
        ],
        **(dict(rough=0.4) if mud else {}),
    )


def choose(U, wanted=None, near=()):
    """מחזיר (מפתח, גיליון, הסבר). כמה תקופות מוצהרות: צריך לבחור, לא מנחשים."""
    S = sheets()
    hit, miss = declared(U, near)
    if wanted:
        return wanted, S[wanted], "נבחר ידנית" + ("" if wanted in hit else ', והדו"ח לא מצהיר עליו')
    if len(hit) == 1:
        return (
            hit[0],
            S[hit[0]],
            ('הדו"ח כותב רק מאה, והיא כולה בתוך התקופה הזאת' if dated(U) else 'הוצהר בדו"ח')
            + f"; פרטי הבנייה מאזור {S[hit[0]]['region']}",
        )
    if hit and len({S[k]["period"] for k in hit}) == 1:
        return None, NEUTRAL, "התקופה מוצהרת, ויש פרטי בנייה מכמה אזורים. צריך לבחור: " + ", ".join(hit)
    return (
        None,
        NEUTRAL,
        "כמה תקופות מוצהרות, צריך לבחור: " + ", ".join(hit)
        if hit
        else 'הדו"ח כותב רק מאה, והיא לא קובעת תקופה אחת: ' + ", ".join(miss)
        if miss and all("centur" in n.lower() for n in miss)
        else "אין גיליון לתקופה: " + ", ".join(miss)
        if miss
        else 'הדו"ח לא מצהיר על תקופה',
    )

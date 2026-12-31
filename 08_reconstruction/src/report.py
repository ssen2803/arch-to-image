"""דו"ח אחד או יותר -> עובדות מאומתות של מבנה אחד -> שורות למודל העובדות (facts_v2).

הקריאה במודל מקומי בלבד (Ollama). עובדה נכנסת רק אם הציטוט שלה נמצא בטקסט כלשונו והמספרים מופיעים בציטוט.
איחוד: כל עובדה זוכרת מאיזה דו"ח באה. מידות של מבנה שלם גוברות על מידות של חלק שנחשף; בסתירה הדו"ח המאוחר גובר
והסתירה נרשמת.
"""

import json, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R.parent / "02_layout_pipeline/src")]
SIZE, ROOMS, COURT, ROOM, APSE, COLS = range(1, 7)
AP, CO, RO, M, W = 3, 6, 10, 22, 8  # כמו facts2_data
num = dict(type=["number", "null"])
s = dict(type="string")
Q = dict(type="string", minLength=6)
LOC = ["", "N", "S", "E", "W", "NE", "NW", "SE", "SW", "center"]
obj = lambda **k: dict(type="object", properties=k, required=list(k))
arr = lambda o: dict(type="array", items=o)
KINDS = [
    "stairs",
    "cistern",
    "winepress",
    "oil_press",
    "oven",
    "stable",
    "upper_story",
    "roof_tiles",
    "mosaic",
    "pool",
    "tower",
]
SCHEMA = obj(
    building=obj(
        length_m=num, width_m=num, extent=dict(type="string", enum=["full", "exposed_part", "unclear"]), quote=s
    ),
    room_count=obj(value=num, quote=s),
    courts=arr(obj(quote=Q, length_m=num, width_m=num, location=dict(type="string", enum=LOC))),
    rooms=arr(obj(quote=Q, length_m=num, width_m=num, location=dict(type="string", enum=LOC))),
    columns=obj(count=num, quote=s),
    apse=obj(diameter_m=num, quote=s),
    features=arr(
        obj(
            kind=dict(type="string", enum=KINDS),
            where=dict(type="string", enum=["inside", "outside", "courtyard", ""]),
            quote=Q,
        )
    ),
    periods=arr(obj(name=s, quote=Q)),
    wall_width=obj(value_m=num, quote=s),
)
PROMPT = """You read an archaeological excavation report about one building and copy the facts it STATES. Never infer, never compute.
- building: outer dimensions of the whole building, only if written. extent: "full" when they are of the complete building, "exposed_part" when only of the exposed part.
- room_count: number of rooms, only if a number (digit or word) is written.
- courts, rooms: each one described. A hall, chamber, compartment, division, apartment, passage, corridor, vestibule, stable or shop is also a room. One entry for each passage of the text: 'three small rooms on the north' is one entry, not three. Every entry needs its quote. length_m, width_m only if written for it. location: its position inside the building, only if written; '' otherwise.
- columns, apse: only if described as part of the building; count or diameter only if written.
- features: other built features from the list. where: inside, outside or courtyard, only if written.
- periods: the period to which the building is dated.
- wall_width: only if written.
Areas, squares, treading floors, vats, cisterns and tombs are not rooms. quote: an exact copy, character by character, of the shortest passage that states the fact with its dimensions, at most 30 words. Use null, '' or empty lists when nothing is stated."""
norm = lambda t: (
    re.sub(r"\s+", " ", t.replace("–", "-").replace("−", "-").replace("’", "'").replace("“", '"').replace("”", '"'))
    .strip()
    .lower()
)
WORD = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}


def nums(t):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", t)] + [
        float(WORD[w]) for w in re.findall(r"[a-z]+", t) if w in WORD
    ]


SPACE = "room|chamber|hall|kitchen|store|compartment|division|apartment|passage|corridor|vestibule|stable|cell|shop|magazine"
MANY = "rooms|chambers|halls|kitchens|stores|storerooms|compartments|divisions|apartments|passages|corridors|vestibules|stables|cells|shops|workshops|magazines"
DR = r"(?:north|south)?-?(?:east|west)?(?:ern)?(?:wards?)?"


def direction(q):
    """מיקום לפי הציטוט עצמו, ולא לפי המודל. כיוון של פתח, של קיר או של חזית הוא לא מיקום של החלל."""
    q = re.sub(
        r"\b(?:fac(?:es|ing)|open(?:s|ing|ed)?|enter(?:ed|ing)|look(?:s|ing)|project(?:s|ing)|protrud(?:es|ing))\s+(?:only\s+)?(?:to|on|onto|from|in|at|out|toward|towards|beyond)?\s*(?:the\s+)?(?=[nsew])"
        + DR
        + r"\b",
        " ",
        q,
    )
    q = re.sub(r"\b(?=[nsew])" + DR + r"\s+(?:walls?|doors?|doorways?|entrances?|fa[cç]ades?|windows?|ends?)\b", " ", q)
    m = re.search(r"in the ([a-z-]+(?: ?(?:part|side|corner|wing))?) of the (?:building|house|structure|complex)", q)
    q = m[1] if m else q  # "in the northeast of the building" קודם ל"צפונית לחצר"
    k = re.findall(r"\b(north|south)?-?(east|west)?(?:ern)?\b", q)
    d = [a[:1] + b[:1] for a, b in k if a or b]
    return d[0].upper() if len(set(d)) == 1 else "center" if not d and re.search(r"\bcent(er|re|ral)", q) else ""


OPP = dict(N="S", S="N", E="W", W="E", NE="SW", SW="NE", NW="SE", SE="NW")


def beside(q):
    """'the house occupies the east side of a court': הבית ליד החצר, והחצר מחוץ לו, ממערב. מחזיר את הצד שבו
    החצר, או ''."""
    m = re.search(
        r"\b(?:occup(?:ies|ied|ying)|stands?|lies|on|at|along)\s+(?:on\s+|at\s+)?the\s+("
        + DR
        + r")\s+side\s+of\s+(?:a|the|its|this|an)\s+(?:[a-z,-]+\s+){0,3}(?:court|courtyard)\b",
        q,
    )
    d = direction("in the " + m[1]) if m and m[1] else ""
    return OPP.get(d, "") if not re.search(r"\brooms?\b|\bchambers?\b|\bhall\b", q) else ""


def yard(U):
    """הצד שבו החצר, כשהדו"ח מזכיר חצר רק מחוץ לבית. אחרת ''."""
    C = [f.get("outside") or "" for f in U if f["kind"] == "court"]
    return C[0] if C and all(C) else ""


def spoken(q):
    """מה שנאמר על חדר במילים: כמה כאלה, ואיזה גודל. 'three small rooms' -> (3, 'small')."""
    m = re.search(r"\b(" + "|".join(WORD) + r"|\d+)\s+(?:[a-z,-]+\s+){0,3}(?:" + MANY + r")\b", q)
    n = (WORD.get(m[1]) if m[1] in WORD else int(m[1])) if m else 1
    w = (
        "narrow"
        if re.search(r"\bnarrow\b|\bcorridor|\belongated\b|\bpassage(?:way)?s?\b", q)
        else "large"
        if re.search(r"\b(?:large|big|spacious|main|great)\b", q)
        else "small"
        if re.search(r"\b(?:small|tiny|little|vestibules?)\b", q)
        else ""
    )
    return (n if 1 <= n <= 8 else 1), w


def centimetres(c):
    return [
        v
        for m in re.finditer(r"((?:\d+(?:\.\d+)?\s*(?:x|×|by|-|,|and)\s*)*\d+(?:\.\d+)?)\s*(?:cm|centimet\w*)\b", c)
        for v in nums(m[1])
    ]


REST = r"(?:\b(?:the|a|an) )?\b(largest|biggest|smallest|larger|smaller|widest|longest|others?|second|third|fourth|last|latter|former|(?:north|south)?-?(?:east|west)?ern(?:most)?|central|middle|one|each|both)(?: ones?| two| three)?(?: of (?:them|these|those|which))?(?=\s*(?:[(,;:]|\d|(?:was|were|is|are|had|has|with|about|approximately|ca|measur\w+)\b))"


def meant(c, text):
    """'שלושה חדרים, והגדול שבהם (6.0 × 3.5 מ')': הציטוט לא אומר שזה חדר, אבל תחילת המשפט או המשפט שלפניו כן.
    מחזיר את המשפט כולו, או None. כשיש בדרך עוד שם ברבים (בורות, קירות) לא ידוע על מה מדובר."""
    m = re.search(REST, c)
    S = sentences(text)
    i = next((i for i, s in enumerate(S) if c in norm(s)), None) if m else None
    if i is None:
        return None
    s = norm(S[i])
    head = s[: s.index(c) + m.start()]
    head = head if re.search("[a-z]{4}", head) or not i else norm(S[i - 1])
    k = list(re.finditer(rf"\b(?:{MANY})\b", head))
    return (
        S[i].strip()
        if k
        and not re.search(
            r"\b(?!(?:was|is|its|has|this|thus|as|across|various|previous|less|loess|glass|grass)\b)[a-z]+s\b",
            head[k[-1].end() :],
        )
        else None
    )


def verified(d, text, src):
    """רק מה שאפשר להוכיח מהטקסט. מחזיר עובדות [{kind, v, loc, quote, src}] ומספר הפסולות."""
    T = norm(text)
    out, bad = [], 0

    def take(kind, q, vals, need=None, **k):
        nonlocal bad
        c = norm(q or "").strip(" .")
        if not c:
            return
        v = [float(x) for x in vals if x]
        small = centimetres(c) if kind in ("size", "court", "room", "apse", "wall_width") else []
        v = [x / 100 if x in small else x for x in v]
        there = (
            len(c) > 3 and c in T and all(any(abs(x - h) < 1e-6 for h in nums(c) + [n / 100 for n in small]) for x in v)
        )
        ok = there and (need is None or re.search(need, c))  # 'עובי 90 ס"מ' הוא 0.9 מ', גם אם המודל כתב 90
        if there and not ok and kind == "room" and v and (w := meant(c, text)):
            ok, q = True, w
        if ok:
            out.append(dict(kind=kind, v=sorted(v, reverse=True) if len(v) == 2 else v, quote=q.strip(), src=src, **k))
        else:
            bad += 1

    b = d["building"]
    take("size", b["quote"], (b["length_m"], b["width_m"]), extent=b["extent"]) if b["length_m"] and b[
        "width_m"
    ] else None
    if d["room_count"]["value"]:
        take("rooms", d["room_count"]["quote"], (d["room_count"]["value"],), "room|chamber|space")
    for k, need in (("courts", "court|atrium"), ("rooms", SPACE)):
        for q in d[k]:
            take(k[:-1], q["quote"], (q["length_m"], q["width_m"]), need, loc=direction(norm(q["quote"])))
    if d["columns"]["quote"]:
        take("columns", d["columns"]["quote"], (d["columns"]["count"],), "column|pillar|colonnade")
    if d["apse"]["quote"]:
        take("apse", d["apse"]["quote"], (d["apse"]["diameter_m"],), "aps")
    for q in d["features"]:
        take(
            "feature", q["quote"], (), WORDS.get(q["kind"]), name=q["kind"], where=q["where"]
        )  # 'גג שטוח' אינו רעפים: חייבת להופיע המילה עצמה
    for q in d["periods"]:
        take("period", q["quote"], (), name=q["name"])
    if d["wall_width"]["value_m"]:
        take("wall_width", d["wall_width"]["quote"], (d["wall_width"]["value_m"],))
    return out, bad


WORDS = dict(
    cistern="cistern",
    winepress="wine ?press",
    oil_press="oil ?press|olive press",
    oven="tabun|\\boven",
    stable="\\bstables?\\b|manger",
    upper_story="upper (?:story|storey|stories|storeys|floor|rooms|part of the house)|second (?:story|storey)|two (?:stories|storeys)|two-stor",
    stairs="stair",
    roof_tiles="roof tiles",
    mosaic="mosaic",
    pool="\\bpools?\\b|reservoir",
    tower="\\btower",
)
# קיצורים שהנקודה אחריהם לא מסיימת משפט: "The church of St. Anne" נחתך באמצע
SHORT = "".join(rf"(?<!\b{w}\.)" for w in "St Sts Mt Dr Fr Fig fig Figs figs No Nos Vol vol cf ca".split())


def sentences(text):
    return re.split(rf"(?<=[a-z)]\.){SHORT}\s+(?=[A-Z])", re.sub(r"\s+", " ", text))


STONE = dict(
    limestone=r"\blimestone|\bnari\b",
    basalt=r"\bbasalt\w*",
    kurkar=r"\bkurkar|\bsandstone",
    chalk=r"\bchalk\b",
    mudbrick=r"\bmud-? ?bricks?",
    granite=r"\bgranite",
)


def stone(text, src):
    """ממה נבנו הקירות: החומר שהכי הרבה משפטים אומרים שבנו ממנו. סלע, רצפות וכלים (קערת בזלת, סלע קירטון) לא
    נספרים. הציטוט הוא המשפט הראשון."""
    hit, wall = {}, r"\b(?:walls?|foundations?|superstructure|buil[td]\w*|constructed|masonry)\b"
    for s in sentences(text):
        for k, w in STONE.items():
            m = rf"(?:{w})(?! \w*\s?(?:bedrock|rock|floor|layer|hill|bowl|vessel|grind|mill|mortar|pestle|weight|tool|implement|object|fragment|lid|column|capital|pav|surface))"
            if re.search(
                rf"{wall}[^.;]{{0,80}}{m}|{m}[^.;]{{0,40}}(?:{wall}|\bashlars?\b|\bfield ?stones?\b|\bblocks?\b|\bboulders?\b)",
                s.lower(),
            ):
                hit.setdefault(k, []).append(s.strip())
    return [
        dict(kind="material", v=[], quote=q[0], src=src, name=k, n=len(q), by="word")
        for k, q in sorted(hit.items(), key=lambda t: -len(t[1]))[:1]
    ]


USE = dict(
    church=r"church|basilica|chapel",
    synagogue="synagogue",
    monastery="monastery",
    mosque="mosque",
    fort="fort|fortress|fortlet|caravanserai",
    bath="bath-?house|baths",
    villa="villa",
    farm="farm-?(?:house|stead)|farm",
    house="house|dwelling|residence|residential (?:building|structure|unit|complex)",
)
# מבני ציבור. המילים האלה מופיעות גם בדו"ח על בית, ולכן הם נקבעים רק כשאין סוג אחר, והמשפט הראשון או השני מדבר
# עליהם (purpose)
CIVIC = dict(gate=r"gates?|gateways?", street=r"cardo|decumanus|streets?")
CORE = dict(
    gate=r"\b(?:the|this|a) (?:[a-z]+ ){0,3}(?:gate|gateway) (?:is|was|has|had|consist\w*|comprise\w*)\b|\bis an? (?:[a-z]+ ){0,3}(?:gate|gateway)\b",
    street=r"\b(?:the|this|a) (?:[a-z]+ ){0,3}(?:street|cardo) (?:is|was|has|had|runs?|ran)\b",
)
HALLS = ("church", "synagogue")  # מבנים שיש להם אולם גבוה עם גג משלו
AWAY = r"\b(?:\d+(?:\.\d+)? ?(?:km|kilomet\w+)|nearby|neighbou?ring|adjacent|vicinity|similar|parallels?|compared?|comparable|elsewhere|other sites|unlike)\b"


def purpose(text, src):
    """מה היה המבנה: סוג המבנה שהכי הרבה משפטים מזכירים. משפט שמדבר על אתר אחר (מרחק, השוואה) או ששולל לא
    נספר. אזכור יחיד מספיק רק כשהוא במשפט הראשון. הציטוט הוא המשפט הראשון שמזכיר אותו."""
    hit, S = {}, sentences(text)
    for i, s in enumerate(S):
        q = s.lower()
        if re.search(AWAY, q) or re.search(r"\b(?:no|not|without)\b", q):
            continue
        for k, w in USE.items():
            if re.search(rf"\b(?:{w})s?\b", q):
                hit.setdefault(k, []).append((i, s.strip()))
    if "house" in hit and len(hit) > 1 and any(len(v) >= 2 for k, v in hit.items() if k != "house"):
        del hit["house"]  # בכנסייה או בחווה מתוארים גם בתים. שם המבנה עצמו קודם
    q = [(k, v) for k, v in hit.items() if len(v) >= 2 or v[0][0] == 0]
    if not q:
        for k, w in CIVIC.items():
            v = [
                (i, s.strip())
                for i, s in enumerate(S)
                if re.search(rf"\b(?:{w})\b", s.lower()) and not re.search(AWAY + r"|\b(?:no|not|without)\b", s.lower())
            ]
            if len(v) >= 2 and v[0][0] <= 1 and any(re.search(CORE[k], s.lower()) for _, s in v):
                q.append((k, v))
    return [
        dict(kind="use", v=[], quote=v[0][1], src=src, name=k, n=len(v), by="word")
        for k, v in sorted(q, key=lambda t: -len(t[1]))[:1]
    ]


OLD = r"(?:(?:ancient|old|walled|upper|lower|roman|byzantine|crusader|medieval|mamluk|early islamic) )"
# מילים שמדברות על עיר עתיקה
INNER = rf"\b(?:within|inside|in) (?:the )?{OLD}+(?:city|town)\b(?! (?:gate|wall\b))|\b(?:within|inside) the (?:city |town )?walls\b|\binsulae?\b"
# יכולות לדבר גם על העיר של היום
TOWN = rf"\b(?:within|inside|in) the (?:city|town)\b(?! (?:gate|wall|council|hall))|\b(?:heart|cent(?:er|re)|middle|(?:north|south|east|west)\w* (?:part|side|quarter|sector|edge)) of the {OLD}*(?:city|town)\b|\b(?:city|town) (?:quarter|blocks?)\b|\b(?:residential|domestic) quarter\b"
# משפט על החפירה עצמה, שמספר איפה היא היום
DUG = r"\b(?:excavat\w*|survey\w*|probes?|trenche?s?|inspect\w*|conducted|carried out|undertaken|performed|construction|development|map ref\w*|neighbou?rhood)\b"


def inner(text, src):
    """האם האתר עמד בתוך עיר, לפי מילים מפורשות. משפט על מקום אחר, על העיר של היום או עם שלילה לא נחשב. משפט
    על החפירה עצמה נחשב רק כשכתוב בו שהעיר עתיקה. בלי משפט כזה אין הנחה, והסביבה נשארת שדות."""
    ok = lambda q: (
        (re.search(INNER, q) or re.search(TOWN, q) and not re.search(DUG, q))
        and not re.search(AWAY + r"|\b(?:no|not|without|outside|modern|present-day|today|current)\b", q)
    )
    s = next((s for s in sentences(text) if ok(s.lower())), None)
    return [dict(kind="setting", v=[], quote=s.strip(), src=src, name="city", by="word")] if s else []


TOP = dict(
    gable=r"\b(?:gabled?|pitched|double-pitched|sloping|tiled) (?:\w+ )?roofs?\b|\broof tiles\b|\bpeaked roof",
    flat=r"\bflat (?:\w+ )?roofs?\b|\broof (?:was|is) (?:probably )?flat\b|\broofed (?:over )?with (?:\w+ ){0,3}slabs\b|\broofing slabs\b|\bslab roof",
)
VAULT = dict(
    vault=r"\b(?:cross|groin(?:ed)?|rib(?:bed)?|barrel)[ -]vault(?:s|ed|ing)?\b(?! (?:cistern|cellar|crypt|tomb|shaft|room|chamber))|\bvaulted (?:roofs?|ceilings?|nave|aisles?|bays?)\b"
)  # קמרונות אבן מעל האולם. רק בכנסייה ובבית כנסת: בבית קמרון הוא של חדר אחד או של בור מים


def cover(text, src, hall=False):
    """איזה גג היה, לפי מה שכתוב: דו-שיפועי (גם לפי רעפים שנמצאו) או שטוח, ובאולם (hall) גם קמרונות אבן.
    כשכתובים שניים לא נקבע דבר, כי לא ידוע איזה חלק קורה באיזה גג."""
    hit = {
        k: s.strip()
        for s in reversed(sentences(text))
        for k, w in (TOP | (VAULT if hall else {})).items()
        if re.search(w, s.lower()) and not re.search(r"\b(?:no|not|without|absence|lacks?)\b", s.lower())
    }
    return (
        [dict(kind="roof", v=[], quote=q, src=src, name=k, by="word") for k, q in hit.items()] if len(hit) == 1 else []
    )


def dome(text, src):
    """כיפה שהדו"ח מזכיר. חצי כיפה מעל אפסיס, וכיפת הסלע, הן לא כיפה של המבנה."""
    s = next(
        (
            s
            for s in sentences(text)
            if re.search(r"(?<!half[ -])(?<!semi[ -])(?<!semi)\bdomes?\b(?! of the (?:rock|apse|ascension))", s.lower())
            and not re.search(r"\b(?:no|not|without|absence|lacks?)\b|" + AWAY, s.lower())
        ),
        None,
    )
    return [dict(kind="dome", v=[], quote=s.strip(), src=src, by="word")] if s else []


LEAD = r"\b(?:roof(?:s|ing)?|domes?|cupola)\b[^.;]{0,60}\b(?:covered|sheathed|clad|plated|made)\b[^.;]{0,25}\blead\b|\b(?:covered|sheathed|clad|roofed) (?:with|in) (?:[a-z]+ ){0,3}lead\b|\b(?:lead|leaden) (?:sheets?|plates?|roofs?|roofing)\b|\broofs? of lead\b"


def lead(text, src):
    """האם הדו"ח אומר שהגג של האולם היה מכוסה בעופרת."""
    s = next(
        (
            s
            for s in sentences(text)
            if re.search(LEAD, s.lower()) and not re.search(r"\b(?:no|not|without|absence|lacks?)\b|" + AWAY, s.lower())
        ),
        None,
    )
    return [dict(kind="cover", v=[], quote=s.strip(), src=src, name="lead", by="word")] if s else []


def eye(text, src):
    """האם הדו"ח אומר שבראש הגג או הכיפה היה פתח עגול לשמיים."""
    s = next(
        (
            s
            for s in sentences(text)
            if re.search(
                r"\boculus\b|\b(?:roof|dome|cupola)\b[^.;]{0,90}\b(?:round|circular) (?:opening|hole)\b|\b(?:round|circular) (?:opening|hole)\b[^.;]{0,40}\b(?:roof|dome|cupola)\b",
                s.lower(),
            )
            and not re.search(r"\b(?:no|not|without|absence|lacks?)\b|" + AWAY, s.lower())
        ),
        None,
    )
    return [dict(kind="eye", v=[], quote=s.strip(), src=src, by="word")] if s else []


PAVED = r"\b(?:streets?|roads?|square|plaza)\b[^.;]{0,60}\bpaved\b|\bpaved (?:[a-z]+ ){0,2}(?:streets?|roads?|square|plaza)\b"


def paving(text, src):
    """האם הדו"ח אומר שהרחוב או הכיכר היו מרוצפים באבן. חלוקים, לבנים ועפר כבוש הם לא לוחות אבן."""
    s = next(
        (
            s
            for s in sentences(text)
            if re.search(PAVED, s.lower())
            and not re.search(
                r"\b(?:no|not|without|absence|lacks?|mosaics?|pebbles?|cobble\w*|gravel|earth|bricks?)\b|" + AWAY,
                s.lower(),
            )
        ),
        None,
    )
    return [dict(kind="paving", v=[], quote=s.strip(), src=src, by="word")] if s else []


def tall(text, src):
    """הגבהים שהדו"ח נותן לשער, לקשתות ולמגדלים שלו: v=[גובה], ובקשת שכתוב גם הרוחב שלה [רוחב, גובה]. כל חלק
    של משפט נקרא לבד, כי 'המגדל המזרחי שרד לגובה 12 מ', המערבי 11 מ' הם שני גבהים."""
    n, out = r"(?:about |ca\.? |some )?(\d+(?:\.\d+)?) ?m(?:et\w+)?", []
    for s in sentences(text):
        if re.search(r"\b(?:no|not|without)\b|" + AWAY, s.lower()):
            continue
        for q in re.split(r"[,;] |\band (?=the\b)|\bwhile\b", norm(s)):
            h = re.search(rf"{n} (?:high|tall|in height)\b|\bheight of {n}\b|\b(?:stands?|stood|rises?) {n}\b", q)
            k = re.search(r"\b(?:(towers?)|(arch|arches|archway|passage|passages)|(gate|gateway))\b", q)
            w = re.search(rf"{n} wide\b|\bwidth of {n}\b", q)
            if h and k:
                name = ("tower", "arch", "gate")[k.lastindex - 1]
                out.append(
                    dict(
                        kind="height",
                        v=[
                            *([float(next(v for v in w.groups() if v))] if w and name == "arch" else []),
                            float(next(v for v in h.groups() if v)),
                        ],
                        quote=s.strip(),
                        src=src,
                        name=name,
                        by="word",
                    )
                )
    return out


SQUARE = r"\b(?:paved|public|town|city) square\b|\b(?:a|the) (?:[a-z]+ ){0,2}square, paved\b|\bplaza\b"


def square(q):
    """כיכר מרוצפת שהמשפט מתאר ליד שער או רחוב: dict(side=הצד או None, size=(אורך, רוחב) או None, column=האם
    עמד בה עמוד). side הוא None גם כשכתוב רק 'לפני השער', ואז היא בצד שהחזית פונה אליו. None כשאין כיכר."""
    q = norm(q)
    m = re.search(SQUARE, q)
    if not m or re.search(r"\b(?:no|not|without)\b", q):
        return None
    n = r"(\d+(?:\.\d+)?)"
    d = re.search(rf"\b({TO}) of (?:the |this )?(?:[a-z]+ ){{0,2}}?(?:gate|gateway|arch|street)\b", q)
    v = re.search(rf"{n} ?(?:m ?)?(?:x|×|by) ?{n} ?m", q[m.start() :])
    return dict(
        side=d and d[1].replace("-", ""),
        size=v and (float(v[1]), float(v[2])),
        column=bool(
            re.search(
                r"\bcolumn\b[^.;]{0,40}\b(?:middle|cent(?:er|re))\b|\b(?:middle|cent(?:er|re))\b[^.;]{0,30}\bcolumn\b",
                q,
            )
        ),
    )


YARD = r"(?:court|courtyard|atrium)\b"
RING = rf"\b(?:around|surrounding|enclosing)\s+(?:(?:an?|the|its|one)\s+)?(?:[a-z-]+\s+){{0,2}}{YARD}|\b(?:central|inner|internal)\s+(?:[a-z-]+\s+)?{YARD}|\b{YARD}[^.;]{{0,40}}\bsurrounded\s+(?:on\s+[a-z ]+\s+)?by\b"


def around(text, F, src):
    """'חמישה חדרים סביב חצר': מודל השפה מדלג לפעמים על החצר או על מספר החדרים. רק ניסוחים שאומרים בבירור
    שהחצר היא של המבנה, כי חצר מוזכרת גם אצל השכנים."""
    out, have, w = [], {f["kind"] for f in F}, "|".join(WORD)
    rooms = rf"({w}|\d+)\s+(?:[a-z-]+\s+){{0,2}}(?:rooms|chambers)\b"
    for s in sentences(text):
        q = norm(s)
        if re.search(AWAY, q) or re.search(r"\b(?:no|not|without|absence|lacks?)\b", q):
            continue
        if "court" not in have and re.search(RING, q):
            have.add("court")
            out.append(dict(kind="court", v=[], quote=s.strip(), src=src, by="word"))
        m = re.search(
            rf"\b{rooms}\s+(?:[a-z]+\s+){{0,2}}(?:around|surrounding)\b|\bsurrounded\s+(?:on\s+[a-z ]+\s+)?by\s+{rooms}",
            q,
        )
        n = m and (m[1] or m[2])
        n = n and (WORD[n] if n in WORD else int(n))
        if n and "rooms" not in have and 2 <= n <= 40:
            have.add("rooms")
            out.append(dict(kind="rooms", v=[float(n)], quote=s.strip(), src=src, by="word"))
    return out


TO = r"(?:north|south)-?(?:east|west)|north|south|east|west"
YARDS = "court|courtyard|atrium"
WHOLE = "it|building|church|basilica|chapel|synagogue|monastery|mosque|house|villa|farm|farmhouse|fort|fortress|bath|bathhouse|structure|complex"
BESIDE = re.compile(
    rf"(?:(\d+(?:\.\d+)?) ?m(?:et\w+)? )?(?:to the )?\b({TO})(?: and ({TO}))? of (?:the |its |this )?(?:[a-z]+ ){{0,2}}?({WHOLE}|{YARDS})\b"
)


def pools(q):
    """הבריכות שהמשפט מתאר, כשלכל אחת כתובים גם הצד וגם המידות: [dict(side='north', size=(אורך, רוחב),
    far=המרחק במטרים או None, court=האם הצד הוא של החצר ולא של המבנה כולו)]. אחרת [], כי אין לדעת איפה הבריכה
    או כמה היא גדולה.
    המידות צמודות למילה בריכה: 'a court, 17 x 19 m, above the pools' הן המידות של החצר. כמה בריכות במשפט אחד:
    הצדדים והמידות לפי הסדר, ומידות אחת לכולן רק כשכתוב each. בריכה של גת או של בית בד היא לא בריכת מים."""
    q = norm(q)
    n = r"(\d+(?:\.\d+)?)"
    size = rf"(?:{n} ?(?:m ?)?(?:x|×|by) ?{n}(?= ?m)|{n} ?m long and {n} ?m wide)"
    name = WORDS["pool"]
    if not re.search(name, q) or re.search(
        r"\b(?:wine|oil|tread|press|collect|settling)|\b(?:no|not|without|absence|lacks?)\b", q
    ):
        return []
    P = [
        dict(
            side=side.replace("-", ""),
            far=float(m[1]) if m[1] else None,
            court=bool(re.fullmatch(YARDS, m[4]))
            or m[4] == "it"
            and bool(re.search(rf"\b(?:{YARDS})\b", q[: m.start()])),
        )
        for m in BESIDE.finditer(q)
        for side in (m[2], m[3])
        if side
    ]
    D = []
    for part in re.split(rf"(?={name})", q)[1:]:
        m = re.search(size, part[:90])
        if m and not re.search(rf"\b(?:{WHOLE}|{YARDS}|{SPACE}|{MANY}|walls?|towers?)\b", part[: m.start()]):
            D.append(m)
    D = [
        tuple(sorted((float(v) for v in m.groups() if v), reverse=True))
        for m in D or re.finditer(rf"{size} ?m(?: [a-z-]+){{0,3}}? (?:{name})", q)
    ]
    D = D * len(P) if len(D) == 1 and re.search(r"\beach\b", q) else D
    return [dict(p, size=d) for p, d in zip(P, D)] if len(P) == len(D) else []


def missed(text, F, src):
    """מתקן שמופיע במילה מפורשת והמודל דילג עליו. משפט עם שלילה לא נכנס. הציטוט הוא המשפט כולו. בריכה נכנסת גם
    כשהמודל ציטט אותה במשפט שלא אומר איפה היא וכמה היא גדולה, ויש משפט אחר שכן."""
    where = [s for s in sentences(text) if pools(s)]
    have = {f["name"] for f in F if f["kind"] == "feature" and (f["name"] != "pool" or not where or pools(f["quote"]))}
    out = []
    for s in where + sentences(text):
        for k, w in WORDS.items():
            if (
                k not in have
                and re.search(w, s.lower())
                and not re.search(r"\b(?:no|not|without|absence|lacks?)\b", s.lower())
            ):
                have.add(k)
                out.append(dict(kind="feature", v=[], quote=s.strip(), src=src, name=k, where="", by="word"))
    use = purpose(text, src)
    name = use[0]["name"] if use else None
    hall = name in HALLS
    more = (
        dome(text, src) + lead(text, src) + eye(text, src)
        if hall
        else tall(text, src)
        + paving(text, src)
        + [
            dict(kind="feature", v=[], quote=s.strip(), src=src, name="square", where="", by="word")
            for s in sentences(text)
            if square(s)
        ][:1]
        if name in CIVIC
        else []
    )
    return out + stone(text, src) + use + inner(text, src) + cover(text, src, hall) + more


# טוקנים לטקסט, לפי weight. החלון הוא 8,192, וחלק ממנו להנחיה ולתשובה. מה שלא נכנס נחתך בלי הודעה. עד הגודל
# הזה נבדק שכל העובדות נמצאות (results/long/criteria.md)
WINDOW = 5100


def weight(text):
    """כמה מקום הטקסט תופס בחלון, הערכה מלמעלה. כל ספרה וכל סימן הם טוקן, ולכן טבלה של ממצאים תופסת פי ארבעה
    מטקסט רגיל באותו אורך."""
    return round(1.25 * len(re.findall(r"[^\W\d_]+", text)) + len(re.findall(r"[^\w ]|\d|_", text)))


def join(x, y):
    """תשובות על שני חלקים של אותו דו"ח. רשימות מצטרפות. ממה שיש ממנו רק אחד נלקח הראשון שיש לו ציטוט, ומידות
    של המבנה כולו קודמות למידות של חלק ממנו."""
    one = lambda a, b: (
        b
        if not a.get("quote") or a.get("extent", "full") != "full" and b.get("quote") and b.get("extent") == "full"
        else a
    )
    return {k: x[k] + y[k] if isinstance(x[k], list) else one(x[k], y[k]) for k in x}


def stuck(s, n=6):
    """המודל חוזר על עצמו: סוף התשובה s הוא אותה רשומה, או אותן שתיים עד ארבע רשומות, n פעמים ברצף. או תו או
    מילה שחוזרים בלי סוף."""
    E = re.findall(r"\{[^{}]*\}", s[-9000:])
    return any(len(E) >= p * n and E[-p * n :] == E[-p:] * n for p in range(1, 5)) or any(
        s.endswith(s[-p:] * max(8, 60 // p)) for p in range(1, 40) if len(s) > 400
    )


def ask(text, model, chat):
    """תשובת המודל. דו"ח ארוך נקרא בחלקים. לפעמים המודל חוזר על עצמו עד שהתשובה נקטעת וה-JSON שבור. אז שואלים
    שוב עם מעט אקראיות (temperature), ואם גם זה לא עוזר, מחלקים. החיתוך תמיד בסוף משפט, הקרוב ביותר לאמצע."""
    cut = [m.end() for m in re.finditer(r"\n|[.;] ", text) if 100 < m.end() < len(text) - 100]
    if weight(text) <= WINDOW or not cut:
        for k in range(3):
            try:
                return json.loads(
                    chat(
                        model,
                        [dict(role="system", content=PROMPT), dict(role="user", content=text)],
                        SCHEMA,
                        8192,
                        1800,
                        4000,
                        stop=stuck,
                        **(dict(temperature=0.3, seed=k) if k else {}),
                    )["message"]["content"]
                )
            except json.JSONDecodeError:
                if k == 2 and not cut:
                    raise
    i = min(cut, key=lambda c: abs(c - len(text) // 2))
    return join(ask(text[:i], model, chat), ask(text[i:], model, chat))


def read(text, src, model="gemma4:26b"):
    from extract_layout_local import chat

    raw = ask(text, model, chat)
    F, bad = verified(raw, text, src)
    return F + skipped(text, F, src), bad, raw


def skipped(text, F, src):
    """כל מה שהחוקים מוסיפים לעובדות F שמודל השפה החזיר."""
    return around(text, F, src) + missed(text, F, src)


def told(f):
    """מה שנגזר מהציטוט בחוקים ולא ממודל השפה: מיקום, כמה חדרים, גודל במילים, וחצר שמחוץ למבנה."""
    if f["kind"] not in ("court", "room"):
        return f
    q = norm(f["quote"])
    m = re.search(REST, q) if f["kind"] == "room" and f["v"] and re.search(rf"\b(?:{MANY})\b", q) else None
    q = q[m.start() :] if m and m[1] not in ("each", "both") else q  # המידות של הגדול שבהם הן לא של כולם
    o = beside(q) if f["kind"] == "court" else ""
    n, w = spoken(q)
    q = (
        (re.search(rf"\bcentral\s+(?:[a-z-]+\s+)?{YARD}", q) or [""])[0]
        if f["kind"] == "court" and f.get("by") == "word"
        else q
    )  # הכיוון במשפט שלם הוא לא בהכרח של החצר
    return dict(f, loc="" if o else direction(q), **(dict(n=n, word=w) if f["kind"] == "room" else dict(outside=o)))


def merge(F):
    """F: רשימת עובדות מכל הדו"חות לפי סדר הזמן. מחזיר רשימה מאוחדת וסתירות."""
    F = [told(f) for f in F]
    out, clash = [], []
    one = lambda k: [f for f in F if f["kind"] == k]
    for k in ("size", "rooms", "columns", "apse", "wall_width"):
        q = one(k)
        if k == "size":
            q = [f for f in q if f["extent"] == "full"] or [
                f for f in q if f["extent"] == "unclear"
            ]  # חלק שנחשף הוא לא גודל המבנה
        if q:
            out.append(q[-1])
            [clash.append((k, f["v"], q[-1]["v"], f["src"], q[-1]["src"])) for f in q[:-1] if f["v"] != q[-1]["v"]]
    for k in ("court", "room"):
        kept = []
        for f in one(k):  # אותו חלל בשני דו"חות: אותן מידות ומיקום שלא סותר
            same = next(
                (
                    g
                    for g in kept
                    if g["src"] != f["src"]
                    and (g["v"] == f["v"] or not f["v"] or not g["v"])
                    and (g["loc"] == f["loc"] or not g["loc"] or not f["loc"])
                    and (k == "court" or g["v"])
                ),
                None,
            )
            if same:
                same["v"] = same["v"] or f["v"]
                same["loc"] = same["loc"] or f["loc"]
            elif not (k == "room" and not f["v"] and not f["loc"] and not f["word"] and not f.get("whole")):
                kept.append(dict(f))
        out += kept
    seen = set()
    for f in one("feature") + one("period"):
        n = (f["kind"], re.sub(r" period|\(.*?\)", "", f["name"].lower()).strip())
        if n not in seen:
            seen.add(n)
            out.append(f)
        elif n == ("feature", "pool") and pools(f["quote"]):
            out = [f if g["kind"] == "feature" and g["name"] == "pool" and not pools(g["quote"]) else g for g in out]
    for k in ("material", "use"):
        q = one(k)
        n = {f["name"]: sum(g["n"] for g in q if g["name"] == f["name"]) for f in q}
        out += sorted(q, key=lambda f: -n[f["name"]])[:1]
    out += (
        one("roof")[-1:] + one("dome")[:1] + one("cover")[:1] + one("paving")[:1] + one("eye")[:1] + one("setting")[:1]
    )
    out += [
        f
        for i, f in enumerate(one("height"))
        if (f["name"], f["v"]) not in [(g["name"], g["v"]) for g in one("height")[:i]]
    ]
    return out, clash


XY = dict(N=(0, -1), S=(0, 1), E=(1, 0), W=(-1, 0), NE=(1, -1), NW=(-1, -1), SE=(1, 1), SW=(-1, 1), center=(0, 0))


def all_floors(U):
    """מספר חדרים בבניין עם קומה עליונה, בלי לומר שהוא של קומת הקרקע: לא חל על התוכנית."""
    q = [f for f in U if f["kind"] == "rooms"]
    return (
        bool(q)
        and any(f["kind"] == "feature" and f["name"] == "upper_story" for f in U)
        and not re.search(r"ground|lower|first (?:floor|stor)", norm(q[0]["quote"]))
    )


def listed(U):
    """החדרים לפי סדר השורות במטריצה: קודם אלה עם מידות, מהגדול לקטן. 'שלושה חדרים קטנים' הם שלוש שורות."""
    q = [f for f in U if f["kind"] == "room" and (f["v"] or f.get("loc") or f.get("word"))]
    return [
        f
        for f in sorted(q, key=lambda f: -np.prod(f["v"]) if len(f["v"]) == 2 else 0)
        for _ in range(1 if f["v"] else f.get("n", 1))
    ][: M - RO]


# מידות אופייניות לחדר שתואר רק במילים: חציון בבתי שבטה שאינם במבחן, במטרים וביחס לשורש שטח המבנה
TYPICAL = dict(
    large=((8.5, 5.5), (0.458, 0.282)), small=((4.8, 3.5), (0.242, 0.178)), narrow=((8.2, 2.9), (0.407, 0.152))
)
TYPICAL[""] = ((5.4, 4.3), (0.288, 0.216))
TYPICAL["court"] = ((9.5, 7.2), (0.55, 0.413))


def guessed(U, F):
    """{שורה: (אורך, רוחב)} לחדרים ולחצר בלי מידות. הערכה בלבד: מוצגת ככזו, ולא נכנסת לעובדות."""
    a = float(F[0, 1] * F[0, 2]) ** 0.5
    k = {RO + j: f.get("word", "") for j, f in enumerate(listed(U)) if len(f["v"]) != 2}
    k = {2: "court", **k} if F[2, 0] and not F[2, 5] else k
    return {i: tuple(v * a for v in TYPICAL[w][1]) if a else TYPICAL[w][0] for i, w in k.items()}


def rows(U, estimate=None):
    """עובדות מאוחדות -> מטריצה (22, 8) למודל. estimate: הערכת גודל (אורך, רוחב) של המשתמש, רק אם הדו"ח לא אומר."""
    F = np.zeros((M, W), np.float32)
    g = lambda k: [f for f in U if f["kind"] == k]
    h = lambda v: max(0.5, round(v * 2) / 2)

    def put(i, kind, f, single=False):
        v = f["v"] if len(f["v"]) == (1 if single else 2) else []
        loc = XY.get(f.get("loc", ""))
        F[i] = [kind, h(v[0]) if v else 0, h(v[1]) if len(v) > 1 else 0, *(loc or (0, 0)), bool(v), loc is not None, 0]

    size = (
        g("size")[0]["v"]
        if g("size") and len(g("size")[0]["v"]) == 2
        else sorted(estimate, reverse=True)
        if estimate
        else None
    )
    if size:
        F[0] = [SIZE, h(size[0]), h(size[1]), 0, 0, 1, 0, 0]
    if g("rooms") and not all_floors(U):
        F[1] = [ROOMS, g("rooms")[0]["v"][0], 0, 0, 0, 1, 0, 0]
    if [f for f in g("court") if not f.get("outside")]:
        put(2, COURT, next(f for f in g("court") if not f.get("outside")))
    if g("apse"):
        put(AP, APSE, g("apse")[0], True)
    if g("columns"):
        f = g("columns")[0]
        F[CO] = [COLS, f["v"][0] if f["v"] else 0, 0, 0, 0, bool(f["v"]), 0, 0]
    for j, f in enumerate(listed(U)):
        put(RO + j, ROOM, f)
    return F

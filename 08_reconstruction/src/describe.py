"""מה משפט אחד מדו"ח אומר על חדר: תארים, מקום בבניין, מספר החדר, והיחס שלו לחדרים אחרים. בלי מודל שפה, רק לפי המילים.

"Room 3 is a small square room in the west of the building, south of Room 2" ->
labels {'3'}, adj {'small', 'square'}, places [('W', '')], rel [('S', {'label': '2'})]
"""

import re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import report as rp

BIG = {
    "large",
    "larger",
    "largest",
    "great",
    "big",
    "bigger",
    "biggest",
    "spacious",
    "main",
    "substantial",
    "sizeable",
    "sizable",
    "vast",
    "huge",
    "expansive",
    "extensive",
}
SMALL = {"small", "smaller", "smallest", "little", "tiny", "minute", "compact", "modest"}
LONG = {"long", "narrow", "elongated", "oblong", "corridor-like"}
MID = {"medium", "medium-sized", "mid-sized", "moderate", "moderately-sized", "moderately sized"}
ADJ = "|".join(sorted(BIG | SMALL | LONG | MID | {"arched", "square", "vaulted", "central"}, key=len, reverse=True))
FILL = r"rectangular|roughly|nearly|almost|approximately|fairly|rather|relatively|very|quite|notably|slightly|single|additional|other|another|second|third|fourth|more|distinct|simple|paved|plastered|trapezoidal|irregular|adjacent|adjoining|corner|interior|inner|outer|sized|shaped|aforementioned|previous|preceding|first|last|same|whole|entire|two|three|four|five|six|remaining"
KIND = r"rooms?|chambers?|halls?|apartments?|vestibules?|passages?|spaces?|corridors?|compartments?|cells?|kitchens?|store-?rooms?|units?"
BUILDING = r"(?:building|house|structure|complex|compound|edifice|ground[- ]plan|plan|dwelling|layout|church|block)"
PART = r"(?:parts?|side|corner|wing|portion|section|quadrant|half|area|edge|extremity|extreme|sector|zone|periphery|perimeter|reaches|range|row)"
EDGE = {"edge", "extremity", "extreme", "periphery", "perimeter", "end", "wall"}
DW = r"(?:central-)?((?:north|south)-?(?:east|west)|north|south|east|west)(?:er(?:n|ly))?(most)?(?:-central)?(?:wards?)?\b"
FAR = r"((?:(?:far|extreme|very|immediate|immediately|directly|just|due|slightly|somewhat|outer)[ -])*)"
MOD = rf"(?:(?:{ADJ}|{FILL}|{DW.replace('(most)', '(?:most)').replace(')?((?:north', ')?(?:(?:north')})(?:[ ,]+(?:and )?|-))"
NP = re.compile(rf"\b((?:{MOD})*)({KIND})\b")
LABEL = re.compile(
    r"\b([Rr]ooms?|[Cc]hambers?|[Hh]alls?|[Ss]paces?|[Uu]nits?|[Cc]ells?|[Ll]oc(?:us|i)|[Cc]orridors?) (?=(?:\d{1,4}|[A-Z]|[IVX]{1,4})\b(?! ?[×x.]\s?\d))|\b[Rr]ooms? \((?=\d{1,3}(?:(?:, | and |[-–])\d{1,3})*\))|\b(?=L\d{1,4}\b)"
)
ONE = r"(?:\d{1,4}|L\d{1,4}|[IVX]{1,4}|[A-Z])\b"
SIDES = ("N", "S", "E", "W", "NE", "NW", "SE", "SW")
DIR = lambda w: "".join(k for k, v in (("N", "north"), ("S", "south"), ("E", "east"), ("W", "west")) if v in w)
# "הקיר הצפוני" הוא לא מקום של חדר
AFTER = r"(?:walls?|doors?|doorways?|entrances?|entries|openings?|fa[cç]ades?|windows?|ends?|slope|bank|coast)\b"


def marked(s):
    """'Rooms 2 and L105' -> 'rooms #2# and #L105#'. האותיות הגדולות נחוצות כדי לזהות מספר של חדר, ולכן זה
    קורה לפני norm."""
    o, i = "", 0
    for m in LABEL.finditer(s):
        if m.start() < i:
            continue
        q = re.match(rf"{ONE}(?:(?:, | and |, and | or |[-–/])(?:[Rr]oom )?{ONE})*", s[m.end() :])
        if not q:
            continue
        w = re.sub(
            r"\b(\d{1,4})[-–](\d{1,4})\b",
            lambda k: (
                ", ".join(str(v) for v in range(int(k[1]), int(k[2]) + 1)) if 0 < int(k[2]) - int(k[1]) < 9 else k[0]
            ),
            q[0],
        )
        o += s[i : m.end()] + re.sub(ONE, lambda k: f"#{k[0]}#", w)
        i = m.end() + q.end()  # 'Rooms 3-5' הם שלושה חדרים
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"#[^#]*#|[^#]+", lambda k: k[0] if k[0][0] == "#" else rp.norm("|" + k[0] + "|")[1:-1], o + s[i:]),
    ).strip()


def words(a):
    return set(re.findall(rf"\b(?:{ADJ})\b", a))


def spots(a, corner=False):
    """מקומות שכתובים כתואר: 'the northeastern corner room' -> [('NE', 'corner')]."""
    return [
        (DIR(m[1]), "corner" if corner or "corner" in a and len(DIR(m[1])) == 2 else "most" if m[2] else "")
        for m in re.finditer(rf"\b{DW}", a)
    ]


def target(s):
    """מי כתוב בתחילת s, אחרי 'מצפון ל': (סוג, מה ידוע עליו, אורך). None: משהו שהוא לא חדר."""
    m = re.match(rf"(?:the |its )(?:{FAR}{DW} )?(?:end|{PART}|walls?) of (?=[a-z#])", s)
    if m and not re.match(rf"the (?:[a-z-]+ ){{0,2}}{BUILDING}\b", s[m.end() :]) and (x := target(s[m.end() :])):
        return x[0], x[1], x[2] + m.end()  # "לצד הצפוני של חדר 5"
    m = re.match(r"the first (?:room|space|chamber|one)\b", s)
    if m:
        return "first", {}, m.end()
    m = re.match(r"(?:it|them|the latter|the former)\b|(?:this|these|that|those)(?= *(?:[.,;)]|$|and\b|is\b|was\b))", s)
    if m:
        return "it", {}, m.end()
    m = re.match(
        rf"(?:the |a |an )?(?:{MOD})*(?:(?:{KIND}) )?(#\w+#(?:(?:, and |, | and | or |[-/])(?:(?:{KIND}) )?#\w+#)*)", s
    )
    if m:
        return "label", dict(labels=re.findall(r"#(\w+)#", m[1])), m.end()
    m = re.match(r"(?:the|this|a|an|its|that) (?:[a-z-]+ ){0,3}?(?:court|courtyard|atrium)\b", s)
    if m:
        return "court", {}, m.end()
    m = re.match(
        rf"the (?:(?:exact |very )?(?:center|centre|middle|core|heart)|central (?:{PART}|core|axis))\b(?: of the (?:[a-z-]+ )?{BUILDING})?|(?:the|this) (?:[a-z-]+ ){{0,2}}{BUILDING}\b",
        s,
    )
    if m:
        return "building", {}, m.end()
    m = re.match(
        rf"(the|this|that|these|those|a|an|its|two|three|several) ((?:{MOD})*)({KIND})\b(?:(?: (?:which|that) (?:is|was|lies|lay))?(?: (?:situated|located|positioned|lying|found|placed))? (?:in|at|on|to) the {FAR}{DW}(?: ({PART}))?(?: of the {BUILDING})?(?! of))?",
        s,
    )
    if m and not m[5] and (z := re.match(rf" to (?:its|the) {FAR}{DW}(?! of)", s[m.end() :])):
        return "some", {}, m.end() + z.end()  # 'the room to its north': אומר רק שיש שם חדר
    if m:
        a, p = (
            words(m[2]),
            spots(m[2])
            + (
                [
                    (
                        DIR(m[5]),
                        "corner"
                        if m[7] == "corner"
                        else "most"
                        if m[6] or re.search("far|extreme|very", m[4]) or m[7] in EDGE
                        else "",
                    )
                ]
                if m[5]
                else []
            ),
        )
        if m[3].endswith("s") or m[1] in ("two", "three", "several"):
            return "many", {}, m.end()
        if "central" in a:
            a, p = a - {"central"}, p + [("center", "")]
        return (
            (
                "it"
                if not a
                and not p
                and re.search("previous|preceding|aforementioned|last|same|described", m[0])
                or m[1] == "this"
                and not p
                else "room"
                if a or p
                else "some"
            ),
            dict(adj=a, places=p, labels=[]),
            m.end(),
        )
    m = re.match(r"the (?:previously|just|first|last|preceding|previous) (?:[a-z]+ )?(?:room|space|chamber|one)\b", s)
    return ("it", {}, m.end()) if m else None


SIDE = re.compile(
    rf"(?:\b(?:situated|located|positioned|lying|placed|set|found|lies|lay|stands?|and) )?(?:\b(?:to|on|at|in|toward|towards|along) )?(?:\b(?:the|its|their) )?\b{FAR}{DW}(?: (?:side|{PART}))?,? (?:of|from|to) (?=[a-z#])"
)
ITS = re.compile(
    rf"(?:^|(?<=[,;] )|\b(?:{KIND}) )(?:(?:situated|located|positioned|lying) )?(?:to|on|at|in) (?:its|their) {FAR}{DW}(?: {PART})?|\b(?:to|on) (?:its|their) {FAR}{DW}\b(?= (?:was|is|were|are|lay|lies)\b)"
)
TOUCH = re.compile(
    r"\b(?:next to|beside|adjacent to|adjoin(?:s|ing|ed)?|abut(?:s|ting)|connect(?:s|ed|ing) (?:to|with)|communicat\w+ with|behind|beyond|off|bordering|borders|(?:leads?|leading|led|opens?|opening|opened) (?:on|in)?to|(?:accessed|entered|reached|approached) (?:only )?(?:from|through|via)) "
)
BETWEEN = re.compile(r"\b(?:between|separat(?:es|ing|ed)) (?=[a-z#])")
AROUND = re.compile(
    r"\b(?:flanked|bordered|surrounded|enclosed|framed|bounded)\b[^.;]*|\bwith (?:[a-z-]+ ){1,4}(?:rooms|chambers|spaces)\b[^.;]*"
)
THAN = re.compile(
    r"\b(?:slightly |much |somewhat )?(?:larger|smaller|bigger|longer|wider|narrower|deeper|shorter) than [^.;,]*"
)
PLACE = re.compile(
    rf"(?P<verb>\b[a-z]+ )?\b(?P<prep>in|on|at|along|within|across|near|toward|towards|against|to|occup\w+|extend\w*|spann?\w*|dominat\w+|form\w*|fill\w*)(?: (?!the|its|in|on)[a-z]+)? (?:the |a )?{FAR}{DW}(?: (?P<part>{PART}|end|wall)\b)?(?P<of> of the (?:[a-z-]+ )?{BUILDING})?"
)
HOLDS = re.compile(
    rf"\bthe {FAR}{DW} (?:{PART}) of the (?:[a-z-]+ )?{BUILDING} (?:consist|compris|includ|contain|held|had|(?:was|is) (?:occupied|taken))\w*"
)
MIDDLE = re.compile(
    rf"\b(?:in|at|near|occup\w+|on) (?:the |a )?(?:very |exact |approximate |geometric )?(?:(?:center|centre|middle|heart)\b(?: of the (?:[a-z-]+ )?{BUILDING}\b| of the plan\b|(?! of\b))|central (?:{PART}|position|location|place)\b)|\bcentrally\b|\bcentral position\b"
)
DOOR = re.compile(
    rf"\b(?:doors?|doorways?|openings?|entrances?|thresholds?|passages?)\b(?: [^.;]{{0,40}}?)? (?:in|through|on) (?P<its>its|(?:the ))? ?{FAR}{DW} (?:wall|side)(?P<of> of (?=[a-z#]))?"
)
LED = re.compile(
    r"^[^.;]{0,60}?\b(?:led|leads|leading|open(?:s|ed|ing)?|connect(?:s|ed|ing)?|(?:gave|gives|giving|provided|provides) access|access)\b (?:from (?:it|there) )?(?:in|on)?to "
)


def doors(s, q):
    """'A doorway in the southern wall of Room 1 led to Room 2': חדר 2 צמוד לחדר 1, מדרום לו. מחזיר (המשפט בלי
    זה, היחסים). q: הציטוט של החדר שמתואר. כשמתואר חדר 1, זה רק נמחק."""
    m = DOOR.search(s)
    x = target(s[m.end() :]) if m and m["of"] else ("it", {}, 0) if m and (m["its"] or "").strip() == "its" else None
    k = m and x and LED.match(s[m.end() + x[2] :])
    if not k:
        return s, []
    b = m.end() + x[2] + k.end()
    c = marked(q)
    i = s.find(c.strip(" ."))
    y = re.match(rf"(?:(?:a|an|the|another) )?(?:{MOD})*(?:(?:{KIND})\b)? ?(?:\(?#\w+#)?", s[b:])
    if i < 0 or i + len(c.strip(" .")) > b:
        return s[b:], [(DIR(m[3]), x[:2]), ("", x[:2])]
    return s[: m.start()] + " " + s[b + (y.end() if y else 0) :], []


def parse(s, q=None):
    """המשפט כולו -> dict(labels, adj, places, rel, n). q: הציטוט, כשהוא רק חלק מהמשפט. places: [(צד, 'corner'
    | 'most' | '')]. rel: [(צד או '', מי, מה ידוע עליו)]. n=0: רבים בלי מספר."""
    s, led = doors(marked(s), q or s)
    s = AROUND.sub(" ", THAN.sub(" ", s))
    rel, places, centre = [], [], []

    def cut(a, b):
        nonlocal s
        s = s[:a] + " " + s[b:]

    i = 0
    while m := BETWEEN.search(s, i):  # "בין חדר 2 לחדר 3"
        i = m.end()
        x = target(s[i:])
        w = x and re.match(r",? and (?:(?:to|with|by) )?", s[i + x[2] :])
        y = target(s[i + x[2] + w.end() :]) if w else None
        if x and x[0] == "label" and len(x[1]["labels"]) > 1:
            q = [("label", dict(labels=[k])) for k in x[1]["labels"]]
            rel += [("between", *q)] if len(q) == 2 else [("", k) for k in q]
            cut(m.start(), i + x[2])
            i = m.start()
        elif y:
            rel.append(("between", x[:2], y[:2]))
            cut(m.start(), i + x[2] + w.end() + y[2])
            i = m.start()
        elif x:
            cut(m.start(), i + x[2])
            i = m.start()
    i = 0
    while m := SIDE.search(s, i):  # "מדרום לחדר 2"
        x = target(s[m.end() :])
        d = DIR(m[2])
        if x and x[0] == "building":
            i = m.end()
            (centre.append((d, "")) if re.search("cent|middle|core|heart|axis", s[m.end() : m.end() + x[2]]) else None)
            (cut(m.start(), m.end() + x[2]), i := m.start()) if centre and re.search(
                "cent|middle|core|heart|axis", s[m.end() : m.end() + x[2]]
            ) else None
            continue
        if x:
            k = m.end() + x[2]
            rel.append((d, x[:2]))
            cut(m.start(), k)
            i = m.start()
        else:
            q = re.match(r"(?:the |a |an |this |its )?(?:[a-z-]+ ){0,2}[a-z-]+", s[m.end() :])
            cut(m.start(), m.end() + (q.end() if q else 0))
            i = m.start()
    i = 0
    while m := TOUCH.search(s, i):  # "צמוד לחדר 2"
        i = m.end()
        x = target(s[i:])
        if x and x[0] != "building":
            rel.append(("", x[:2]))
            cut(m.start(), i + x[2])
            i = m.start()
    i = 0
    while m := ITS.search(s, i):
        d = DIR(m[2] or m[5])
        rel.append((d, ("it", {})))
        k = re.match(rf"\b(?:{KIND}) ", m[0])
        cut(m.start() + (k.end() if k else 0), m.end())
        i = m.start()
    # 'The southern part of the building consisted of a large hall'
    places += [(DIR(m[2]), "") for m in HOLDS.finditer(s)]
    for m in PLACE.finditer(s):
        far, dw, most, part = m[3], m[4], m[5], m["part"]
        before = (m["verb"] or "").strip()
        if (
            re.match(r"fac(?:es|ing)|open\w*|enter\w*|look\w*|project\w*|protrud\w*|door\w*|entrance|access\w*", before)
            or re.match(r" " + AFTER, s[m.end() :])
            or part == "end"
            and not m["of"]
            or part == "wall"
            and not (m["prep"] in ("along", "against") and m["of"])
        ):
            continue
        places.append(
            (
                DIR(dw),
                "corner"
                if part == "corner"
                else "most"
                if most or re.search("far|extreme|very|outer", far) or part in EDGE
                else "",
            )
        )
    N = list(NP.finditer(s))
    a, n = set(), 1
    if N:
        m = N[0]
        a |= words(m[1])
        places += spots(m[1], "corner" in m[1])
        n = 0 if m[2].endswith("s") else 1
        for q in N[1:]:
            if re.search(
                r"\b(?:is|was|are|were|forms?|formed|comprises|constitutes)(?: also| itself)? (?:a|an|the|one of the) $",
                s[: q.start()],
            ):
                a |= words(q[1])
                places += spots(q[1])
    m = re.search(
        rf"\b(?:is|was|were|are)\s+(?:(?:very|quite|relatively|fairly|rather|both|also|roughly|nearly|almost|the|a|an)\s+)*((?:(?:{ADJ})\b(?:[ ,]+(?:and )?)?)+)",
        s,
    )
    a |= words(m[1]) if m else set()
    k, w = rp.spoken(s)
    L = re.findall(r"#(\w+)#", s)
    if w and not a & (BIG | SMALL | LONG):
        a.add(w)
    places += centre
    mid = (
        "central" in a
        or bool(MIDDLE.search(s))
        or bool(re.search(r"\b(?:north|south|east|west)-central\b|\bcentral-(?:north|south|east|west)", s))
    )
    n = k if k > 1 else max(n, len(L)) if len(L) > 1 and n == 0 else n
    P = []
    for p in places:
        if all(p[0] != q[0] for q in P) and not (
            P and set(p[0]) & {dict(N="S", S="N", E="W", W="E").get(c) for q in P for c in q[0]}
        ):
            P.append(p)
    return dict(
        labels=set(L), adj=a - {"central"}, places=P[:2] + [("center", "")] * mid, rel=led + rel, n=n, text=s.strip()
    )


ONLY = re.compile(
    rf"(?:{DW}(?: (?:side|{PART}))? (?:of|from|to)|\bbetween(?: [^,;.]* and)?|\bbeside|\bbehind|\bbeyond|\badjoining|\b(?:adjacent|next) to|\bthan|\b(?:connect|lead|led|open)\w* (?:to|with|into|onto)|\boff)(?: the| a| an| this)? $"
)  # מה שבא מיד אחרי זה הוא חדר שרק הוזכר


def whole(text, F):
    """מצרף לכל עובדת חדר את whole: המשפט שלה מהדו"ח, מתחילת התיאור של החדר ועד תחילת התיאור של החדר הבא. מודל
    השפה מצטט לפעמים רק חצי משפט.
    None ב-whole: הציטוט הוא רק אזכור של חדר בתוך תיאור של חדר אחר, או המשך של תיאור שכבר נקרא."""
    S = [(s, rp.norm(s)) for s in rp.sentences(text)]
    B = {}
    for f in F:
        if f["kind"] != "room":
            continue
        c = rp.norm(f["quote"]).strip(" .")
        i = next((i for i, (_, n) in enumerate(S) if c in n), None)
        f["whole"] = f["quote"]
        if i is not None:
            B.setdefault(i, []).append((S[i][1].index(c), S[i][1].index(c) + len(c), f))
    for i, Q in B.items():
        s, n = S[i]
        Q.sort(key=lambda q: (q[0], -q[1]))
        keep = []
        for a, b, f in Q:
            mention = not f.get("v") and ONLY.search(n[:a])
            again = any(a >= x and b <= y for x, y, _ in keep)
            more = keep and not NP.search(
                re.sub(r"^.*?\b(?:of|from|to|by|than) ", "", n[a:b])
                if re.match(rf"(?:situated|located|positioned|lying|flanked|adjacent|next|{FAR}{DW})", n[a:b])
                else n[a:b]
            )
            if keep and (mention or again) or more or not keep and mention and len(Q) > 1:
                f["whole"] = None
            elif keep and re.match(
                r"(?:situated|located|positioned|lying|flanked|bordered|surrounded|adjacent|next)\b", n[a:b]
            ):
                f["whole"] = None
            else:
                keep.append((a, b, f))
        same = len(s) == len(n)
        for j, (a, b, f) in enumerate(keep):
            x, y = (0 if j == 0 else a), (keep[j + 1][0] if j + 1 < len(keep) else len(n))
            f["whole"] = (s if same else n)[x:y].strip(" ,;")
    return F

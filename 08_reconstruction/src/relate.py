"""מה ליד מה: יחסים בין חללים מהטקסט -> סידור במטרים, בלי להניח שהבית הוא מלבן מלא.

  "three small rooms in a row on the north of it" -> שלושה מלבנים בשורה, צמודים לחדר שלפניהם מצפון.
מודל השפה מציע אילו חללים יש ומה היחס ביניהם. כמות, גודל וכיוון נקבעים בחוקים מתוך הציטוט, ויחס בלי מילה שתומכת בו נמחק.
"""

import json, re, sys
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import report as rp

T = 3
KIND = ["room", "passage", "vestibule", "stable", "stairs", "tower", "court", "portico"]
SIDE = ["", "N", "S", "E", "W", "NE", "NW", "SE", "SW"]
V = dict(N=(0, -1), S=(0, 1), E=(1, 0), W=(-1, 0), NE=(1, -1), NW=(-1, -1), SE=(1, 1), SW=(-1, 1))
OPP = rp.OPP
i_ = dict(type="integer")
SCHEMA = rp.obj(
    spaces=rp.arr(
        rp.obj(
            id=i_,
            quote=rp.Q,
            kind=dict(type="string", enum=KIND),
            count=i_,
            length_m=rp.num,
            width_m=rp.num,
            side=dict(type="string", enum=SIDE),
            of=dict(type="string", enum=["", "building", "space"]),
            anchor=dict(type=["integer", "null"]),
            between=rp.arr(i_),
        )
    )
)
PROMPT = """You read a description of ONE building and list its GROUND FLOOR spaces and where each one lies relative to the others. Only what is written.
For every passage that mentions a space, one entry, in the order of the text:
- id: 1, 2, 3...
- quote: the exact words of the text, including the words that say where it is.
- kind: room (also hall, chamber, compartment, division, apartment), passage (also corridor), vestibule (also entrance), stable, stairs (a stair hall), tower, court, portico (also colonnade).
- count: how many such spaces the passage mentions.
- length_m, width_m: only if written.
- side: the compass side on which it lies, relative to the anchor.
- of: "space" when the place is given relative to another space of the list, and then anchor is the id of that space. The courtyard is a space. "building" when relative to the whole building. '' when no place is given.
- between: two ids when it lies between two spaces; the same id twice when it lies between the spaces of one entry.
"beyond", "adjoining", "next to", "behind" without a compass side: side '' and anchor the space named.
Rooms of an upper floor, tombs, streets, niches and other houses are not listed.

Example text: "Around a paved courtyard lie two large rooms on the east and a stable on the south. North of the two rooms is a narrow passage, and beyond it a small chamber. In the northwest corner of the building stood a tower."
Example answer: {"spaces":[{"id":1,"quote":"a paved courtyard","kind":"court","count":1,"length_m":null,"width_m":null,"side":"","of":"","anchor":null,"between":[]},{"id":2,"quote":"two large rooms on the east","kind":"room","count":2,"length_m":null,"width_m":null,"side":"E","of":"space","anchor":1,"between":[]},{"id":3,"quote":"a stable on the south","kind":"stable","count":1,"length_m":null,"width_m":null,"side":"S","of":"space","anchor":1,"between":[]},{"id":4,"quote":"North of the two rooms is a narrow passage","kind":"passage","count":1,"length_m":null,"width_m":null,"side":"N","of":"space","anchor":2,"between":[]},{"id":5,"quote":"beyond it a small chamber","kind":"room","count":1,"length_m":null,"width_m":null,"side":"","of":"space","anchor":4,"between":[]},{"id":6,"quote":"In the northwest corner of the building stood a tower","kind":"tower","count":1,"length_m":null,"width_m":null,"side":"NW","of":"building","anchor":null,"between":[]}]}"""
NOUN = dict(
    room=rp.SPACE + r"|section|\bpair\b|\bset\b",
    passage="passage|corridor",
    vestibule="vestibule|entrance|porch|antechamber",
    stable="stable|manger|" + rp.SPACE,
    stairs="stair",
    tower="tower",
    court="court|yard|atrium",
    portico="portic|colonnade|loggia",
)  # המילה שחייבת להופיע בציטוט
REFER = r"^(?:this|these|that|those|the (?:same|latter|former)|one of (?:them|these|those|which))\b"
NEAR = r"(?:on|at) (?:one|the other|each|either|both)\b|added to|beyond|adjoin|adjacent|next|beside|behind|rear|between|either side|connect|in front|opening (?:up)?on|leads? to|flank|at (?:its|the) end|both ends|each end|attached|along"
WINDOW = 2300  # טוקנים לטקסט, לפי rp.weight. כאן ההנחיה והתשובה ארוכות, ולכן נשאר פחות מקום


def short(text):
    """דו"ח ארוך: רק המשפטים שמזכירים חלל או את המבנה. בחלקים אי אפשר לקרוא כאן, כי חלל אחד מפנה לאחר."""
    n = re.compile("|".join([*NOUN.values(), r"\b(?:building|house|structure|villa|dwelling)"]))
    return text if rp.weight(text) <= WINDOW else " ".join(s for s in rp.sentences(text) if n.search(rp.norm(s)))


def read(text, model="gemma4:26b"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "02_layout_pipeline/src"))
    from extract_layout_local import chat

    t = short(text)
    return whole(
        chat(
            model,
            [dict(role="system", content=PROMPT), dict(role="user", content=t)],
            SCHEMA,
            8192 if rp.weight(t) <= WINDOW else 16384,
            1800,
            4000,
            stop=rp.stuck,
        )["message"]["content"]
    )


def whole(s):
    """תשובה שנקטעה באמצע (המודל חזר על עצמו): נשארות הרשומות השלמות, כל אחת פעם אחת. חלוקת הטקסט לשניים לא
    מתאימה כאן, כי חלל אחד מפנה לאחר."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    o, seen, d, i = [], set(), json.JSONDecoder(), s.find("[") + 1
    while i > 0:
        i = s.find("{", i)
        if i < 0:
            break
        try:
            q, i = d.raw_decode(s, i)
        except json.JSONDecodeError:
            break
        k = (rp.norm(q.get("quote", "")), q.get("kind"))
        if k not in seen:
            seen.add(k)
            o.append(q)
    return dict(spaces=o)


def compass(q):
    """כל הכיוונים שנכתבו בציטוט, בלי כיוון של קיר, פתח או חזית."""
    q = re.sub(
        r"\b(?:fac(?:es|ing)|look(?:s|ing))\s+(?:to\s+|toward\s+|towards\s+)?(?:the\s+)?(?=[nsew])" + rp.DR + r"\b",
        " ",
        q,
    )
    q = re.sub(r"\b(?=[nsew])" + rp.DR + r"\s+(?:walls?|doors?|doorways?|fa[cç]ades?|windows?)\b", " ", q)
    return [
        (a[:1] + b[:1]).upper()
        for a, b in re.findall(r"\b(north|south)?-?(east|west)?(?:ern(?:most)?|wards?)?\b", q)
        if a or b
    ]


YARD = r"\s+(?:side|end|part|half)\s+of\s+(?:a|the|its|this|an)\s+(?:[a-z,-]+\s+){0,3}(?:court|courtyard|atrium)\b"
RING = r"\b(?:around|surround\w*|encircl\w*|(?:grouped|arranged|built) about|on (?:all|every|three|four|its four|all four|all its) sides?)\b"


def sides(q):
    """'rooms around a court' -> 4, 'on three sides' -> 3, אחרת 0."""
    return 0 if not re.search(RING, q) else 3 if re.search(r"\bthree (?:sides|of its sides)\b", q) else 4


def outside(Tx):
    """'the house occupies the east side of a court' -> 'W': החצר ממערב לבית כולו. '' אם לא נאמר. הנושא חייב
    להיות הבית ולא חדר."""
    m = re.search(
        r"\b(?:house|building|residence|dwelling|villa|structure|it|which)\s+(?:[a-z]+ly\s+)?(?:occup(?:ies|ied|ying)|(?:st(?:ands?|ood)|l(?:ies|ay)|(?:is|was)(?:\s+(?:built|set|situated|located))?)\s+(?:on|at|along))\s+the\s+("
        + rp.DR
        + r")"
        + YARD,
        Tx,
    )
    return OPP.get((compass(m[1]) or [""])[0], "") if m else ""


DEF = (
    r"\b(?:the|these|those|this|its)\s+(?:(?:"
    + "|".join(rp.WORD)
    + r"|\d+)\s+)?(?:(?!(?:an?|the|of|in|on|at|with|and|by|it|is|"
    + "|".join(rp.WORD)
    + r")\b)[a-z-]+,?\s+){0,3}(?:(?:"
    + rp.SPACE
    + r"|corridor|passage|tower|portico)s?|courts?|courtyards?)\b"
)


def own(q, kind):
    """החלק בציטוט שמדבר על החלל עצמו, בלי חללים אחרים שהוא נשען עליהם: 'a passage west of the three large
    rooms' -> 'a passage west of'."""
    s = re.sub(DEF, " ", q)
    return s if re.search(NOUN[kind], s) else q


def checked(raw, text, why=None):
    """רק מה שהציטוט תומך בו. מחזיר [{i, n, kind, word, v, side, to, mid, quote}] ומספר היחסים שנמחקו. to:
    מיקום ברשימה, 'building' או None.
    why: רשימה שמתמלאת בסיבות."""
    Tx = rp.norm(text)
    L, pos, why = [], {}, [] if why is None else why
    yard = outside(Tx)
    for e in raw["spaces"]:
        q = rp.norm(e["quote"]).strip(" .,;")
        if len(q) < 4 or q not in Tx:
            why.append((e["id"], "הציטוט לא בטקסט"))
            continue
        if re.search(r"\bupper (?:floor|stor|room)|\babove\b", q) and not re.search(r"ground|lower", q):
            why.append((e["id"], "קומה עליונה"))
            continue
        if e["kind"] == "stairs" and not re.search(r"stair\w*[ -](?:hall|well|tower|room|case hall)", q):
            why.append((e["id"], "מדרגות הן מתקן ולא חלל"))
            continue
        if not re.search(NOUN[e["kind"]], q):
            why.append((e["id"], "אין בציטוט שם של חלל"))
            continue
        o = own(q, e["kind"])
        n, w = rp.spoken(o)
        n = 2 if n == 1 and re.search(r"\bpair\b|\bcouple of\b", o) else n
        ring = sides(q) if e["kind"] != "court" else 0
        some = n == 1 and bool(re.search(r"\b(?:" + rp.MANY + r")\b", o))
        n = max(2, ring) if some else n
        many = any(rp.spoken(rp.norm(k["quote"]))[0] > 1 for k in raw["spaces"] if k is not e)
        if re.search(REFER, q) or many and re.search(r"\b(?:north|south|east|west)ernmost\b", q):
            why.append((e["id"], "הפניה לחלל שכבר נמנה"))
            continue
        c = compass(re.sub(rp.DR + YARD, " court ", q) if e["kind"] == "court" else q)
        side = e["side"] if e["side"] in c or not c and e["side"] == "" else c[0] if len(set(c)) == 1 else ""
        v = sorted(
            (x for x in (e["length_m"], e["width_m"]) if x and any(abs(x - h) < 1e-6 for h in rp.nums(q))), reverse=True
        )
        to = (
            pos.get(e["anchor"]) if e["of"] == "space" or e["anchor"] else "building" if e["of"] == "building" else None
        )
        ok = bool(side) or bool(ring) or bool(re.search(NEAR, q))
        side = "" if ring else side
        if ring and to in (None, "building"):
            to = next((k["i"] for k in L if k["kind"] == "court"), to)  # 'חדרים מסביב' בלי עוגן: מסביב לחצר
        if to is not None and not ok:
            to = None
            why.append((e["id"], "אין בציטוט מילה שתומכת ביחס"))
        mid = [pos[k] for k in e["between"] if k in pos][:2] if "between" in q else []
        w = w or ("narrow" if e["kind"] == "passage" else "small" if e["kind"] in ("vestibule", "stairs") else "")
        both = bool(re.search(r"both ends|each end|(?:each|either|both) (?:sides?|end)|flanked by two", q))
        n = (
            1
            if both
            and re.search(
                r"\bone (?:on|at) (?:either|each)|flanked by two|\ba (?:[a-z]+ ){0,2}(?:" + rp.SPACE + r")\b", q
            )
            else n
        )
        if e["kind"] == "court" and yard and not any(k["kind"] == "court" for k in L):
            side, to = yard, "building"
        pos[e["id"]] = len(L)
        L.append(
            dict(
                i=len(L),
                n=max(1, min(8, n if n > 1 else 1)),
                kind=e["kind"],
                word=w,
                v=v if len(v) == 2 else [],
                side=side,
                to=to,
                mid=mid,
                both=both,
                ring=ring,
                some=some,
                other=next(
                    (k["i"] for k in L if k["to"] == to is not None and "on one side" in rp.norm(k["quote"])), None
                )
                if re.search(r"on the other\b", q)
                else None,
                quote=e["quote"].strip(),
            )
        )
    return L, len(why)


def size(e, r, court=None):
    """(ארוך, קצר) בתאים. מידה מהטקסט נשמרת; אחרת מידה אופיינית עם שונות."""
    v = e["v"] or np.array(rp.TYPICAL["court" if e["kind"] == "court" else e["word"]][0]) * r.uniform(0.85, 1.15)
    return tuple(int(round(x * 4)) for x in v)


def hull(R):
    R = np.array(R)
    return (*R[:, :2].min(0), *R[:, 2:].max(0))


def clash(a, P):
    return sum(max(p[0] - a[2], a[0] - p[2], p[1] - a[3], a[1] - p[3]) < T for p in P)


def block(e, L, d, r, span=None, depth=None):
    """החללים של פריט אחד בשורה שמקבילה לצלע d של העוגן, כולל מה שנמצא ביניהם. מחזיר [(פריט, רוחב לאורך השורה,
    עומק)]."""
    k, c = size(e, r)
    long_side = e["word"] == "narrow" or r.random() < 0.5
    k, c = (k, c) if long_side else (c, k)
    c = depth if depth and not e["v"] else c
    o = [(e["i"], k, c)] * e["n"]
    for m in (m for m in L if m["mid"] and set(m["mid"]) == {e["i"]} and e["n"] > 1):
        a, b = size(m, r)
        o.insert(len(o) // 2, (m["i"], b if not m["v"] else a, c if not m["v"] else b))
    return o


def stretch(B, side, L, lo=0.7, hi=1.4):
    """שורה בלי מידות שאורכה קרוב לאורך הצלע נמתחת אליה: קירות של חללים צמודים מתיישרים."""
    g = T * (len(B) - 1)
    n = sum(b[1] for b in B)
    f = (side - g) / n
    if any(L[b[0]]["v"] for b in B) or not lo < f < hi or min(b[1] for b in B) * f < 4:
        return B
    w = [int(round(b[1] * f)) for b in B]
    w[-1] += side - g - sum(w)
    return [(b[0], a, b[2]) for b, a in zip(B, w)]


def level(B, L):
    """חללים בשורה אחת בלי מידות מקבלים עומק אחד: שורה בנויה בין שני קירות מקבילים."""
    q = [b[2] for b in B if not L[b[0]]["v"]]
    c = max([b[2] for b in B if L[b[0]]["v"]] or [int(round(np.mean(q)))] if q else [0])
    return [(i, k, d if L[i]["v"] else c) for i, k, d in B]


def seat(B, box, d, r, k=0, L=None):
    """שורה B צמודה מבחוץ לצלע d של box. k: 0 מיושר לתחילת הצלע, 1 לסופה, 2 לאמצע. מחזיר מלבנים."""
    B = level(B, L) if L else B
    x0, y0, x1, y1 = box
    n = sum(b[1] for b in B) + T * (len(B) - 1)
    hor = d in "NS"
    lo, hi = (x0, x1) if hor else (y0, y1)
    s = (lo, hi - n, (lo + hi - n) // 2)[k]
    o = []
    for i, a, c in B:
        o.append(
            (
                i,
                (
                    (s, y0 - T - c, s + a, y0 - T)
                    if d == "N"
                    else (s, y1 + T, s + a, y1 + T + c)
                    if d == "S"
                    else (x0 - T - c, s, x0 - T, s + a)
                    if d == "W"
                    else (x1 + T, s, x1 + T + c, s + a)
                ),
            )
        )
        s += a + T
    return o


def between(E):
    """'מבואה בין החצר לחדר הגדול': א, אחריו זה, ואחריו ב, באותו כיוון."""
    E = [dict(e) for e in E]
    by = {e["i"]: e for e in E}
    for e in E:
        if len(set(e["mid"])) == 2 and all(k in by for k in e["mid"]):
            a, b = e["mid"]
            a, b = (b, a) if by[a]["to"] == b else (a, b)
            side = by[b]["side"] if by[b]["to"] == a else ""
            if by[a]["to"] == e["i"]:
                continue
            e.update(to=a, side=side)
            by[b].update(to=e["i"], side=side)
    return E


def spread(E, r):
    """פריט שנמצא 'מסביב' מתחלק לשורות בצדדים שונים של העוגן, בערך שווה בשווה."""
    o = []
    for e in E:
        k = min(e.get("ring") or 0, e["n"])
        if not k or e["to"] in (None, "building"):
            o.append(e)
            continue
        c = np.full(k, e["n"] // k) + (np.arange(k) < e["n"] % k)
        o += [dict(e, n=int(a), side=d, both=False) for a, d in zip(c, r.permutation(list("NSEW"))[:k])]
    return o


def arrange(L, r):
    """סידור אחד: [(פריט, מלבן פנימי)] וציון (נמוך = טוב). החצר בלי מידות נקבעת לפי השורות שסביבה."""
    E = spread(between([e for e in L if e["kind"] != "portico"]), r)
    by = {e["i"]: e for e in E}
    mids = {e["i"] for e in E if e["mid"] and len(set(e["mid"])) == 1 and by.get(e["mid"][0], dict(n=1))["n"] > 1}
    put, way, bad = {}, {}, 0
    yard = next((e for e in E if e["kind"] == "court"), None)
    out = yard and yard["to"] == "building" and yard["side"]
    court = None if out else yard
    E = [e for e in E if not (out and e is yard)]
    main = lambda e: e["side"][:1] if e["side"] in ("N", "S", "E", "W") else ""
    if court:
        ring = [
            e
            for e in E
            if e["i"] not in mids
            and e is not court
            and main(e)
            and (e["to"] in (court["i"], "building") or e["to"] is None)
        ]
        rows = {d: [] for d in "NSEW"}
        [rows[main(e)].extend(block(e, L, main(e), r)) for e in ring]
        run = lambda d: sum(b[1] for b in rows[d]) + T * max(0, len(rows[d]) - 1)
        a, b = size(court, r)
        a, b = (a, b) if r.random() < 0.5 else (b, a)
        if not court["v"]:
            a, b = max(run("N"), run("S"), 0) or a, max(run("E"), run("W"), 0) or b
        C = (0, 0, a, b)
        put[court["i"]] = [C]
        for d in ("EWNS", "NSEW")[int(r.integers(2))]:
            if rows[d]:
                free = 3.0 if not any(L[b_[0]]["word"] for b_ in rows[d]) else 1.4
                u = hull([q for v in put.values() for q in v]) if r.random() < 0.8 else C
                B = (C[0], u[1], C[2], u[3]) if d in "EW" else (u[0], C[1], u[2], C[3])
                n_ = sum(
                    clash(q, [v for w in put.values() for v in w])
                    for _, q in seat(
                        stretch(rows[d], B[3] - B[1] if d in "EW" else B[2] - B[0], L, 0.7, free),
                        B,
                        d,
                        np.random.default_rng(0),
                        0,
                        L,
                    )
                )
                B = C if n_ else B  # השורה השנייה סוגרת גם את הפינות; חדר שלא נאמר עליו גודל יכול להיות רחב
                for i, q in seat(
                    stretch(rows[d], B[3] - B[1] if d in "EW" else B[2] - B[0], L, 0.7, free),
                    B,
                    d,
                    r,
                    int(r.integers(3)),
                    L,
                ):
                    put.setdefault(i, []).append(q)
                    way[i] = d
    todo = [e for e in E if e["i"] not in put and e["i"] not in mids]
    for _ in range(3 * len(todo) + 1):
        if not todo:
            break
        e = todo.pop(0)
        to = e["to"] if e["to"] in by else None
        if to is not None and to not in put and to not in mids and any(q["i"] == to for q in todo):
            todo.append(e)
            continue
        flat = [q for v in put.values() for q in v]
        pal = (
            [
                q
                for q in todo
                if q["to"] == e["to"] is not None
                and main(q) == main(e) != ""
                and not (q["mid"] or q["v"] or e["v"] or e["both"])
            ]
            if to is not None
            else []
        )  # 'מעבר ומבואה בקצה המערבי': שניים באותו צד
        if pal and r.random() < 0.5:
            [todo.__setitem__(todo.index(q), dict(q, to=e["i"])) for q in pal[:1]]
            pal = []  # אחד מעבר לשני; אחרת הם חולקים את הצלע
        if not flat:
            k, c = size(e, r)
            B = block(e, L, "N", r)
            put_ = seat(B, (0, 0, 0, 0), "S", r)
            [put.setdefault(i, []).append(q) for i, q in put_]
            continue
        A = put.get(to) or flat
        box = hull(A)
        corner = e["side"] in ("NE", "NW", "SE", "SW")
        in_court = corner and court and e["to"] == court["i"]
        O = []
        if in_court:  # "in the southeast angle is the stable": בתוך פינת החצר
            c = put[court["i"]][0]
            a, b = size(e, r)
            for w, h in ((a, b), (b, a)):
                if w < 0.7 * (c[2] - c[0]) and h < 0.7 * (c[3] - c[1]):
                    x = c[0] if "W" in e["side"] else c[2] - w
                    y = c[1] if "N" in e["side"] else c[3] - h
                    O.append((0, [(e["i"], (x, y, x + w, y + h))], e["side"][0]))
        if (
            corner and not in_court
        ):  # "בפינה הצפון-מערבית של המבנה": בתוך פינת המלבן החוסם אם היא פנויה, אחרת צמוד מבחוץ ומיושר אליה
            a, b = size(e, r)
            ex = [q for i, v in put.items() if not (court and i == court["i"]) for q in v]
            c = put[court["i"]][0] if court and court["i"] in put else None
            for w, h in ((a, b), (b, a)):
                for x in (box[0], box[0] - T - w) if "W" in e["side"] else (box[2] - w, box[2] + T):
                    for y in (box[1], box[1] - T - h) if "N" in e["side"] else (box[3] - h, box[3] + T):
                        q = (x, y, x + w, y + h)
                        over = (
                            c
                            and max(gap(q, c)) < T
                            and not (q[0] >= c[0] and q[1] >= c[1] and q[2] <= c[2] and q[3] <= c[3])
                        )
                        hb = hull([box, q])
                        O.append(
                            (
                                100 * (clash(q, ex) + bool(over))
                                + 12
                                * (
                                    (hb[2] - hb[0]) * (hb[3] - hb[1]) / max(1, (box[2] - box[0]) * (box[3] - box[1]))
                                    - 1
                                )
                                + (0 if any(touch(q, v) for v in ex) or c and not over and max(gap(q, c)) < 0 else 50)
                                + r.uniform(0, 1),
                                [(e["i"], q)],
                                e["side"][0],
                            )
                        )
        if not O:
            D = [main(e)] if main(e) else [way[to]] if to in way else list(e["side"]) if e["side"] else list("NSEW")
            if e.get("other") in way:
                D = [OPP[way[e["other"]]]]  # 'מצד אחד... ומהצד השני'
            if e["both"] and to is not None:
                D = ["W", "E"] if way.get(to) in ("N", "S", None) else ["N", "S"]
            for d in D:
                side = (box[3] - box[1]) if d in "EW" else (box[2] - box[0])
                row_end = to in way and d not in (way[to], OPP[way[to]])
                dep = None
                for _ in range(3):
                    if pal:
                        B = stretch([b for q in (e, *pal) for b in block(q, L, d, r)], side, L, 0.3, 3)
                    elif row_end and not e["v"]:
                        a, c = size(e, r)
                        B = [(e["i"], side, c if e["word"] in ("narrow", "small") or r.random() < 0.5 else a)] * 1
                        B = B if e["n"] == 1 or e["both"] else None
                    else:
                        B = None
                    B = B or stretch(block(e, L, d, r, depth=dep), side, L)
                    for k in range(3):
                        q = seat(B, box, d, r, k, L)
                        hit = sum(clash(v, flat) for _, v in q)
                        O.append(
                            (
                                100 * hit
                                + abs(sum(b[1] for b in B) + T * (len(B) - 1) - side) / 8
                                + 3 * (k == 2)
                                + r.uniform(0, 4),
                                q,
                                d,
                            )
                        )
        O.sort(key=lambda o: o[0])
        take = O[:1]
        todo = [q for q in todo if q not in pal] if not in_court else todo
        if e["both"] and to is not None and O[0][2] in "NSEW":
            take += [o for o in O if o[2] == OPP[O[0][2]]][:1]
        for s, q, d in take:
            bad += s
            way.setdefault(e["i"], d)
            [put.setdefault(i, []).append(v) for i, v in q]
    if out and put:
        d = yard["side"][0]
        b = hull([q for v in put.values() for q in v])
        n = (b[3] - b[1]) if d in "EW" else (b[2] - b[0])
        k, c = size(yard, r)
        k = k if yard["v"] else n
        put[yard["i"]] = [q for _, q in seat([(yard["i"], k, c)], b, d, r)]
        court = yard
    R = [(i, q) for i, v in put.items() for q in v]
    h = hull([q for _, q in R])
    for i, (a, p) in enumerate(R):
        for b, q in R[i + 1 :]:
            c = court and court["i"] in (a, b)
            u, v = (p, q) if not c or a == court["i"] else (q, p)
            inside = c and v[0] >= u[0] and v[1] >= u[1] and v[2] <= u[2] and v[3] <= u[3]
            bad += 0 if inside else 100 * (max(q[0] - p[2], p[0] - q[2], q[1] - p[3], p[1] - q[3]) < T)
    area = sum((q[2] - q[0] + T) * (q[3] - q[1] + T) for _, q in R)
    return R, bad + 12 * (np.prod(np.subtract(h[2:], h[:2]) + T) / area - 1) + 40 * sum(e["i"] not in put for e in E)


def arrangements(L, n, r, tries=600):
    P = sorted((arrange(L, r) for _ in range(tries)), key=lambda p: p[1])
    o, seen = [], set()
    for R, s in P:
        h = hull([q for _, q in R])
        key = tuple(sorted((i, *(np.subtract(q, (*h[:2], *h[:2])) // 6)) for i, q in R))
        if key not in seen:
            seen.add(key)
            o.append((R, s))
        if len(o) == n:
            break
    return o


def inner(R, court, f, N=128, only=None):
    """פנים החללים שתוארו, בלי שקעים שנסגרו במקרה בין קירות."""
    h = np.array(hull([q for _, q in R]), float)
    o = np.floor(N // 2 - (h[:2] + h[2:]) / 2 * f)
    m = np.zeros((N, N), bool)
    for i, q in R:
        if i != court and (only is None or i in only):
            m[
                int(round(q[1] * f + o[1])) : int(round(q[3] * f + o[1])),
                int(round(q[0] * f + o[0])) : int(round(q[2] * f + o[0])),
            ] = True
    return m


def raster(R, court=None, N=128):
    """-> קירות החללים, גדר החצר (הנחה: הטקסט אומר חצר ולא קיר), מסכת חצר, מה שידוע, וקנה המידה (קטן מ-1 אם
    הבית גדול מ-30 מ').
    ידוע: החללים, הקירות, ומה שמחוץ למלבן החוסם. שקע בתוך המלבן החוסם נשאר לא ידוע, והמודל מחליט אם היה בו משהו."""
    h = np.array(hull([q for _, q in R]), float)
    f = min(1.0, (N - 8) / (max(h[2] - h[0], h[3] - h[1]) + 2 * T))
    o = np.floor(N // 2 - (h[:2] + h[2:]) / 2 * f)
    z = lambda: np.zeros((N, N), bool)
    w, free, c, k = z(), z(), z(), z()

    def box(q, g=0):
        return np.s_[
            int(round(q[1] * f + o[1])) - g : int(round(q[3] * f + o[1])) + g,
            int(round(q[0] * f + o[0])) - g : int(round(q[2] * f + o[0])) + g,
        ]

    room = [q for i, q in R if i != court]
    yard = [q for i, q in R if i == court]
    for q in room:
        w[box(q, T)] = True
    for q in room:
        free[box(q)] = True
    for q in yard:
        c[box(q)] = True
    w &= ~free
    c &= ~(w | free)
    ring = z()
    for q in yard:
        ring[box(q, T)] = True
        ring[box(q)] = False
    fence = ring & ~w & ~free
    k[box(h, T)] = True
    void = k & ~(w | free | c | fence)
    void = ndimage.binary_opening(void, np.ones((7, 7)))
    return w, fence, c, ~void, f


def gap(p, q):
    return max(q[0] - p[2], p[0] - q[2]), max(q[1] - p[3], p[1] - q[3])


def touch(p, q):
    """קיר משותף: רווח של עובי קיר בציר אחד וחפיפה של חצי מטר לפחות בשני."""
    a, b = gap(p, q)
    return a <= T + 1 and b <= -2 or b <= T + 1 and a <= -2


def verify(L, R):
    """בדיקה עצמאית של כל יחס מול המלבנים, בלי לדעת איך סודרו. [(פריט, האם מתקיים)]."""
    P = {}
    [P.setdefault(i, []).append(q) for i, q in R]
    o = []
    mid = lambda q: ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)
    allh = hull([q for _, q in R])
    for e in L:
        if e["kind"] == "portico":
            continue
        p = P.get(e["i"], [])
        ok = len(p) >= e["n"]
        if ok and e["to"] is not None:
            A = P.get(e["to"], []) if e["to"] != "building" else None
            h = hull(A) if A else allh
            if e["side"]:
                d = V[e["side"]]
                m = mid(h)
                s = ((h[2] - h[0]) / 2, (h[3] - h[1]) / 2)
                for q in p:
                    v = [(mid(q)[a] - m[a]) / s[a] for a in (0, 1)]
                    ok &= all(v[a] * d[a] > 0.2 for a in (0, 1) if d[a])
            # חלל שביניהם מחבר אותם
            A = A and A + [q for m in L if set(m["mid"]) == {e["i"], e["to"]} for q in P.get(m["i"], [])]
            if A:
                ok &= all(
                    any(touch(q, a) for a in A + p if a != q)
                    or any(a[0] <= q[0] and a[1] <= q[1] and a[2] >= q[2] and a[3] >= q[3] for a in A)
                    for q in p
                ) and any(touch(q, a) or gap(q, a)[0] < 0 and gap(q, a)[1] < 0 for q in p for a in A)
        if ok and e.get("ring") and isinstance(e["to"], int):
            h = hull(P.get(e["to"], [allh]))
            ok &= len(
                {d for q in p for d, g in zip("EWSN", (q[0] - h[2], h[0] - q[2], q[1] - h[3], h[1] - q[3])) if g >= 0}
            ) >= min(e["n"], e["ring"])
        if ok and len(e["mid"]) == 2:
            S = [q for m in e["mid"] for q in P.get(m, [])]
            ok &= sum(touch(p[0], q) for q in S) >= 2
        o.append((e["i"], bool(ok)))
    return o


def linked(L):
    return sum(e["n"] for e in L if e["kind"] != "portico") > 1 and any(e["to"] is not None or e["mid"] for e in L)


def lacking(F, L):
    """הטקסט אומר שיש עוד: מספר חדרים גדול ממה שתואר, או מידות מבנה. רק אז המודל משלים; אחרת לא ממציאים חדרים."""
    return bool(F[0, 0] or F[1, 0] and F[1, 1] > sum(e["n"] for e in L if e["kind"] not in ("court", "portico")))


def propose(m, F, L, n=16, k=2, w=1.0, seed=77, N=128):
    """n סידורים שונים, k השלמות לכל אחד. מחזיר [(ציון, תוכנית (קיר, פנים, חצר), גדר, סידור, קנה מידה)] מהטוב לגרוע."""
    import sketch as sk

    m = m if N == 128 and lacking(F, L) else None
    r = np.random.default_rng(seed)
    A = arrangements(L, n, r)
    court = next((e["i"] for e in L if e["kind"] == "court"), None)
    out = []
    S = [raster(R, court, N) for R, _ in A]
    C = np.stack([np.stack([w_ | g, k_]) for w_, g, _, k_, _ in S])
    need = [j for j in range(len(A)) if not S[j][3].all()]
    P = {j: [np.stack([C[j][0], C[j][0], S[j][2]])] for j in range(len(A))}
    if need and m is not None:
        Z = sk.fill(
            m,
            np.repeat(C[need], k, 0),
            np.repeat(F[None], len(need) * k, 0),
            [seed + 1000 * j for j in range(len(need) * k)],
            w,
        )
        [P.__setitem__(j, list(Z[a * k : a * k + k])) for a, j in enumerate(need)]
    for j, ((R, s), (w_, g, c, kn, f)) in enumerate(zip(A, S)):
        bad = sum(not ok for _, ok in verify(L, R))
        for p in P[j]:
            v = p.copy()
            v[0] = np.where(kn, w_, v[0])
            v[2] = c
            v[1] = v[0] | c | np.where(kn, inner(R, court, f, N), v[1])
            out.append((100 * bad + s, v, g & ~v[0], R, f))
    return sorted(out, key=lambda o: o[0])


NAME = dict(
    room=("חדר", "חדרים"),
    passage=("מעבר", "מעברים"),
    vestibule=("מבואה", "מבואות"),
    stable=("אורווה", "אורוות"),
    stairs=("חדר מדרגות", "חדרי מדרגות"),
    tower=("מגדל", "מגדלים"),
    court=("חצר", "חצרות"),
    portico=("סטיו", "סטווים"),
)
FEM = ("vestibule", "stable", "court")
ADJ = dict(
    small=("קטן", "קטנה", "קטנים", "קטנות"),
    large=("גדול", "גדולה", "גדולים", "גדולות"),
    narrow=("צר וארוך", "צרה וארוכה", "צרים וארוכים", "צרות וארוכות"),
)
SAY = dict(
    N="מצפון", S="מדרום", E="ממזרח", W="ממערב", NE="מצפון-מזרח", NW="מצפון-מערב", SE="מדרום-מזרח", SW="מדרום-מערב"
)


def call(e):
    """'3 חדרים קטנים'"""
    many, fem = e["n"] > 1, e["kind"] in FEM
    a = ADJ[e["word"]][2 * many + fem] if e["word"] and not (e["kind"] in ("passage", "vestibule", "stairs")) else ""
    return " ".join(v for v in (str(e["n"]) if many else "", NAME[e["kind"]][many], a) if v)


def told(L, R):
    """טבלת היחסים למשתמש: מה נכתב, והאם הוא מתקיים בתוכנית שנבנתה."""
    ok = dict(verify(L, R))
    o = []
    for e in L:
        if e["kind"] == "portico":
            continue
        t = L[e["to"]] if isinstance(e["to"], int) else None
        to = (
            " ל" + "-" * (t["n"] > 1) + call(t)
            if t
            else " לבית"
            if e["kind"] == "court"
            else " של המבנה"
            if e["to"] == "building"
            else ""
        )
        s = SAY.get(e["side"], "") if e["kind"] == "court" or t else "ב" + SAY[e["side"]][1:] if e["side"] else ""
        asked = (
            "בין " + " לבין ".join(call(L[k]) for k in dict.fromkeys(e["mid"]))
            if e["mid"]
            else (
                s
                or (
                    "משני הצדדים"
                    if e["both"]
                    else "משלושה צדדים"
                    if e.get("ring") == 3
                    else "מסביב"
                    if e.get("ring")
                    else "צמוד"
                )
            )
            + to
            if e["to"] is not None
            else "מוזכר, בלי מקום"
        )
        if e["v"]:
            asked += f", {e['v'][0]:g} × {e['v'][1]:g} מ'"
        if e.get("some"):
            asked += f" (כמה חדרים לא כתוב, הנחנו {e['n']})"
        o.append(dict(what=call(e), asked=asked, built="כן" if ok[e["i"]] else "לא", ok=ok[e["i"]], quote=e["quote"]))
    return o

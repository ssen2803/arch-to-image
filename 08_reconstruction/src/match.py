"""איזה חדר בתוכנית הוא איזה חדר בטקסט: קשר ישיר בין צורה למילים.

  "three small rooms in a row on the north of it" -> שלושת החדרים הקטנים שבצפון התוכנית.
קובעים הגודל ביחס לשאר החדרים, הצורה (צר וארוך), הצד בבניין, והמידות כשהן כתובות. כשיש שתי התאמות טובות כמעט
באותה מידה, אין תשובה.
מההתאמה נגזר מה שהטקסט אומר על חדרים מסוימים: מעל אילו יש קומה, אילו מחולקים לשתי קומות נמוכות, ואיפה עוברת הקשת.
"""

import itertools, re, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import describe as ds, report as rp, scene as sc
from describe import BIG, SMALL, LONG

TWO = r"\b(?:two|double|2|three|3|four|4)[ -](?:stor|floor)\w*|\bplaced above\b"
ADJ = r"larg(?:est|er|e)|great|big(?:gest|ger)?|spacious|main|small(?:est|er)?|little|tiny|long|narrow|elongated|arched|square|oblong|vaulted|central"
KIND = r"rooms?|chambers?|halls?|apartments?|vestibules?|passages?"
LOW = SMALL | {"narrow"}
MOST = {"largest", "biggest", "smallest"}
BAY = 3.5  # BAY: כמה מטרים לוחות אבן מכסים בלי תמיכה. הערכה
WAY = dict(N=(0, -1), S=(0, 1), E=(1, 0), W=(-1, 0))


def phrases(t):
    """שמות עצם של חללים עם התארים שלהם ומקומם בטקסט: 'a large arched room' -> ({large, arched}, 2, 19)."""
    return [
        (set(re.findall(ADJ, m[0])), m.start(), m.end())
        for m in re.finditer(rf"\b(?:(?:{ADJ})[ ,]+(?:and )?)+(?:{KIND})\b", t)
    ]


def stacked(t):
    """התארים של החללים שהטקסט אומר עליהם שהם בשתי קומות: הביטוי הקרוב ביותר לכל 'two storeys', עד 45 תווים."""
    o = []
    for c in re.split(r"[.;]", t):
        P = phrases(c)
        for m in re.finditer(TWO, c):
            g = sorted((max(m.start() - b, a - m.end()), i) for i, (_, a, b) in enumerate(P))
            if (
                g
                and g[0][0] < 45
                and not re.search(r"\b(?:no|not|without|never)\b", c[max(0, m.start() - 25) : m.start()])
            ):
                o.append(P[g[0][1]][0])
    return o


def repeats(t):
    return bool(re.search(r"\bupper (?:part|floor|stor)[^.;]*\b(?:repetition|repeats?|same|similar|identical)\b", t))


def says(text):
    """מה הטקסט אומר על קומות. stacked: תארים של חדרים בשתי קומות. repeat: הקומה העליונה חוזרת על התחתונה.
    bulge: תארים של חדר שבולט מהבניין, והצד. terrace: הוא נמוך מהשאר, והגג שלו משמש מרפסת."""
    t = rp.norm(text)
    b = None
    for c in re.split(r"[.;]", t):
        m = re.search(r"\b(?:protrud|project)(?:es?|ing|s)\b(?: beyond)?(?: the)? ?(north|south|east|west)?", c)
        P = [p for p in phrases(c) if m and p[2] <= m.start()]
        if P and b is None:
            b = [sorted(P[-1][0]), (m[1] or "")[:1].upper()]
    return dict(
        stacked=[sorted(a) for a in stacked(t)],
        repeat=repeats(t),
        bulge=b,
        terrace=bool(re.search(r"\bprojection\b[^.;]*\b(?:terrace|complete in (?:one|two))\b", t)),
    )


def rooms(t):
    """החדרים של תוכנית (קיר, פנים, חצר): מסכה, שטח, צדדים ומקום ביחס למרכז הבניין (1 = הקצה), וכמה הוא רחוק
    מכל פינה (edge). חצר לא נספרת, ובליטות של פתחים לא נמדדות."""
    w, g, c = t
    full = w | g | c
    if not full.any():
        return []
    L = sc.rooms(w, full) if getattr(t, "cells", None) is None else t.cells
    y, x = np.where(full)
    mid, half = np.array([x.min() + x.max(), y.min() + y.max()]) / 2, np.array([np.ptp(x), np.ptp(y)]) / 2 + 0.5
    o = []
    for i in np.unique(L[L > 0]):
        m = L == i
        k = ni.binary_opening(m, np.ones((3, 3)), iterations=2)
        k = k if k.sum() > 0.5 * m.sum() else m
        if c[m].mean() > 0.5:
            continue
        q = np.argwhere(k)
        a = (
            min(
                (
                    np.ptp(q @ R, 0) + 1
                    for R in (
                        np.array([[np.cos(v), -np.sin(v)], [np.sin(v), np.cos(v)]]) for v in np.radians(range(0, 90, 5))
                    )
                ),
                key=np.prod,
            )
            * sc.CELL
        )
        o.append(
            dict(
                id=int(i),
                mask=m,
                core=k,
                far=ni.distance_transform_edt(~m),
                area=float(k.sum()) * sc.CELL**2,
                long=float(max(a)),
                short=float(min(a)),
                mid=q.mean(0)[::-1],
                at=(q.mean(0)[::-1] - mid) / half,
                reach={k: float(((q[:, ::-1] - mid) / half @ WAY[k]).max()) for k in WAY},
                edge={
                    a + b: float(np.abs((q[:, ::-1] - mid) / half - np.add(WAY[a], WAY[b])).max(1).min())
                    for a in "NS"
                    for b in "EW"
                },
            )
        )
    return o


def same(a, b):
    """האם שתי קבוצות של תארים יכולות לתאר אותו חדר: יש תואר משותף, או תארים באותה משמעות."""
    return bool(a & b) or any(a & g and b & g for g in (BIG, SMALL, LONG))


def alike(x, e):
    """האם 'האולם הגדול' או 'החדר שבפינה הדרומית-מזרחית' (x) הוא החדר e שתואר לפניו."""
    if x["adj"] and not same(x["adj"], e["adj"]):
        return False
    if x["places"] and not e["places"]:
        return False
    if not x["places"]:
        return bool(x["adj"])
    a, b = x["places"][0][0], e["places"][0][0]
    return a == b or "center" not in (a, b) and (set(a) <= set(b) or set(b) <= set(a)) and bool(x["adj"])


def told(U):
    """החדרים שהדו"ח מתאר: מספר או אות (labels), תארים, מקום בבניין, כמות, מידות, ויחס לחדרים אחרים. אותו
    תיאור שחוזר, למשל כשמתוארת הקומה העליונה, הוא פריט אחד.
    rel: [(צד או '', מספרי הפריטים)]. 'court' במקום מספר פריט: הצד כתוב ביחס לחצר. hidden: חדר שהוזכר רק כדי
    לומר איפה חדר אחר. הוא עוזר לחפש ולא מוצג."""
    o, last = [], None

    def find(who, x):
        """מספרי הפריטים של מה שהוזכר. חדר שהוזכר ועוד לא תואר נכנס כפריט מוסתר."""
        if who == "court":
            return ["court"]
        if who == "it":
            return [last] if last is not None else []
        if who == "first":
            return [next(i for i, e in enumerate(o) if not e["hidden"])] if last is not None else []
        if who not in ("label", "room"):
            return []
        q = []
        for y in (
            [dict(labels={k}, adj=set(), places=[]) for k in x["labels"]] if who == "label" else [dict(x, labels=set())]
        ):
            i = next(
                (
                    i
                    for i in range(len(o) - 1, -1, -1)
                    if (y["labels"] & o[i]["labels"] if who == "label" else alike(y, o[i]))
                ),
                None,
            )
            if i is None:
                o.append(dict(y, rel=[], n=1, v=[], quote="", hidden=True))
                i = len(o) - 1
            q.append(i)
        return q

    for f in U:
        if f["kind"] != "room" or f.get("whole", "") is None:
            continue
        d = ds.parse(f.get("whole") or f["quote"], f["quote"])
        q = ds.parse(f["quote"])
        rel = []  # התארים והמספר הם של החדר שבציטוט, גם כשהמשפט מתחיל בחדר אחר
        if ds.NP.search(rp.norm(f["quote"])) and (q["adj"] or q["n"] > 1):
            d.update(adj=q["adj"], n=q["n"])
        if q["labels"]:
            d.update(
                labels=q["labels"],
                rel=[
                    r for r in d["rel"] if not any(w[0] == "label" and set(w[1]["labels"]) & q["labels"] for w in r[1:])
                ],
            )
        if last is None:
            d["places"] += [
                (r[0], "") for r in d["rel"] if r[0] in ds.SIDES and r[1][0] == "it" and not d["places"]
            ]  # 'בצד הצפוני שלו', ועוד לא תואר שום חדר: של הבניין
        for side, *who in d["rel"]:
            q = [find(*w) for w in who]
            if side == "between":
                rel += [("between", q[0][0], q[1][0])] if all(q) else [("", k) for g in q for k in g]
            else:
                rel += [(side, k) for k in q[0]]
        e = dict(
            labels=d["labels"],
            adj=d["adj"],
            places=d["places"],
            rel=rel,
            n=d["n"],
            v=sorted(v for v in f.get("v") or [] if v)[-2:],
            quote=f["quote"],
            hidden=False,
        )
        used = {k for r in rel for k in r[1:]}
        vague = any(w[0] == "it" for r in d["rel"] for w in r[1:])  # 'it' הוא לא תמיד החדר האחרון שתואר

        def twin(i, p):
            """האם e הוא תיאור נוסף של החדר p: אותו מספר, או אותם תארים באותו מקום."""
            if i in used or p["v"] and e["v"] and p["v"] != e["v"]:
                return False
            if p["labels"] and e["labels"]:
                return bool(p["labels"] & e["labels"]) and (p["n"] == e["n"] or p["hidden"])
            again = vague and p["n"] > 1 and p["n"] >= e["n"] and [r[0] for r in p["rel"]] == [r[0] for r in e["rel"]]
            new = bool(
                re.match(r"(?:a|an|another|additional)\b", rp.norm(e["quote"]))
            )  # 'a room' הוא חדר חדש, 'the room' יכול להיות חדר שכבר תואר
            return (
                alike(p, e)
                if p["hidden"]
                else p["places"][:1] == e["places"][:1]
                and (again or p["rel"] == e["rel"] and not new)
                and (p["adj"] == e["adj"] or same(p["adj"], e["adj"]))
                and bool(e["adj"] or e["places"] or e["rel"])
            )

        i = next((i for i, p in enumerate(o) if twin(i, p)), None)
        if i is None:
            o.append(e)
            last = len(o) - 1
        elif o[i]["hidden"]:
            o[i] = dict(
                e, adj=o[i]["adj"] | e["adj"], labels=o[i]["labels"] | e["labels"], places=e["places"] or o[i]["places"]
            )
            last = i
        else:
            o[i].update(
                n=max(o[i]["n"], e["n"]),
                adj=o[i]["adj"] | e["adj"],
                v=o[i]["v"] or e["v"],
                labels=o[i]["labels"] | e["labels"],
            )
            last = i
    return o


clip = lambda v: float(np.clip(v, 0, 1))


def beside(S, A, d):
    """כמה החדרים S, כקבוצה, רחוקים מלהיות מצד d של החדרים A, מ-0 עד 1. d='': רק צמודים. d='between': A הם שני
    חדרים, ו-S ביניהם."""
    far = lambda A: float(np.mean([min(a["far"][r["mask"]].min() for a in A) for r in S])) * sc.CELL
    to = lambda a: (lambda v: v / (np.hypot(*v) + 1e-9))(np.mean([r["mid"] for r in S], 0) - a["mid"])
    if d == "":
        return clip((far(A) - 1.5) / 1.5)
    if d == "between":
        return clip((float(to(A[0]) @ to(A[1])) + 0.5) / 0.7)
    v = np.mean([r["mid"] for r in S], 0) - np.mean([a["mid"] for a in A], 0)
    v = v / (np.hypot(*v) + 1e-9)
    return clip(max(0, 0.85 - min(float(v @ WAY[k]) for k in d) * len(d) ** 0.5) / 0.5 + max(0, far(A) - 1.5) / 1.5)


def misfits(e, S, R):
    """כמה קבוצת החדרים S רחוקה ממה שכתוב על e עצמו, בלי היחס לחדרים אחרים: ציון מ-0 עד 1 לכל דבר שכתוב."""
    c, out = [], [q["area"] for q in R if all(q is not r for r in S)]
    mean = lambda g: float(np.mean([g(r) for r in S]))
    more = lambda a, b: clip((a / b - 1) / 0.3)
    a = e["adj"]  # more: הבדל של 30% ומעלה הוא ברור
    if a & BIG and out:
        c.append(mean(lambda r: np.mean([more(v, r["area"]) for v in out])))
    if a & SMALL and out:
        c.append(mean(lambda r: np.mean([more(r["area"], v) for v in out])))
    if a & MOST and out:
        c.append(mean(lambda r: more(max(out), r["area"]) if a & MOST & BIG else more(r["area"], min(out))))
    if a & ds.MID and len(out) > 1:
        c.append(
            mean(
                lambda r: clip(
                    (max(np.mean([more(v, r["area"]) for v in out]), np.mean([more(r["area"], v) for v in out])) - 0.6)
                    / 0.4
                )
            )
        )
    if a & LONG:
        c.append(mean(lambda r: clip((2 - r["long"] / r["short"]) / 0.7)))
    if "square" in a:
        c.append(mean(lambda r: clip((r["long"] / r["short"] - 1.15) / 0.5)))
    ways = [d for d, _ in e["places"] if d != "center"]
    for d, how in e["places"]:
        if d == "center":
            free = [k for k, z in ((0, "EW"), (1, "NS")) if not any(set(w) & set(z) for w in ways)] or [0, 1]
            c.append(mean(lambda r: clip((max(abs(float(r["at"][k])) for k in free) - 0.25) / 0.4)))
        elif how == "most":
            c.append(mean(lambda r: clip((max(q["reach"][k] - r["reach"][k] for k in d for q in R) - 0.05) / 0.25)))
        else:
            c.append(mean(lambda r: clip((0.25 - min(float(r["at"] @ WAY[k]) for k in d)) / 0.5)))
            if how == "corner" and len(d) == 2 and out:
                c.append(mean(lambda r: clip((r["edge"][d] - min(q["edge"][d] for q in R)) / 0.2)))
    if e["v"]:
        c.append(
            mean(
                lambda r: clip(
                    (max(abs(a / b - 1) for a, b in zip((r["short"], r["long"])[-len(e["v"]) :], e["v"])) - 0.1) / 0.25
                )
            )
        )
    return c


def numbered(E, R, at):
    """{מספר הפריט: החדרים שלו}, כשהמספר שהדו"ח נותן לחדר כתוב על התוכנית (loci.py). כשרוב מה שהמשפט אומר לא
    מתקיים בחדר הזה, המספר כנראה נקרא לא נכון, ולא מחברים. חדר מקבל פריט אחד: הראשון שתואר."""
    import loci

    o, used = {}, set()
    for k, e in enumerate(E):
        S = [loci.room(R, at.get(n)) for n in loci.numbers(e)]
        if (
            not S
            or None in S
            or len(set(S)) < len(S)
            or not e["hidden"]
            and (e["n"] not in (0, len(S)) or used & set(S))
        ):
            continue
        c = misfits(e, [R[i] for i in S], R)
        if c and np.mean(c) > 0.5:
            continue
        o[k] = tuple(sorted(S))
        used |= set() if e["hidden"] else set(S)
    return o


def link(t, U, good=0.25, margin=0.1, keep=400, full=False, at=None):
    """[(פריט מהטקסט, החדרים שלו)]. נשארות רק התאמות טובות, שאין להן חלופה טובה כמעט באותה מידה. good ו-margin
    נבחרו על בתי הפיתוח (words_test.py).
    at: איפה כתוב כל לוקוס על התוכנית (loci.cells). חדר שהמספר שלו כתוב שם ידוע, והשאר מחופשים סביבו. בלי at
    הכול לפי המילים."""
    R = rooms(t)
    E = told(U)
    held = numbered(E, R, at) if at and R else {}
    sure = lambda K: [
        (E[k] if E[k]["hidden"] else dict(E[k], by="number"), [R[i] for i in held[k]]) for k in K if not E[k]["hidden"]
    ]
    late = [k for k in held if k >= 10]
    if held and len(R) > 16:
        return [] if full else sure(sorted(held))
    every, E = E, E[:10]
    yard = (
        dict(mid=np.argwhere(t[2]).mean(0)[::-1], far=ni.distance_transform_edt(~t[2]))
        if t[2].sum() * sc.CELL**2 > 3.75
        else None
    )
    if not R or not E or len(R) > 16:
        return []
    rel = [
        (k, d, q)
        for k, e in enumerate(E)
        for d, *q in e["rel"]
        if all(i == "court" and yard is not None or i != "court" and i < len(E) for i in q)
    ]
    own, pairs = {}, {}

    def alone(k, S):
        if (k, S) not in own:
            own[k, S] = misfits(E[k], [R[i] for i in S], R)
        return own[k, S]

    size = [len(alone(k, (0,))) + sum(r[0] == k for r in rel) for k in range(len(E))]
    order = sorted(
        (k for k in range(len(E)) if E[k]["n"] or k in held),
        key=lambda k: (k not in held, E[k]["hidden"], -len(alone(k, (0,)))),
    )
    at = {k: i for i, k in enumerate(order)}
    rel = [r for r in rel if r[0] in at and all(i == "court" or i in at for i in r[2])]
    due = {
        k: [r for r in rel if max(at[i] for i in [r[0], *(i for i in r[2] if i != "court")]) == at[k]] for k in order
    }

    def between(r, P):
        """כמה היחס r לא מתקיים כשהחדרים חולקו לפי P."""
        k, d, q = r
        S, A = P[k], tuple(P[i] if i != "court" else "court" for i in q)
        if not S or not all(A):
            return 0.0 if not S else 1.0
        if (d, S, A) not in pairs:
            pairs[d, S, A] = beside(
                [R[i] for i in S], [yard if a == "court" else R[i] for a in A for i in ([0] if a == "court" else a)], d
            )
        return pairs[d, S, A]

    def cost(k, S):
        return (
            (0.0 if E[k]["hidden"] and not size[k] else 1.0)
            if not S
            else (0.0 if E[k]["hidden"] else 1.0)
            if not size[k]
            else sum(alone(k, S)) / size[k]
        )

    def best(ban=None):
        """(מחיר, {פריט: החדרים שלו}) של החלוקה הזולה ביותר. ban: (פריט, חדרים) שאסור לזווג."""
        B = [(0.0, {}, frozenset(i for k in late for i in held[k]))]
        for k in order:
            C = (
                [held[k]]
                if k in held
                else [
                    S
                    for S in ([*itertools.combinations(range(len(R)), E[k]["n"])] if E[k]["n"] <= len(R) else []) + [()]
                    if (k, S) != ban
                ]
            )
            N = []
            for v, P, taken in B:
                for S in C:
                    if not E[k]["hidden"] and taken & set(S):
                        continue
                    Q = {**P, k: S}
                    N.append(
                        (
                            v + cost(k, S) + sum(between(r, Q) / size[r[0]] for r in due[k]),
                            Q,
                            taken if E[k]["hidden"] else taken | set(S),
                        )
                    )
            B = sorted(N, key=lambda b: b[0])[:keep]
        return B[0]

    v, P, _ = best()
    o = []
    for k in order:
        S = P[k]
        if not S or E[k]["hidden"]:
            continue
        c = (sum(alone(k, S)) + sum(between(r, P) for r in rel if r[0] == k)) / max(1, size[k])
        gap = np.inf if k in held else best((k, S))[0] - v
        if full:
            o.append((k, E[k], S, c, gap))
        elif k in held or c <= good and gap >= margin:
            o.append((k, dict(E[k], by="number") if k in held else E[k], [R[i] for i in S]))
    if full:
        return o
    E = every
    return [q[1:] for q in sorted(o, key=lambda q: q[0])] + sure(late)


def own(quote, rooms=1):
    """השם שהדו"ח עצמו נותן לחדר, כמו L244 או Room 3. ריק כשאין שם, וכשיש יותר משם אחד או יותר מחדר אחד: אז לא
    ידוע מי הוא מי."""
    q = re.findall(
        r"\b(?:L\.? ?|[Ll]ocus )(\d{1,4}[a-z]?)\b|\b[Rr]oom (?:[Nn]o\. ?)?(\d{1,3}[a-z]?|[A-Z](?=\W|$))", quote
    )
    return ("L" + q[0][0] if q[0][0] else "Room " + q[0][1]) if len(q) == rooms == 1 else ""


def named(M):
    """מה שהאפליקציה מציגה על ההתאמה: הציטוט, כמה חדרים הוא מתאר, השטח שלהם בתוכנית, והשם של החדר בדו"ח אם יש לו שם."""
    return [
        dict(
            quote=e["quote"],
            rooms=len(S),
            area=round(sum(r["area"] for r in S), 1),
            name=own(e["quote"], len(S)),
            **({"by": e["by"]} if "by" in e else {}),
        )
        for e, S in M
    ]


def picture(t, M, seen=None, side=720):
    """התוכנית, ועליה מספר על כל חדר שהדו"ח מתאר, לפי הסדר של named, ומתחתיו השם שלו בדו"ח. seen: הקירות שנחפרו."""
    from PIL import Image, ImageDraw, ImageFont

    w, g, c = t
    a = np.full((*w.shape, 3), 255, np.uint8)
    a[g] = (240, 232, 214)
    a[c] = (250, 215, 160)
    for _, S in M:
        for r in S:
            a[r["mask"]] = (176, 214, 190)  # ירוק: כתוב בדו"ח
    a[w] = (200, 105, 25)
    if seen is not None:
        a[w & seen] = (40, 90, 170)
    y, x = np.where(w | g | c)
    y0, x0 = max(0, y.min() - 3), max(0, x.min() - 3)
    q = a[y0 : y.max() + 4, x0 : x.max() + 4]
    k = max(2, side // max(q.shape[:2]))
    o = Image.fromarray(np.kron(q, np.ones((k, k, 1), np.uint8)))
    d = ImageDraw.Draw(o)
    f = ImageFont.load_default(max(20, 7 * k))
    small = ImageFont.load_default(max(12, 3 * k))
    for i, (e, S) in enumerate(M, 1):
        for r in S:
            v, u = np.argwhere(r["core"]).mean(0) - (y0, x0) + 0.5
            d.text((u * k, v * k), str(i), (25, 60, 45), f, anchor="mm")
            d.text((u * k, (v + 5.5) * k), own(e["quote"], len(S)), (25, 60, 45), small, anchor="mm")
    return o


def low(s):
    """התארים של חדרים שהטקסט מחלק לשתי קומות נמוכות: 'two storeys in the three small rooms'."""
    return [set(a) for a in s.get("stacked", []) if "arched" not in a and set(a) & LOW]


def storey(J, sheet=None):
    """גובה של קומה, ביחידות של חדר רגיל. 2 בבית עם חדר שתקרתו על קשת, כשהטקסט אומר שלידו יש חדרים בשתי קומות,
    או כשכך בונים לפי גיליון התקופה (sheet). J: facts.json."""
    return 1 if not J.get("arched") else 2 if low(J.get("says") or {}) else sheet["storeys"] if sheet else 1


def upper(t, M, s, high=1):
    """מסכת החדרים שמעליהם יש קומה עליונה. None כשהטקסט לא אומר אילו. M: מה ש-link החזיר. s: מה ש-says החזיר.
    high: כמו ב-storey. כש-high הוא 2 ורק החדרים הנמוכים הם בשתי קומות, שתי הקומות הן בגובה של חדר הקשת, ואין
    מעליהן עוד אחת."""
    R = rooms(t)
    up = [set(a) for a in s.get("stacked", [])]
    if high > 1 and up and not s.get("repeat") and not any("arched" in a for a in up):
        return np.zeros_like(t[0])
    pick = R if s.get("repeat") else [r for e, S in M for r in S if any(e["adj"] & a for a in up)]
    if s.get("terrace") and s.get("bulge"):
        a, d = s["bulge"]
        S = next((S for e, S in M if e["adj"] & set(a)), [])
        if S and d:
            low = max(S, key=lambda r: float(r["at"] @ WAY[d]))
            pick = [r for r in pick if r["id"] != low["id"]]
    return np.any([r["mask"] for r in pick], 0) if pick else None


def arched(t, M):
    """(החדר עם הקשת, האם הטקסט אומר איזה). בלי התאמה: החדר הגדול ביותר."""
    r = next((S[0] for e, S in M if "arched" in e["adj"] and len(S) == 1), None)
    R = rooms(t)
    return (r, True) if r else (max(R, key=lambda r: r["area"]), False) if R else (None, False)


def halves(t, M, s):
    """מפה של חדרים שמחולקים לשתי קומות נמוכות ליד חדר עם קשת גבוהה. הערך הוא המקור: הטקסט, או כלל (חדר קטן
    מחצי חדר הקשת, שלוחות אבן מכסים בלי קשת)."""
    o = np.zeros_like(t[0], np.uint8)
    a, _ = arched(t, M)
    up = low(s)
    if a is None:
        return o
    for r in rooms(t):
        if r["id"] != a["id"] and r["area"] <= a["area"] / 2 and r["short"] <= BAY + 0.5:
            o[r["mask"]] = sc.RULE
    for e, S in M:
        if any(e["adj"] & v & LOW for v in up) and "arched" not in e["adj"]:
            for r in S:
                o[r["mask"]] = sc.TEXT
    return o


def arch(t, r):
    """איפה הקשת של חדר r: [(מסכת הרצועה, הציר שלאורכו היא נמתחת)], והאם רואים בתוכנית את האומנות שלה.
    אומנות: שתי בליטות של קיר זו מול זו, שמקצרות את החדר במטר לפחות. אין כאלה: כמה שפחות קשתות, כך שכל לוח אבן
    מכסה עד BAY מטרים."""
    q = np.argwhere(r["core"])
    (y0, x0), (y1, x1) = q.min(0), q.max(0) + 1
    w = t[0][y0:y1, x0:x1]
    best = None
    if r["core"].sum() < 0.7 * w.size:
        return [], False
    for ax in (0, 1):
        n = w.shape[ax] - w.sum(ax)
        m = len(n)
        ends = lambda j: all(np.take(w if ax == 0 else w.T, i, 0)[j] for i in (0, -1))
        C = [j for j in range(m // 4, m - m // 4) if np.median(n) - n[j] >= 1.0 / sc.CELL and ends(j)]
        if C and (best is None or np.median(n) - n[C].min() > best[0]):
            best = (np.median(n) - n[C].min(), ax, min(C), min(max(C) + 1, min(C) + 5))

    def strip(ax, a, b):
        m = np.zeros_like(t[0])
        m[(slice(y0, y1), slice(x0 + a, x0 + b)) if ax == 0 else (slice(y0 + a, y0 + b), slice(x0, x1))] = True
        return m & ~t[0], ax

    if best:
        return [strip(*best[1:])], True
    k = {ax: int(np.ceil(w.shape[1 - ax] * sc.CELL / BAY)) - 1 for ax in (0, 1)}
    ax = min((0, 1), key=lambda a: (k[a], w.shape[a]))
    n = w.shape[1 - ax]
    return [
        strip(ax, int(n * (i + 1) / (k[ax] + 1)) - 1, int(n * (i + 1) / (k[ax] + 1)) + 2) for i in range(k[ax])
    ], False


def floors(t, M, s, up=0, count=None):
    """מה scene.house צריך לדעת כדי לבנות בית שיש בו חדר עם קשת גבוהה: halves ו-arches. up: החדרים שיש מעליהם קומה.
    count: כמה חדרים הדו"ח סופר בכל הקומות. כשהמספר יוצא נכון רק בלי החלוקה שבאה מהכלל, היא יורדת."""
    h = halves(t, M, s)
    a, said = arched(t, M)
    many = lambda h: sum(
        (1 + bool(h[r["mask"]].max())) * (1 + bool(isinstance(up, np.ndarray) and up[r["mask"]].mean() > 0.5))
        for r in rooms(t)
    )
    text = np.where(h == sc.TEXT, h, 0)
    if count and many(h) != count and many(text) == count:
        h = text
    A = arch(t, a)[0] if a else []
    return dict(halves=h, arches=[(m, ax, sc.TEXT if said else sc.RULE) for m, ax in A])

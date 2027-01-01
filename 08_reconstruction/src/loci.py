"""המספרים שמחברים את הדו"ח לתוכנית.

חופרים נותנים מספר לכל מקום (לוקוס, L244) ולכל קיר (W34). אותו מספר כתוב בדו"ח ומצויר על התוכנית, ולכן הוא
הקשר הישיר ביותר בין משפט למקום.
את המספרים שעל התוכנית קורא from_plan.read. כאן מוצאים אותם בטקסט, בכללים ובלי מודל שפה, ואומרים מה כתוב על כל
מקום ובאיזה חדר של התוכנית המספר נמצא.
"""

import json, re
from pathlib import Path
import numpy as np
import report as rp
from hebrew import hebrew, units

HEAD = {
    "L": r"(?:\bL\.?|\b[Ll]oc(?:us|i)\.?|(?<![א-ת])[ובלהמש]{0,2}לוקוס(?:ים)?|(?<![א-ת])[ובלהמש]{0,2}ל['׳])",
    "W": r"(?:\bW\.?|\b[Ww]alls?|(?<![א-ת])[ובלהמש]{0,2}קיר(?:ות)?|(?<![א-ת])[ובלהמש]{0,2}ק['׳])",
}
# 'walls 3 m long' הוא לא קיר מספר 3
NUMBER = (
    r"""(\d{1,5})(?![.,]?\d)(?!\s*(?:(?:m|cm|mm|km|sq|courses?|rows?|stones?)\b|%|[×x]\s*\d|[מס]["'׳״]|נדבכים|שורות))"""
)
JOIN = r"\s*(,|;|and\b|&|/|–|—|-|to\b|ו-?|עד)\s*(?:and\s+)?"


def sentences(t):
    return (
        [q for s in units(t) for q in re.split(r"(?<=[.!?])\s+(?=[LW]\.?\s?\d)", s)]
        if hebrew(t)
        else [q for s in rp.sentences(t) for q in re.split(r"(?:(?<=\d\.)|(?<=CE\.))\s+(?=[A-Z])", s)]
    )  # משפט נגמר לפעמים במספר או בתאריך: 'in L202. A wall', 'the sixth century CE. A wall'


def said(text):
    """{('L' או 'W', מספר): [המשפטים שבהם הוא מוזכר]}. 'Loci 101, 102', 'L101–L104' ו'לוקוסים 12 ו-14' הם כמה מספרים."""
    o = {}
    for s in sentences(text):
        for k, h in HEAD.items():
            for m in re.finditer(rf"{h}\s?{NUMBER}", s):
                N, i = [m[1]], m.end()
                while (q := re.match(rf"{JOIN}({h}\s?)?{NUMBER}", s[i:])) and (
                    q[2] or len(q[3]) == len(N[0])
                ):  # מספר בלי אות ממשיך את הרשימה רק כשהוא באותו אורך: 'L244, 12 sherds'
                    a, b = int(N[-1]), int(q[3])
                    N += [str(v) for v in range(a + 1, b)] if re.match("[–—-]|to|עד", q[1]) and 0 < b - a <= 12 else []
                    N.append(q[3])
                    i += q.end()
                for n in N:
                    if s not in o.setdefault((k, n), []):
                        o[k, n].append(s)
    return o


def clip(s, n, most=320):
    """משפט ארוך נחתך סביב המקום שבו המספר n מוזכר."""
    if len(s) <= most:
        return s
    i = next((m.start() for m in re.finditer(rf"(?<!\d){n}(?!\d)", s)), 0)
    a = max(0, min(i - most // 2, len(s) - most))
    b = a + most
    a = s.find(" ", a) + 1 if a else 0
    b = s.rfind(" ", a, b) if b < len(s) else len(s)
    return "…" * (a > 0) + s[a:b] + "…" * (b < len(s))


def told(texts):
    """{(האות, המספר): [{src, text}]}: מה כל הדו"חות יחד אומרים על כל מספר."""
    T = {}
    for i, t in enumerate(texts, 1):
        for k, S in said(t).items():
            T.setdefault(k, []).extend(dict(src=i, text=clip(s, k[1])) for s in S)
    return T


ranked = lambda K: sorted(K, key=lambda k: (k[0], int(k[1])))
quoted = lambda S, most: dict(says=S[:most], more=max(0, len(S) - most))
meant = lambda l, T: [(t, l["num"]) for t in l["kind"] or "LW" if (t, l["num"]) in T]  # בלי אות: לוקוס או קיר


def joined(L, texts, most=6):
    """מה הדו"חות אומרים על כל מספר שכתוב על התוכנית: [{name: 'L244', at: [[x, y]], says: [{src, text}],
    more}]. L: הרשימה loci שב-plan.json. x ו-y: חלק מרוחב התמונה ומגובהה.
    מספר שנכתב על התוכנית בלי אות הוא לוקוס או קיר, לפי הטקסט. כשיש בטקסט גם לוקוס וגם קיר במספר הזה, לא ידוע
    מי הוא, והוא לא מוצג."""
    T, o = told(texts), {}
    for l in L:
        K = meant(l, T)
        if len(K) == 1:
            o.setdefault(K[0], []).append([l["x"], l["y"]])
    return [dict(name=k[0] + k[1], at=o[k], **quoted(T[k], most)) for k in ranked(o)]


def confirmed(C, L, texts):
    """מהמועמדים C, מספרים שאולי כתובים לאורך קיר (plan_text.aside), רק מה שהדו"ח מאשר: מספר שהוא מזכיר, שלא נמצא
    כבר ב-L, הקריאה הראשונה, ושנקרא במקום אחד. שני מספרים שונים שהתאשרו באותו מקום נפסלים שניהם."""
    T, have, o = told(texts), {(l["kind"] or "", l["num"]) for l in L}, {}
    for c in C:
        k = (c["kind"], c["num"])
        if k in T and k not in have and ("", k[1]) not in have:
            o.setdefault(k, []).append(c)
    mid = lambda c: ((c["box"][0] + c["box"][2]) / 2, (c["box"][1] + c["box"][3]) / 2)
    same = lambda a, b: max(abs(p - q) for p, q in zip(mid(a), mid(b))) < a["box"][2] - a["box"][0]  # הכיתוב עומד
    A = [Q[0] for Q in o.values() if all(same(Q[0], q) for q in Q)]
    return [a for a in A if not any(b is not a and same(a, b) for b in A)]


def slip(a, b):
    """האם a הוא b עם טעות אחת: ספרה אחת אחרת, או שתי ספרות סמוכות שהתחלפו."""
    d = [i for i, (p, q) in enumerate(zip(a, b)) if p != q]
    return len(a) == len(b) and (
        len(d) == 1 or len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] + a[d[1]] == b[d[1]] + b[d[0]]
    )


def slips(R, P, most=3):
    """מספרים שאולי נכתבו עם טעות אחת (slip). R: מה שכתוב רק בדו"ח, ו-P: מה שכתוב רק על התוכנית, [(סוג, מספר)].
    שורה לכל מספר מ-R, עם כל המספרים מ-P שנבדלים ממנו בטעות אחת, כשיש אחד עד most כאלה: [{report, plan: [...]}].
    נבדק ב-apart_test.py --go2."""
    C = [(r, [p for p in P if p[0] in ("", r[0]) and slip(r[1], p[1])]) for r in R]
    return [dict(report="".join(r), plan=["".join(p) for p in c]) for r, c in C if 0 < len(c) <= most]


def beside(texts, K, on):
    """{מספר מ-K: [המספרים מ-on שמוזכרים איתו באותו משפט]}, לפי הסדר שבו הם מוזכרים."""
    o = {k: [] for k in K}
    for t in texts:
        for s in sentences(t):
            q = list(said(s))
            for k in o.keys() & set(q):
                o[k] += [c for c in q if c in on and c not in o[k]]
    return o


def passed(name, *marks):
    """תוצאה של מבחן מ-results/loci. ריק כשהמבחן לא רץ, או כשאחד מהתנאים marks לא עבר."""
    p = Path(__file__).resolve().parents[1] / "results/loci" / name
    q = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return q if q and all(q["criteria"][k] for k in marks) else {}


def follows():
    """מה נמדד על הדו"חות המאושרים: מספרים של משפט אחד קרובים יותר על התוכנית (near_test.py)."""
    return passed("near.json", "Y-1", "Y-2")


def trusted():
    """כמה אפשר לסמוך על slips (apart_test.py). found: מה היה נמצא במספור של real תוכניות אמיתיות. extra: כמה שורות
    מיותרות היו לתוכנית במבחן על made תוכניות מלאכותיות. ריק כשאחד מהם לא רץ, או כשהמבחן לא עבר."""
    a, b = passed("apart_2.json", "X-6", "X-7"), passed("slips_real.json")
    return dict(found=b["found"], real=b["plans"], extra=a["extra"]["mean"], made=a["plans"]) if a and b else {}


def apart(L, texts, most=6):
    """מה לא מסכים בין הדו"חות לתוכנית, לפי המספרים שכתובים בשניהם. L ו-texts: כמו ב-joined.
    both: כמה מספרים כתובים בשניהם. report: [{name, near, says, more}], מספרים שרק הדו"ח מזכיר, ו-near: מי שמוזכר
    איתם באותו משפט ונמצא על התוכנית. plan: [{name, at}], מספרים שכתובים רק על התוכנית. slips: מה מהם נבדל
    בטעות אחת."""
    T, P, seen, hit, sure = told(texts), {}, set(), set(), set()
    for l in L:
        k, K = (l["kind"], l["num"]), meant(l, T)
        seen.update(K)
        sure.update(K if len(K) == 1 else ())
        if K:
            hit.add(k)
        else:
            P.setdefault(k, []).append([l["x"], l["y"]])
    R = [k for k in ranked(T) if k not in seen]
    near = beside(texts, R, sure)
    return dict(
        both=min(len(seen), len(hit)),
        report=[dict(name=k[0] + k[1], near=[c[0] + c[1] for c in near[k]], **quoted(T[k], most)) for k in R],
        plan=[dict(name=k[0] + k[1], at=P[k]) for k in ranked(P)],
        slips=slips(R, ranked(P)),
    )


def cells(L, seen):
    """איפה כתוב כל לוקוס ברשת של התוכנית: {מספר: [(שורה, עמודה)]}. ב-plan.json המקום נמדד מהקיר הראשון בכל
    ציר. seen: הקירות שנחפרו, ברשת שבה המבנה הושלם."""
    if not L or not seen.any():
        return {}
    y, x = (int(v.min()) for v in np.where(seen))
    o = {}
    for l in L:
        if l["kind"] != "W":
            o.setdefault(l["num"], []).append((l["row"] + y, l["col"] + x))
    return o


def spots(at, w, turn=0.0, margin=12):
    """{מספר: [(x, y), ...]}: המקומות של כל מספר במטרים בסצנה, אחרי שהמבנה הסתובב ב-turn. at: cells. w: הקירות
    באותה רשת. מקום שרחוק מהקירות, למשל בחתך או בשטח חפירה אחר, לא נספר."""
    from turn import spin

    y, x = np.where(w)
    near = lambda p: y.min() - margin <= p[0] <= y.max() + margin and x.min() - margin <= p[1] <= x.max() + margin
    n = w.shape[0] / 2
    put = lambda p: tuple(75 + 0.25 * v for v in spin(p[1] - n, p[0] - n, -turn))
    return {k: [put(p) for p in q if near(p)] for k, q in at.items()} if len(y) else {}


def points(at, w, turn=0.0, margin=12):
    """{מספר: (x, y)}, כמו spots, רק למספר שכתוב במקום אחד: בלי זה לא ידוע איפה הלוקוס."""
    return {k: q[0] for k, q in spots(at, w, turn, margin).items() if len(q) == 1}


def placed(L, texts, seen):
    """כמו joined, אבל at הוא המקום של כל מספר ברשת שבה המבנה הושלם, כמו ב-cells: [(שורה, עמודה)]."""
    if not L or not seen.any():
        return []
    y, x = (int(v.min()) for v in np.where(seen))
    return joined([dict(l, x=l["row"] + y, y=l["col"] + x) for l in L], texts)


def pins(J, w, turn=0.0):
    """J (placed) -> אותם מספרים עם at: [(x, y), ...] במטרים בסצנה, לסימון על המודל. w ו-turn: כמו ב-spots. מספר
    שכתוב על התוכנית בשני מקומות מסומן בשניהם, כמו שהוא מצויר."""
    P = spots({j["name"]: j["at"] for j in J or ()}, w, turn)
    return [dict(j, at=P[j["name"]]) for j in J or () if P.get(j["name"])]


def room(R, P, near=2.0):
    """באיזה חדר (מקום ברשימה של match.rooms) כתוב המספר. None כשהוא לא בחדר, או כשהוא כתוב בשני חדרים. מספר
    שנכתב על שפת קיר שייך לחדר שעד חצי מטר ממנו. מספר שכתוב גם מחוץ לחדרים, למשל בחתך שמצויר ליד התוכנית, שייך
    לחדר."""
    o = set()
    for y, x in P or ():
        D = [
            r["far"][int(y), int(x)] if 0 <= y < r["far"].shape[0] and 0 <= x < r["far"].shape[1] else np.inf for r in R
        ]
        if D and min(D) <= near:
            o.add(int(np.argmin(D)))
    return o.pop() if len(o) == 1 else None


def numbers(e):
    """מספרי הלוקוסים של חדר שהדו"ח מתאר (match.told). 'Room 17' הוא לא לוקוס 17."""
    return list(
        dict.fromkeys(
            [l[1:] for l in sorted(e["labels"]) if re.fullmatch(r"L\d+", l)]
            + [n for t, n in said(e["quote"]) if t == "L" and n in e["labels"]]
        )
    )

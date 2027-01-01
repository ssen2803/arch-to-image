"""השרשרת המלאה: דו"חות -> עובדות -> כמה תוכניות אפשריות -> סצנה עם מקורות -> ציור.

  python src/from_report.py NAME דוח1.txt דוח2.txt [--plan תוכנית.png] [--size 20 16] [--reuse]
יש תוכנית חפירה: הקירות שלה נשארים במקומם, והמודל מציע רק את מה שמעבר להם (from_plan.py).
אין תוכנית: שום קיר אינו "נחפר במקומו". המודל מציע פריסות שמתאימות לעובדות, ובוחרים את זו שהכי מתאימה להן.
"""

import argparse, json, os, re, subprocess, sys, time, zlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import describe, hebrew, match as mt, period, relate as rl, report as rp, scene as sc
from match import phrases, repeats, stacked

D_ROOMS = rp.RO
SCORE = 6  # גרסת הציון. תוכנית שנבחרה בציון ישן נבחרת מחדש
SITES = Path(os.environ.get("RECON_SITES") or R / "out/reports")


def facts_of(paths, out):
    A = []
    for i, p in enumerate(paths, 1):
        c = out / f"facts_{i}.json"
        t = time.time()
        text = hebrew.ready(p, out, i)  # דו"ח בעברית מתורגם קודם
        if not c.exists():
            f, bad, raw = rp.read(text, i)
            c.write_text(
                json.dumps(dict(facts=f, rejected=bad, raw=raw), ensure_ascii=False, indent=1), encoding="utf-8"
            )
        q = json.loads(c.read_text(encoding="utf-8"))
        if q.get("raw"):
            q["facts"], q["rejected"] = rp.verified(
                q["raw"], text, i
            )  # תיקון באימות חל גם על קריאה ישנה, בלי להריץ שוב את מודל השפה
        q["facts"] = describe.whole(text, q["facts"] + rp.skipped(text, q["facts"], i))
        A += q["facts"]
        print(f"report {i}: {len(q['facts'])} facts, {q['rejected']} rejected, {time.time() - t:.0f}s", flush=True)
    off = out / "drop.json"
    off = set(json.loads(off.read_text(encoding="utf-8"))) if off.exists() else set()
    return rp.merge([f for f in A if fact_key(f) not in off])  # עובדות שהמשתמש ביטל


def relations_of(paths, out):
    """מה ליד מה, מהדו"ח שמתאר הכי הרבה חללים. ציטוט שהמשתמש ביטל בטבלת העובדות לא משתתף."""
    off = out / "drop.json"
    off = {rp.norm(k.split("|", 3)[3]) for k in json.loads(off.read_text(encoding="utf-8"))} if off.exists() else set()
    A = []
    for i, p in enumerate(paths, 1):
        c = out / f"rel_{i}.json"
        text = hebrew.text_of(p, out, i)
        if not c.exists():
            c.write_text(json.dumps(rl.read(text), ensure_ascii=False, indent=1), encoding="utf-8")
            subprocess.run(
                ["ollama", "stop", "gemma4:26b"], capture_output=True
            )  # מודל השפה תופס את הזיכרון שהסידור והציור צריכים
        q = json.loads(c.read_text(encoding="utf-8"))
        q["spaces"] = [e for e in q["spaces"] if not any(k == rp.norm(e["quote"]) for k in off)]
        A.append(rl.checked(q, text)[0])
    return max(A, key=lambda L: sum(e["n"] for e in L if e["to"] is not None or e["mid"]))


def fact_key(f):
    return f"{f['src']}|{f['kind']}|{f.get('name', '')}|{f['quote']}"


def opened(m):
    """מוחק בליטות דקות בלי לקצץ פינות: איחוד של פתיחה במעוין (קירות אלכסוניים) ובריבוע (קירות ישרים)."""
    return ni.binary_opening(m, iterations=2) | ni.binary_opening(m, np.ones((5, 5)))


def clean(d, seen=None):
    """דגימה -> קיר ואזור של המבנה הגדול בלבד."""
    w = d[0] | seen if seen is not None else d[0]
    full = ni.binary_fill_holes(ni.binary_closing(np.pad(w | d[1], 8), iterations=3)[8:-8, 8:-8])
    L, n = ni.label(opened(full))
    if n == 0:
        return None
    full = L == (np.argmax(np.bincount(L.ravel())[1:]) + 1)
    return w & full, full, d[2] & full


# המודל שמשלים סביב תוכנית חפירה: שתי רשתות (mean_start.py). מוחלף רק אחרי מבחן
# (06_layout_prior/results/app_v4/criteria_2.md, W-1). מה שאחרי ~: ההצעות המגוונות
# (results/options/criteria.md)
WEIGHTS = "plain_v5_s0_h4+facts_v3_s0@700~2,4,0,16,800.pt"
# המודל שמציע בית מטקסט בלבד: זה שנבחן במסלול הזה (results/text_to_plan, results/real_text)
SKETCHER = "facts_v2_s0.pt"


def completer(name=None):
    """מודל טעון ומוכן. בלי שם: המודל של מסלול התוכנית, ברשת שלו (from_plan.SIDE). SKETCHER: של מסלול הטקסט,
    תמיד ברשת של 32 מ'. שתי רשתות יחד: 'plain+draw@800' (mean_start.py)."""
    import from_plan as fp, mean_start

    return mean_start.load(name or WEIGHTS, 128 if name else fp.SIDE)


def misfit(t, F, D):
    """עד כמה הדגימה סוטה מהעובדות: מידות, מספר חללים, חצר וחדרים. 0 = מתאימה. לכל עובדה סטייה יחסית עד 1."""
    q, _ = D.facts(np.stack(t))
    q = D.quant(q)
    e = []
    rel = lambda a, b: min(1.0, float(np.mean(np.abs(a - b) / b)))
    if F[0, 0]:
        e += [rel(q[0, 1:3], F[0, 1:3]) if q[0, 0] else 1.0] * 2
    if F[1, 0]:
        e.append(rel(q[1, 1:2], F[1, 1:2]) if q[1, 0] else 1.0)
    if F[2, 0]:
        e.append(1.0 if not q[2, 0] else rel(q[2, 1:3], F[2, 1:3]) if F[2, 5] else 0.0)
    if F[2, 0] and F[2, 6]:
        e.append(
            min(1.0, float(np.abs(q[2, 3:5] - F[2, 3:5]).sum()) / 2) if q[2, 0] else 1.0
        )  # כיוון החצר. נוסף אחרי מבחני text_to_plan, שלא מדדו אותו
    used = set()
    for f in F[D.RO :]:
        if not f[0] or not f[5]:
            continue
        c = [
            (rel(q[j, 1:3], f[1:3]) + 0.5 * (f[6] > 0 and tuple(q[j, 3:5]) != tuple(f[3:5])), j)
            for j in range(D.RO, D.M)
            if q[j, 0] and j not in used
        ]
        if c:
            v, j = min(c)
            used.add(j)
            e.append(min(1.0, v))
        else:
            e.append(1.0)
    return float(np.mean(e)) if e else 0.0


SIDE = {
    (0, 0): "מרכז",
    (0, -1): "צפון",
    (0, 1): "דרום",
    (1, 0): "מזרח",
    (-1, 0): "מערב",
    (1, -1): "צפון-מזרח",
    (-1, -1): "צפון-מערב",
    (1, 1): "דרום-מזרח",
    (-1, 1): "דרום-מערב",
}


def same_side(asked, built, loose=False):
    """'בצפון' בחדר שתואר במילים מתקיים גם בצפון-מערב. במבחנים נדרש כיוון מדויק."""
    a, b = tuple(asked), tuple(built)
    return a == b or loose and any(a) and all(x == y for x, y in zip(a, b) if x)


def nooks(t):
    """חדרונים: חללים של 0.75 עד 3 מ"ר שיש קיר סביבם, חוץ מפתח של עד מטר. הם קטנים מכדי להיספר כחדרים
    (house_stats.compartments), אבל דו"ח יכול להזכיר אותם. [((מזרח-מערב, צפון-דרום), שטח במ"ר)], מהגדול
    לקטן."""
    w = np.pad(t[0], 6)
    r = np.pad(t[1], 6) | w
    y, x = np.where(r)
    mid, half = np.array([x.max() + x.min(), y.max() + y.min()]) / 2, np.array([np.ptp(x), np.ptp(y)]) / 2 + 1e-6
    o = {}
    for k in ((1, 5), (5, 1)):  # הפתח נסגר לאורך הקיר שלו בלבד, כי חדרון צר כמעט כמו הפתח
        L, n = ni.label(r & ~ni.binary_closing(w, np.ones(k)))
        for i in range(1, n + 1):
            m = L == i
            edge = ni.binary_dilation(m) & ~m
            y, x = np.where(m)
            p = (np.array([x.mean(), y.mean()]) - mid) / half
            if 12 <= len(y) < 48 and ni.binary_erosion(m, np.ones((3, 3))).any() and w[edge].mean() >= 0.75:
                o[(int(y.mean()) // 2, int(x.mean()) // 2)] = (
                    tuple(int(v) for v in np.where(np.abs(p) < 0.33, 0, np.sign(p))),
                    len(y) / 16,
                )
    return sorted(o.values(), key=lambda v: -v[1])


def check(t, F, D, soft=(), small=False):
    """לכל עובדה מספרית: מה נכתב, מה נבנה, והאם זה מתאים (מידה בסטייה של עד 15%, מספר חדרים וכיוון בדיוק).
    small: חדר בלי מידות יכול להיות גם חדרון."""
    q = D.quant(D.facts(np.stack(t))[0])
    o = []
    rel = lambda a, b: float(np.max(np.abs(a - b) / b))
    dim = lambda f: " × ".join(f"{v:g}" for v in f[1:3]) + " מ'"
    loc = lambda f: SIDE[(int(f[3]), int(f[4]))]

    def add(what, f, g, size, side, loose=False):
        if not g[0]:
            return o.append(
                dict(
                    what=what,
                    asked=", ".join(([dim(f)] if size else []) + ([loc(f)] if side else [])),
                    built="אין",
                    ok=False,
                )
            )
        o.append(
            dict(
                what=what,
                asked=", ".join(([dim(f)] if size else []) + ([loc(f)] if side else [])),
                built=", ".join(([dim(g)] if size else []) + ([loc(g)] if side else [])) or "יש",
                ok=(not size or rel(g[1:3], f[1:3]) <= 0.15) and (not side or same_side(f[3:5], g[3:5], loose)),
            )
        )

    if F[0, 0]:
        add("מידות המבנה", F[0], q[0], True, False)
    if F[1, 0]:
        o.append(dict(what="מספר חדרים", asked=f"{F[1, 1]:g}", built=f"{q[1, 1]:g}", ok=bool(q[1, 1] == F[1, 1])))
    if F[2, 0]:
        add("חצר", F[2], q[2], F[2, 5] > 0, F[2, 6] > 0)
    used = set()
    for i, f in enumerate(F[D.RO :], D.RO):
        if not f[0] or not (f[5] or f[6]):
            continue
        c = [
            (
                (rel(q[j, 1:3], f[1:3]) if f[5] else 0)
                + 0.5 * (f[6] > 0 and not same_side(f[3:5], q[j, 3:5], i in soft)),
                j,
            )
            for j in range(D.RO, D.M)
            if q[j, 0] and j not in used
        ]
        j = min(c)[1] if c else None
        k = (
            next((v for v in nooks(t) if same_side(f[3:5], v[0], True)), None)
            if small and f[6] > 0 and not f[5] and not (c and same_side(f[3:5], q[j, 3:5], i in soft))
            else None
        )
        if k:
            o.append(dict(what="חדר", asked=loc(f), built=f'{SIDE[k[0]]}, חדרון של {k[1]:.1f} מ"ר', ok=True))
            continue
        used.add(j)
        add("חדר", f, q[j] if c else np.zeros(D.W), f[5] > 0, f[6] > 0, i in soft)
    return o


def layouts(F, seed=3, soft=None, wall=None):
    """יש חלל עם מידות: מלבנים מהטקסט והשלמה (sketch.py, criteria_5.md). אין: 16 הצעות ושלושה סבבי תיקון
    (refine.py, criteria_3.md). מחזיר [(סטייה, תוכנית)] מהמתאימה ביותר."""
    import facts2_data as D
    from refine import refine

    m = completer(SKETCHER)
    if F[2, 5] or F[D.RO :, 5].any() or any(i != 2 for i in soft or {}):
        from sketch import propose

        P, E, K = propose(m, F, 16, 2, 1.0, seed, soft=soft, wall=wall)
        print("sketch: did not fit", K[0][2])
        return [(e, clean(p)) for p, e in zip(P, E) if clean(p) is not None], D
    P, E, H = refine(m, F[None], seed=seed)
    print("rounds", [round(h[0], 3) for h in H])
    return [(e, clean(p)) for p, e in zip(P[0], E[0]) if clean(p) is not None], D


def related(L, F, seed=3):
    """סידור לפי יחסים (relate.py). בית גדול מ-30 מ' מקבל רשת של 50 מ'. מחזיר [(ציון, תוכנית, גדר, סידור)]."""
    big = (
        max(
            np.subtract(
                *np.array(rl.hull([q for _, q in rl.arrangements(L, 1, np.random.default_rng(seed))[0][0]])).reshape(
                    2, 2
                )[::-1]
            )
        )
        + 6
        > 120
    )
    N = 200 if big else 128
    m = None
    if rl.lacking(F, L) and not big:
        m = completer(SKETCHER)
    return [
        (s, tuple(np.asarray(c) > 0 for c in v), g, R) for s, v, g, R, _ in rl.propose(m, F, L, 16, 2, 1.0, seed, N)
    ]


def origin(t):
    return 75 - t[0].shape[0] * 0.125  # פינת הרשת בסצנה של 150 מ'


def pic(t, s=250, seen=None):
    a = np.full((*t[0].shape, 3), 255, np.uint8)
    a[t[1]] = (240, 232, 214)
    a[t[2]] = (250, 215, 160)
    a[t[0]] = (200, 105, 25)
    if seen is not None:
        a[seen] = (40, 90, 170)
    return Image.fromarray(a).resize((s, s), 0)


def storeys(U, L=None, R=None, N=128, text=""):
    """אילו חדרים מקבלים קומה עליונה. None: הדו"ח לא מזכיר קומה. מסכה: הטקסט אומר אילו חדרים. מספר: ידוע שיש
    קומה, ולא מעל מה."""
    if not any(f["kind"] == "feature" and f["name"] == "upper_story" for f in U):
        return None
    if not L:
        return 2
    t = rp.norm(text)
    room = [e for e in L if e["kind"] != "court"]
    up = stacked(t)
    own = lambda e: next((a for a, *_ in phrases(rp.norm(e["quote"]))), set())
    if repeats(t):
        pick = [e["i"] for e in room]
    else:
        pick = [e["i"] for e in room if any(own(e) & a for a in up)]
    if pick:
        return rl.inner([v if v[0] in pick else (None, v[1]) for v in R], None, 1.0, N, only=pick)
    return max(1, round(sum(e["n"] for e in room) / 2))


def build(
    t,
    U,
    C=None,
    seed=0,
    roof="plaster",
    fence=None,
    upper=None,
    crisp=False,
    high=1,
    bare=False,
    corbel=False,
    stucco=False,
    land=None,
    place=None,
    part=None,
    foot=None,
    share=None,
    trust=None,
    use=None,
    says=None,
    turn=0.0,
    raw=None,
    ruled=False,
    whole=False,
    around=None,
    at=None,
    told=None,
    said=None,
):
    """סצנה סביב הבית. מתקנים שהדו"ח מזכיר נכנסים; סביבה לפי גיליון התקופה. fence: גדר חצר שהטקסט לא מתאר,
    ולכן היא נמוכה ומסומנת ככלל.
    C: (קירות שנחפרו, מה שידוע). bare: רק מה שנחפר, קירות נמוכים בלי השלמה, באותה סביבה. land: הגידולים ובעלי
    החיים של גיליון התקופה. part: מפת המבנים כשיש כמה (compound.py). place: (קו רוחב, קו אורך) של האתר, ואז
    השטח בא ממפת הגבהים. foot: S.foot של סצנה אחרת (מה בנוי בה, החצרות והכניסות), כדי שהסביבה תצא זהה לשלה.
    share, trust: כמו ב-load_plan, למודל שבדפדפן. use: סוג המבנה (use_of). לכנסייה יש אולם גבוה עם גג משלו.
    says: מה הטקסט אומר על קומות (match.says). around: 'city' כשהאתר עמד בתוך עיר, ואז סביבו בתים מומצאים
    (city.py) ולא שדות. turn, raw, ruled, whole, at, told, said: כמו ב-load_plan. הכיוונים של הדו"ח ושל מפת הגבהים
    הם ביחס לצפון, והסצנה מסובבת ממנו."""
    import features, loci, town

    S = sc.Scene(150, 150, 0.125, 8)
    S.turn = turn
    S.ruled, S.whole = ruled, whole
    S.places = loci.pins(told, (raw or t)[0], turn) if told and not bare else []
    place = place and (*place[:2], turn)
    w, full, c = t
    g = np.zeros_like(w) if fence is None else fence
    o = origin(t)
    y, x = np.where(c)
    cx = (x.mean() * 0.25, y.mean() * 0.25) if len(y) > 40 and C is None else None
    names = {f["name"] for f in U if f["kind"] == "feature"}
    r = np.random.default_rng(seed)
    if share is not None:
        j, k = int(round(o / S.res)), int(round(0.25 / S.res))
        a = np.kron(share + 1, np.ones((k, k), np.uint8))
        S.share = np.zeros(S.n, np.uint8)
        S.share[j : j + a.shape[0], j : j + a.shape[1]] = a
        S.trust = trust
    beside = rp.yard(U)
    stairs, up, n = (
        sc.TEXT if "stairs" in names else False,
        0 if upper is None else upper,
        1 if part is None else int(part.max()),
    )
    hall = None if bare or not use else use_hall(use, w | g, full | g | c, c)
    floors, M = {}, []
    city, street, front = civic(use, w, U, turn) if part is None and not bare else (None, None, None)
    if street:
        full, c, cx, high = (
            ni.binary_fill_holes(full | street[0] | w),
            np.zeros_like(c),
            None,
            2,
        )  # המעברים שלאורך הרחוב מקורים, וגבוהים מחדר של בית. גם חנות שפתוחה אליהם לכל רוחבה מקורה
    if city:
        full, c = full | w, np.zeros_like(c)  # בשער גם הקירות והעמודים הם המבנה: אין בו שטח סגור אחד
    if (
        says and part is None and not (bare or hall or city or street)
    ):  # אילו חדרים הם אלה שהטקסט מתאר, ומה הוא אומר עליהם
        import turn as tn

        M = mt.link(t, U, at=at) if raw is None else tn.rooms(mt.link(raw, U, at=at), t)
        m = mt.upper(t, M, says, high) if upper is not None else None
        upper = up = upper if m is None else m
        up = 0 if up is None else up
        if high > 1:
            floors = mt.floors(t, M, says, up, counted(U))
    if part is not None and not bare:
        import compound as cp

        info = cp.houses(
            S,
            t,
            C[0],
            part,
            o,
            up,
            stairs,
            seed,
            hall,
            corbel=corbel,
            stucco=stucco,
            roof=roof,
            high=high,
            crisp=crisp,
            beside=beside,
        )
        i = part == cp.chief(t, part)
        full, c = full & i, c & i  # מתקנים שהטקסט מזכיר נמדדים מהמבנה הראשי
    elif city:
        import gate

        info = gate.gate(
            S, city, o, o, np.zeros_like(w) if C is None else C[0], [f for f in U if f["kind"] == "height"], seed, front
        )
    else:
        info = (
            sc.remains(S, C[0], o, o)
            if bare
            else sc.house(
                S,
                w | g,
                full | g | c,
                o,
                o,
                cx,
                known=np.zeros_like(w) if C is None else C[0],
                stairs=stairs,
                corbel=corbel,
                stucco=stucco,
                seed=seed,
                roof=roof,
                low=g if g.any() else None,
                upper=up,
                crisp=crisp,
                high=high,
                yard=None if C is None else c,
                beside=beside,
                hall=hall,
                cells=hall[0]["cells"] if hall else getattr(t, "cells", None),
                **floors,
            )
        )  # תוכנית חפירה: כל חלל שרובו חצר נשאר פתוח, גם כשיש כמה
    info["hall_from"] = "text" if hall and hall[2] == sc.TEXT else "rule"
    info["links"] = M
    info["arches"] = [
        ("xy"[k], *(float(o + v * 0.25) for v in (np.where(m)[1 - k].mean() + 0.5, q.min(), q.max() + 1)))
        for m, k, _ in floors.get("arches", [])
        for q in [np.where(mt.arched(t, M)[0]["core"])[1 - k]]
    ]
    # הגבעות מומצאות: נמוכות, כדי שלא יטילו צל על מה שהדו"ח מתאר
    S.g = 0.25 * town.ground(S, np.array([o, o]), np.array([150 - o, 150 - o]), 0, r)
    mine = (S.mat > 0).any(0) | (S.gm == sc.COURT) if foot is None else foot["land"]
    way = None
    if foot is None:  # גם החצרות, הרחוב, הבריכות והכיכר עומדים על שטח ישר
        k = lambda v: max(0, int(round(v / S.res)))
        for *_, q in () if bare else features.pads(S, U, full if full.any() else w, c, o, o, info.get("front")):
            q and mine.__setitem__(np.s_[k(q[1] - 1) : k(q[3] + 1), k(q[0] - 1) : k(q[2] + 1)], True)
        if any(f["kind"] == "feature" and f["name"] == "square" for f in U):
            way = (S.gm == sc.COURT) & False
        if street:
            import gate

            way = gate.road(S, street, o, o)
            j = k(o)
            b = np.kron(street[1], np.ones((2, 2), bool))
            mine[j : j + len(b), j : j + len(b)] |= b
    if place:
        import terrain

        G = terrain.near(place, 150.0, mine[::4, ::4])
        if G is not None:
            S.g = np.clip(ni.zoom(G, 4, order=1, mode="nearest", grid_mode=True), -40, 40).astype(np.float32)
            S.gs = sc.MAP
            S.far = terrain.rings(place, 150.0, land, seed)
    info["features"] = (
        []
        if bare
        else features.put(
            S,
            U,
            full if full.any() else w,
            c,
            o,
            o,
            info.get("front"),
            loci.points(at, (raw or t)[0], turn) if at else None,
        )
    )
    [
        f.update(
            placed=bool(info.get("stairs")),
            spot=S.steps,
            assumed=["המקום לאורך הקיר" if beside and not c.any() else "צד החצר"],
        )
        for f in info["features"]
        if f["name"] == "stairs"
    ]
    [
        f.update(placed=True, assumed=[] if isinstance(upper, np.ndarray) else ["מעל אילו חדרים"])
        for f in info["features"]
        if f["name"] == "upper_story"
        and (info.get("upper") or "halves" in floors and (floors["halves"] == sc.TEXT).any())
    ]
    [
        f.update(placed=True, assumed=["הגובה והשיפוע"])
        for f in info["features"]
        if f["name"] == "roof_tiles" and info.get("hall") == "gable"
    ]
    [f["assumed"].append("באיזה מבנה") for f in info["features"] if n > 1 and f["placed"]]
    [
        f.update(placed=True, assumed=[] if info["tower_text"] else ["הגובה"])
        for f in info["features"]
        if city and info["tower"] and f["name"] == "tower"
    ]
    features.mark(S, U, info["features"], said)
    [
        g.update(why=features.why(f, c.any()))
        for f, g in zip((f for f in U if f["kind"] == "feature"), info["features"])
        if not g["placed"]
    ]
    if street and way is not None:
        S.gm[way & ~(S.mat > 0).any(0)] = sc.COURT
        info["gates"] = []
        info["street"] = True  # הרחוב ממשיך אל מעבר לקטע שנחפר. זו הנחה
    if any(f["name"] == "square" and f["placed"] for f in info["features"]) and foot is None:
        way = (S.gm == sc.COURT) | (way if way is not None else False)  # גם בכיכר לא יעמוד עץ
    wet = (S.gm == sc.WATER) & any(f["name"] == "pool" and f.get("pools") for f in info["features"])
    S.foot = foot or dict(
        **({} if way is None else dict(road=way)),
        **(dict(ways=gate.ways(S, city, info)) if city else {}),
        **(dict(clear=S.gm == sc.COURT) if hall else {}),
        land=mine,
        foot=(S.mat > 0).any(0) | wet,
        yard=S.gm == sc.COURT,
        gates=info.pop("gates", []),
        goals=[f["at"] for f in info["features"] if f.get("placed") and "at" in f],
    )
    built = ni.binary_dilation(S.foot["foot"][::8, ::8] | lanes(S, S.foot))
    town_ = ni.binary_dilation(built, iterations=9)
    free = ~ni.binary_dilation(built, iterations=5)
    back = free.copy()
    back[np.where(built)[0].max() + 2 :] = False
    if around == "city" and not bare:
        near = houses(S, built, roof, seed, info, U, city)
        back &= ~near
        free &= ~near
        built |= S.lot[::8, ::8] > 0
        info["city"] = True  # העיר מומצאת, ולכן היא לא מופיעה בתמונה של מה שנחפר
    town.env(
        S,
        r,
        built,
        free,
        town_,
        nplots=0 if around == "city" and bare else 4,
        groups=(2 if around != "city" or bare else 6) + 2 * n,
        herds=int(around != "city"),
        fields=back,
        land=land,
    )
    if way is not None and not bare:
        near_ = ni.distance_transform_edt(~S.foot["foot"][::8, ::8]) < 15
        town.crowd(
            S, np.random.default_rng([seed, 9]), way & np.kron(near_, np.ones((8, 8), bool))
        )  # רחוב וכיכר ריקים נראו נטושים
    town.wear(
        S,
        np.random.default_rng([seed, 5]),
        tufts=14 * {**town.LAND, **(land or {})}["wild"][0],
        **{
            k: v | np.kron(near, np.ones((8, 8), bool)) if k == "yard" and info.get("city") else v
            for k, v in S.foot.items()
            if k not in ("land", "road", "clear")
        },
    )
    return S, info  # חלקות מגודרות רק מאחורי הבית ולצדו: הן מומצאות, ואסור שיתפסו את קדמת התמונה


def houses(S, built, roof, seed, info, U, gate_):
    """בתי העיר שסביב האתר. לפני כל כניסה נשארת רחבה. סביב שער עם מגדלים העיר היא רק בצד של הכיכר, כשהדו"ח
    אומר איפה היא: מעבר לשער זה כבר מחוץ לעיר. מחזיר איפה יש עיר, ברשת של מטר."""
    import city as ct

    tall = (S.mat > 0).any(0)
    busy = tall[::8, ::8] & ~(S.gm == sc.WATER)[::8, ::8]
    clear = built | np.isin(S.gm, (sc.COURT, sc.WATER))[::8, ::8]
    y, x = np.mgrid[: busy.shape[0], : busy.shape[1]] + 0.5
    for g in S.foot["gates"]:
        clear |= np.hypot(x - g[0], y - g[1]) < ct.SQUARE
    q = next((f for f in info["features"] if f["name"] == "square" and f.get("pools")), None)
    side = None
    if (
        gate_
        and info.get("tower")
        and q
        and any(
            f["kind"] == "feature" and f["name"] == "square" and (rp.square(f["quote"]) or {}).get("side") for f in U
        )
    ):
        b = np.where(S.foot["foot"])
        side = (float(b[1].mean() * S.res), float(b[0].mean() * S.res), info["front"])
    ct.put(S, busy, seed, roof, side, clear)
    return S.urban | (ni.distance_transform_edt(S.lot[::8, ::8] == 0) < 12)


def civic(use, w, U, turn=0.0):
    """שער ורחוב עמודים (gate.py): (החלקים של השער או None, המעברים שלאורך הרחוב או None, לאן פונה החזית של
    השער). כשלא נמצא בתוכנית מעבר או שורת עמודים, המבנה נבנה בכללים של בית."""
    if not use or use["name"] not in rp.CIVIC:
        return None, None, None
    import gate, features
    from turn import spin

    if use["name"] == "street":
        return None, gate.walks(w), None
    q = gate.parts(w)
    s = next((v for f in U if f["kind"] == "feature" and f["name"] == "square" and (v := rp.square(f["quote"]))), None)
    return q, None, q and gate.facing(q, spin(*features.DIR[s["side"]], -turn) if s and s["side"] else None)


def lanes(S, foot):
    """איפה עוברת דרך או רחוב, ברשת של מטר: שם לא יעמדו גדר, עץ או חלקה. גם לא בחצר של כנסייה (clear)."""
    k = int(round(1 / S.res))
    im = Image.new("L", tuple(n // k for n in S.n[::-1]))
    d = ImageDraw.Draw(im)
    [d.line([tuple(p) for p in w[:2]], fill=1, width=int(w[2] + 3)) for w in foot.get("ways", ())]
    m = np.asarray(im) > 0
    return np.any([m, *(foot[n][::k, ::k] for n in ("road", "clear") if n in foot)], 0)


def counted(U):
    """כמה חדרים הדו"ח סופר בכל הקומות יחד. None כשהוא לא סופר, או כשהמספר הוא של קומת הקרקע."""
    return next((int(f["v"][0]) for f in U if f["kind"] == "rooms" and f["v"]), None) if rp.all_floors(U) else None


HALLS = rp.HALLS


def use_of(O, U):
    """סוג המבנה: מה שהמשתמש קבע (use.json: שם, או null כשהסוג לא ידוע), ואם לא קבע, מה שכתוב בדו"ח. roof: הגג
    שכתוב בדו"ח. None כשלא ידוע."""
    p = O / "use.json"
    n = json.loads(p.read_text(encoding="utf-8")) if p.exists() else ""
    n = next((f["name"] for f in U if f["kind"] == "use"), None) if n == "" else n
    return (
        dict(
            name=n,
            roof=next((f["name"] for f in U if f["kind"] == "roof"), None),
            dome=next(
                (
                    ("crossing" if re.search(r"crossing|transept", f["quote"].lower()) else True)
                    for f in U
                    if f["kind"] == "dome"
                ),
                False,
            ),
            eye=any(f["kind"] == "eye" for f in U),
        )
        if n
        else None
    )


def setting(O):
    """מה היה סביב האתר: מה שהמשתמש קבע (around.json: city או fields), ואם לא קבע, מה שכתוב בדו"ח. רחוב עמודים
    היה רק בעיר. בלי כל אלה: שדות."""
    a, f = O / "around.json", O / "facts.json"
    v = json.loads(a.read_text(encoding="utf-8")) if a.exists() else ""
    U = json.loads(f.read_text(encoding="utf-8"))["facts"] if f.exists() else []
    return v or (
        "city" if any(q["kind"] == "setting" or q["kind"] == "use" and q["name"] == "street" for q in U) else "fields"
    )


def styled(use, s):
    """סוג המבנה, ועליו מה שגיליון התקופה אומר על הגג של כנסיות: לוחות אבן (slabs) או קמרונות (vault)."""
    q = s.get("church") or {}
    return use and dict(use, slabs=bool(q.get("slabs")), vault=bool(q.get("vault")))


def use_hall(use, wall, full, yard):
    """האולם של כנסייה, סוג הגג שלו והמקור: מה שכתוב בדו"ח, ואם לא כתוב, כלל: קמרונות בתקופה שבנתה אותם, ואחרת
    church.roof."""
    if use["name"] not in HALLS:
        return None
    import church

    h = church.hall(wall, full, yard)
    return h and (
        dict(h, slabs=use.get("slabs", False), dome=use.get("dome", False), eye=use.get("eye", False)),
        use.get("roof") or ("vault" if use.get("vault") else church.roof(h, use.get("slabs", False))),
        sc.TEXT if use.get("roof") else sc.RULE,
    )


def load_plan(O, turned=True):
    """התוכנית שנבחרה, ומה שנלווה לה: גדר חצר וקומה עליונה. תוכנית שנשמרה לפני שהיה יישור מיושרת כאן.
    turned: התוכנית מסובבת כך שהקירות לאורך הסצנה (turn.py). turn: הזווית. raw: התוכנית כמו שהיא, עם הצפון למעלה.
    share: כמה הקיר סביר (sure.shown). trust מלא כשהאחוז נמדד על מבנים אמיתיים, ואחרת זה אחוז ההצעות שיש בהן
    קיר במקום. במבנה שהושלם בחלקים חופפים אין share בכלל. ruled: הקירות המוצעים הם הארכה של מה שנמצא, בלי הרשתות (from_plan.ruled). whole: רואים בתוכנית
    את המבנה כולו, ולכן הקירות הם "בתוכנית" ולא "נחפר". at: איפה כתוב כל לוקוס על התוכנית, כשיש בה מבנה אחד
    (loci.cells). told: המקום של כל מספר שגם הדו"ח מזכיר, ומה הוא אומר עליו (loci.placed). said: התרגום של כל דו"ח
    בעברית (hebrew.parts), כדי להראות את המשפט כמו שנכתב."""
    import loci, straight as st, sure

    p = O / "plan.json"
    c = O / "check.json"
    whole = c.exists() and bool(json.loads(c.read_text(encoding="utf-8")).get("whole"))
    z = np.load(O / "plan.npz")
    A, r = sure.shown(z, str(z["key"])) if "share" in z and "key" in z else (z["share"] if "share" in z else None, None)
    up = z["upper"] if "upper" in z else None
    t = tuple(z["plan"])
    t = t if "fence" in z or "crisp" in z else st.straight(t, z["seen"] if "seen" in z else np.zeros_like(t[0]))
    L = json.loads(p.read_text(encoding="utf-8")).get("loci") if p.exists() and "seen" in z else None
    m = dict(
        fence=z["fence"] if "fence" in z and z["fence"].any() else None,
        upper=None if up is None or not up.any() else up if up.ndim else int(up),
        crisp=True,
        C=np.stack([z["seen"]] * 2) if "seen" in z else None,
        part=z["part"] if "part" in z else None,
        share=A,
        trust=r,
        ruled="ruled" in z,
        whole=whole,
        around=setting(O),
        at=loci.cells(L, z["seen"]) if L is not None and "part" not in z else None,
        told=loci.placed(L, [q.read_text(encoding="utf-8") for q in sorted(O.glob("report_*.txt"))], z["seen"])
        if L
        else None,
        said=[hebrew.parts(q, O, i) for i, q in enumerate(sorted(O.glob("report_*.txt")), 1)],
    )
    if not turned:
        return t, m
    import turn

    q, m = turn.plan(t, m)
    return q, dict(m, raw=t)


def saved(p, key):
    """האם הקובץ נשמר לאותם נתונים בדיוק."""
    if not p.exists():
        return False
    with np.load(p) as z:
        return "key" in z and str(z["key"]) == key


def moved(a, dy, dx):
    """הזזה של מפה באותה רשת. מה שיוצא נחתך."""
    o = np.zeros_like(a)
    h, w = a.shape
    y, x, v, u = max(0, dy), max(0, dx), min(h, h + dy), min(w, w + dx)
    if v > y and u > x:
        o[y:v, x:u] = a[y - dy : v - dy, x - dx : u - dx]
    return o


def keep(p, key, Z, **more):
    """כל ההצעות שמוצגות נשמרות, כדי שהמשתמש יוכל לבחור אחרת בלי להריץ את המודל שוב. Z: [(תוכנית, מה שנחפר,
    גדר, קומה עליונה, בדיקת העובדות)]. more: עוד מפות, אחת לכל הצעה, או None."""
    o = dict(
        plan=[np.stack(z[0]) for z in Z],
        seen=[z[1] for z in Z],
        fence=[z[2] for z in Z],
        upper=[0 if z[3] is None else z[3] for z in Z],
        **{k: v and v[: len(Z)] for k, v in more.items()},
    )
    np.savez_compressed(
        p,
        key=key,
        checks=json.dumps([z[4] for z in Z], ensure_ascii=False),
        **{k: np.stack(v) for k, v in o.items() if v and v[0] is not None},
    )


def settle(O, key):
    """ההצעה שנבנית: הראשונה, או זו שהמשתמש בחר (pick.json) כשהוא ראה את ההצעות האלה. נכתבים התוכנית, בדיקת
    העובדות ומפת הביטחון שלה."""
    import sure

    C, u, of = O / "plan.npz", O / "pick.json", zlib.crc32(key.encode())
    u = json.loads(u.read_text(encoding="utf-8")) if u.exists() else {}
    with np.load(O / "options.npz") as G:
        K = json.loads(str(G["checks"]))
        n = len(K)
        own = [j for j, k in enumerate(K) if k.get("ruled")]
        i = u["i"] if u.get("of") == of and 0 <= u["i"] < n else 0
        q = {
            k: G[k][i]
            for k in ("plan", "seen", "fence", "upper", "part", "share", "chance", "ring", "told", "next")
            if k in G
        }
        c = dict(K[i], option=i, options=n - len(own), of=of, **({"simple": own[0]} if own else {}))
    if c.get("ruled"):
        q = {k: v for k, v in q.items() if k not in ("share", "chance", "ring", "told", "next")}
        q["ruled"] = True  # האחוזים והריבוע לחפירה נבדקו על ההצעות של הרשתות
    if "share" in q:  # trust: כמה מהקירות המוצעים צפויים להיות נכונים, כשזה נמדד למודל הזה
        A, r = sure.shown(q, key)
        c["trust"] = None
        if A is None:  # מבנה שהושלם בחלקים חופפים: אין מספר שאפשר לסמוך עליו, ולכן אין מפת ביטחון
            q = {k: v for k, v in q.items() if k not in ("share", "chance", "ring", "told")}
            (O / "sure.png").unlink(missing_ok=True)  # מפה מבנייה קודמת
        elif r:
            new = q["plan"][0] & (sure.away(q["seen"]) > sure.NEAR)
            c["trust"] = dict(
                r, expect=round(float(A[new].mean())) if new.any() else None, **sure.checked(sure.helped(q))
            )
    if "next" in q:
        c["next"] = next_square()
    if (
        saved(C, key)
        and (O / "check.json").exists()
        and json.loads((O / "check.json").read_text(encoding="utf-8")) == json.loads(json.dumps(c))
    ):
        return
    np.savez_compressed(C, key=key, option=i, crisp=True, **q)
    dump(O / "check.json", c)
    (O / "sure.png").unlink(missing_ok=True)
    if "share" in q:
        certainty(q["plan"], q["seen"], A, q["next"] if c.get("next") else None).save(O / "sure.png")


def frame(P, az=200, el=42, fov=40, size=(1536, 1024), margin=0.88):
    """מצלמה שרואה את כל הנקודות P (x, y, z): מחזיר (עין, נקודת מבט). מתרחקת עד שהכול בפנים."""
    from render3d import orbit

    P = np.array(P, float)
    c = (P.min(0) + P.max(0)) / 2
    t = np.tan(np.radians(fov / 2))
    for d in np.arange(8, 400, 1.0):
        e = np.array(orbit(c, d, az, el))
        f = c - e
        f /= np.linalg.norm(f)
        h = np.cross(f, [0, 0, 1.0])
        h /= np.linalg.norm(h)
        u = np.cross(h, f)
        q = P - e
        z = q @ f
        if (
            (z > 1).all()
            and (np.abs(q @ h / z) < t * margin).all()
            and (np.abs(q @ u / z) < t * margin * size[1] / size[0]).all()
        ):
            break
    return e.tolist(), c.tolist()


def aim(info, az=200.0):
    """כיוון המצלמה: מדרום, ובכנסייה אלכסון שרואים בו את החזית ואת הצד הדרומי יותר."""
    f = info.get("front")
    off = lambda v: abs((v - az + 180) % 360 - 180)
    return dict(az=az if f is None else min(((f + d) % 360 for d in (-35, 35)), key=off))


def outward(S, g, r=0.8):
    """לאן פונה הקיר שבו השער g (x, y במטרים): האזימוט של הניצב שלו, כלפי חוץ. None כשאין שם קיר ברור."""
    k = int(3 * r / S.res)
    y, x = int(g[1] / S.res), int(g[0] / S.res)
    m = np.pad(S.foot["foot"] | S.foot["yard"], k + 1)[y : y + 2 * k + 3, x : x + 2 * k + 3].astype(np.float32)
    d = -np.array([ni.gaussian_filter(m, r / S.res, order=q)[k + 1, k + 1] for q in ((0, 1), (1, 0))]) * r / S.res
    return float(np.degrees(np.arctan2(d[0], -d[1])) % 360) if np.hypot(*d) > 0.1 else None


def along(S, P, info, fov=40, eye=1.7, tilt=2.5):
    """מבט לאורך רחוב עמודים: (עין, נקודת מבט, כיוון השמש). אדם עומד באמצע הרחוב, קצת לפני הקטע שבתוכנית, כך
    שהעמודים הראשונים שהוא רואה הם בשולי התמונה. הוא מביט צפונה, וברחוב שחוצה מזרחה. השמש כמעט מאחוריו, ולכן
    היא מגיעה לשתי שורות העמודים."""
    y, x = np.where(S.foot["road"])
    ns = bool(S.foot["road"].any(1).all())
    P = np.array(P, float)
    lo, hi = P.min(0), P.max(0)
    wide = (np.ptp(x if ns else y) + 1) * S.res
    back = wide / 2 / np.tan(np.radians(fov / 2)) - 6
    mid = float((x if ns else y).mean() + 0.5) * S.res
    at, first, h = (
        ((mid, min(hi[1] + back, S.n[0] * S.res - 1)), (mid, hi[1] - 1), (0.0, -1.0))
        if ns
        else ((max(lo[0] - back, 1.0), mid), (lo[0] + 1, mid), (1.0, 0.0))
    )
    e = np.array([*at, max(sc.ground(S, *at), sc.ground(S, *first)) + eye])
    a = np.radians(tilt)
    b = np.radians(200 if ns else 250)
    info.update(raised=0, along=True)
    return (
        e.tolist(),
        (e + 20 * np.r_[np.array(h) * np.cos(a), np.sin(a)]).tolist(),
        (float(np.sin(b) * 0.766), float(-np.cos(b) * 0.766), 0.62),
    )


FACE, LONG = 12.0, 40.0


def face(P, az):
    """הנקודות שהמצלמה צריכה לראות מול חזית שפונה לאזימוט az. במבנה ארוך מ-LONG מטרים אלה רק FACE המטרים
    הקרובים לחזית: כשכל המבנה בפנים, המצלמה עומדת כל כך רחוק שרואים בעיקר קרקע."""
    d = np.array([np.sin(np.radians(az)), -np.cos(np.radians(az))])
    s = P[:, :2] @ d
    return P if np.ptp(s) <= LONG else np.c_[P[:, :2] + np.maximum(s.max() - FACE - s, 0)[:, None] * d, P[:, 2]]


def stand(S, P, info, fov=40, size=(1536, 1024), eye=1.7):
    """מבט של אדם שעומד מול הכניסה: (עין, נקודת מבט, כיוון השמש). העין 1.7 מ' מעל הקרקע, באלכסון שרואים בו את
    החזית ועוד צד, ובמרחק שבו המבנה כולו בפנים, או רק החזית כשהמבנה ארוך (face).
    הכניסה: החזית של כנסייה, או השער הקרוב למבנה. מבין האלכסונים נבחר זה שבו פחות דברים מסתירים, כולל המדרון,
    ואם אין הבדל, הצד המואר. השמש זזה לשעה שבה החזית מוארת, אבל רק בין זריחה לשקיעה (70 עד 290 מעלות).
    כשגם שם המדרון מסתיר יותר מעשירית מתחתית הקירות, המצלמה עולה מטר אחר מטר, כמו מגג של בית, עד 15 מ'. כמה
    היא עלתה נרשם ב-info['raised']. ברחוב עמודים אין חזית, והמבט הוא לאורכו (along)."""
    if info.get("street") and "road" in S.foot:
        return along(S, P, info, fov, eye)
    P = np.array(P, float)
    c = (P.min(0) + P.max(0)) / 2
    t = np.tan(np.radians(fov / 2))
    door = info.get("front")
    gates = sorted(S.foot.get("gates") or [], key=lambda g: np.hypot(*(np.array(g) - c[:2])))
    d = np.array(gates[0]) - c[:2] if gates else np.array([-1.0, 1.0])
    door = outward(S, gates[0]) if door is None and gates else door
    door = float(np.degrees(np.arctan2(d[0], -d[1])) % 360) if door is None else door
    if info.get("front") is not None:
        P = face(P, door)
        c = (P.min(0) + P.max(0)) / 2
    cell = lambda q: tuple((np.asarray(q)[..., k] / S.res).astype(int).clip(0, S.n[1 - k] - 1) for k in (1, 0))
    full = lambda q: (
        (S.mat[(slice(None), *cell(q))] > 0)
        & (S.lo[(slice(None), *cell(q))] < q[..., 2])
        & (S.hi[(slice(None), *cell(q))] > q[..., 2])
    ).any(0)

    def rows(far, q, m):
        z = far * np.cos(m) + q[:, 2] * np.sin(m)
        return z, (q[:, 2] * np.cos(m) - far * np.sin(m)) / z / (
            t * size[1] / size[0]
        )  # באיזה גובה בתמונה כל נקודה, מ-1- עד 1

    def place(az, up=0):
        h = -np.array([np.sin(np.radians(az)), -np.cos(np.radians(az))])
        side = np.array([h[1], -h[0]])
        for dist in np.arange(8, 400, 0.5):
            e = np.r_[c[:2] - h * dist, 0.0]
            e[2] = sc.ground(S, *e[:2]) + eye + up
            q = P - e
            far, x = q[:, :2] @ h, q[:, :2] @ side
            lo, hi = -0.6, 1.2
            if far.min() < 3 or S.gm[cell(e)] == sc.WATER:
                continue
            for _ in range(30):
                m = (lo + hi) / 2
                z, v = rows(far, q, m)
                lo, hi = (
                    (m, hi) if v.max() / 0.82 + v.min() / 0.55 > 0 else (lo, m)
                )  # הטיית המצלמה: המבנה מתחיל ברבע התחתון של התמונה ונגמר מתחת לקצה העליון
            if v.max() <= 0.82 and (np.abs(x / z) < 0.86 * t).all():
                break
        if dist > 90 and v.min() > -0.45:  # מבנה גדול שנראה מרחוק: בלי זה חצי מהתמונה היא קרקע ריקה
            lo, hi = m, 1.2
            for _ in range(30):
                m = (lo + hi) / 2
                lo, hi = (m, hi) if rows(far, q, m)[1].min() > -0.45 else (lo, m)
        (x0, y0, _), (x1, y1, top) = P.min(0), P.max(0)
        u = np.linspace(0.05, 0.95, 9)
        X, Y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        seen = [np.c_[X, 0 * X + y] for y, k in ((y0, e[1] < y0), (y1, e[1] > y1)) if k] + [
            np.c_[0 * Y + x, Y] for x, k in ((x0, e[0] < x0), (x1, e[0] > x1)) if k
        ]  # הצדדים שפונים למצלמה
        seen = np.concatenate(seen)
        f = np.c_[seen, np.full(len(seen), 0.15 * top)] - e
        w = e + f * np.linspace(0, 1, 300)[:, None, None]
        hill = (sc.grounds(S, w[..., 0], w[..., 1]) > w[..., 2]).any(0).mean()
        q = np.array([(*v, top * z) for v in seen for z in (0.3, 0.6, 0.9)])
        f = q - e
        n = np.linalg.norm(f, axis=1)
        w = np.linspace(0.5, n - 2.5, 160)[..., None]
        hid = full(e + f / n[:, None] * w).any(0).mean()
        return e, e + 20 * np.r_[h * np.cos(m), np.sin(m)], hid, hill

    off = lambda a, b: abs((a - b + 180) % 360 - 180)
    best = min(
        (k for k in (-32, 32, -20, 20, -44, 44)),
        key=lambda k: (round(max(place(door + k)[2:]) * 5), abs(abs(k) - 32), off(door + k, 225)),
    )
    up, (e, look, *_) = next(((u, q) for u in range(16) for q in [place(door + best, u)] if q[3] <= 0.1), None) or min(
        ((u, place(door + best, u)) for u in range(16)), key=lambda q: q[1][3]
    )
    info["raised"] = up
    a = np.radians(np.clip((door + np.sign(best) * 35) % 360, 70, 290))
    return e.tolist(), look.tolist(), (float(np.sin(a) * 0.766), float(-np.cos(a) * 0.766), 0.62)


def court_points(t):
    """החצר לבדה, למבט מקרוב מלמעלה. None כשאין חצר."""
    y, x = np.where(t[2])
    o = origin(t)
    return (
        [(o + a * 0.25, o + b * 0.25, h) for a in (x.min(), x.max()) for b in (y.min(), y.max()) for h in (0, 3.0)]
        if len(y)
        else None
    )


def points(t, info):
    o = origin(t)
    y, x = np.where(t[0] | t[1])
    P = [
        (o + a * 0.25, o + b * 0.25, h)
        for a in (x.min(), x.max())
        for b in (y.min(), y.max())
        for h in (0, info.get("peak", 3.5))
    ]
    return (
        P
        + [
            (f["at"][0] + a, f["at"][1] + b, 0)
            for f in info.get("features", [])
            if "at" in f
            for a in (-4, 4)
            for b in (-4, 4)
        ]
        + [(x, y, 0) for f in info.get("features", []) for q in f.get("pools", []) for x in q[::2] for y in q[1::2]]
    )


def sunny(info, sun=(-0.62, 0.45, 0.62)):
    """כיוון השמש במבט מלמעלה. כשהחזית פונה מזרחה, השמש של הבוקר, אחרת היא הייתה בצל."""
    return (-sun[0], *sun[1:]) if 45 < (info.get("front") or 0) < 135 else sun


def plan_of(O, facts_only):
    """תוכנית חפירה של האתר: מה המודל המקומי קרא עליה, תיקונים של המשתמש, והקירות. None כשאין תוכנית. סיכום
    ותמונת בקרה נשמרים."""
    p = O / "plan_image.png"
    if not p.exists():
        return None
    import from_plan as fp, loci

    c = O / "plan_read.json"
    if not c.exists():
        try:
            q = fp.read(p)
        except (OSError, ValueError, KeyError) as e:
            print("plan read failed", type(e).__name__)
            q = {}
        dump(c, q)
        subprocess.run(["ollama", "stop", "gemma4:26b"], capture_output=True)
    q = json.loads(c.read_text(encoding="utf-8"))
    u = O / "plan_user.json"
    q.update({k: v for k, v in (json.loads(u.read_text(encoding="utf-8")) if u.exists() else {}).items() if v})
    T = [t.read_text(encoding="utf-8") for t in sorted(O.glob("report_*.txt"))]
    q["confirmed"] = loci.confirmed(q.get("along") or [], q.get("labels") or [], T)
    r = fp.excavated(p, q)
    s = dict(
        bar_m=q.get("bar_m"),
        width_m=q.get("width_m"),
        north=q.get("north") or "none",
        ok=r is not None,
        bar_found=bool(fp.bars(p)),
        section=bool(q.get("section")),
    )
    if r is None:
        s["why"] = fp.why(p, q)
        (O / "plan_walls.png").unlink(missing_ok=True)
        if s["why"] == "NO_WALLS":
            w, h = fp.Image.open(p).size
            b = fp.bars(p)
            fp.overlay(
                p,
                np.zeros((h, w), bool),
                None if q.get("width_m") or not b else [b[0].x0, b[0].x1, b[0].y0, b[0].y1],
                O / "plan_walls.png",
            )  # המשתמש יכול לסמן את הקירות ביד
    (O / "parts.png").unlink(missing_ok=True)
    if r is not None:
        import compound as cp

        g = r[0]
        s.update(
            {k: v for k, v in r[2].items() if k not in ("mask", "floor", "known", "ground", "gone")},
            buildings=q.get("buildings") or "auto",
            gap=q.get("gap") or cp.GAP,
            whole=bool(q.get("whole")),
        )
        r[2]["whole"] = s["whole"]
        L = cp.wanted(g, q) if max(g.shape) <= cp.WIDEST else None
        r[2]["parts"] = L
        fp.overlay(
            p,
            r[2]["mask"],
            r[2]["bar"],
            O / "plan_walls.png",
            known=r[2]["known"] if L is None and not s["whole"] else None,
            gone=r[2]["gone"],
        )
        size = [max(g.shape)] if L is None else [cp.span(L == i) for i in range(1, L.max() + 1)]
        s.update(
            fits=s["whole"] or max(size) <= fp.LIMIT,
            limit=round(fp.LIMIT * fp.RES),
            tiles=not s["whole"] and any(fp.FITS < v <= fp.LIMIT for v in size),
        )
        r[2]["tiles"] = s["tiles"]
        if L is not None:
            s.update(count=int(L.max()), lone=max(0, -int(L.min())))
            cp.picture(L).save(O / "parts.png")
        if max(g.shape) > cp.WIDEST:
            s.update(ok=False, too_big=True)
            r = None
    dump(O / "plan.json", s)
    return r


def next_square():
    """מה שנמדד על הריבוע המומלץ (squares.tested), או None. בלי מבחן שעבר על הרשת הזאת היישום לא ממליץ."""
    import squares

    return squares.tested(WEIGHTS.split("+")[0])


def around(r, F, seed=3):
    """השלמה סביב מה שנחפר. מחזיר [(סטייה, תוכנית, הקירות שנחפרו באותה רשת, מקום)], את הקירות של כל ההצעות,
    מונחות לפי הראשונה, ואת from_plan.chance. מבנה שנכנס לרשת אחת מקבל גם את העובדות; גדול יותר מושלם בריבועים
    חופפים ובלעדיהן, ומעל from_plan.LIMIT הוא לא מושלם.
    כשהמשתמש הקיף את השטח שנחפר, ב-r[2]['next'] נרשם הריבוע שכדאי לחפור בו עוד (from_plan.dig_next).
    ההסכמה נמדדת על כל ההצעות כמו שהמודל נתן אותן, כי כך היא נבדקה. שמונה ההצעות שמוצגות עוברות יישור, ופתחים
    בקירות המוצעים נסגרים (straight.py)."""
    import from_plan as fp, straight as st

    g, free, q = r
    if q.get("whole"):
        t, v, s = fp.whole(completer(), g, F, seed=seed, hall=bool(q.get("hall")), yards=not q.get("civic"))
        return [(0.0, t, v, s)], None, None
    if max(g.shape) > fp.LIMIT:
        N = max(200, max(g.shape) + 40)
        s = ((N - g.shape[0]) // 2, (N - g.shape[1]) // 2)
        w = fp.put(g, *s, N)
        return [(0.0, (w, st.area(w), np.zeros_like(w)), w, s)], None, None
    m, more = fp.fitted(completer(), g.shape)
    F = np.zeros_like(F) if "side" in more else F
    Z = fp.complete(m, g, free, F, seed=seed, **more)
    at = Z[0][3]
    if q.get("dug_m2") and "side" not in more and next_square():
        q["next"] = fp.dig_next(m, g, free, F, Z, seed=seed, **more)
    return (
        [(e, st.straight(t, v, free=fp.put(free, *s, len(v))), v, s) for e, t, v, s in Z[:8]],
        np.stack([fp.put(t[0], at[0] - s[0], at[1] - s[1], len(t[0])) for _, t, _, s in Z]),
        fp.chance(m, g, free, F, seed=seed, **more),
    )


def together(r, seed=3):
    """תוכנית של כמה מבנים: כל אחד מושלם לבד (compound.py). מחזיר את ההצעות כמו around, ואת מה
    ש-compound.complete החזיר."""
    import compound as cp

    W = bool(r[2].get("whole"))
    Q = cp.complete(completer(), r[0], r[2]["floor"], r[2]["parts"], seed, whole=W, ground=r[2].get("ground"))
    return (
        [(0.0, t, Q["seen"], None) for t in (Q["shows"][:1] if W else Q["shows"])],
        None if W else Q["agree"],
        None,
        Q,
    )


def certainty(t, seen, share, at=None):
    """מפת הביטחון של ההצעה שנבנית: כחול = נחפר; כתום = קיר מוצע, מבהיר לכהה לפי share. אותם צבעים כמו במודל
    שבדפדפן (app/viewer.js). at: הפינה של הריבוע שכדאי לחפור בו עוד, מסומן במסגרת כהה."""
    a = np.full((*seen.shape, 3), 255.0)
    a[t[1]] = (246, 240, 228)
    a[t[0]] = sc.shades(share[t[0]])
    a[seen] = (40, 90, 170)
    im = Image.fromarray(a.astype(np.uint8)).resize((768, 768), 0)
    if at is not None:
        import squares

        k = 768 / len(seen)
        y, x = (float(v) * k for v in at)
        r = squares.SIDE * squares.CELLS * k
        ImageDraw.Draw(im).rectangle((x, y, x + r, y + r), outline=(28, 36, 44), width=5)
    return im


def dump(p, o):
    p.write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8")


def main(a):
    O = SITES / a.name
    O.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if getattr(a, "plan", None):
        import open_file

        open_file.flat(Image.open(a.plan)).save(O / "plan_image.png")
        (O / "plan_read.json").unlink(missing_ok=True)
    if getattr(a, "bar", None) or getattr(a, "north", None):
        dump(O / "plan_user.json", dict(bar_m=a.bar, north=a.north))
    U, clash = facts_of(a.reports, O)
    text = " ".join(hebrew.text_of(p, O, i) for i, p in enumerate(a.reports, 1))
    J = dict(
        facts=U,
        clash=clash,
        places=period.place(text),
        says=mt.says(text),
        arched=bool(re.search(r"\barched (?:room|chamber|hall|stor)|\btransverse arch", rp.norm(text))),
    )
    dump(O / "facts.json", J)
    said = rp.rows(U)[0, 0] > 0
    dug = plan_of(O, a.facts_only)
    given = (O / "plan_image.png").exists()
    L = [] if said or given else relations_of(a.reports, O)
    L = L if rl.linked(L) and sum(e["n"] for e in L if e["kind"] not in ("court", "portico")) > 1 else []
    dump(
        O / "layout.json",
        dict(
            how="plan" if given else "relate" if L else "sketch",
            spaces=[dict(what=rl.call(e), quote=e["quote"]) for e in L],
        ),
    )
    if a.facts_only:
        return
    import from_plan as fp

    if given and dug is None:
        q = json.loads((O / "plan.json").read_text(encoding="utf-8"))
        sys.exit("TOO_BIG" if q.get("too_big") else q["why"])  # בלי קנה מידה אין מטרים, ובלי קירות אין מבנה
    parts = dug[2].get("parts") if dug else None
    kind = use_of(O, U)
    if dug and dug[2].get("whole") and parts is None and kind and kind["name"] in HALLS:
        dug[2]["hall"] = True
    if dug and dug[2].get("whole") and parts is None and kind and kind["name"] in rp.CIVIC:
        dug[2]["civic"] = True
    F = rp.rows(U, None if L else a.size)
    soft = rp.guessed(U, F)
    wall = next((f["v"][0] for f in U if f["kind"] == "wall_width" and f["v"]), None)
    if not L and not given and not (F[0, 0] or F[2, 5] or F[D_ROOMS:, 5].any() or len(soft) > 1):
        sys.exit("NO_SIZE")  # בלי מידות, בלי יחסים ובלי חדרים אין ממה לבנות
    import facts2_data as D

    key = json.dumps(
        [
            SCORE,
            F.tolist(),
            wall or 0,
            L,
            None
            if dug is None
            else [
                dug[0].shape,
                np.packbits(dug[0]).tolist(),
                zlib.crc32(np.packbits(dug[1]).tobytes()),
                WEIGHTS,
                "straight 4",
                *(["whole"] if dug[2].get("whole") else []),
                *(["hall 3"] if dug[2].get("hall") else []),
                *(["portico 2"] if dug[2].get("whole") and dug[2].get("hall") else []),
                *(["civic 1"] if dug[2].get("civic") else []),
                *([f"mosaic {fp.STRIDE}"] if dug[2].get("tiles") else []),
                *([rp.yard(U)] if rp.yard(U) else []),
            ],
            *([] if parts is None else [zlib.crc32(parts.tobytes())]),
            *(["ruled 1"] if dug is not None and parts is None and not dug[2].get("whole") else []),
        ],
        ensure_ascii=False,
        default=str,
    )
    C = O / "plan.npz"
    G = O / "options.npz"
    if not a.reuse or not (saved(G, key) or saved(C, key)):  # תוכנית שנבנתה לפני שההצעות נשמרו נשארת כמו שהיא
        [(O / f).unlink(missing_ok=True) for f in ("layouts.png", "sure.png", "ruled.png")]
        maps = {}
        base = dict(estimate=a.size, all_floors=rp.all_floors(U))
        up = storeys(U)
        if given:
            Z, A, H, Q = (*around(dug, F), None) if parts is None else together(dug)
            Z = [(e, (*t[:2], np.zeros_like(t[2])), *x) for e, t, *x in Z] if parts is None and rp.yard(U) else Z
            Z = Z[:8]
            at = Z[0][3]
            easy = parts is None and A is not None
            if easy:
                _, first, v, _ = Z[0]
                Z.append((0.0, fp.ruled(v, fp.put(dug[1], *at, len(v)), first[2]), v, at))  # ועוד הצעה, בלי הרשתות
            if Q:
                maps = dict(
                    part=list(Q["parts"]),
                    **(
                        {}
                        if A is None
                        else dict(share=list(Q["near"]), chance=None if Q["odds"] is None else list(Q["odds"]))
                    ),
                )
            elif A is not None:
                q = fp.share(A)
                maps = dict(
                    share=[moved(q, s[0] - at[0], s[1] - at[1]) for *_, s in Z],
                    chance=None
                    if H is None
                    else [fp.put(H, s[0] - fp.PAD, s[1] - fp.PAD, len(t[0]), np.uint8) for _, t, _, s in Z],
                )
            if "share" in maps:
                maps["ring"] = [np.bool_(dug[2].get("dug_m2"))] * len(Z)
                maps["told"] = [np.bool_(parts is None and F[:, 0].any())] * len(Z)  # sure.helped
            if parts is None and dug[2].get("next"):
                maps["next"] = [np.array(dug[2]["next"]) + s for *_, s in Z]
            base.update(
                how="plan",
                buildings=int(parts.max()) if Q else 1,
                left=len(Q["left"]) if Q else 0,
                lone=max(0, -int(parts.min())) if Q else 0,
                guessed=0,
                court_guessed=False,
                sized=True,
                completed=A is not None,
                limit=round(fp.LIMIT * fp.RES),
                tiles=bool(dug[2].get("tiles")),
                whole=bool(dug[2].get("whole")),
                yard=rp.yard(U) if parts is None else "",
            )
            Z = [
                (
                    t,
                    v,
                    None,
                    up,
                    dict(
                        base,
                        facts=check(t, F, D, soft, True) if F[:, 0].any() and v.shape[0] == 128 else [],
                        courts=int(ni.label(t[2])[1]),
                        dug_m2=round(float(v.sum()) / 16, 1),
                        added_m2=round(float((t[0] & ~v).sum()) / 16, 1),
                        **({"ruled": True} if easy and i == len(Z) - 1 else {}),
                    ),
                )
                for i, (_, t, v, _) in enumerate(Z)
            ]
            show = [pic(t, seen=v) for t, v, *_, c in Z if not c.get("ruled")]
            if easy:
                pic(Z[-1][0], 500, Z[-1][1]).save(O / "ruled.png")
        elif L:
            Z = related(L, F)[:8]
            base.update(
                how="relate",
                estimate=None,
                guessed=sum(e["n"] for e in L if not e["v"] and e["kind"] != "court"),
                court_guessed=any(e["kind"] == "court" and not e["v"] for e in L),
                sized=any(e["v"] for e in L),
            )
            show = [pic((t[0] | g, *t[1:])) for _, t, g, _ in Z]
            Z = [
                (t, None, g, storeys(U, L, P, t[0].shape[0], text), dict(base, facts=rl.told(L, P))) for _, t, g, P in Z
            ]
        else:
            import straight as st

            Z, _ = layouts(F, soft=soft, wall=wall)
            print("facts:", D.say(F))
            print("misfit best 6", [round(v, 3) for v, _ in Z[:6]])
            Z = [st.straight(t, np.zeros_like(t[0])) for _, t in Z[:8]]
            show = [pic(t) for t in Z]
            base.update(
                how="sketch",
                guessed=sum(i != 2 for i in soft),
                court_guessed=2 in soft,
                sized=bool(F[0, 0] or F[2, 5] or F[D_ROOMS:, 5].any()),
            )
            Z = [(t, None, None, up, dict(base, facts=check(t, F, D, soft))) for t in Z]
        keep(G, key, Z, **maps)
        if len(show) > 1:
            S = Image.new("RGB", (1040, 520), "white")
            [
                (
                    S.paste(q, (i % 4 * 260, i // 4 * 260)),
                    ImageDraw.Draw(S).text(
                        (i % 4 * 260 + 7, i // 4 * 260 + 3), str(i + 1), (90, 80, 70), ImageFont.load_default(22)
                    ),
                )
                for i, q in enumerate(show)
            ]
            S.save(O / "layouts.png")
    if saved(G, key):
        settle(O, key)
    plan, more = load_plan(O)
    import terrain

    more = dict(more, place=terrain.of(O), use=use_of(O, U), says=J["says"], high=mt.storey(J))
    S, info = build(plan, U, **more)
    north, was = load_plan(O, False)
    M, n = mt.link(north, U, at=was["at"]) if info.pop("links") else [], counted(U)
    dump(O / "features.json", info["features"])
    dump(
        O / "built.json",
        dict(
            use=more["use"] and more["use"]["name"],
            hall=info.get("hall"),
            hall_from=info["hall_from"],
            exposed=info.get("exposed"),
            columns=info.get("columns"),
            dome=info.get("dome", False),
            round=info.get("round", False),
            eye=info.get("round", False) and any(f["kind"] == "eye" for f in U),
            paved=bool(info.get("street") or any(f["name"] == "square" and f["placed"] for f in info["features"]))
            and any(f["kind"] == "paving" for f in U),
            lead=(info.get("hall") == "gable" or info.get("round", False)) and any(f["kind"] == "cover" for f in U),
            gate=dict(lanes=info["lanes"], tower=info["tower"], tower_text=info["tower_text"])
            if info.get("lanes")
            else None,
            street=info.get("street", False),
            city=info.get("city", False),
            front=round(float(info["front"]), 1)
            if info.get("front") is not None and more.get("part") is None
            else None,
            links=mt.named(M),
            rows=[dict(what="חדרים בכל הקומות", asked=str(n), built=str(info["chambers"]), ok=n == info["chambers"])]
            if n and info.get("chambers") and more.get("part") is None
            else [],
        ),
    )
    import section

    [(O / f).unlink(missing_ok=True) for f in ("rooms.png", "section.png")]
    section.sheet(S, info["arches"]).save(O / "section.png")
    if M:
        mt.picture(north, M, None if was["C"] is None else was["C"][0]).save(O / "rooms.png")
    eye, look = frame(points(plan, info), **aim(info))
    info["camera"] = [eye, look]
    print(info)
    import figures
    from render3d import Render, depth_image, look_of, source_image

    look_of(period.told(period.NEUTRAL, U))
    o = figures.shot(S, eye, look, 40, (1536, 1024), sun=sunny(info))
    Image.fromarray(o["rgb"]).save(O / "rgb.png")
    depth_image(o["depth"]).save(O / "depth.png")
    source_image(o).save(O / "src.png")
    np.savez_compressed(O / "view.npz", depth=o["depth"], src=o["src"], mat=o["mat"], normal=o["normal"])
    import mesh

    mesh.save(S, O / "model.bin", (eye, look))  # אותה סצנה, לסיבוב בדפדפן
    if given:
        B, _ = build(plan, U, **dict(more, bare=True), foot=S.foot)
        Image.fromarray(Render(figures.without(B)).shoot(eye, look, 40, (1536, 1024), 2)["rgb"]).save(
            O / "found.png"
        )  # אותה מצלמה ואותה סביבה, בלי אנשים: מה שנחפר, ליד השחזור
    print("done", f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    import speed

    speed.fast()
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("reports", nargs="*")
    a.add_argument("--plan", help="תמונה של תוכנית חפירה עם סרגל קנה מידה")
    a.add_argument("--bar", type=float, help="אורך הסרגל במטרים, אם הקריאה טעתה")
    a.add_argument("--north", help="לאן חץ הצפון מצביע בתמונה: up, right, ...")
    a.add_argument("--size", type=float, nargs=2)
    a.add_argument("--reuse", action="store_true", help="אותה תוכנית שכבר נבחרה, רק סצנה ומבט חדשים")
    a.add_argument("--facts-only", action="store_true")
    main(a.parse_args())

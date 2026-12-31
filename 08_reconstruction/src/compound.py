"""מתחם: תוכנית חפירה שיש בה כמה מבנים. כל מבנה מושלם לבד, וכולם נכנסים לאותה סצנה.

המודל למד מבנה אחד בתוך 32 מטרים. לכן לא מראים לו שני מבנים יחד, אלא רק שהשטח של השכן תפוס ואין בו קירות.
split():     אילו קירות שייכים לאותו מבנה: רצף של קירות, שהמרווח בו הוא עד gap מטרים. המשתמש יכול לשנות את המרווח
complete():  משלים את המבנים מהגדול לקטן. מבנה שכבר הושלם תופס את השטח שלו, ולכן שני מבנים לא נכנסים זה בזה
houses():    בונה כל אחד מהם בתלת-ממד
העובדות מהטקסט לא נכנסות להשלמה: אין דרך בטוחה לדעת לאיזה מבנה כל אחת שייכת. מתקנים שהטקסט מזכיר נכנסים למבנה
הראשי (השטח הסגור הגדול ביותר), וזה נרשם כהנחה.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
import from_plan as fp, straight as st

CAP = fp.FITS
GAP = 4.0
SMALL = 2.0
# תאים: תוכנית גדולה מזה לא נכנסת לרשת אחת של המודל, ולכן בודקים אם יש בה כמה מבנים. מטרים: נבחר על אתרי פיתוח
# (results/compound). מ"ר של קיר: פחות מזה הוא שבר ולא מבנה. תאים: יותר מזה לא נכנס לסצנה
WIDEST = 480


def span(m):
    y, x = np.where(m)
    return int(max(np.ptp(y), np.ptp(x))) + 1


def split(g, gap=GAP):
    """מסכת קירות -> מפה של מספרי מבנים, מהגדול לקטן. שבר קטן מצטרף למבנה שבמרחק של עד פעמיים המרווח; אחרת הוא
    נשאר לבד ומסומן במספר שלילי."""
    L, n = ni.label(ni.distance_transform_edt(~g) * fp.RES <= gap / 2, np.ones((3, 3)))
    L = np.where(g, L, 0)
    a = np.bincount(L.ravel(), minlength=n + 1) * fp.RES**2
    big = sorted((i for i in range(1, n + 1) if a[i] >= SMALL), key=lambda i: -a[i])
    o = np.zeros(g.shape, np.int16)
    for k, i in enumerate(big, 1):
        o[L == i] = k
    D = [ni.distance_transform_edt(o != k) * fp.RES for k in range(1, len(big) + 1)]
    lone = 0
    for i in range(1, n + 1):
        if i in big:
            continue
        m = L == i
        d = [q[m].min() for q in D]
        if d and min(d) <= 2 * gap:
            o[m] = int(np.argmin(d)) + 1
        else:
            lone += 1
            o[m] = -lone
    return o


def wanted(g, q):
    """האם לחלק את התוכנית למבנים. מה שהמשתמש קבע (buildings: one או many, gap) קודם; בלעדיו מחלקים רק תוכנית
    שגדולה מ-30 מ'. מחזיר מפה, או None כשהכול מבנה אחד."""
    how = q.get("buildings")
    if how == "one" or how != "many" and max(g.shape) <= CAP:
        return None
    L = split(g, q.get("gap") or GAP)
    n = int(L.max())
    return L if n > 1 or n == 1 and (L < 0).any() and span(L == 1) <= fp.LIMIT else None


def owner(L, r=4.0):
    """לאיזה מבנה שייך כל תא: הקרוב ביותר, עד r מטרים. 0: לאף אחד."""
    d = np.stack([ni.distance_transform_edt(L != i) for i in range(1, int(L.max()) + 1)]) * fp.RES
    return np.where(d.min(0) <= r, d.argmin(0) + 1, 0)


def canvas(g):
    """צלע הרשת של כל המתחם בתאים, והפינה של התוכנית בתוכה. השוליים: המקום שמבנה בקצה יכול לגדול אליו."""
    N = min(WIDEST + 80, max(200, max(g.shape) + 80))
    return N, ((N - g.shape[0]) // 2, (N - g.shape[1]) // 2)


def complete(m, g, floor, L, seed=3, fill=None, n=None, k=None, whole=False, ground=None):
    """g: קירות שנחפרו, floor: איפה ידוע שיש רצפה, L: מפת המבנים. מחזיר dict: plan (קיר, פנים, חצר), seen,
    part (לאיזה מבנה כל תא שייך; שלילי: שבר שלא הושלם), agree (מידת ההסכמה), shows (שמונה הצעות למתחם כולו),
    parts, near ו-odds (part, from_plan.share ו-from_plan.chance, לכל אחת מהשמונה), left (מבנים שלא הושלמו כי
    הם גדולים מדי).
    whole: המשתמש אמר שרואים בתוכנית את המבנים בשלמותם, ולכן אף קיר לא נוסף (from_plan.whole). ground: השטח
    שהמשתמש הקיף ואמר שנחפר."""
    N, c = canvas(g)
    at = lambda a: fp.put(a, *c, N)
    G = at(g)
    ids = range(1, int(L.max()) + 1)
    own = owner(L)
    n = n or (fp.DRAWN if len(ids) <= 4 else 16 if len(ids) <= 8 else 8)
    k = k or 1
    W = {i: at(L == i) for i in ids}
    f = {i: at(floor & (own == i)) for i in ids}
    H = {i: fp.hull_of(W[i] | f[i]) for i in ids}
    K = {
        i: fp.dug(W[i], f[i]) | (at(ground & (own == i)) if ground is not None else False) for i in ids
    }  # H: השטח של כל מבנה. K: מה שכבר ידוע בתוכו
    empty = lambda: [np.zeros((N, N), bool) for _ in range(3)]
    odds = None if whole or getattr(m, "t0", None) is None else np.zeros((8, N, N), np.uint8)
    shows, parts, near, agree, left, taken = (
        [empty() for _ in range(8)],
        np.zeros((8, N, N), np.int16),
        np.zeros((8, N, N), np.uint8),
        np.zeros((N, N)),
        [],
        np.zeros((N, N), bool),
    )
    F = np.zeros((22, 8), np.float32)
    for i in ids:
        block = ni.binary_dilation(np.any([taken, *(H[j] for j in ids if j > i)], 0), iterations=2) & ~W[i]
        y, x = np.where(H[i])
        y0, x0 = y.min(), x.min()
        b = np.s_[y0 : y.max() + 1, x0 : x.max() + 1]
        Z, likely = [], None
        if whole:
            t, v, s = fp.whole(m, W[i][b], F, 8 if len(ids) <= 4 else 4, seed + i, fill)
            Z = [(0.0, t, v, s)]
        elif max(H[i][b].shape) <= fp.LIMIT:
            M, more = fp.fitted(m, H[i][b].shape)
            q = W[i][b], (K[i] & ~G & ~block)[b], F
            more = dict(more, n=min(n, more["n"]), seed=seed + i, block=(block, y0, x0))
            Z = fp.complete(M, *q, fill=fill, k=k, **more)
            likely = None if odds is None else fp.put(fp.chance(M, *q, **more), y0 - fp.PAD, x0 - fp.PAD, N, np.uint8)
        full = lambda t, s: fp.put(t, y0 - s[0], x0 - s[1], N)
        neat = lambda t, v, s: t if whole else st.straight(t, v, free=fp.put((K[i] & ~G)[b], *s, len(v)))
        Z = sorted(
            Z, key=lambda z: (full(z[1][1], z[3]) & block).sum() > 0.05 * z[1][1].sum()
        )  # הצעה שנכנסת לשכן יורדת לסוף
        if Z:
            V = [full(t[0], s) & ~block | W[i] for _, t, _, s in Z]
            agree, close = np.maximum(agree, np.mean(V, 0)), fp.share(V)
            T = [
                [(full(a, s) & ~block) | (W[i] if j < 2 else False) for j, a in enumerate(neat(t, v, s))]
                for _, t, v, s in Z[:8]
            ]  # ההסכמה: על ההצעות כמו שהמודל נתן אותן. מה שמוצג: אחרי יישור
        else:
            left.append(i)
            close = np.zeros((N, N), np.uint8)
            q = ni.binary_fill_holes(ni.binary_closing(np.pad(W[i], 8), iterations=3)[8:-8, 8:-8]) & ~block
            T = [[W[i], q | W[i], np.zeros((N, N), bool)]]
        for q in range(8):  # גם בהצעות האחרות מבנים לא חופפים: נבחרת ההצעה הבאה שלא נכנסת לשכן, ומה שבכל זאת חורג נחתך
            busy = ni.binary_dilation(parts[q] > 0, iterations=2) & ~W[i]
            over = [float((t[1] & busy).sum() / max(1, t[1].sum())) for t in T]
            k_ = min(range(len(T)), key=lambda j: (over[j] > 0.05, over[j] if over[j] > 0.05 else 0, (j - q) % len(T)))
            t = [a & ~busy for a in T[k_]]
            new = t[0] | t[1]
            parts[q][new], near[q][new] = i, close[new]
            if likely is not None:
                odds[q][new] = likely[new]
            for j in range(3):
                shows[q][j] |= t[j]
        taken |= T[0][0] | T[0][1]
    for i in range(1, -int(L.min()) + 1):
        q = at(L == -i)
        parts[:, q] = -i
        for p in shows:
            p[0] |= q
    return dict(
        plan=tuple(shows[0]),
        seen=G,
        part=parts[0],
        agree=np.where(G, 1.0, agree),
        shows=[tuple(s) for s in shows],
        parts=parts,
        near=near,
        odds=odds,
        left=left,
    )


def picture(L, side=1000):
    """בקרה למשתמש: הקירות שנמצאו בכחול, ומסגרת ומספר סביב כל מבנה. שבר שלא שייך לאף מבנה נשאר בלי מסגרת."""
    L = np.pad(L, 8)
    s = max(2, side // max(L.shape))
    a = np.full((*L.shape, 3), 255, np.uint8)
    H = [ni.binary_dilation(fp.hull_of(L == i), iterations=2) for i in range(1, int(L.max()) + 1)]
    for h in H:
        a[ni.binary_dilation(h) & ~h] = (70, 62, 52)
    a[L > 0] = (40, 90, 170)
    a[L < 0] = (150, 170, 200)
    im = Image.fromarray(a).resize((L.shape[1] * s, L.shape[0] * s), 0)
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=30)
    for i, h in enumerate(H, 1):
        y, x = np.where(h)
        d.text(
            (x.min() * s, y.min() * s),
            str(i),
            fill=(43, 38, 32),
            font=f,
            stroke_width=5,
            stroke_fill="white",
            anchor="mm",
        )
    return im


def chief(t, part, court=False):
    """המבנה הראשי: זה שהשטח הסגור שלו (או החצר שלו) הוא הגדול ביותר. לא זה שנמצאו בו הכי הרבה קירות, כי אולי
    הוא לא הושלם."""
    a = t[2] if court else t[1] & ~t[0]
    return 1 + int(np.argmax([(a & (part == i)).sum() for i in range(1, int(part.max()) + 1)]))


def focus(t, part, court=False):
    """המבנה שמציירים מקרוב."""
    i = chief(t, part, court)
    return tuple(a & (part == i) for a in t)


def houses(S, t, seen, part, o, upper=0, stairs=False, seed=0, hall=None, **k):
    """בונה כל מבנה לבד. הקומה העליונה והמדרגות שהטקסט מזכיר נכנסות למבנה הראשי. שבר, ומבנה גדול מדי שאין בו
    חלל סגור, נשארים קיר נמוך כפי שנחפרו."""
    import scene as sc

    A, main = [], chief(t, part)
    for i in range(1, int(part.max()) + 1):
        m = part == i
        w, full, c = (a & m for a in t)
        A.append(
            sc.house(
                S,
                w,
                full | c,
                o,
                o,
                yard=c,
                known=seen & m,
                cells=np.where(m, hall[0]["cells"], -1)
                if (own := bool(hall) and (hall[0]["mask"] & m).sum() > hall[0]["mask"].sum() / 2)
                else None
                if getattr(t, "cells", None) is None
                else np.where(m, t.cells, -1),
                seed=seed + i,
                upper=upper if i == main else 0,
                stairs=stairs if i == main else False,
                hall=hall if own else None,
                **k,
            )
        )
    if (part < 0).any():
        sc.remains(S, t[0] & (part < 0), o, o)
    g = lambda q, d=0: [a.get(q, d) for a in A]
    return dict(
        exposed=round(sum(g("exposed")), 1),
        columns=sum(g("columns")),
        gates=sum(g("gates", []), []),
        peak=max(g("peak", 3.5)),
        top=max(g("top", 3.0)),
        upper=max(g("upper")),
        rooms=sum(g("rooms")),
        court=any(g("court")),
        doors_plan=sum(g("doors_plan")),
        doors_rule=sum(g("doors_rule")),
        buildings=len(A),
        hall=next((a["hall"] for a in A if a.get("hall")), None),
        front=next((a["front"] for a in A if a.get("front") is not None), None),
        **({"stairs": A[main - 1]["stairs"]} if A[main - 1].get("stairs") else {}),
    )

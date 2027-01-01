"""תוכנית חפירה (תמונה) -> הקירות שנחפרו, במטרים ובמקומם. הכלים הם של שלב 07, והכול רץ על המחשב הזה.

  read():   מודל הראייה המקומי קורא את המספר שעל הסרגל, את כיוון הצפון ואת תוויות הלוקוסים
  walls():  אלגוריתם מודד את הסרגל בפיקסלים ומפריד קירות מטקסט, מרשת ומאבנים בודדות
קיר שנמצא נשאר בדיוק כפי שנמצא: חצי קיר נשאר חצי קיר. ההשלמה היא שלב נפרד ומסומן.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
P7 = R.parent / "07_plan_measure"
sys.path[:0] = [str(R / "src")]
sys.path.append(str(P7 / "src"))
DRAWN = 32  # כמה הצעות הרשת מציירת. שמונה מהן מוצגות (varied). הבדיקה: 06_layout_prior/results/options/notes.md
RES = 0.25
SIDE = 160  # SIDE: צלע הרשת שהמודל אומן עליה, בתאים (40 מ', והחלק שנמצא באמצע)
# תאים. FITS: המבנה הארוך ביותר שנכנס לרשת אחת. LIMIT: הארוך ביותר שמושלם (60 מ'), בריבועים חופפים. STRIDE:
# המרחק ביניהם. שניהם נבדקו על 17 מבנים (results/big/notes.md)
FITS, LIMIT, STRIDE = 118, 240, 64
# הכלל הפשוט (ruled), בתאים: שני קירות שפונים זה לזה מתחברים עד 6 מ', וקיר שנקטע ממשיך 4.5 מ'. האורך נבחר על
# מבני הפיתוח (06_layout_prior/results/app_v4/dev.json)
REACH, GOES = 24, 18
TURN = {
    "up": 0,
    "up-right": 45,
    "right": 90,
    "down-right": 135,
    "down": 180,
    "down-left": 225,
    "left": 270,
    "up-left": 315,
}
# גוני אפור בין נייר לבן לנייר כהה; חלק מהתמונה. ב-132 תמונות של תוכניות ואיורים הנייר היה אחיד. WHITE: נייר
# כהה מזה מולבן. עד 240 הקריאה עובדת גם בלי זה. בגוון 225 המסווג לא מצא אף קיר, ורק קירות שחורים ומלאים נקראו
PAPER, MIXED, WHITE = 30, 0.1, 245


def gray(p):
    """התמונה בגוני אפור, על נייר לבן. כשהנייר אפור (סריקה), או לא אחיד (סריקה אפורה שמונחת על עמוד לבן, או
    צילום שחלקו בצל), כל מקום מחולק בגוון הנייר שסביבו: אחרת האלגוריתם מוצא את הנייר, את המסגרת שלו או את הצל,
    ולא את הקירות. תמונה על נייר לבן לא משתנה."""
    g = np.asarray(Image.open(p).convert("L"))
    k = max(1, round(max(g.shape) / 500))
    n = max(3, max(g.shape) // k // 5)
    a = ni.grey_closing(ni.maximum_filter(g, k)[::k, ::k], size=(n, n))
    if (a < int(a.max()) - PAPER).mean() <= MIXED and np.median(a) >= WHITE:
        return g
    a = np.asarray(Image.fromarray(a).resize(g.shape[::-1], Image.BILINEAR), float)
    return np.clip(g * 255.0 / np.maximum(a, 1), 0, 255).astype(np.uint8)


def read(p):
    """מה שכתוב על התוכנית. דורש את מודל השפה המקומי. labels: המספרים שכתובים ישר. along: מספרים שאולי כתובים
    לאורך קיר, והדו"ח עוד צריך לאשר אותם (loci.confirmed)."""
    import plan_text as pt, read_plan_vlm as rv

    g = gray(p)
    v = rv.read_plan(Path(p))
    B = pt.find_text_boxes(g)
    T = pt.read_boxes(g, B) if B else []
    L = pt.found(B, T)
    return dict(
        bar_m=v["scale_bar_total_m"],
        north=v["north_arrow_direction"],
        style=v["wall_drawing_style"],
        section=v["contains_section_drawing"],
        drawings=pictured(p, v),
        labels=L,
        along=along(g, L),
        text_boxes=[list(b) for b, t in zip(B, T) if t],
    )


def along(g, L):
    """plan_text.aside. כשמודל השפה לא עונה אין מועמדים, ומה שכבר נקרא נשאר."""
    import plan_text as pt

    try:
        return pt.aside(g, L)
    except (OSError, ValueError, KeyError) as e:
        print("no numbers along the walls", type(e).__name__)
        return []


def pictured(p, v):
    """כל הציורים שבתמונה, כשמצויר בה משהו חוץ מהתוכנית (drawings.py). אם מודל השפה לא עונה כמו שצריך, הכול
    נחשב תוכנית, כמו קודם."""
    import drawings as dr

    try:
        L = dr.find(p) if v["contains_section_drawing"] else []
    except (OSError, ValueError, KeyError) as e:
        print("drawings failed", type(e).__name__)
        return []
    try:
        return [dict(d, seen=s) for d, s in zip(L, dr.judge(Image.open(p), L))]
    except (OSError, ValueError, KeyError) as e:
        print("no second opinion", type(e).__name__)
        return L  # בלי דעה שנייה הדף לא ממליץ להפריד, והמשתמש בוחר


def drawings_of(q):
    """הציורים שמפרידים ביניהם: רק כשהמשתמש ביקש למדוד רק את התוכנית (split='plan'). הפרדה בלי לשאול נבדקה
    פעמיים ונכשלה, כי באיורים אחדים היא מחקה גם חלק מהתוכנית (results/drawings/notes.md)."""
    return (q.get("drawings") or []) if q.get("split") in ("plan", True) else []


_graph = None


def graph():
    """הגרסה שעברה את הקריטריונים בשלב 07 (v5.2). הקובץ אומן על ציורים מלאכותיים בלבד."""
    global _graph
    if _graph is None:
        from plan_graph import GraphModel

        _graph = GraphModel.load(P7 / "models/plan_graph_v5.pkl").with_thresholds(0.5, 0.7, "between")
    return _graph


def bars(p):
    from plan_cv import binarize, find_scale_bars

    g = gray(p)
    return find_scale_bars(binarize(g)) if g.min() < g.max() else []  # בתמונה בצבע אחד אין סף בין דיו לנייר


def solid(g, s):
    """תוכנית שבה הקיר הוא פס שחור מלא, כמו אצל Butler: הפסים העבים בלבד, בלי כיתוב, מדרגות וקווים. None
    כשהתוכנית לא מצוירת כך (למשל אבן אחר אבן)."""
    from plan_cv import _open_r, binarize

    ink = binarize(g)
    t = _open_r(ink, max(3.0, 0.13 * s))
    area = lambda m: (lambda L: (L, np.r_[0, np.bincount(L.ravel())[1:] / s**2]))(ni.label(m)[0])
    if t.sum() < 0.4 * ink.sum():
        return None
    _, a = area(t)
    if a[a > 1.5].sum() < 0.6 * a.sum():
        return None
    L, a = area(ni.binary_dilation(t, iterations=2) & ink)
    return alone(a[L] >= 0.35, s)


def alone(m, s):
    """בלי שברים של ציורים אחרים מאותו עמוד (חתך, חזית, כיתוב). חתיכות שהמרחק ביניהן עד 2 מ' הן קבוצה אחת.
    קבוצה שכולה מחוץ למבנה הגדול, קטנה מעשירית ממנו, ושהקווים שלה דקים בחמישית לפחות מהקירות שלו, היא לא קיר.
    הספים נמדדו על 20 סריקות (results/read_scans)."""
    C, n = ni.label(ni.distance_transform_edt(~m) <= s)
    if n < 2:
        return m
    A = np.bincount(C[m], minlength=n + 1)
    k = A.argmax()
    d = ni.distance_transform_edt(m)
    top = m & (d == ni.maximum_filter(d, 5))
    w = ni.median(d, np.where(top, C, 0), np.arange(n + 1))
    near = np.unique(C[m & hull_of(m & (C == k))])
    return m & ~np.isin(C, [j for j in range(1, n + 1) if j not in near and A[j] < 0.1 * A[k] and w[j] < 0.8 * w[k]])


# מטרים בין שטחי חפירה נפרדים; פיקסלים למטר שמתחתיהם קו בציור עבה מקיר; מטרים שנכנסים לסצנה אחת
APART, COARSE, MOST = (20, 12, 8, 5, 3), 3.0, 120.0


def scale(p, q, bar_m=None):
    """(פיקסלים למטר, הסרגלים שנמצאו). None במקום המספר כשאין קנה מידה: בלעדיו אין מטרים."""
    B, m, W = bars(p), bar_m or q.get("bar_m"), q.get("width_m")
    if W and W > 0:
        return Image.open(p).size[0] / W, B
    return (B[0].length_px / m if B and m and m > 0 else None), B


def why(p, q):
    """למה אין מה למדוד בתוכנית: אין קנה מידה, הציור קטן מדי, או שלא נמצאו בו קירות."""
    s, _ = scale(p, q)
    return "NO_SCALE" if s is None else "COARSE" if s < COARSE else "NO_WALLS"


def area(m, s, ring, north=None):
    """תוכנית של אתר שלם, שרחבה מ-MOST מטר: נשאר שטח חפירה אחד. מה שהמשתמש הקיף, ובלעדיו השטח שנמצאו בו הכי
    הרבה קירות. שטחים נפרדים רחוקים זה מזה לפחות APART[i] מטר, המרחק הגדול ביותר שנותן שטח שנכנס.
    מחזיר (הקירות, {areas: כמה שטחים יש, בלי שאריות קטנות כמו הכיתוב של הסרגל, share: חלק הקירות שנשאר,
    ringed, of_m: גודל התוכנית כולה}). כשהתוכנית נכנסת כולה, או כשאין בה שטח שנכנס: (m, None)."""

    def span(a):
        y, x = np.where(upright(a, [], north)[0])
        return [round(float(np.ptp(v) + 1) / s, 1) for v in (x, y)] if len(y) else [0.0, 0.0]

    whole = span(m)
    if max(whole) <= MOST:
        return m, None
    if ring.any() and (k := m & ni.binary_dilation(ring, iterations=max(1, int(s)))).any() and max(span(k)) <= MOST:
        return k, dict(areas=0, share=round(float(k.sum() / m.sum()), 2), ringed=True, of_m=whole)
    d = ni.distance_transform_edt(~m)
    for gap in APART:
        L, n = ni.label(d <= gap * s / 2, np.ones((3, 3)))
        c = np.bincount(L[m], minlength=n + 1)
        k = m & (L == int(c.argmax()))
        if max(span(k)) <= MOST:
            return k, dict(
                areas=int((c >= 0.1 * c.max()).sum()),
                share=round(float(k.sum() / m.sum()), 2),
                ringed=False,
                of_m=whole,
            )
    return m, None


def walls(p, q, bar_m=None):
    """מסכת הקירות בפיקסלים ופיקסלים למטר. קנה המידה: מהסרגל, או מרוחב התמונה כשהמשתמש נתן אותו. None כשאין
    קנה מידה: בלעדיו אין מטרים."""
    from plan_cv import structure_mask

    g = gray(p)
    W = q.get("width_m")
    s, B = scale(p, q, bar_m)
    if s is None or s < COARSE:
        return None
    if g.min() == g.max():
        return dict(
            gone=None, mask=np.zeros(g.shape, bool), px_per_m=s, bar=None, scale=None, thickness=None
        )  # דף ריק: המשתמש יכול לצייר עליו את הקירות
    box = [B[0].x0, B[0].x1, B[0].y0, B[0].y1] if B else None
    import drawings as dr

    g, gone = dr.wipe(g, drawings_of(q), [box] if box else [])
    f = solid(g, s)
    if f is not None:
        return dict(gone=gone, mask=f, px_per_m=s, bar=None if W else box, scale=box, thickness=thick(f, s))
    r = structure_mask(
        g,
        s,
        exclude=[tuple(box)] if B else [],
        style=q.get("style"),
        text_boxes=q.get("text_boxes", []),
        graph=graph(),
        loci=q.get("labels", []),
    )
    return dict(
        gone=gone,
        mask=r.mask,
        px_per_m=s,
        bar=None if W else box,
        scale=box,
        thickness=r.stats.get("thickness_median_m"),
    )


def thick(m, s):
    """עובי הקיר האופייני במטרים: פעמיים המרחק מהציר לשפה."""
    d = ni.distance_transform_edt(m)
    top = m & (d == ni.maximum_filter(d, 5))
    return float(2 * np.median(d[top]) / s) if top.any() else None


def grid(mask, s, fill=0.45):
    """פיקסלים -> תאים של 0.25 מ'. תא הוא קיר כשכמעט חצי ממנו קיר. מחזיר (מסכה, פיקסל הפינה)."""
    k = s * RES
    H, W = (int(np.ceil(v / k)) for v in mask.shape)
    y = np.minimum((np.arange(mask.shape[0]) / k).astype(int), H - 1)
    x = np.minimum((np.arange(mask.shape[1]) / k).astype(int), W - 1)
    c = np.zeros((H, W))
    n = np.zeros((H, W))
    np.add.at(c, (y[:, None], x[None]), mask)
    np.add.at(n, (y[:, None], x[None]), 1)
    return c / np.maximum(n, 1) >= fill


def floors(w, labels, s, r=0.75):
    """איפה ידוע שאין קיר: סביב תווית L (לוקוס של רצפה), ובכל חדר סגור שיש בו תווית כזאת. מקום בלי קיר ובלי
    תווית הוא לא ראיה שלא היה שם קיר."""
    o = np.zeros_like(w)
    L, n = ni.label(~w)
    edge = set(np.concatenate([L[0], L[-1], L[:, 0], L[:, -1]]).tolist())
    yy, xx = np.mgrid[: w.shape[0], : w.shape[1]]
    for l in labels:
        if l["kind"] == "W":
            continue
        x, y = (l["box"][0] + l["box"][2]) / 2 / s / RES, (l["box"][1] + l["box"][3]) / 2 / s / RES
        i, j = int(y), int(x)
        if not (0 <= i < w.shape[0] and 0 <= j < w.shape[1]) or w[i, j]:
            continue
        o |= (np.hypot(yy + 0.5 - y, xx + 0.5 - x) <= r / RES) & ~w
        if L[i, j] not in edge:
            o |= L == L[i, j]
    return o


def on_scale(l, box):
    """מספר שכתוב ליד סרגל קנה המידה הוא לא תווית של רצפה. box: הסרגל (x0, x1, y0, y1), או None."""
    a, b, c, d = l["box"]
    x, y, w, h = (a + c) / 2, (b + d) / 2, c - a, d - b
    return bool(box) and box[0] - 2 * w <= x <= box[1] + 2 * w and box[2] - 4 * h <= y <= box[3] + 4 * h


def crop(*A):
    """חותך את כל המסכות לתיבה של הראשונה."""
    y, x = np.where(A[0] | (A[1] if len(A) > 1 else False))
    return [a[y.min() : y.max() + 1, x.min() : x.max() + 1] for a in A]


def put(a, dy, dx, N=128, dtype=bool):
    """מניח מסכה קטנה ברשת NxN כשהפינה שלה ב-(dy, dx). מה שחורג נחתך."""
    o = np.zeros((N, N), dtype)
    h, w = a.shape
    y0, x0, y1, x1 = max(0, dy), max(0, dx), min(N, dy + h), min(N, dx + w)
    if y1 > y0 and x1 > x0:
        o[y0:y1, x0:x1] = a[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
    return o


def spots(shape, size, n, r, N=128):
    """n מקומות שונים לחלק שנחפר בתוך הבית, שיושב סביב מרכז הרשת. size: הערכת המידות בתאים, או None כשאין.
    הציר הארוך לא ידוע, ולכן מנסים את שניהם."""
    h, w = shape
    o = []
    for k in range(n):
        if size is None:
            H, W = h * r.uniform(1, 2), w * r.uniform(1, 2)
        else:
            H, W = (min(size), max(size)) if (k % 2 == 0) == (w >= h) else (max(size), min(size))
        a, b = min(max(0, H - h) / 2, max(0, N - 4 - h) / 2), min(max(0, W - w) / 2, max(0, N - 4 - w) / 2)
        o.append((int(round((N - h) / 2 + r.uniform(-a, a))), int(round((N - w) / 2 + r.uniform(-b, b)))))
    return o


PAD = 100  # השוליים סביב החלק שנחפר ב-local, בתאים


def local(t, s, shape, dtype=bool):
    """מסכה ברשת הבית -> אותה מסכה סביב החלק שנחפר, כדי להשוות בין דגימות שהניחו אותו במקומות שונים."""
    return put(t, PAD - s[0], PAD - s[1], 2 * PAD + max(shape), dtype)


def window(t, v, s, N=128):
    """תוכנית שהושלמה ברשת גדולה -> רשת של 32 מ' שהמבנה באמצעה. מבנה גדול מזה נחתך, אבל מה שנחפר נשאר תמיד בפנים."""
    y, x = np.where(t[0] | t[1] | v)
    a, b = np.where(v)
    d = [
        int(np.clip(N // 2 - (p.min() + p.max() + 1) // 2, 1 - q.min(), N - 2 - q.max()))
        if np.ptp(p) >= N - 2
        else N // 2 - (p.min() + p.max() + 1) // 2
        for p, q in ((y, a), (x, b))
    ]
    return tuple(put(q, *d, N) for q in t), put(v, *d, N), (s[0] + d[0], s[1] + d[1])


def fitted(m, shape):
    """(מודל, מה להוסיף ל-complete) למבנה בגודל הזה. מה שנכנס לרשת אחת רץ כרגיל. מבנה גדול יותר רץ בריבועים
    חופפים (mosaic.py), עם שמונה מטרים פנויים מכל צד."""
    if max(shape) <= FITS:
        return m, dict(n=DRAWN)
    from mosaic import Mosaic

    return Mosaic(m, tile=SIDE, stride=STRIDE), dict(side=int(np.ceil((max(shape) + 64) / 16) * 16), n=min(16, DRAWN))


def mixed(m):
    """הסגנון של המודל (mean_start.style) אם חלק מההצעות שלו מגוונות, או כלום."""
    z = getattr(m, "style", ())
    return z if len(z) > 4 and any(z[i] for i in (0, 2, 4)) else ()


def inputs(w, free, F, n, seed=3, block=None, side=None):
    """מה שהמודל מקבל: (n מקומות של w ברשת, (n, 2, צלע, צלע) קירות ומה שידוע). ברשת של 32 מ' המקום של החפירה
    בתוך המבנה לא ידוע, ולכן מנסים n מקומות; ברשת גדולה יותר היא באמצע, ויש מקום לכל הכיוונים."""
    side = side or SIDE
    size = F[0, 1:3] * 4 if F[0, 0] else None
    S = (
        spots(w.shape, size, n, np.random.default_rng(seed))
        if side == 128
        else [((side - w.shape[0]) // 2, (side - w.shape[1]) // 2)] * n
    )
    busy = lambda s: put(block[0], s[0] - block[1], s[1] - block[2], side) if block else False
    return S, np.stack([np.stack([put(w, *s, side), put(w | free, *s, side) | busy(s)]) for s in S])


def guess(m, w, free, F, n, seed, block, side):
    """מה הרשת הרגילה אומרת: (המקומות של w ברשת, מה שהיא קיבלה, הסיכוי לקיר בכל תא). כשכל המקומות זהים, פעם אחת."""
    import torch

    S, C = inputs(w, free, F, n, seed, block, side)
    S, C = (S, C) if len(set(S)) > 1 else (S[:1], C[:1])
    d = next(m.parameters()).device
    return (
        S,
        C,
        m.mean(torch.from_numpy(C).float().to(d), torch.from_numpy(np.repeat(F[None], len(C), 0)).float().to(d))[:, 0]
        .float()
        .cpu()
        .numpy(),
    )


def dig_next(m, w, free, F, Z, n=16, seed=3, block=None, side=None, **_):
    """הריבוע של 5 על 5 מטר שכדאי לחפור בו עוד: השורה והעמודה של פינתו, בתאים, יחסית לפינה של w. None כשאין
    ריבוע מותר. Z: ההצעות מ-complete.
    זה המקום שבו הרשת הרגילה הכי פחות בטוחה. free חייב להיות כל השטח שנחפר, ולכן זה נכון רק אחרי שהמשתמש הקיף
    אותו. הבדיקה: 06_layout_prior/results/next_dig/criteria.md."""
    import squares

    S, C, p = guess(m, w, free, F, n, seed, block, side)
    s = S[0]
    q = squares.advise(
        p[0], np.mean([put(t[0] | t[1], s[0] - o[0], s[1] - o[1], len(p[0])) for _, t, _, o in Z], 0), C[0][1]
    )
    return None if q is None else tuple(squares.CELLS * a - b for a, b in zip(q, s))


def chance(m, w, free, F, n=16, seed=3, block=None, side=None, **_):
    """במודל של שתי רשתות (mean_start.py): הסיכוי שיש קיר עד חצי מטר מכל תא, 0 עד 100, לפי הרשת הרגילה. במסגרת
    של local. בדיפוזיה לבדה: None.
    כל ההצעות יוצאות מהניחוש הזה, ולכן הן מסכימות ביניהן בקלות רבה מדי. הניחוש עצמו אומר טוב מהן כמה קיר סביר
    (results/place/criteria_sure.md)."""
    if getattr(m, "t0", None) is None:
        return None
    S, _, p = guess(m, w, free, F, n, seed, block, side)
    at = lambda a: np.sum([local(q, s, w.shape, float) for q, s in zip(a, S)], 0)
    q = at(p) / np.maximum(at(np.ones_like(p)), 1)
    return np.round(100 * ni.maximum_filter(q, footprint=np.hypot(*np.mgrid[-2:3, -2:3]) <= 2)).astype(np.uint8)


def complete(m, w, free, F, n=16, k=1, seed=3, gw=1.0, fill=None, block=None, side=None):
    """w: קירות שנחפרו. free: איפה ידוע שאין קיר. F: עובדות מהטקסט (22, 8). מחזיר [(סטייה מהעובדות, תוכנית
    (קיר, פנים, חצר), הקירות שנחפרו באותה רשת, מקום)], וההצעה שמוצגת ראשונה.
    block: (שטח שתפוס בידי מבנים אחרים, השורה והעמודה שבהן w מתחיל בתוכו). המודל רואה אותו כשטח ידוע בלי קירות.
    side: צלע הרשת בתאים (inputs).
    קיר שנחפר נשאר תמיד, גם אם המודל ניתק אותו מהמבנה. הראשונה: דירוג ההתאמה לעובדות ועוד דירוג הדמיון לשאר
    ההצעות. התאמה לעובדות בלבד בחרה גרוע (results/plan_input/criteria.md). אחריה שבע שמייצגות דרכים אחרות
    להשלים (varied), ואז כל השאר לפי אותו סדר.
    במודל שיש לו סגנון (mean_start.style) חצי מהציורים רגילים וחצי מגוונים, והראשונה נבחרת רק מהרגילים. הצעה
    שיש בה גוש קיר באה אחרי כל האחרות. הבדיקה: 06_layout_prior/results/options/notes.md."""
    import facts2_data as D, straight as st
    from from_report import clean, misfit

    if fill is None:
        from sketch import fill
    side = side or SIDE
    S, C = inputs(w, free, F, n, seed, block, side)
    z = mixed(m)
    calm = (n * k + 1) // 2 if z else n * k
    which = dict(which=[0] * calm + [int(z[3])] * (n * k - calm)) if z else {}
    P = fill(
        m,
        np.repeat(C, k, 0),
        np.repeat(F[None], n * k, 0),
        [seed + 1000 * j for j in range(n * k)],
        gw,
        *([8] if side > 192 else []),
        **which,
    )
    o = []  # רשת גדולה: פחות הצעות בכל פעם, בגלל הזיכרון של כרטיס המסך
    for j, p in enumerate(P):
        v, s = C[j // k][0], S[j // k]
        q = clean(p, v)
        if q is not None:
            t = (q[0] | v, q[1] | v, q[2] & ~v)
            if side != 128 and max(w.shape) <= FITS:
                t, v, s = window(t, v, s)  # חפירה גדולה מ-30 מ' נשארת ברשת הגדולה
            o.append([misfit(t, F, D) if F[:, 0].any() else 0.0, t, v, s, j < calm])
    if len(o) < 2:
        return [tuple(q[:4]) for q in o]
    W = np.stack([local(t[0], s, w.shape) for _, t, _, s, _ in o])
    M = alike(W)
    e, usual = np.array([q[0] for q in o]), np.array([q[4] for q in o])
    good = np.array([not st.lumps(t[0], v).any() for _, t, v, _, _ in o])
    rank = lambda v: v.argsort(kind="stable").argsort()

    def order(I):
        far = 1 - (M[np.ix_(I, I)].sum(1) - M.diagonal()[I]) / max(1, len(I) - 1)
        return I[np.argsort(rank(far) + rank(e[I]) if F[:, 0].any() else far, kind="stable")]

    a = order(np.flatnonzero(next(q for q in (usual & good, usual, good, good | True) if q.any())))[0]
    ok = np.union1d(np.flatnonzero(good), [a])
    show = [int(ok[i]) for i in varied(M[np.ix_(ok, ok)], [int(np.searchsorted(ok, a))])]
    rest = [int(j) for j in order(np.arange(len(o))) if j not in show]
    return [tuple(o[j][:4]) for j in (*show, *sorted(rest, key=lambda j: not good[j]))]


def ruled(v, free, court=None):
    """השלמה בלי הרשתות: רק הארכה ישרה של הקירות שנמצאו (real_dig.extend). בחפירות אמיתיות הכלל הזה היה טוב
    לפחות כמו הרשתות (06_layout_prior/results/app_v4/criteria_3.md, R-2), ולכן הוא מוצע לידן.
    v: הקירות שנמצאו. free: איפה ידוע שאין קיר. court: החצר לפי הצעה של הרשתות. הכלל לא יודע מה היה חצר, ולכן
    חלל סגור שרובו בתוך החצר הזאת נשאר פתוח."""
    import scene, straight as st
    from real_dig import extend

    w = extend(np.stack([v, v | free]), REACH, GOES)
    w, full, _ = st.straight((w, w, np.zeros_like(w)), v, free=free)
    L = scene.rooms(w, full)
    return (
        w,
        full,
        np.zeros_like(w) if court is None else np.isin(L, [i for i in np.unique(L)[1:] if court[L == i].mean() > 0.5]),
    )


def alike(W):
    """(n, n): כמה כל שתי הצעות דומות, מ-0 עד 1. שני קירות מתאימים כשהם עד חצי מטר זה מזה."""
    d = [ni.binary_dilation(x, iterations=2) for x in W]
    M = np.array([[2 * (a & e).sum() / max(1, a.sum() + b.sum()) for b, e in zip(W, d)] for a in W])
    return M


def varied(M, order, n=8):
    """אילו n הצעות להציג: הראשונה בסדר נשארת ראשונה, ובכל צעד נוספת זו שהכי מקרבת את כל הציורים להצעה מוצגת
    שדומה להם. כך כל דרך להשלים את המבנה מקבלת נציג, ולא רק הדרך השכיחה."""
    A = (M + M.T) / 2
    np.fill_diagonal(A, 1)
    o = [int(order[0])]
    near = A[o[0]]
    while len(o) < min(n, len(A)):
        g = np.maximum(A, near).sum(1)
        g[o] = -1
        o.append(int(np.argmax(g)))
        near = np.maximum(near, A[o[-1]])
    return o


def share(V):
    """באיזה אחוז מההצעות יש קיר עד חצי מטר מכל תא. V: הקירות של כל הצעה, באותה רשת."""
    return np.round(100 * np.mean([v.any() & (ni.distance_transform_edt(~v) <= 2) for v in V], 0)).astype(np.uint8)


def whole(m, w, F, n=8, seed=3, fill=None, hall=False, yards=True):
    """המשתמש אמר שרואים בתוכנית את המבנה כולו: אף קיר לא נוסף, ולכן גם אין הגבלה על הגודל. חלל שקירות סוגרים
    אותו מקבל גג, גם כשיש בהם פרצות של עד 3 מ'. חלל פתוח נשאר בלי גג.
    המודל אומר רק איזה חלל סגור היה חצר, כשכל השאר ידוע לו: החלל שההסתברות שלו כפול השטח שלו היא הגדולה ביותר,
    אם ההסתברות היא 0.2 לפחות, וכל חלל שהיא בו יותר מחצי.
    נבדק על בתי הפיתוח של שבטה (results/straight/courts.md). מחזיר (תוכנית, הקירות באותה רשת, מקום).
    hall: כנסייה או בית כנסת. החללים והשערים שלהם אחרים (church.parts, church.closed), האולם אף פעם לא חצר,
    וחצר שהטקסט נותן את המידות שלה (F[2]) היא החלל שמתאים להן. כשהטקסט לא מזכיר חצר, רק חלל רחב מאוד
    (church.OPEN) נשאר פתוח: קפלה היא לא חצר.
    yards: האם לחפש חצר. לשער ולרחוב אין חצר, והמודל לא נשאל."""
    import church, scene, straight as st

    big = max(w.shape) > FITS
    N = max(SIDE, int(np.ceil((max(w.shape) + 24) / 16) * 16)) if big else SIDE
    s = tuple((N - k) // 2 for k in w.shape)
    v = put(w, *s, N)
    if not yards:
        t = (v, st.area(v), np.zeros_like(v))
        return (t, v, s) if big or N == 128 else window(t, v, s)
    if fill is None:
        from sketch import fill
    if big:
        from mosaic import Mosaic

        m = Mosaic(m, tile=SIDE, stride=48)  # כאן המודל רק מחפש חצר. התשובות נבדקו בעין במרווח הזה
    P = fill(
        m,
        np.repeat(np.stack([v, np.ones_like(v)])[None], n, 0),
        np.repeat((np.zeros_like(F) if big else F)[None], n, 0),
        [seed + 1000 * j for j in range(n)],
        1.0,
        **(dict(which=[0] * n) if mixed(m) else {}),
    )
    full = church.closed(v) if hall else st.area(v)
    if hall:
        import gate

        full = full | gate.porticoes(v, ~full & ~v)[0]  # סטיו לאורך הקיר, מבחוץ
    L = church.parts(v, full) if hall else scene.rooms(v, full)
    told = church.court(L, v, F[2]) if hall else None
    h = church.hall(v, full, None if told is None else L == told, L) if hall else None
    nave = int(np.bincount(L[h["mask"]]).argmax()) if h else 0
    p = P[:, 2].mean(0)
    at = {i: (float(p[L == i].mean()), int((L == i).sum())) for i in np.unique(L)[1:]}
    best = max(at, key=lambda i: at[i][0] * at[i][1], default=None) if told is None else 0
    disc = (h["disc"] or {}).get("id", 0) if h else 0
    wide = (
        {i for i in at if i != nave and church.span((L == i) & ~(disc > 0 and h["cells"] == disc)) > church.OPEN}
        if h
        else set()
    )  # wide: חלל שאף קורה לא מגשרת עליו
    t = (
        v,
        full,
        np.isin(
            L,
            [
                i
                for i, (q, _) in at.items()
                if i == told or i in wide or (not hall or F[2, 0]) and i != nave and q > (0.2 if i == best else 0.5)
            ],
        ),
    )
    return (t, v, s) if big or N == 128 else window(t, v, s)


def hull_of(m):
    """המצולע הקמור של המסכה, כמסכה."""
    from scipy.spatial import ConvexHull, QhullError
    from PIL import ImageDraw

    y, x = np.where(m)
    P = np.stack([x, y], 1)
    try:
        P = P[ConvexHull(P).vertices]
    except QhullError:
        return m.copy()  # קיר אחד ישר בעובי תא: אין שטח סביבו
    im = Image.new("L", m.shape[::-1])
    ImageDraw.Draw(im).polygon([tuple(map(int, p)) for p in P], fill=1)
    return np.asarray(im) > 0


def upright(m, labels, north):
    """מסובב את המסכה ואת מרכזי התוויות כך שהצפון למעלה. חץ שלא נמצא: מניחים שהצפון כבר למעלה."""
    a = TURN.get(north, 0)
    H, W = m.shape
    if a % 90 == 0:
        o = np.rot90(m, a // 90)
    else:
        o = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).rotate(a, expand=True, resample=Image.NEAREST)) > 0
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    L = []
    for l in labels:
        x, y = (l["box"][0] + l["box"][2]) / 2 - W / 2, (l["box"][1] + l["box"][3]) / 2 - H / 2
        u, v = x * c + y * s + o.shape[1] / 2, -x * s + y * c + o.shape[0] / 2
        L.append(dict(l, box=[u, v, u, v]))
    return o, L


def overlay(p, m, bar, out, side=1400, known=None, gone=None):
    """התוכנית שהמשתמש נתן: בכחול מה שזוהה כקיר (אותו כחול של "נחפר" בכל המערכת), במסגרת אדומה הסרגל שנמדד,
    ומואפר מה שלא ידוע אם נחפר."""
    from PIL import ImageDraw

    a = np.asarray(Image.open(p).convert("RGB")).astype(np.float32)
    if known is not None:
        u = ~(known | m)
        a[u] = a[u] * 0.62 + np.array([150, 160, 165]) * 0.38
    if gone is not None:
        a[gone] = a[gone] * 0.3 + 235 * 0.7  # ציור אחר, שלא נמדד
    a[m] = a[m] * 0.4 + np.array([40, 90, 170]) * 0.6
    im = Image.fromarray(a.astype(np.uint8))
    if bar:
        ImageDraw.Draw(im).rectangle((bar[0] - 3, bar[2] - 3, bar[1] + 3, bar[3] + 3), outline=(200, 45, 35), width=3)
    im.thumbnail((side, side))
    im.save(out)


TOOLS = ("none", "wall", "open", "blank")  # ביטול סימון, קיר שחסר, אין כאן קיר, לא נחפר


def stroke(d, k, W, c):
    """משיכת מברשת אחת על ציור ברוחב W. הקואורדינטות והרדיוס הם חלק מרוחב התמונה."""
    r, P = max(1.0, k["r"] * W), [(x * W, y * W) for x, y in k["pts"]]
    if len(P) > 1:
        d.line(P, fill=c, width=max(1, round(2 * r)))
    for x, y in P:
        d.ellipse((x - r, y - r, x + r, y + r), fill=c)


def marked(strokes, shape):
    """משיכות המברשת של המשתמש על תמונת התוכנית -> מפה של 0 עד 3 לפי TOOLS. משיכה מאוחרת גוברת."""
    from PIL import ImageDraw

    H, W = shape
    im = Image.new("L", (W, H))
    d = ImageDraw.Draw(im)
    for k in strokes or []:
        if k["tool"] in TOOLS:
            stroke(d, k, W, TOOLS.index(k["tool"]))
    return np.asarray(im)


def outlined(strokes, shape):
    """השטח שהמשתמש הקיף בקו (הכלי dug): שם חפרו, ולכן מקום בלי קיר הוא באמת מקום בלי קיר. "מחיקת סימון" מוחקת
    גם ממנו."""
    from PIL import ImageDraw

    H, W = shape
    im = Image.new("L", (W, H))
    d = ImageDraw.Draw(im)
    for k in strokes or []:
        if k["tool"] == "dug" and len(k["pts"]) > 2:
            d.polygon([(x * W, y * W) for x, y in k["pts"]], fill=1)
        elif k["tool"] == "none":
            stroke(d, k, W, 0)
    return np.asarray(im) > 0


def fence(m):
    """קו שמקיף את כל הקירות: נקודות, כחלק מרוחב התמונה. היישום מציע אותו למי שיודע שכל מה שבין הקירות נחפר."""
    from scipy.spatial import ConvexHull, QhullError

    y, x = np.where(m & ~ni.binary_erosion(m))
    P = np.stack([x, y], 1)
    try:
        return [[round(float(v) / m.shape[1], 4) for v in P[i]] for i in ConvexHull(P).vertices]
    except (QhullError, ValueError):
        return []


def beside(z, w, most=None):
    """השטח שהוקף, כמה שנכנס ממנו סביב הקירות לרשת אחת. כך שטח חפירה גדול לא הופך מבנה קטן לגדול מדי בשביל המודל.
    most: לכל היותר כמה תאים מהתיבה של הקירות. בלי הגבלה: כך נבחר על מבני הפיתוח
    (06_layout_prior/results/app_v4/criteria_5.md), וגם כשהשטח גדול בהרבה מהמבנה זה עדיף על 3 מ'."""
    o = np.zeros_like(z)
    b = []
    for p in np.where(w):
        a, e = int(p.min()), int(p.max()) + 1
        n = e - a
        k = max(0, ((FITS if n <= FITS else LIMIT) - n) // 2)
        k = k if most is None else min(most, k)
        b.append(slice(max(0, a - k), e + k))
    o[tuple(b)] = z[tuple(b)]
    return o


def segment(n, a):
    """קטע ישר של n תאים בזווית a, כמסכה קטנה."""
    h = n // 2
    t = np.linspace(-h, h, 6 * n)
    q = np.zeros((2 * h + 1, 2 * h + 1), bool)
    q[np.round(t * np.sin(a)).astype(int) + h, np.round(t * np.cos(a)).astype(int) + h] = True
    return q


def closed(w, gap=7, widest=3.0):
    """חדרים שכל הקירות שלהם נמצאו: שטח מוקף קירות, כשפרצות של עד מטר וחצי נחשבות פתחים, ואף נקודה בו לא רחוקה
    מקיר יותר מ-3 מ'. שטח סגור רחב יותר יכול להיות אמצע בניין שלא נחפר.
    הפרצות נסגרות לאורך קווים ישרים, ולכן עובי הקיר לא משנה. ב-126 חפירות הפיתוח נמצאו כך 119 חדרים, ורק באחד
    מהם הסתתר קטע קיר."""
    p = gap + 3
    v = np.pad(w, p)
    e = np.any([v] + [ni.binary_closing(v, segment(gap, np.pi * k / 8)) for k in range(8)], 0)[p:-p, p:-p]
    L, _ = ni.label(ni.binary_fill_holes(e) & ~e)
    o = np.zeros(w.shape, bool)
    for i, s in enumerate(ni.find_objects(L), 1):
        m = L[s] == i
        if m.sum() * RES**2 >= 1.5 and ni.distance_transform_edt(np.pad(m, 1)).max() * RES <= widest:
            o[s] |= m
    return o


def dug(w, floor):
    """מה שאומרים למודל שכבר ידוע: הקירות שנמצאו, מקום שיש בו תווית של רצפה או שהמשתמש סימן, וחדרים שכל הקירות
    שלהם נמצאו. שטח ריק אחר הוא לא ראיה שלא היה שם קיר, ולכן לא אומרים עליו כלום.
    נבדק על 42 מבני פיתוח ו-126 חפירות (results/place): 0.493, לעומת 0.492 כשאומרים רק איפה יש קירות, ו-0.370
    בהנחה הראשונה, שכל מה שבין הקירות נחפר."""
    return w | floor | closed(w)


def spread(g, s, shape):
    """תאים של 0.25 מ' -> פיקסלים של התמונה."""
    k = s * RES
    y, x = (np.minimum((np.arange(n) / k).astype(int), m - 1) for n, m in zip(shape, g.shape))
    return g[y[:, None], x[None]]


def excavated(p, q):
    """תוכנית -> (קירות, איפה ידוע שאין קיר, סיכום), ברשת 0.25 מ' כשהצפון למעלה. None כשאין קנה מידה. מה
    שהמשתמש סימן ביד גובר על המדידה. q["confirmed"]: מספרים לאורך קיר שהדו"ח אישר. הם מתחברים לדו"ח, והקירות
    נמדדים בלעדיהם."""
    r = walls(p, q)
    if r is None:
        return None
    s, k = r["px_per_m"], marked(q.get("marks"), r["mask"].shape)
    m = (r["mask"] | (k == 1)) & (k < 2)
    ring = outlined(q.get("marks"), m.shape)
    import drawings as dr, plan_text as pt

    mine = lambda L: [l for l in L if not dr.inside(l["box"], drawings_of(q))]
    N = mine([*pt.once(q.get("labels", [])), *q.get("confirmed", [])])
    q = dict(q, labels=mine(q.get("labels", [])))
    m, part = (m, None) if q.get("whole") else area(m, s, ring, q.get("north"))
    g0 = grid(m, s)
    near = q.get("labels", [])
    if part:
        y, x = np.where(m)
        near = [
            l
            for l in near
            if y.min() - 3 * s <= (l["box"][1] + l["box"][3]) / 2 <= y.max() + 3 * s
            and x.min() - 3 * s <= (l["box"][0] + l["box"][2]) / 2 <= x.max() + 3 * s
        ]
    if g0.sum() < 12:
        return None
    blank = grid(k == 3, s) & ~g0
    f0 = (floors(g0, [l for l in near if not on_scale(l, r["scale"])], s) | grid(k == 2, s)) & ~g0 & ~blank
    ring = grid(ring, s)
    z0 = ring & ~g0 & ~blank
    known = spread(dug(g0, f0) | z0, s, m.shape)
    turn = lambda a: grid(upright(a, [], q.get("north"))[0], s)
    g = turn(m)
    if g.sum() < 12:
        return None
    N = [l for l in N if not on_scale(l, r["scale"])]
    y0, x0 = (int(v.min()) for v in np.where(g))
    loci = [
        dict(
            kind=l["kind"] or "",
            num=l["num"],
            x=round((l["box"][0] + l["box"][2]) / 2 / m.shape[1], 4),
            y=round((l["box"][1] + l["box"][3]) / 2 / m.shape[0], 4),
            row=round(float(u["box"][1]) / (s * RES) - y0, 1),
            col=round(float(u["box"][0]) / (s * RES) - x0, 1),
            **({"turn": l["turn"]} if "turn" in l else {}),
        )
        for l, u in zip(N, upright(m, N, q.get("north"))[1])
    ]  # המספרים שכתובים על התוכנית: מקום בתמונה, ומקום ברשת ביחס לקיר הראשון (loci.py)
    fl, z = (turn(spread(a, s, m.shape)) & ~g for a in (f0, z0))
    size = crop(g, fl)[0].shape
    z = beside(z, g | fl)
    _, _, g, fl, z = crop(g | fl, z, g, fl, z)
    kn = (dug(g, fl) | z) & ~g
    return (
        g,
        kn,
        dict(
            px_per_m=round(s, 2),
            thickness=r["thickness"] or thick(m, s),
            bar=r["bar"],
            mask=m,
            known=known,
            floor=fl,
            ground=z,
            gone=r["gone"],
            split=r["gone"] is not None,
            chose=q.get("split") or None,
            agree=dr.agreed(q.get("drawings") or []),
            others=[d["kind"] for d in dr.others(q.get("drawings") or [])]
            if any(d["kind"] == "plan" for d in q.get("drawings") or [])
            else [],
            dug_m2=round(float(ring.sum()) * RES**2),
            fence=fence(m),
            size_m=[round(v * RES, 1) for v in size[::-1]],
            labels=len(q.get("labels", [])),
            loci=loci,
            area=part,
            walls_m2=round(float(g.sum()) * RES**2, 1),
        ),
    )

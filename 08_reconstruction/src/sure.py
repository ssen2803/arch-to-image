"""כמה סביר שקיר מוצע היה שם באמת. היישום מראה מספר אחד: באיזה אחוז מהמקרים היה קיר אמיתי, עד חצי מטר מהמקום.

בדיפוזיה לבדה המספר מחושב משני דברים: בכמה מההצעות יש קיר באותו מקום, וכמה רחוק המקום ממה שנמצא (signs).
בשתי רשתות (mean_start.py) הוא מחושב מהסיכוי שהרשת הרגילה נותנת לקיר (from_plan.chance), אחרי כיול (odds).
המקדמים נמדדים על מבני הפיתוח (place_test.py trust), ונבדקים על מבני המבחן (place_test.py sure). הם תקפים רק
למודל שנבדק, ורק למבנה שנכנס לרשת אחת.
בתוכניות של חפירות אמיתיות האחוז הזה גבוה מדי. כמה, נמדד לחוד (place_test.py real), והיישום אומר את זה ליד
האחוז (field).
כשהרשתות לא קיבלו אף עובדה הן יודעות פחות, ולמצב הזה יש כיול משלו (place_test.py unaided), אם הוא עבר את המבחן שלו.
שני תיקונים נוסו (field_sure.py). בממוצע הם קירבו אותו לאמת, אבל כל אחד מהם נכשל באחד התנאים שלו, ולכן אף אחד
מהם לא נמצא כאן.
"""

import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

NEAR, FAR = 0.75, 16.0  # קרוב מזה לא נבדק (זה הקיר שנמצא עצמו), ורחוק מזה אין כמעט דוגמאות


def away(seen):
    """המרחק של כל תא מהקיר הקרוב שנמצא, במטרים."""
    return np.clip(ni.distance_transform_edt(~seen) / 4, NEAR, FAR) if seen.any() else np.full(seen.shape, FAR)


def signs(share, d):
    """share: אחוז ההצעות שיש בהן קיר (0 עד 100). d: מטרים. קיר שכולן מסכימות עליו נחלש עם המרחק, וקיר של הצעה
    אחת חלש בכל מקום, ולכן יש גם מכפלה."""
    s, l = np.asarray(share, float) / 100, np.log(np.asarray(d, float) / 3)
    return np.stack([s, l, s * l], -1)


def odds(chance):
    """הסיכוי של הרשת הרגילה (0 עד 100), בסולם שבו הכיול הוא קו ישר."""
    p = np.clip(np.asarray(chance, float) / 100, 0.01, 0.99)
    return np.log(p / (1 - p))[..., None]


def rate(share, d, coef):
    return 1 / (1 + np.exp(-(coef[0] + signs(share, d) @ np.asarray(coef[1:], float))))


def percent(share, seen, coef, chance=None):
    """המספר שהיישום מראה, בקפיצות של 5: המדידה לא מדויקת יותר מזה, וקיר ארוך נשאר מלבנים מעטים במודל שבדפדפן.
    שני מקדמים: כיול של chance."""
    return (5 * np.round(20 * (guess(odds(chance), coef) if len(coef) == 2 else rate(share, away(seen), coef)))).astype(
        np.uint8
    )


def even(b):
    """משקל לכל תא, כך שכל מבנה נחשב אותו דבר, גדול או קטן. b: המבנה של כל תא."""
    return (
        len(b)
        / len(np.unique(b))
        / np.unique(b, return_inverse=True, return_counts=True)[2][np.unique(b, return_inverse=True)[1]]
    )


def fit(X, y, b):
    """מקדמים של רגרסיה לוגיסטית. X: signs, או רק חלק מהעמודות."""
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=1e3, max_iter=1000).fit(X, y, sample_weight=even(b))
    return [float(m.intercept_[0]), *map(float, m.coef_[0])]


def guess(X, c):
    return 1 / (1 + np.exp(-(c[0] + X @ np.asarray(c[1:]))))


def gap(p, y, b, n=5):
    """מה הובטח ומה היה, ב-n קבוצות שוות של קירות מהפחות סביר לסביר ביותר. מחזיר (ההפרש הממוצע, [(הובטח, היה)])."""
    w = even(b)
    i = np.argsort(p, kind="stable")
    k = np.minimum(np.cumsum(w[i]) / w.sum() * n, n - 1e-9).astype(int)
    g = [
        (np.average(p[i][k == j], weights=w[i][k == j]), np.average(y[i][k == j], weights=w[i][k == j]))
        for j in range(n)
    ]
    return float(np.mean([abs(a - c) for a, c in g])), [(round(float(a), 3), round(float(c), 3)) for a, c in g]


def each(p, y, b):
    """כמה האחוז סוטה בתוך בניין אחד, בממוצע על הבניינים. gap נכון בממוצע על כולם יחד, והסטיות של בניינים
    שונים מתקזזות בו."""
    return float(np.mean([abs(p[b == u].mean() - y[b == u].mean()) for u in np.unique(b)]))


def auc(p, y, b):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p, sample_weight=even(b)))


def compare(both, one, y, b, n=1000):
    """האם שני הסימנים יחד מפרידים בין קיר נכון לשגוי טוב יותר מההסכמה לבדה. ההפרש ב-AUC, עם רווח של 90% שדוגם
    מבנים שלמים."""
    U = np.unique(b)
    at = {u: np.flatnonzero(b == u) for u in U}
    r = np.random.default_rng(0)
    z = []
    for _ in range(n):
        t = r.choice(U, len(U))
        i = np.concatenate([at[u] for u in t])
        g = np.concatenate([np.full(len(at[u]), k) for k, u in enumerate(t)])
        if 0 < y[i].mean() < 1:
            z.append(auc(both[i], y[i], g) - auc(one[i], y[i], g))
    return dict(
        share=round(auc(one, y, b), 3),
        both=round(auc(both, y, b), 3),
        diff=round(auc(both, y, b) - auc(one, y, b), 3),
        lo=round(float(np.quantile(z, 0.05)), 3),
        hi=round(float(np.quantile(z, 0.95)), 3),
    )


def left_out(X, y, b):
    """מה היה מובטח לכל מבנה, לפי מקדמים שנמדדו רק על האחרים."""
    p = np.zeros(len(y))
    for u in np.unique(b):
        t = b != u
        p[~t] = guess(X[~t], fit(X[t], y[t], b[t]))
    return p


def load(name="trust"):
    p = Path(__file__).resolve().parents[1] / f"results/place/{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def counted(key):
    """האם מותר להראות ליד קיר בכמה מההצעות הוא מופיע. לא כשאחד המבנים הושלם בחלקים חופפים (mosaic): במבחן
    על מבנים כאלה קיר שכמעט כל ההצעות מסכימות עליו היה שם רק ב-58% מהמקומות, ונדרשו 70% (results/big/notes.md)."""
    return '"mosaic' not in key


def shown(q, key):
    """(המפה שהיישום מראה, על כמה מבנים היא נמדדה). q: המפות share ו-chance של ההצעה, seen, ring: האם המשתמש
    הקיף את השטח שנחפר, ו-told: האם הרשתות קיבלו עובדה. כשלא נמדד כלום למודל הזה: אחוז ההצעות שמסכימות, ו-None.
    כשגם הוא לא אמין: (None, None)."""
    if not counted(key):
        return None, None
    r = trusted(key, helped(q))
    return (
        (q["share"], None)
        if r is None or len(r["coef"]) < 4 and "chance" not in q
        else (
            percent(q["share"], q["seen"], r["coef"], q["chance"] if "chance" in q else None),
            dict(n=r["n"], **field("ring" in q and bool(q["ring"]), helped(q))),
        )
    )


def helped(q):
    """האם הרשתות קיבלו עובדה אחת לפחות. תוכנית שנשמרה לפני שזה נרשם: כמו קודם, הכיול עם עובדות."""
    return "told" not in q or bool(q["told"])


def unaided():
    """הכיול למצב שבו הרשתות לא קיבלו אף עובדה (place_test.py unaided). ריק כשהוא של מודל אחר, או כשלא עבר."""
    q = load("trust_bare")
    return q if q.get("pass") and all(q["pass"].values()) and q["weights"] == load().get("weights") else {}


def field(ring=False, told=True):
    """מה קרה לאחוז הזה בתוכניות של חפירות אמיתיות: dict(real=(מה הובטח, מה היה, כמה תוכניות)). ריק כשזה לא
    נמדד על המודל הזה, או כשההפרש קטן מ-5%.
    ring: המשתמש הקיף את השטח שנחפר, ולזה יש מדידה נפרדת (place_test.py line). told: helped."""
    q = load("sure_real")
    u = load("sure_line") if ring else {}
    q = dict(u["real"], weights=u["weights"]) if u.get("real") else q
    if not told and unaided():  # לכיול הנפרד יש מדידה משלו (place_test.py unaided_real)
        u = load("real_bare")
        q = dict(u["line" if ring else "real"]["after"], weights=u["weights"]) if u else {}
    a, b = (round(100 * q.get(k, 0)) for k in ("promised", "there"))
    return (
        dict(real=[a, b, q["plans"]])
        if q.get("plans") and q["weights"] == load().get("weights") and abs(a - b) >= 5
        else {}
    )


def checked(told=True):
    """מה נמצא כשהאחוזים נבדקו על מבנים שלא השתתפו בכיול (place_test.py sure): dict(test=(כמה מבנים, בכמה
    נקודות הם סטו על כולם יחד, ובכמה בתוך בניין אחד)). ריק כשזה לא נבדק על המודל הזה, או לא עבר.
    שם הרשתות קיבלו עובדות מהמבנה השלם. bare: מה הובטח ומה היה כשאין אף עובדה (place_test.py bare), אם זה נמדד
    ואין למצב הזה כיול משלו. told=False: המבחן של הכיול הנפרד, שגם בו לא הייתה אף עובדה."""
    own = unaided()
    if not told and own:
        q = own["test"]["after"]
        return dict(test=[q["plans"], round(100 * q["gap"]), round(100 * q["each"])], told=False)
    q, u, w = load("sure_test"), load("sure_bare"), load().get("weights")
    if not q.get("pass", {}).get("S-1") or q["weights"] != w:
        return {}
    return dict(
        test=[q["buildings"], round(100 * q["gap"]), round(100 * q["each"])],
        **(dict(bare=[round(100 * u[k]) for k in ("promised", "there")]) if u.get("weights") == w and not own else {}),
    )


def trusted(key, told=True):
    """המקדמים, אם הם נמדדו על המודל של התוכנית הזאת. key: המפתח של התוכנית, ובו שם המשקלים, ו-mosaic כשאחד
    המבנים גדול מרשת אחת (counted). אחרת None. told: האם הרשתות קיבלו עובדה (helped)."""
    q = load()
    name = q.get("weights", "").removesuffix(".pt")
    mine = any(json.dumps(name + e) in key for e in ("", ".pt"))  # במפתח השם כתוב עם סיומת הקובץ
    if not (q.get("coef") and mine and counted(key)):
        return None
    q = q if told else unaided() or q
    return dict(coef=q["coef"], n=q["buildings"])

"""ריבוע חפירה של 5 על 5 מטר על התוכנית: איפה מותר להציע אותו, ואיפה הוא ילמד הכי הרבה. הבדיקה: next_dig.py,
results/next_dig/criteria.md

המפות הן ברשת של המודל, 4 תאים במטר. ריבוע מתחיל תמיד במטר שלם, ומתואר לפי הפינה השמאלית העליונה שלו (y, x) במטרים.
"""

import json
from pathlib import Path

import numpy as np

TEST = Path(__file__).resolve().parents[1] / "results/next_dig/test_160.json"
SIDE = 5  # צלע הריבוע במטרים, כמו ריבוע חפירה רגיל
CELLS = 4  # תאים במטר
NEW = 0.6  # לפחות החלק הזה של הריבוע עוד לא נחפר


def coarse(a):
    """מפה בתאים של 0.25 מ' -> הממוצע בכל מטר מרובע."""
    h, w = a.shape[-2:]
    return a.reshape(*a.shape[:-2], h // CELLS, CELLS, w // CELLS, CELLS).mean((-3, -1))


def box(a):
    """הסכום בכל ריבוע של SIDE מטר, לפי הפינה השמאלית העליונה: (..., n, n) -> (..., n - SIDE + 1, n - SIDE + 1)."""
    s = np.pad(a, [(0, 0)] * (a.ndim - 2) + [(1, 0), (1, 0)]).cumsum(-1).cumsum(-2)
    return s[..., SIDE:, SIDE:] - s[..., :-SIDE, SIDE:] - s[..., SIDE:, :-SIDE] + s[..., :-SIDE, :-SIDE]


def square(at, n):
    """מסכה של הריבוע שפינתו ב-at, ברשת של n תאים."""
    m = np.zeros((n, n), bool)
    y, x = (int(v) * CELLS for v in at)
    m[y : y + SIDE * CELLS, x : x + SIDE * CELLS] = True
    return m


def allowed(inside, known):
    """הריבועים שמותר להציע: רובם עוד לא נחפר, ורוב מה שחדש בהם נמצא בתוך המבנה. inside: הסיכוי שתא בתוך
    המבנה, לפי הרשת. לא נעזרים בתשובה."""
    new = coarse((~known).astype(float))
    n = box(new)
    return (n >= NEW * SIDE**2) & (box(new * (coarse(inside.astype(float)) > 0.5)) >= 0.5 * n)


def unsure(p, known):
    """כמה הרשת לא בטוחה אם יש קיר, בכל ריבוע: הסכום של p(1 - p) במה שעוד לא נחפר."""
    return box(coarse(p * (1 - p) * ~known))


def best(score, ok):
    return np.unravel_index(np.where(ok, score, -np.inf).argmax(), ok.shape)


def advise(p, inside, known):
    """הריבוע שכדאי לחפור בו עוד, או None אם אין ריבוע מותר. p: הסיכוי לקיר לפי הרשת הרגילה."""
    ok = allowed(inside, known)
    return tuple(int(v) for v in best(unsure(p, known), ok)) if ok.any() else None


def tested(net):
    """פי כמה הריבוע המומלץ שיפר את ההשלמה לעומת ריבוע אקראי, ועל כמה מבנים. None אם המבחן לא עבר, או שהוא
    נעשה על רשת אחרת. net: השם של הרשת הרגילה."""
    q = json.loads(TEST.read_text(encoding="utf-8")) if TEST.exists() else None
    if q is None or q["name"].split("+")[0] != net or not (q["pass"]["G-1"] and q["pass"]["G-2"]):
        return None
    return dict(ratio=q["ratio"], n=q["whole"]["against random"]["unsure"]["n"])

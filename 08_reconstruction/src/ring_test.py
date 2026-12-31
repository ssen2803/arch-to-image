"""בית שידוע רק קו המתאר שלו: איזו רשת מציעה חדרים כמו בבתים אמיתיים? ברובע (quarter.py) יש שישה מבנים כאלה.
כאן אותה פעולה על מבני הפיתוח, שהתוכנית שלהם ידועה. זו בחירה, לא מבחן.

  python src/ring_test.py NAME:SIDE ...     -> results/quarter/rings.json
נבחרת הרשת שאצלה מספר החדרים ואורך הקירות הפנימיים הכי קרובים לאמת, בממוצע של שניהם. F1 נרשם לידם: מקו מתאר
בלבד אף רשת לא יודעת איפה עמדו הקירות.
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import app_test as T, from_plan as fp, lines, quarter as qu, straight as st
from join_test import loose

near = lambda a, b: 1 - abs(a - b) / max(a, b, 1e-9)


def houses():
    """התוכניות של מבני הפיתוח שנכנסים לרשת אחת: (קיר, פנים, חצר) והשטח שבתוך קו המתאר."""
    o = []
    for q in T.buildings()[0][::3]:
        x = np.stack([np.asarray(a, bool) for a in q[3]])
        full = ni.binary_fill_holes(x[0] | x[1])
        y, z = np.where(full)
        b = np.s_[max(0, y.min() - 4) : y.max() + 5, max(0, z.min() - 4) : z.max() + 5]
        if max(full[b].shape) <= 112:
            o.append((x[(slice(None), *b)], full[b]))
    return o


def look(w, full, x):
    """w: כל הקירות של ההצעה. מחזיר F1 של הקירות הפנימיים, קרבת מספר החדרים, קרבת האורך, חדרים, חדרים באמת,
    מטרים, מטרים באמת, קצוות חופשיים."""
    r = qu.ring(full)
    m = full & ~ni.binary_dilation(r, iterations=2)
    L = lambda a: (lines.thin(a) & m).sum() / 4
    n = lambda a: len(T.E.compartments(a | r, full)[1])
    k, t = n(w), n(x[0])
    f = lines.f1(w | r, x[0], m)
    return f[0] if f else np.nan, near(k, t), near(L(w), L(x[0])), k, t, L(w), L(x[0]), loose(w | r, m)


def main(names, n=8):
    H = houses()
    J = dict(houses=len(H), proposals=n)
    K = ("f1", "rooms_close", "metres_close", "rooms", "rooms_real", "metres", "metres_real", "ends")
    J["real_ends"] = round(float(np.mean([look(x[0], f, x)[-1] for x, f in H])), 1)
    A = {}
    for a in names:
        t = time.time()
        name, side = a.rsplit(":", 1)
        fp.SIDE = int(side)
        m = T.H.load(name, fp.SIDE)
        O = []
        for x, full in H:
            w = qu.ring(full)
            q = qu.fill(m, full, w, np.zeros_like(full), n)[0]
            O.append(look(st.straight((q[0] | w, q[1] | w, q[2] & ~w), w, free=np.zeros_like(w))[0], full, x))
        A[a] = dict(zip(K, np.nanmean(np.array(O, float), 0).round(3).tolist()))
        A[a]["like_real"] = round((A[a]["rooms_close"] + A[a]["metres_close"]) / 2, 3)
        print(a, A[a], f"{time.time() - t:.0f}s", flush=True)
    J.update(choice=max(A, key=lambda a: A[a]["like_real"]), networks=A)
    O = R / "results/quarter"
    O.mkdir(parents=True, exist_ok=True)
    (O / "rings.json").write_text(json.dumps(J, indent=1, ensure_ascii=False), encoding="utf-8")
    print("CHOICE", J["choice"])


if __name__ == "__main__":
    main(sys.argv[1:])

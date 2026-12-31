"""שני ניסיונות לתקן את האחוז שליד קיר מוצע בתוכניות של חפירות אמיתיות, שבהן הוא גבוה מדי.
קריטריונים ותוצאות: results/place/criteria_field.md, results/place/criteria_field_2.md. בממוצע שניהם קירבו את
האחוז לאמת, אבל כל אחד מהם נכשל באחד התנאים שלו. לכן היישום לא קורא מכאן כלום: הוא משתמש בכיול הראשון
(sure.py), ואומר לידו בכמה הוא טעה בחפירות.

  python src/field_sure.py cells NAME both    # הקירות שהיישום מציע בתוכניות האמיתיות, ומה היה שם. נשמר רק על המחשב הזה
  python src/field_sure.py test NAME          # כיול שמתחשב גם בכמה הקירות שנמצאו שבורים -> results/place/field.json
  python src/field_sure.py step NAME          # אותו צעד לכל האחוזים -> results/place/excavation.json

כל דו"ח נבדק עם תיקון שחושב בלעדיו. לתיקיית התוצאות יוצאים ממוצעים בלבד.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ni

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent / "06_layout_prior/src")]
import place_test as PT
import sure

CELLS = ROOT.parent / "data/restricted/approved/field_sure"  # תאים של תוכניות אמיתיות: לא יוצאים מהמחשב
LIMIT, LOSS = 0.1, 0.02


def length(seen):
    """האורך הממוצע של קטע רצוף של קיר שנמצא, במטרים. במבנים שפורסמו כמה מטרים, ובתוכנית של חפירה בערך מטר וחצי."""
    import lines

    return float(lines.thin(seen).sum()) / 4 / max(1, ni.label(seen, np.ones((3, 3)))[1])


def worn(m):
    """אותו אורך בסולם של הכיול."""
    return np.log(np.clip(np.asarray(m, float), 1, 30))


def step(said, there):
    """בכמה האחוז היה גבוה מדי, בסולם של הכיול. said: מה הובטח בממוצע, there: מה היה שם בממוצע (0 עד 1)."""
    return float(sure.odds(100 * said)[0] - sure.odds(100 * there)[0])


def lowered(p, d):
    """אותו צעד לכל האחוזים (0 עד 1). הסדר ביניהם לא משתנה."""
    p = np.clip(np.asarray(p, float), 0.001, 0.999)
    return 1 / (1 + np.exp(d - np.log(p / (1 - p))))


def features(E, lengths):
    """מה שממנו מחושב האחוז: הסיכוי לפי הרשת הרגילה, והאורך הממוצע של קטע קיר שנמצא. E: כמו
    ב-place_test.trust. lengths: האורך בכל חפירה."""
    return np.c_[sure.odds(E[:, 4]), worn(np.asarray(lengths)[E[:, 0].astype(int)])]


def fit(X, y, b, field):
    """b: המבנה או התוכנית של כל תא. field: האם זו חפירה אמיתית. לשתי הקבוצות אותו משקל, ובתוך קבוצה לכל מבנה
    אותו משקל."""
    from sklearn.linear_model import LogisticRegression

    w = np.zeros(len(y))
    for k in (field, ~field):
        w[k] = sure.even(b[k]) / k.sum()
    m = LogisticRegression(C=1e3, max_iter=1000).fit(X, y, sample_weight=w * len(y) / 2)
    return [float(m.intercept_[0]), *map(float, m.coef_[0])]


def left_out(X, y, b, field, unit):
    """האחוז של כל תא לפי כיול שלא ראה את היחידה שלו. unit: הדו"ח (בחפירות) או המבנה (בפיתוח)."""
    p = np.zeros(len(y))
    for u in np.unique(unit):
        t = unit != u
        p[~t] = sure.guess(X[~t], fit(X[t], y[t], b[t], field[t]))
    return p


def summary(p, y, b):
    g, T = sure.gap(p, y, b)
    w = sure.even(b)
    return dict(
        units=len(np.unique(b)),
        cells=len(y),
        gap=round(g, 3),
        each=round(sure.each(p, y, b), 3),
        groups=T,
        promised=round(float(np.average(p, weights=w)), 3),
        there=round(float(np.average(y, weights=w)), 3),
        auc=round(sure.auc(p, y, b), 3),
    )


def cells(name, rule):
    """אותן חפירות ואותה פונקציה כמו ב-place_test.py real ו-line."""
    import real_dig as RD

    m, _ = PT.loaded(name, rule)
    CELLS.mkdir(parents=True, exist_ok=True)
    rep, R = RD.reports(), RD.cases()
    for line in (False, True):
        t = time.time()
        Q, of = PT.field(line)
        E = PT.trust(m, Q, rule)
        np.savez_compressed(
            CELLS / f"{name}{'_line' * line}.npz",
            E=E.astype(np.float32),
            plan=np.array(of),
            report=np.array([rep[i] for i in of]),
            ok=np.array([bool(r[1]) for r in R]),
            length=np.array([length(q[2][0]) for q in Q]),
        )
        print("CELLS", "line" if line else "walls", len(E), f"{time.time() - t:.0f}s", flush=True)


def published(name):
    """התאים של מבני הפיתוח ושל מבני המבחן, מהקבצים ש-place_test.py שמר: (E, המבנה של כל תא, האורך בכל חפירה)."""
    E, Q = np.load(PT.O / f"trust_{name}.npz")["E"], PT.cases()
    z, T = np.load(PT.O / f"sure_{name}.npz"), PT.digs()[0]
    return dict(
        dev=(E, E[:, 0].astype(int) // 3, [length(q[2][0]) for q in Q]),
        test=(z["E"], z["b"], [length(q[2][0]) for q in T]),
    )


def together(name, line=False):
    """הפיתוח והחפירות האמיתיות יחד: (X, y, המבנה, חפירה אמיתית?, היחידה שיוצאת בכל פעם, האחוז לפי הכיול
    הראשון, עבר בקרה?)."""
    E, b, lengths = published(name)["dev"]
    z = np.load(CELLS / f"{name}{'_line' * line}.npz")
    e = z["E"]
    i = e[:, 0].astype(int)
    plan, rep = z["plan"][i], z["report"][i]
    X = np.r_[features(E, lengths), features(e, z["length"])]
    field = np.r_[np.zeros(len(E), bool), np.ones(len(e), bool)]
    _, b2 = np.unique(plan, return_inverse=True)
    _, r2 = np.unique(rep, return_inverse=True)
    return (
        X,
        np.r_[E[:, 3], e[:, 3]],
        np.r_[b, 1000 + b2],
        field,
        np.r_[b, 1000 + r2],
        sure.guess(X[:, :1], sure.load()["coef"]),
        np.r_[np.ones(len(E), bool), z["ok"][i]],
    )


def test(name):
    assert sure.load()["weights"] == name, "trust.json is of another model"
    f = PT.O / "field.json"
    assert not f.exists(), f"tested already. To run it again, first move {f} to another folder"
    X, y, b, field, unit, first, ok = together(name)
    p = left_out(X, y, b, field, unit)
    before, after = summary(first[field], y[field], b[field]), summary(p[field], y[field], b[field])
    dev = summary(p[~field], y[~field], b[~field])
    E, of, lengths = published(name)["test"]
    new = summary(sure.guess(features(E, lengths), fit(X, y, b, field)), E[:, 3], of)
    J = dict(
        weights=name,
        plans=after["units"],
        reports=len(np.unique(unit[field])),
        before=before,
        after=after,
        development=dev,
        test=new,
        checked=dict(
            before=summary(first[field & ok], y[field & ok], b[field & ok]),
            after=summary(p[field & ok], y[field & ok], b[field & ok]),
        ),
    )
    if (CELLS / f"{name}_line.npz").exists():  # השטח שנחפר ידוע. אותם מקדמים, בלי הדו"ח שנבדק
        X2, y2, b2, field2, unit2, first2, _ = together(name, True)
        p2 = np.zeros(len(y2))
        for u in np.unique(unit2[field2]):
            t = unit != u
            p2[unit2 == u] = sure.guess(X2[unit2 == u], fit(X[t], y[t], b[t], field[t]))
        J["outlined"] = dict(
            before=summary(first2[field2], y2[field2], b2[field2]), after=summary(p2[field2], y2[field2], b2[field2])
        )
    J["pass"] = {
        "U-1": after["gap"] <= LIMIT,
        "U-2": max(dev["gap"], new["gap"]) <= LIMIT,
        "U-3": after["auc"] >= before["auc"] - LOSS,
    }
    f.write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("FIELD", json.dumps(J))


def one_step(first, y, b, rep):
    """האחוז של כל תא אחרי צעד אחד, שחושב רק מהתוכניות של הדו"חות האחרים."""
    p = np.zeros(len(y))
    for r in np.unique(rep):
        t = rep != r
        w = sure.even(b[t])
        p[~t] = lowered(first[~t], step(np.average(first[t], weights=w), np.average(y[t], weights=w)))
    return p


def by_plan(p, y, b):
    """כמה האחוז סוטה בממוצע בכל תוכנית."""
    return np.array([abs(p[b == u].mean() - y[b == u].mean()) for u in np.unique(b)])


def second_try(name):
    """criteria_field_2.md. אותם תאים כמו בניסיון הראשון."""
    import real_dig as RD

    J0 = sure.load()
    assert J0["weights"] == name, "trust.json is of another model"
    f = PT.O / "excavation.json"
    assert not f.exists(), f"tested already. To run it again, first move {f} to another folder"
    J = dict(weights=name)
    for mode, line, there in (
        ("walls", "", sure.load("sure_real")),
        ("outlined", "_line", sure.load("sure_line")["real"]),
    ):
        z = np.load(CELLS / f"{name}{line}.npz")
        e = z["E"]
        i = e[:, 0].astype(int)
        b, rep, ok, y = z["plan"][i], z["report"][i], z["ok"][i], e[:, 3]
        first = sure.guess(sure.odds(e[:, 4]), J0["coef"])
        p = one_step(first, y, b, rep)
        plans = np.unique(b)
        nearer = RD.gap(by_plan(first, y, b), by_plan(p, y, b), np.array([rep[b == u][0] for u in plans]))
        J[mode] = dict(
            plans=len(plans),
            reports=len(np.unique(rep)),
            step=round(step(there["promised"], there["there"]), 3),
            before=summary(first, y, b),
            after=summary(p, y, b),
            nearer=nearer,
            checked=dict(before=summary(first[ok], y[ok], b[ok]), after=summary(p[ok], y[ok], b[ok])),
        )
    J["pass"] = {
        "E-1": J["walls"]["after"]["gap"] <= LIMIT,
        "E-2": J["outlined"]["after"]["gap"] <= LIMIT,
        "E-3": min(J[k]["nearer"]["lo"] for k in ("walls", "outlined")) > 0,
    }
    f.write_text(json.dumps(J, indent=1), encoding="utf-8")
    print("STEP", json.dumps(J))


if __name__ == "__main__":
    what, name, *A = sys.argv[1:]
    dict(cells=cells, test=test, step=second_try)[what](name, *A)

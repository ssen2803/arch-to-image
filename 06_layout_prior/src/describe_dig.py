"""תיאור של המבחן הראשי אחרי הפסיקה, לא פסיקה חדשה: דיוק, כיסוי ורוחב הקיר המוצע בכל שיטה, והציון לפי סוג
החפירה. -> results/dig_v3/describe.json

python src/describe_dig.py
"""

import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import dig_masks as DM, eval_dig as E, lines


def one(a):
    """(F1, דיוק, כיסוי, רוחב הקיר במטרים, השטח של הקירות ביחס לאמת), רק באזור שהוסתר."""
    w, c, t = a
    m = ~c[1]
    w = (w & m) | c[0]
    q = lines.f1(w, t, m) or (np.nan,) * 3
    return (*q, (w & m).sum() * 0.25 / max(1, (lines.thin(w) & m).sum()), (w & m).sum() / max(1, (t & m).sum()))


def main():
    J, G = [], []
    arms = E.ran()
    for s, g, X, ids, M, F in E.sites():
        for a in arms:
            P, z = E.load(a, s)
            for j, (i, c) in enumerate(M):
                if a != "llm" or j in z["used"]:
                    J.append((P[j, int(z["pick"][j]) if "pick" in z else 0, 0], c, X[i][0]))
                    G.append((a, g, f"{s}{i}", DM.KINDS[j % 3]))
        for j, (i, c) in enumerate(M):
            J.append((X[i][0], c, X[i][0]))
            G.append(("truth", g, f"{s}{i}", DM.KINDS[j % 3]))
    with ProcessPoolExecutor(5) as ex:
        V = np.array(list(ex.map(one, J, chunksize=20)))
    a, g, b, k = (np.array(v) for v in zip(*G))
    mean = lambda q: (
        np.mean(
            [
                np.nanmean(
                    [np.nanmean(V[q & (g == h) & (b == u)], 0) for u in np.unique(b[g == h]) if (q & (b == u)).any()], 0
                )
                for h in range(1, 5)
            ],
            0,
        )
        .round(3)
        .tolist()
    )  # כמו בציון: כל מבנה אותו דבר, וכל קבוצת מבנים אותו דבר
    O = {
        n: dict(
            zip(("f1", "precision", "recall", "width_m", "area_ratio"), mean(a == n)),
            **{q: mean((a == n) & (k == q))[0] for q in DM.KINDS},
        )
        for n in ("truth", *arms)
    }
    (E.O / "describe.json").write_text(json.dumps(O, indent=1))
    [print(n, q) for n, q in O.items()]


if __name__ == "__main__":
    main()

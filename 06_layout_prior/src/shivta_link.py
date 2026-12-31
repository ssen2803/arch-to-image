"""חיבור בתי שבטה: לוח צבעוני (55-81) <-> תוכנית כללית <-> טבלת הטקסט.

בכל לוח כל חדר מסומן במספר הקומות וכל חצר ב-c. לכל צבע סופרים חדרים וחצרות ומשדכים ליחידה בטקסט,
ובנפרד מיישרים את הלוח לתוכנית הכללית (הזזה + קנה מידה, בלי סיבוב) כדי להעביר את מיקומי החצרות.
"""

import csv, json, sys, collections
from pathlib import Path
import numpy as np
import pypdfium2 as pdfium
from scipy import ndimage as ni
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).parent))
from shivta_plan import D

T = Path(__file__).resolve().parents[2]
S = 2.5
PXM = 12.74 / 2
M = json.loads((D / "units/meta.json").read_text(encoding="utf-8"))
for m in M:
    z = np.load(D / f"units/{m['id']:03d}.npz")
    ys, xs = np.where(z["region"])
    m["c"] = np.array([m["box"][0] + xs.mean() * 0.25 * PXM, m["box"][1] + ys.mean() * 0.25 * PXM])
    m["col"] = np.array(m["color"])
TXT = list(csv.DictReader(open(T / "data/period_catalog/shivta_units.csv", encoding="utf-8-sig")))


def plate(b, i):
    """סימונים לפי צורה (רובם צרובים בתמונה): ספרת קומות = חדר, c = חצר. נבדק מול הסימונים שהם טקסט ב-PDF."""
    pg = b[i]
    im = np.array(pg.render(scale=2 * S).to_pil().convert("RGB"))
    small = i in (57, 59)  # בגושים 1 ו-3 הסימונים קטנים
    dark = im.max(2) < 110
    wall = ni.binary_dilation(ni.binary_opening(dark, np.ones((7, 7))), np.ones((5, 5)))
    L, n = ni.label(dark & ~wall, np.ones((3, 3)))
    marks = []
    for k, sl in enumerate(ni.find_objects(L), 1):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if not (11 if small else 23) <= h <= 45 or not 5 <= w <= 36:
            continue
        m = L[sl] == k
        r = w / h
        f = m.mean()
        if not 0.22 < f < 0.55:
            continue
        bg = im[max(0, sl[0].start - 4) : sl[0].stop + 4, max(0, sl[1].start - 4) : sl[1].stop + 4].reshape(-1, 3)
        bg = bg[bg.max(1) > 120]
        if len(bg) < 20:
            continue
        col = np.median(bg, 0)
        if col.min() > 235:
            continue  # רקע לבן: כותרת או מבנה לא משויך
        mid = m[int(0.35 * h) : int(0.65 * h)]
        opened = mid[:, int(0.6 * w) :].mean() < 0.12 and mid[:, : int(0.35 * w)].mean() > 0.3
        hole = (ni.binary_fill_holes(m) & ~m).sum() > 3
        if 0.72 < r < 0.95 and opened and not hole:
            ch = "c"
        elif 0.33 < r < 0.72 and not hole:
            ch = "1"
        else:
            continue
        marks.append((ch, (sl[1].start + sl[1].stop) / 4, (sl[0].start + sl[0].stop) / 4, col))
    grp = []
    for mk in marks:
        for g in grp:
            if np.abs(g["col"] - mk[3]).max() <= 7:
                g["m"].append(mk)
                break
        else:
            grp.append(dict(col=mk[3], m=[mk]))
    i2 = im[::2, ::2].astype(int)
    keep = []
    for g in grp:
        ys, xs = np.where(np.abs(i2 - g["col"]).max(2) <= 7)
        if len(xs) < 400:
            continue
        g["c"] = np.array([xs.mean(), ys.mean()])
        g["rooms"] = sum(k[0] != "c" for k in g["m"])
        g["courts"] = [k[1:3] for k in g["m"] if k[0] == "c"]
        keep.append(g)
    return keep


def register(grp, s):
    """קנה המידה של הלוחות אחיד (0.452; גוש 1: 0.897), לכן זוג אחד קובע הזזה. מחפשים את ההזזה שמסבירה הכי הרבה
    קבוצות."""
    P = [(g, m) for g in grp for m in M if np.abs(g["col"] - m["col"]).max() <= 9]
    best = (0, 1e9, None)
    for g1, m1 in P:
        t = m1["c"] - s * g1["c"]
        c = sorted((np.hypot(*(s * g["c"] + t - m["c"])) / PXM, id(g), m["id"]) for g, m in P)
        hit = {}
        used = set()
        for d, gi, mi in c:
            if d < 4 and gi not in hit and mi not in used:
                hit[gi] = (d, mi)
                used.add(mi)
        k = (len(hit), sum(h[0] for h in hit.values()))
        if k[0] > best[0] or (k[0] == best[0] and k[1] < best[1]):
            best = (*k, (s, t, {g: h[1] for g, h in hit.items()}))
    return best


if __name__ == "__main__":
    b = pdfium.PdfDocument(D / "Band_2_Tafeln.pdf")
    out = []
    tot = collections.Counter()
    for bl in range(1, 28):
        grp = plate(b, 56 + bl)
        tx = [t for t in TXT if t["block"] == str(bl)]
        n, err, reg = register(grp, 0.897 if bl == 1 else 0.452)
        if grp and tx:
            C = np.array(
                [
                    [
                        abs(g["rooms"] - int(t["rooms"] or 0)) + 2 * abs(len(g["courts"]) - int(t["courts"] or 0))
                        for t in tx
                    ]
                    for g in grp
                ]
            )
            I, J = linear_sum_assignment(C)
            pair = dict(zip(I, J))
        else:
            pair = {}
        ex = 0
        for gi, g in enumerate(grp):
            t = tx[pair[gi]] if gi in pair else None
            exact = t is not None and C[gi, pair[gi]] == 0
            same = [k for k, u in enumerate(tx) if t and (u["rooms"], u["courts"]) == (t["rooms"], t["courts"])]
            fn = {tx[k]["function"] for k in same}
            hom = len({u["function"] for u in tx}) == 1
            ex += exact
            pid = reg[2].get(id(g)) if reg else None
            rec = dict(
                block=bl,
                plan_id=pid,
                rooms=g["rooms"],
                n_courts=len(g["courts"]),
                text_unit=t["unit"] if t else None,
                function=t["function"] if t else None,
                variant=t["variant"] if t else None,
                match="exact" if exact and len(same) == 1 else "exact_tied" if exact else "loose" if t else "none",
                function_sure=bool(t is not None and (hom or (exact and len(fn) == 1))),
            )
            if pid is not None:
                m = M[pid]
                rec["courts_m"] = [
                    [round(float(v), 2) for v in ((reg[0] * np.array(c) + reg[1]) - np.array(m["box"][:2])) / PXM]
                    for c in g["courts"]
                ]
            out.append(rec)
            tot[rec["match"]] += 1
        if n < len(grp) or bl in (12, 15, 21):
            print(
                f"block {bl:2d} colours {len(grp)} text {len(tx)} exact {ex} | registered {n} of {len(grp)} err {err / max(n, 1):.2f} m scale {reg[0] if reg else 0:.3f}",
                [(g["rooms"], len(g["courts"])) for g in grp],
                "| text",
                [(t["rooms"], t["courts"]) for t in tx],
            )
    (D / "units/link.json").write_text(json.dumps(out, indent=0), encoding="utf-8")
    F = collections.Counter(r["function"] for r in out if r["function_sure"] and r["plan_id"] is not None)
    print(
        "function sure", F, "| marks", sum(r["rooms"] for r in out), "rooms", sum(r["n_courts"] for r in out), "courts"
    )
    print(tot, "plan units linked", len({r["plan_id"] for r in out if r["plan_id"] is not None}), "of", len(M))

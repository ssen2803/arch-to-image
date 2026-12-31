"""מדדים זהים לבית אמיתי ולבית מחולל: מסכת קיר (ורצפה) ב-0.25 מ' -> חדרים, חצר, צדדים עם חדרים, צפיפות קיר."""

import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

D = Path(__file__).resolve().parents[2] / "data/external/shivta_roehl2010/units"


def compartments(wall, region):
    f = region & ~wall
    f = np.pad(f, 3)
    d = ni.distance_transform_edt(f) * 0.25
    core, n = ni.label(d > 0.8)
    ix = ni.distance_transform_edt(core == 0, return_distances=False, return_indices=True)
    L = np.where(f, core[tuple(ix)], 0)[3:-3, 3:-3]
    a = np.bincount(L.ravel(), minlength=n + 1) / 16
    return L, [i for i in range(1, n + 1) if a[i] >= 3], a


def rect(ys, xs):
    P = np.c_[xs, ys] * 0.25
    b = None
    for t in np.radians(range(0, 90, 6)):
        e = (
            np.ptp(
                np.percentile(P @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), [1, 99], axis=0), axis=0
            )
            + 0.25
        )
        if b is None or e.prod() < b[0].prod():
            b = (e, t)
    return b


def stats(wall, region, court=None):
    """court: (y, x) במטרים, או None -> החלל הגדול ביותר."""
    L, ids, a = compartments(wall, region)
    if len(ids) < 2:
        return None
    c = max(ids, key=lambda i: a[i])
    if court is not None:
        v = L[int(court[0] / 0.25), int(court[1] / 0.25)]
        if v in ids:
            c = v
    ys, xs = np.where(region)
    e, t = rect(ys, xs)
    R = [rect(*np.where(L == i))[0] for i in ids if i != c]
    cy, cx = np.where(L == c)
    _, ct = rect(cy, cx)
    rot = np.array([[np.cos(ct), -np.sin(ct)], [np.sin(ct), np.cos(ct)]])
    q = np.c_[cx, cy] @ rot
    lo, hi = np.percentile(q, [2, 98], axis=0)
    m = (lo + hi) / 2
    sides = 0
    for ax, end in ((0, lo), (0, hi), (1, lo), (1, hi)):  # 1.6 מ' מעבר לשפת החצר: האם יש שם חדר?
        hit = 0
        S = np.linspace(0.2, 0.8, 7)
        for s in S:
            p = np.empty(2)
            p[ax] = end[ax] + np.sign(end[ax] - m[ax]) * 6.5
            p[1 - ax] = lo[1 - ax] + s * (hi - lo)[1 - ax]
            x, y = np.round(rot @ p).astype(int)
            hit += 0 <= y < L.shape[0] and 0 <= x < L.shape[1] and L[y, x] in ids and L[y, x] != c
        sides += hit >= 4
    A = region.sum() / 16
    return dict(
        area=A,
        long=e.max(),
        short=e.min(),
        rooms=len(ids) - 1,
        court_area=a[c],
        court_frac=a[c] / A,
        court_is_largest=float(c == max(ids, key=lambda i: a[i])),
        sides=sides,
        room_short=[float(r.min()) for r in R],
        room_long=[float(r.max()) for r in R],
        wall_frac=(wall & region).sum() / region.sum(),
    )


def real(function="domestic"):
    out = []
    for r in json.loads((D / "link.json").read_text(encoding="utf-8")):
        if r["plan_id"] is None or not r["function_sure"] or r["function"] != function:
            continue
        z = np.load(D / f"{r['plan_id']:03d}.npz")
        c = r["courts_m"]
        s = stats(z["wall"], z["region"] | z["wall"], c[0][::-1] if c else None)
        if s:
            out.append(dict(s, id=r["plan_id"], block=r["block"], marks=r["rooms"], n_courts=len(c)))
    return out


def table(*sets):
    q = lambda v: "/".join(f"{x:.2f}" if max(np.abs(v)) < 2 else f"{x:.1f}" for x in np.percentile(v, [10, 50, 90]))
    for k in (
        "area",
        "long",
        "short",
        "rooms",
        "court_area",
        "court_frac",
        "court_is_largest",
        "sides",
        "room_short",
        "room_long",
        "wall_frac",
    ):
        print(f"{k:17s}", *[f"{q(np.hstack([np.atleast_1d(s[k]) for s in S])):22s}" for S in sets])


if __name__ == "__main__":
    R = real()
    one = [r for r in R if r["n_courts"] == 1]
    print(len(R), "domestic |", len(one), "single court")
    table(R, one)
    print("sides hist", np.bincount([r["sides"] for r in one]))
    print("n fit 32 m:", sum(r["long"] <= 31 for r in one))

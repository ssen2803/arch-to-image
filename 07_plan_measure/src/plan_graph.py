"""גרסה 5: גרף של רכיבי הדיו בתוכנית (הצעה של סטודנט הפרויקט, 14.12.2026).

במקום כללים קבועים וסגירה מורפולוגית עגולה, שלושה שלבים:
  1. כל רכיב דיו (אחרי העיבוד המקדים של plan_cv.prepare) הופך לצומת עם וקטור תכונות: שטח, שטח ממולא,
     שפה, מעטפת קמורה, צורה (צירים ראשיים), עובי קו, קצוות חופשיים, דמיון לאותיות, גוון, וצפיפות הדיו סביבו.
  2. בין כל שני רכיבים שהשפות שלהם קרובות מ-GMAX_M נוצרת קשת עם תכונות: המרחק ביחס לגודל האבנים, דמיון בין
     שני הצמתים, הכיוון של הרווח ביחס לצירים שלהם, ומה יש ברווח עצמו (דיו, אפור, רכיבים אחרים).
  + תוויות שהמודל המקומי קרא בתוכנית (הצעה נוספת של הסטודנט): L מסמנת לוקוס, כלומר שטח פתוח, ו-W מסמנת קיר.
    לכל צומת: המרחק ל-L ול-W הקרובות, והאם יש L בתוכו. לכל קשת: המרחק של ה-L הקרובה מהרווח. וכלל אחד קשיח:
    גישור לא מכסה מרכז של תווית L.
  3. מסווג אחד (gradient boosting) מחליט אילו צמתים הם חלק מקיר, ומסווג שני אילו קשתות לגשר. גישור נעשה לאורך
     הקשת בלבד: המעטפת הקמורה של הצדדים שפונים זה לזה, ולא סגירה עגולה סביב כל אבן.

גרסה 6 (ניסוי מבוקר מול 5.2, results/v6_criteria.md):
  6א. build(ctx, neighbors="delaunay"): שכנות טבעית במקום K השכנים הקרובים. שני רכיבים שכנים אם ורק אם צלע
      בטריאנגולציית Delaunay של נקודות השפה מחברת ביניהם, באורך עד GMAX_M. אין K: צלע כזו קיימת רק כשאין
      נקודה של רכיב שלישי במעגל שעובר דרך שתי הנקודות ("אין כלום ביניהם"), כמו בחלוקת דף לפי וורונוי של שטחים.
  6ב. שרשראות W: שלב 2 מקבל תכונות יחסיות על גרף הקיר ששלב 1 חזה (chain_features): האם השרשרת מכילה
      עוגן W (הצומת הקרוב לתווית W שנקראה), כמה צעדים לעוגן, שטח הדיו והאורך של השרשרת, ומספר העוגנים.

את שני המסווגים מאמנים על תוכניות סינתטיות, והתוויות נלקחות מהאמת של המחולל, בלי תיוג אנושי
(src/train_graph.py). העיבוד המקדים והסופי זהים לגרסה 4 (plan_cv.prepare, plan_cv.finish_graph).
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from plan_cv import _glyphs

STYLE_LIST = ["stone_by_stone_outline", "stone_by_stone_filled", "solid_fill", "two_parallel_lines"]
GMAX_M = 1.0  # קשתות רק בין רכיבים שהשפות שלהם קרובות מזה
K_NEIGH = 8  # לכל צומת לכל היותר כמה קשתות (לשכנים הקרובים ביותר)
MIN_DIAG_M = 0.05  # רכיב קטן מזה (נקודה, רעש) לא נכנס לגרף
STONE_MAX_M2 = 1.5  # רכיב ממולא קטן מזה נחשב לאבן: ממלאים אותו, ואם הוא פתוח גם את המעטפת שלו
BAND_TOL_M = 0.10  # בגישור: נקודות השפה שקרובות לצד השני עד המרחק בין הרכיבים ועוד זה
SPLIT_M = 2.0  # רכיב שהאלכסון שלו ארוך מזה (רשת של קווים, קירות של שני קווים שמחוברים לגבול החפירה)
TILE_M = 1.0  # נחתך לאריחים בגודל הזה, וכל חתיכה היא צומת נפרד
W_KEEP = 0.2  # ברירת המחדל של read_loci (חלק תוויות ה-W שנשארות). ניסוי הרגישות של גרסה 6 קובע 1.0
ANCHOR_M = 0.5  # גרסה 6ב: עוגן W הוא הצומת שהשפה שלו הכי קרובה למרכז התווית, אם המרחק עד זה
HOP_CAP = 10  # גרסה 6ב: תקרה למרחק בצעדים מעוגן
CHAIN_NAMES = ["ch_anchor", "ch_hop", "ch_ink_m2", "ch_extent_m", "ch_n_anchor"]

NODE_NAMES = (
    [
        "log_ink_m2",
        "log_filled_m2",
        "ring",
        "log_hull_m2",
        "solidity",
        "major_m",
        "minor_m",
        "elong",
        "h_m",
        "w_m",
        "stroke_max_m",
        "stroke_mean_m",
        "ends",
        "ends_per_m",
        "h_text",
        "w_text",
        "glyph",
        "has_text_h",
        "gray_mean",
        "ink_density_1m",
        "log_s",
    ]
    + [f"style_{k}" for k in STYLE_LIST]
    + ["dist_L_m", "dist_W_m", "L_inside", "has_L"]
    + ["nn_gap_m", "n_within_0.3m", "n_within_1m", "nbr_dlogfilled", "nbr_ring_frac", "nbr_align"]
)
_PAIR = ["log_filled_m2", "ring", "stroke_max_m", "elong", "ends", "glyph", "solidity", "ink_density_1m"]
EDGE_NAMES = (
    ["gap_m", "gap_rel_mean", "gap_rel_min", "size_ratio"]
    + [f"{k}_{f}" for k in _PAIR for f in ("min", "max")]
    + [
        "seg_ink",
        "seg_ink0",
        "seg_gray",
        "seg_light",
        "cos_a",
        "cos_b",
        "cos_ab",
        "crowd",
        "log_s",
        "seg_L_m",
        "mid_W_m",
    ]
    + [f"style_{k}" for k in STYLE_LIST]
)


@dataclass
class Graph:
    lab: np.ndarray  # תוויות הרכיבים (ndi.label על הדיו אחרי העיבוד המקדים)
    ids: np.ndarray  # מספר הרכיב של כל צומת
    sl: list  # מלבן חוסם של כל צומת
    X: np.ndarray  # וקטור התכונות של כל צומת
    pts: list  # דגימה של נקודות השפה של כל צומת (y, x), בקואורדינטות של התמונה
    filled_m2: np.ndarray
    ring: np.ndarray
    hull_m2: np.ndarray
    poly: list  # קודקודי המעטפת הקמורה (x, y) במלבן החוסם, או None
    E: np.ndarray  # קשתות: זוגות של אינדקסי צמתים (i < j)
    EP: np.ndarray  # הנקודות הקרובות: ya, xa (על i), yb, xb (על j)
    F: np.ndarray  # וקטור התכונות של כל קשת
    s: float
    shape: tuple
    Lc: np.ndarray  # מרכזי תוויות L (y, x)
    Wc: np.ndarray | None = None  # מרכזי תוויות W (y, x). גרסה 6ב


def _style_vec(style):
    return [float(style == k) for k in STYLE_LIST]


def build(ctx: dict, neighbors: str = "knn") -> Graph:
    """neighbors: "knn" (גרסה 5, עד K_NEIGH שכנים לכל צומת) או "delaunay" (גרסה 6א, שכנות טבעית)."""
    g, ink, ink0, s, style, text_h = ctx["g"], ctx["ink"], ctx["ink0"], ctx["s"], ctx.get("style"), ctx.get("text_h")
    lab, n = ndi.label(ink, structure=np.ones((3, 3)))
    lab, n = _split_big(lab, n, s)
    objs = ndi.find_objects(lab)
    dt = ndi.distance_transform_edt(ink)
    nb = ndi.convolve(ink.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant")
    ends = np.bincount(lab[ink & (nb == 2)], minlength=n + 1)
    glyph = _glyphs(objs, text_h) if text_h else set()
    dens = ndi.uniform_filter(ink0.astype(np.float32), size=max(3, int(round(1.0 * s))))
    sv = _style_vec(style)
    cell = max(1, int(round(0.04 * s)))
    th = text_h or 0.0
    loci = ctx.get("loci") or []
    cen = lambda k: np.asarray(
        [[(b["box"][1] + b["box"][3]) / 2, (b["box"][0] + b["box"][2]) / 2] for b in loci if b.get("kind") == k], float
    ).reshape(-1, 2)
    Lc, Wc = cen("L"), cen("W")
    TL, TW = (cKDTree(Lc) if len(Lc) else None), (cKDTree(Wc) if len(Wc) else None)
    CAP = 3.0
    rows, ids, sls, pts, filled_l, ring_l, hull_l, poly_l, ang_l, diag_l = [], [], [], [], [], [], [], [], [], []
    for i, sl in enumerate(objs, 1):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        diag = float(np.hypot(h, w))
        if diag < max(4.0, MIN_DIAG_M * s):
            continue
        comp = lab[sl] == i
        a = int(comp.sum())
        fm = ndi.binary_fill_holes(comp)
        filled = int(fm.sum())
        ring = (filled - a) / max(filled, 1)
        bd = fm & ~ndi.binary_erosion(fm)
        by, bx = np.nonzero(bd)
        hull_area, poly = float(filled), None
        if len(by) >= 3:
            try:
                H = ConvexHull(np.stack([bx, by], 1).astype(float))
                hull_area, poly = max(float(H.volume), float(filled)), np.stack([bx, by], 1)[H.vertices]
            except Exception:  # נקודות על קו אחד
                pass
        ys, xs = np.nonzero(fm)
        if len(ys) >= 3:
            ev, evec = np.linalg.eigh(np.cov(np.stack([xs, ys]).astype(float)))
            major, minor = 4 * np.sqrt(max(ev[1], 0)), 4 * np.sqrt(max(ev[0], 0))
            ang = float(np.arctan2(evec[1, 1], evec[0, 1]))
        else:
            major = minor = 1.0
            ang = 0.0
        dv = dt[sl][comp]
        maxdt, meandt = float(dv.max()), float(dv.mean())
        length_m = a / max(2 * meandt, 1.0) / s
        gy, gx = by + sl[0].start, bx + sl[1].start
        _, first = np.unique((gy // cell) * 1_000_003 + (gx // cell), return_index=True)
        pts.append(np.stack([gy[first], gx[first]], 1))
        cy, cx = int(ys.mean()) + sl[0].start, int(xs.mean()) + sl[1].start
        P_ = np.stack([gy, gx], 1).astype(float)
        dL = min(CAP, TL.query(P_)[0].min() / s) if TL is not None else CAP
        dW = min(CAP, TW.query(P_)[0].min() / s) if TW is not None else CAP
        Lin = 0.0
        for ly, lx in Lc:
            yy_, xx_ = int(ly) - sl[0].start, int(lx) - sl[1].start
            if 0 <= yy_ < h and 0 <= xx_ < w and fm[yy_, xx_]:
                Lin += 1
        rows.append(
            [
                np.log(a / s / s + 1e-6),
                np.log(filled / s / s + 1e-6),
                ring,
                np.log(hull_area / s / s + 1e-6),
                filled / max(hull_area, 1.0),
                major / s,
                minor / s,
                minor / max(major, 1e-6),
                h / s,
                w / s,
                2 * maxdt / s,
                2 * meandt / s,
                float(ends[i]),
                ends[i] / max(length_m, 0.02),
                h / th if th else 0.0,
                w / th if th else 0.0,
                float(i in glyph),
                float(th > 0),
                float(g[sl][comp].mean()) / 255.0,
                float(dens[cy, cx]),
                np.log(s),
            ]
            + sv
            + [dL, dW, Lin, float(len(Lc) > 0)]
        )
        ids.append(i)
        sls.append(sl)
        filled_l.append(filled / s / s)
        ring_l.append(ring)
        hull_l.append(hull_area / s / s)
        poly_l.append(poly)
        ang_l.append(ang)
        diag_l.append(diag)
    N = len(ids)
    X = np.asarray(rows, float).reshape(N, len(NODE_NAMES) - 6)  # 6 עמודות ההקשר מתווספות בסוף
    ang_a, diag_a = np.asarray(ang_l), np.asarray(diag_l)
    E, EP, F = np.zeros((0, 2), int), np.zeros((0, 4)), np.zeros((0, len(EDGE_NAMES)))
    ctxf = np.zeros((N, 6))
    ctxf[:, 0] = GMAX_M
    if N >= 2:
        allp = np.concatenate(pts).astype(float)
        own = np.repeat(np.arange(N), [len(p) for p in pts])
        T = cKDTree(allp)
        R = GMAX_M * s
        best: dict = {}
        nbrs = [[] for _ in range(N)]
        dl = _delaunay_pairs(allp, own, R) if neighbors == "delaunay" else None
        for i in range(N):
            P = pts[i].astype(float)
            lst = T.query_ball_point(P, r=R)
            cand = np.unique(np.fromiter((k for l in lst for k in l), int)) if len(lst) else np.zeros(0, int)
            cand = cand[own[cand] != i]
            if not len(cand):
                continue
            dd, ii = cKDTree(P).query(allp[cand])
            oj = own[cand]
            order = np.lexsort((dd, oj))
            ojs = oj[order]
            sel = order[np.r_[True, ojs[1:] != ojs[:-1]]]
            js, ds = oj[sel], dd[sel]
            pa, pb = P[ii[sel]], allp[cand[sel]]
            ctxf[i, 0] = ds.min() / s
            ctxf[i, 1] = (ds <= 0.3 * s).sum()
            ctxf[i, 2] = (ds <= 1.0 * s).sum()
            if dl is not None:
                continue
            for t in np.argsort(ds)[:K_NEIGH]:
                j = int(js[t])
                nbrs[i].append((j, pb[t] - pa[t]))
                key = (min(i, j), max(i, j))
                if key not in best or best[key][0] > ds[t]:
                    a_, b_ = (pa[t], pb[t]) if i < j else (pb[t], pa[t])
                    best[key] = (float(ds[t]), a_, b_)
        if dl is not None:  # גרסה 6א: הקשתות והשכנים מהטריאנגולציה, לא מ-K הקרובים
            for (i, j), (d_, a_, b_) in dl.items():
                best[(i, j)] = (d_, a_, b_)
                nbrs[i].append((j, b_ - a_))
                nbrs[j].append((i, a_ - b_))
        for i in range(N):
            if nbrs[i]:
                js = [j for j, _ in nbrs[i]]
                ctxf[i, 3] = float(np.median(X[js, 1] - X[i, 1]))
                ctxf[i, 4] = float(np.mean(X[js, 2] >= 0.25))
                cs = [abs(np.cos(ang_a[i] - np.arctan2(v[0], v[1]))) for _, v in nbrs[i] if np.hypot(*v) > 0]
                ctxf[i, 5] = float(np.mean(cs)) if cs else 0.0
        if best:
            keys = sorted(best)
            E = np.asarray(keys, int)
            EP = np.asarray([[*best[k][1], *best[k][2]] for k in keys], float)
            ink_f, ink0_f = ink, ink0
            light = g < 236
            pi = {k: NODE_NAMES.index(k) for k in _PAIR if k in NODE_NAMES}
            rowsE = []
            for (i, j), (ya, xa, yb, xb) in zip(E, EP):
                d = float(np.hypot(yb - ya, xb - xa))
                L = max(2, int(np.ceil(d)) + 1)
                yy = np.clip(np.round(np.linspace(ya, yb, L)).astype(int), 0, ink.shape[0] - 1)
                xx = np.clip(np.round(np.linspace(xa, xb, L)).astype(int), 0, ink.shape[1] - 1)
                inner = slice(1, -1) if L > 2 else slice(0, L)
                va = np.arctan2(yb - ya, xb - xa)
                mid = ((ya + yb) / 2, (xa + xb) / 2)
                crowd = len(set(own[T.query_ball_point(mid, r=max(2.0, 0.15 * s))]) - {i, j})
                fi, fj = filled_l[i], filled_l[j]
                pair = []
                for k in _PAIR:
                    a_, b_ = X[i, pi[k]], X[j, pi[k]]
                    pair += [min(a_, b_), max(a_, b_)]
                rowsE.append(
                    [
                        d / s,
                        d / ((diag_a[i] + diag_a[j]) / 2),
                        d / min(diag_a[i], diag_a[j]),
                        min(fi, fj) / max(fi, fj, 1e-9),
                    ]
                    + pair
                    + [
                        float(ink_f[yy[inner], xx[inner]].mean()),
                        float(ink0_f[yy[inner], xx[inner]].mean()),
                        float(g[yy, xx].mean()) / 255.0,
                        float(light[yy[inner], xx[inner]].mean()),
                        abs(np.cos(ang_a[i] - va)),
                        abs(np.cos(ang_a[j] - va)),
                        abs(np.cos(ang_a[i] - ang_a[j])),
                        float(crowd),
                        np.log(s),
                        _seg_dist(Lc, ya, xa, yb, xb, s, CAP),
                        min(CAP, float(np.hypot(Wc[:, 0] - mid[0], Wc[:, 1] - mid[1]).min()) / s) if len(Wc) else CAP,
                    ]
                    + sv
                )
            F = np.asarray(rowsE, float)
    X = np.concatenate([X, ctxf], 1) if N else np.zeros((0, len(NODE_NAMES)))
    return Graph(
        lab,
        np.asarray(ids, int),
        sls,
        X,
        pts,
        np.asarray(filled_l),
        np.asarray(ring_l),
        np.asarray(hull_l),
        poly_l,
        E,
        EP,
        F,
        s,
        ink.shape,
        Lc,
        Wc,
    )


def _delaunay_pairs(allp: np.ndarray, own: np.ndarray, R: float) -> dict | None:
    """גרסה 6א: זוגות הרכיבים שצלע Delaunay (על נקודות השפה של כל הרכיבים) מחברת ביניהם, באורך עד R.
    לכל זוג (i < j): (אורך הצלע הקצרה ביותר, הקצה שלה על i, הקצה שלה על j). None אם אין טריאנגולציה
    (פחות משלוש נקודות, או כולן על קו אחד), ואז build חוזר ל-K השכנים."""
    if len(allp) < 3 or own.min() == own.max():
        return None
    try:
        tri = Delaunay(allp)
    except Exception:  # QhullError: כל הנקודות על קו אחד
        return None
    S = tri.simplices
    e = np.concatenate([S[:, [0, 1]], S[:, [1, 2]], S[:, [0, 2]]])
    e = e[own[e[:, 0]] != own[e[:, 1]]]
    sw = own[e[:, 0]] > own[e[:, 1]]
    e[sw] = e[sw][:, ::-1]
    d = np.hypot(*(allp[e[:, 0]] - allp[e[:, 1]]).T)
    ok = d <= R
    e, d = e[ok], d[ok]
    if not len(e):
        return {}
    oi, oj = own[e[:, 0]], own[e[:, 1]]
    order = np.lexsort((d, oj, oi))
    e, d, oi, oj = e[order], d[order], oi[order], oj[order]
    first = np.r_[True, (oi[1:] != oi[:-1]) | (oj[1:] != oj[:-1])]
    return {
        (int(a), int(b)): (float(dd), allp[p].copy(), allp[q].copy())
        for a, b, dd, (p, q) in zip(oi[first], oj[first], d[first], e[first])
    }


def w_anchors(pts: list, Wc: np.ndarray | None, s: float) -> np.ndarray:
    """גרסה 6ב: לכל תווית W, הצומת שנקודות השפה שלו הכי קרובות למרכז שלה, אם המרחק עד ANCHOR_M."""
    if Wc is None or not len(Wc) or not len(pts):
        return np.zeros(0, int)
    allp = np.concatenate(pts).astype(float)
    own = np.repeat(np.arange(len(pts)), [len(p) for p in pts])
    d, k = cKDTree(allp).query(np.asarray(Wc, float))
    return np.unique(own[k[d <= ANCHOR_M * s]]).astype(int)


def chain_features(
    N: int,
    E: np.ndarray,
    pn: np.ndarray,
    pe: np.ndarray,
    t_node: float,
    t_edge: float,
    anchors: np.ndarray,
    ink_m2: np.ndarray,
    boxes: np.ndarray,
    s: float,
) -> np.ndarray:
    """גרסה 6ב: תכונות יחסיות לכל צומת, על גרף הקיר ששלב 1 חזה (צמתים עם pn >= t_node, וקשתות עם pe >= t_edge
    ששני הקצוות שלהן בגרף). שרשרת = רכיב הקשירות של הצומת בגרף הזה (צומת שלא נחזה כקיר: שרשרת של עצמו).
    העמודות (CHAIN_NAMES): האם יש בשרשרת עוגן W, מרחק בצעדים לעוגן (עד HOP_CAP), שטח הדיו של השרשרת במ"ר,
    האורך שלה במטרים (האלכסון של המלבן החוסם את כל הצמתים שלה), ומספר העוגנים בה. boxes: y0, y1, x0, x1."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra

    if N == 0:
        return np.zeros((0, len(CHAIN_NAMES)))
    wall = pn >= t_node
    keep = (pe >= t_edge) & wall[E[:, 0]] & wall[E[:, 1]] if len(E) else np.zeros(0, bool)
    Ek = E[keep] if len(E) else np.zeros((0, 2), int)
    A = coo_matrix((np.ones(len(Ek)), (Ek[:, 0], Ek[:, 1])), shape=(N, N)).tocsr()
    nc, comp = connected_components(A, directed=False)
    anc = np.zeros(N, bool)
    anc[np.asarray(anchors, int)] = True
    n_anc = np.bincount(comp, weights=anc.astype(float), minlength=nc)
    ink = np.bincount(comp, weights=ink_m2, minlength=nc)
    B = np.asarray(boxes, float).reshape(N, 4)
    y0, x0 = np.full(nc, np.inf), np.full(nc, np.inf)
    y1, x1 = np.full(nc, -np.inf), np.full(nc, -np.inf)
    np.minimum.at(y0, comp, B[:, 0])
    np.maximum.at(y1, comp, B[:, 1])
    np.minimum.at(x0, comp, B[:, 2])
    np.maximum.at(x1, comp, B[:, 3])
    ext = np.hypot(y1 - y0, x1 - x0) / s
    hop = np.full(N, float(HOP_CAP))
    if anc.any():
        D = dijkstra(A, directed=False, indices=np.nonzero(anc)[0], unweighted=True, min_only=True, limit=HOP_CAP)
        hop = np.minimum(D, HOP_CAP)
    return np.stack([(n_anc[comp] > 0).astype(float), hop, ink[comp], ext[comp], n_anc[comp]], 1)


def graph_chain(G: Graph, pn: np.ndarray, pe: np.ndarray, t_node: float, t_edge: float) -> np.ndarray:
    """chain_features על גרף שנבנה ב-build."""
    N = len(G.ids)
    boxes = np.asarray([[sl[0].start, sl[0].stop, sl[1].start, sl[1].stop] for sl in G.sl], float).reshape(N, 4)
    ink = np.exp(G.X[:, 0]) if N else np.zeros(0)
    return chain_features(N, G.E, pn, pe, t_node, t_edge, w_anchors(G.pts, G.Wc, G.s), ink, boxes, G.s)


def node2_matrix(X: np.ndarray, pn1: np.ndarray, CF: np.ndarray) -> np.ndarray:
    """הקלט של מסווג הצמתים בשלב 2: התכונות של גרסה 5, ההסתברות משלב 1, ותכונות השרשרת."""
    return np.concatenate([X, pn1[:, None], CF], 1)


def edge2_matrix(F: np.ndarray, E: np.ndarray, pn2: np.ndarray, pe1: np.ndarray, CF: np.ndarray) -> np.ndarray:
    """הקלט של מסווג הקשתות בשלב 2: התכונות של גרסה 5, ההסתברות של שני הצמתים משלב 2 (מינימום ומקסימום),
    ההסתברות של הקשת משלב 1, ותכונות השרשרת של שני הקצוות (מינימום ומקסימום)."""
    if not len(E):
        return np.zeros((0, F.shape[1] + 3 + 2 * len(CHAIN_NAMES)))
    a, b = pn2[E[:, 0]], pn2[E[:, 1]]
    ca, cb = CF[E[:, 0]], CF[E[:, 1]]
    return np.concatenate(
        [F, np.minimum(a, b)[:, None], np.maximum(a, b)[:, None], pe1[:, None], np.minimum(ca, cb), np.maximum(ca, cb)],
        1,
    )


def _split_big(lab: np.ndarray, n: int, s: float) -> tuple[np.ndarray, int]:
    """רכיב ארוך מ-SPLIT_M נחתך לאריחים של TILE_M: החלטה אחת על כל הרכיב לא מתאימה כשקירות מחוברים לקווים אחרים."""
    big = np.zeros(n + 1, bool)
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is not None and np.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) > SPLIT_M * s:
            big[i] = True
    if not big.any():
        return lab, n
    B = big[lab]
    T = max(4, int(round(TILE_M * s)))
    yy, xx = np.nonzero(B)
    key = lab[yy, xx].astype(np.int64) * 10_000_000 + (yy // T) * 10_000 + (xx // T)
    uk, inv = np.unique(key, return_inverse=True)
    out = lab.copy()
    out[yy, xx] = n + 1 + inv
    return out, n + len(uk)


def _seg_dist(C: np.ndarray, ya, xa, yb, xb, s: float, cap: float) -> float:
    """המרחק (במטרים, עד cap) של הנקודה הקרובה ב-C מהקטע בין (ya, xa) ל-(yb, xb)."""
    if not len(C):
        return cap
    a, b = np.array([ya, xa]), np.array([yb, xb])
    v = b - a
    t = np.clip(((C - a) @ v) / max(v @ v, 1e-9), 0, 1)
    return min(cap, float(np.hypot(*(C - (a + t[:, None] * v)).T).min()) / s)


def read_loci(meta: dict, boxes_read: list | None, w_keep: float | None = None) -> list[dict]:
    """התוויות ש\"נקראו\" בתוכנית סינתטית: תוויות האלמנטים והטקסט הנוסף, רק אלה שהקופסה שלהן נקראה.
    בתוכניות האמיתיות W נדירה (0 עד 5 לתוכנית, מול כ-12 L בחציון), ובמחולל יש W ליד כל קיר. לכן נשארת רק
    w_keep מתוויות ה-W, בהגרלה קבועה לכל תוכנית, באימון ובהערכה כאחד."""
    import random

    w_keep = W_KEEP if w_keep is None else w_keep
    if not boxes_read:
        return []
    got = {tuple(b) for b in boxes_read}
    R = random.Random(meta["seed"] * 31 + 7)
    out = []
    for lb in meta.get("labels", []) + meta.get("extra_texts", []):
        k = lb["text"][:1]
        if tuple(lb["box"]) not in got or k not in ("W", "L"):
            continue
        if k == "W" and R.random() >= w_keep:
            continue
        out.append({"kind": k, "box": lb["box"]})
    return out


def labels(
    G: Graph, wall: np.ndarray, other: np.ndarray | None, edge_mode: str = "segment"
) -> tuple[np.ndarray, np.ndarray]:
    """תוויות מהאמת של המחולל. צומת: 1 אם לפחות חצי מהדיו שלו בתוך קיר (בשוליים של 3 ס"מ), -1 (לא נכנס לאימון)
    אם הוא בעיקר מתקן או בור, אחרת 0. קשת: 1 אם שני הצמתים קיר, ולפחות 70% מהרווח ביניהם בתוך קיר.
    edge_mode="drawn" (גרסה 5.3): במקום הקטע הישר, 70% מהפיקסלים שהגישור המצויר מוסיף. כך היעד של המסווג
    הוא מה שהמסכה תצייר בפועל, וגישור שבולט לתוך פינה פנימית מקבל 0."""
    r = max(1, int(round(0.03 * G.s)))
    W = ndi.binary_dilation(wall, iterations=r)
    O = ndi.binary_dilation(other, iterations=r) if other is not None else np.zeros_like(W)
    yN = np.zeros(len(G.ids), int)
    for k, (i, sl) in enumerate(zip(G.ids, G.sl)):
        comp = G.lab[sl] == i
        fw, fo = W[sl][comp].mean(), O[sl][comp].mean()
        yN[k] = 1 if fw >= 0.5 else (-1 if fo >= 0.5 else 0)
    yE = np.zeros(len(G.E), int)
    for k, ((i, j), (ya, xa, yb, xb)) in enumerate(zip(G.E, G.EP)):
        if yN[i] == -1 or yN[j] == -1:
            yE[k] = -1
        elif yN[i] == 1 and yN[j] == 1 and edge_mode == "drawn" and (fr := _drawn_added(G, k, W)) is not None:
            yE[k] = int(fr >= 0.7)
        elif yN[i] == 1 and yN[j] == 1:
            L = max(2, int(np.ceil(np.hypot(yb - ya, xb - xa))) + 1)
            yy = np.round(np.linspace(ya, yb, L)).astype(int)
            xx = np.round(np.linspace(xa, xb, L)).astype(int)
            yE[k] = int(W[yy, xx].mean() >= 0.7)
    return yN, yE


def edge_matrix(G: Graph, pn: np.ndarray) -> np.ndarray:
    """תכונות הקשת, ועוד ההסתברות של שני הצמתים להיות קיר (מהמסווג הראשון)."""
    if not len(G.E):
        return np.zeros((0, len(EDGE_NAMES) + 2))
    a, b = pn[G.E[:, 0]], pn[G.E[:, 1]]
    return np.concatenate([G.F, np.minimum(a, b)[:, None], np.maximum(a, b)[:, None]], 1)


def render(G: Graph, pos: np.ndarray, epos: np.ndarray, bridge: str = "hull") -> np.ndarray:
    """המסכה מההחלטות: הדיו של כל צומת חיובי; אבן (ממולא קטן מ-STONE_MAX_M2) ממולאת, ואבן פתוחה גם במעטפת שלה;
    וכל קשת חיובית בין שני צמתים חיוביים מגושרת: המעטפת הקמורה של נקודות השפה שפונות זו לזו.
    bridge: "hull" (גרסה 5) - כל המעטפת. "clip" (גרסה 5.1, נבדקה ואין לה השפעה) - רק נקודות שקרובות לאחד משני
    הרכיבים עד חצי הרווח ועוד BAND_TOL_M. "between" (גרסה 5.2) - רק נקודות שהכיוונים מהן לנקודה הקרובה בכל אחד
    משני הרכיבים יוצרים זווית של 120 מעלות לפחות: פוגה בין שתי אבנים כן, משולש בפינה פנימית (כ-90 מעלות) לא."""
    m = np.zeros(G.shape, bool)
    for k in np.nonzero(pos)[0]:
        i, sl = G.ids[k], G.sl[k]
        comp = G.lab[sl] == i
        m[sl] |= comp
        if G.filled_m2[k] <= STONE_MAX_M2:
            m[sl] |= ndi.binary_fill_holes(comp)
            if G.ring[k] < 0.25 and G.hull_m2[k] <= STONE_MAX_M2 and G.poly[k] is not None:
                im = Image.new("1", (sl[1].stop - sl[1].start, sl[0].stop - sl[0].start), 0)
                ImageDraw.Draw(im).polygon([tuple(map(float, p)) for p in G.poly[k]], fill=1, outline=1)
                m[sl] |= np.asarray(im, dtype=bool)
    if len(G.E):
        tol = BAND_TOL_M * G.s
        H, W = G.shape
        canvas = Image.new("1", (W, H), 0)
        dr = ImageDraw.Draw(canvas)
        for k in np.nonzero(epos)[0]:
            i, j = G.E[k]
            if not (pos[i] and pos[j]):
                continue
            ya, xa, yb, xb = G.EP[k]
            poly, d = _bridge_poly(G, k)
            if len(G.Lc) and _covers(poly, (xa, ya, xb, yb), G.Lc, G.s):
                continue  # גישור שמכסה מרכז של תווית L: לוקוס הוא שטח פתוח, לא קיר
            if bridge != "hull":
                _clipped_bridge(m, G, i, j, poly, (xa, ya, xb, yb), d, tol, bridge)
            elif poly:
                dr.polygon(poly, fill=1, outline=1)
            else:
                dr.line([(xa, ya), (xb, yb)], fill=1, width=max(2, int(0.05 * G.s)))
        m |= np.asarray(canvas, dtype=bool)
    return m


def _bridge_poly(G: Graph, k: int):
    """המצולע של הגישור לאורך קשת k: המעטפת הקמורה של נקודות השפה בשני הרכיבים שקרובות לרכיב השני עד הרווח
    ועוד BAND_TOL_M. מחזיר (מצולע בקואורדינטות x, y או None, הרווח בפיקסלים)."""
    i, j = G.E[k]
    ya, xa, yb, xb = G.EP[k]
    d = float(np.hypot(yb - ya, xb - xa))
    tol = BAND_TOL_M * G.s
    Pi, Pj = G.pts[i].astype(float), G.pts[j].astype(float)
    di, _ = cKDTree(Pj).query(Pi)
    dj, _ = cKDTree(Pi).query(Pj)
    Q = np.concatenate([Pi[di <= d + tol], Pj[dj <= d + tol]])
    if len(Q) < 3:
        return None, d
    try:
        hv = ConvexHull(Q[:, ::-1]).vertices
    except Exception:
        return None, d
    return [tuple(map(float, q)) for q in Q[hv][:, ::-1]], d


def _drawn_added(G: Graph, k: int, W: np.ndarray) -> float | None:
    """גרסה 5.3: איזה חלק מהפיקסלים שהגישור המצויר מוסיף (מחוץ לדיו של שני הרכיבים) נמצא בתוך W."""
    i, j = G.E[k]
    poly, _ = _bridge_poly(G, k)
    if not poly:
        return None
    P = np.asarray(poly)
    x0, y0 = max(0, int(P[:, 0].min())), max(0, int(P[:, 1].min()))
    x1, y1 = min(G.shape[1], int(P[:, 0].max()) + 2), min(G.shape[0], int(P[:, 1].max()) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    im = Image.new("1", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(im).polygon([(px - x0, py - y0) for px, py in P], fill=1, outline=1)
    win = G.lab[y0:y1, x0:x1]
    add = np.array(im, dtype=bool) & (win != G.ids[i]) & (win != G.ids[j])
    return float(W[y0:y1, x0:x1][add].mean()) if add.any() else None


COS_BETWEEN = -0.5  # גרסה 5.2: זווית של 120 מעלות לפחות. נקבע מראש ב-results/v5_criteria.md, לא כוונן


def _clipped_bridge(m: np.ndarray, G: Graph, i: int, j: int, poly, seg, d: float, tol: float, mode: str):
    """מצייר את הגישור לתוך m, רק בחלק שעובר את התנאי של mode (ראו render)."""
    xa, ya, xb, yb = seg
    P = np.asarray(poly) if poly else np.asarray([(xa, ya), (xb, yb)])
    pad = int(np.ceil(d + tol)) + 3  # הנקודה הקרובה בכל רכיב, לכל נקודה בגישור, נמצאת בתוך החלון
    x0, y0 = max(0, int(P[:, 0].min()) - pad), max(0, int(P[:, 1].min()) - pad)
    x1, y1 = min(G.shape[1], int(P[:, 0].max()) + pad + 1), min(G.shape[0], int(P[:, 1].max()) + pad + 1)
    im = Image.new("1", (x1 - x0, y1 - y0), 0)
    dr = ImageDraw.Draw(im)
    if poly:
        dr.polygon([(px - x0, py - y0) for px, py in P], fill=1, outline=1)
    else:
        dr.line([(xa - x0, ya - y0), (xb - x0, yb - y0)], fill=1, width=max(2, int(0.05 * G.s)))
    br = np.array(im, dtype=bool)
    win = G.lab[y0:y1, x0:x1]
    A, B = win == G.ids[i], win == G.ids[j]
    if mode == "clip" and (A | B).any():
        br &= ndi.distance_transform_edt(~(A | B)) <= d / 2 + tol
    elif mode == "between" and A.any() and B.any():
        dA, (ay, ax) = ndi.distance_transform_edt(~A, return_indices=True)
        dB, (by, bx) = ndi.distance_transform_edt(~B, return_indices=True)
        yy, xx = np.indices(A.shape)
        cos = ((ay - yy) * (by - yy) + (ax - xx) * (bx - xx)) / np.maximum(dA * dB, 1e-9)
        br &= (cos <= COS_BETWEEN) & (dA > 0) & (dB > 0)
    m[y0:y1, x0:x1] |= br


def _covers(poly, seg, Lc: np.ndarray, s: float) -> bool:
    xa, ya, xb, yb = seg
    if not poly:
        return _seg_dist(Lc, ya, xa, yb, xb, s, 1.0) * s <= max(2.0, 0.025 * s)
    P = np.asarray(poly)  # (x, y)
    x0, y0 = P.min(0)
    x1, y1 = P.max(0)
    inside = [(ly, lx) for ly, lx in Lc if x0 <= lx <= x1 and y0 <= ly <= y1]
    if not inside:
        return False
    im = Image.new("1", (int(x1 - x0) + 3, int(y1 - y0) + 3), 0)
    ImageDraw.Draw(im).polygon([(px - x0 + 1, py - y0 + 1) for px, py in P], fill=1, outline=1)
    a = np.asarray(im, dtype=bool)
    return any(a[int(ly - y0 + 1), int(lx - x0 + 1)] for ly, lx in inside)


class GraphModel:
    """שני המסווגים והספים. decide(ctx) מחזיר את המסכה לפני העיבוד הסופי, כמו ש-plan_cv.structure_mask מצפה."""

    def __init__(
        self,
        node_clf,
        edge_clf,
        t_node: float = 0.5,
        t_edge: float = 0.5,
        tag: str = "v5",
        bridge: str = "hull",
        use_loci: bool = True,
        neighbors: str = "knn",
        stage2: dict | None = None,
    ):
        self.node_clf, self.edge_clf, self.t_node, self.t_edge, self.tag = node_clf, edge_clf, t_node, t_edge, tag
        self.bridge, self.use_loci = bridge, use_loci  # use_loci=False: ניסוי הביקורת, בלי תוויות W/L
        self.neighbors = neighbors  # "knn" (גרסה 5) או "delaunay" (גרסה 6)
        # גרסה 6ב: {"node", "edge": המסווגים של שלב 2, "t1_node", "t1_edge": הספים של שלב 1 לגרף הקיר}.
        # אז t_node ו-t_edge הם הספים על ההסתברויות של שלב 2.
        self.stage2 = stage2

    def build(self, ctx: dict) -> Graph:
        return build(ctx if self.use_loci else {**ctx, "loci": []}, neighbors=self.neighbors)

    def predict(self, G: Graph) -> tuple[np.ndarray, np.ndarray]:
        pn = self.node_clf.predict_proba(G.X)[:, 1] if len(G.ids) else np.zeros(0)
        pe = self.edge_clf.predict_proba(edge_matrix(G, pn))[:, 1] if len(G.E) else np.zeros(0)
        if self.stage2 is None:
            return pn, pe
        s2 = self.stage2
        CF = graph_chain(G, pn, pe, s2["t1_node"], s2["t1_edge"])
        pn2 = s2["node"].predict_proba(node2_matrix(G.X, pn, CF))[:, 1] if len(G.ids) else np.zeros(0)
        pe2 = s2["edge"].predict_proba(edge2_matrix(G.F, G.E, pn2, pe, CF))[:, 1] if len(G.E) else np.zeros(0)
        return pn2, pe2

    def decide(self, ctx: dict) -> np.ndarray:
        G = self.build(ctx)
        pn, pe = self.predict(G)
        return render(G, pn >= self.t_node, pe >= self.t_edge, bridge=self.bridge)

    def with_thresholds(self, t_node: float, t_edge: float, bridge: str | None = None) -> "GraphModel":
        b = self.bridge if bridge is None else bridge
        return GraphModel(
            self.node_clf,
            self.edge_clf,
            t_node,
            t_edge,
            f"{self.tag}:{t_node}:{t_edge}" + (f":{b}" if b != "hull" else ""),
            b,
            self.use_loci,
            self.neighbors,
            self.stage2,
        )

    def save(self, path: Path):
        Path(path).write_bytes(
            pickle.dumps(
                {
                    "node": self.node_clf,
                    "edge": self.edge_clf,
                    "t_node": self.t_node,
                    "t_edge": self.t_edge,
                    "tag": self.tag,
                    "bridge": self.bridge,
                    "use_loci": self.use_loci,
                    "neighbors": self.neighbors,
                    "stage2": self.stage2,
                }
            )
        )

    @staticmethod
    def load(path: Path) -> "GraphModel":
        # pickle מריץ קוד בטעינה. נטען רק קובץ שהפרויקט הזה אימן בעצמו (models/, מ-train_graph.py), אף פעם לא
        # קובץ ממקור אחר.
        d = pickle.loads(Path(path).read_bytes())
        return GraphModel(
            d["node"],
            d["edge"],
            d["t_node"],
            d["t_edge"],
            d["tag"],
            d.get("bridge", "hull"),
            d.get("use_loci", True),
            d.get("neighbors", "knn"),
            d.get("stage2"),
        )


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "plan_graph_v5.pkl"

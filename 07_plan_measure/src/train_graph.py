"""אימון שני המסווגים של גרסה 5 (src/plan_graph.py) על תוכניות סינתטיות, בלי תיוג אנושי.

הזרעים של האימון (300000 ומעלה) לא מופיעים באף סט הערכה (1000, 20000, 40000, 80000).
  - רמת ריאליזם 2: 25 תוכניות לכל אחד מ-8 הסגנונות (200), עם הקריאה החלקית של הטקסט שבמחולל;
  - רמה 1: 12 לכל אחד מ-6 סגנונות (72), ורמה 0: 12 לכל אחד מ-4 (48). ברמות 0-1 נקרא 80% מהטקסט.
קנה המידה מוזז ב-3% לכל היותר, כמו השגיאה של סרגל שנמדד. התוויות: plan_graph.labels.
המסווג של הקשתות מקבל גם את ההסתברות של שני הצמתים. באימון היא מגיעה מתחזית out-of-fold
(5 קבוצות לפי תוכנית), כדי שלא יראה הסתברויות מושלמות מדי.

  python 07_plan_measure/src/train_graph.py      # כותב models/plan_graph_v5.pkl ו-results/v5_training.json
  python 07_plan_measure/src/train_graph.py --no-loci --out 07_plan_measure/models/plan_graph_v5_noloci.pkl \
      --report 07_plan_measure/results/v5_training_noloci.json      # ביקורת: אותו אימון בלי תוויות W/L

גרסה 6 (results/v6_criteria.md):
  python 07_plan_measure/src/train_graph.py --neighbors delaunay --bridge between --tag v6a \
      --out 07_plan_measure/models/plan_graph_v6a.pkl --report 07_plan_measure/results/v6a_training.json
  python 07_plan_measure/src/train_graph.py --neighbors delaunay --bridge between --tag v6b --w-chains <tn>:<te> \
      --out 07_plan_measure/models/plan_graph_v6b.pkl --report 07_plan_measure/results/v6b_training.json
--w-chains: שלב 2 עם תכונות השרשרת (plan_graph.chain_features), על גרף הקיר של שלב 1 בספים שניתנו (מהכוונון
של 6א). באימון, ההסתברויות של שלב 1 הן out-of-fold, וכך גם ההסתברויות של הצמתים בשלב 2 שעוברות לקשתות.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TRAIN = [(2, 300000, 25, "ALL_STYLES2"), (1, 310000, 12, "ALL_STYLES"), (0, 320000, 12, "STYLES")]


def _boxes_read(p, realism: int):
    if "text_boxes_read" in p.meta:
        return p.meta["text_boxes_read"]
    R = random.Random(p.meta["seed"] * 13 + 1)  # כמו eval_synth --read-rate 0.8
    return [b for b in p.meta["text_boxes"] if R.random() < 0.8]


def _extract(job):
    seed, style, realism, use_loci, edge_mode, neighbors = job
    import plan_cv
    import plan_graph as pg
    from synth_plans import VLM_STYLE, make_plan

    p = make_plan(seed, style=style, realism=realism)
    g = np.asarray(p.image)
    tb = _boxes_read(p, realism)
    s = p.px_per_m * (1 + random.Random(seed * 17 + 3).uniform(-0.03, 0.03))
    bars = plan_cv.find_scale_bars(plan_cv.binarize(g))
    excl = [(b.x0, b.x1, b.y0, b.y1) for b in bars[:1]]
    ctx = plan_cv.prepare(g, s, exclude=excl, text_boxes=tb)
    ctx["style"] = VLM_STYLE[style]
    ctx["loci"] = pg.read_loci(p.meta, tb) if use_loci else []
    G = pg.build(ctx, neighbors=neighbors)
    yN, yE = pg.labels(G, p.wall_mask, p.meta.get("other_mask"), edge_mode)
    N = len(G.ids)
    extra = {
        "anchors": pg.w_anchors(G.pts, G.Wc, G.s),
        "s": G.s,
        "boxes": np.asarray([[sl[0].start, sl[0].stop, sl[1].start, sl[1].stop] for sl in G.sl], float).reshape(N, 4),
    }
    return G.X.astype(np.float32), yN, G.E, G.F.astype(np.float32), yE, extra


def _clf():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default=str(HERE.parent / "models" / "plan_graph_v5.pkl"))
    ap.add_argument("--report", default=str(HERE.parent / "results" / "v5_training.json"))
    ap.add_argument("--no-loci", action="store_true", help="ניסוי ביקורת: בלי תוויות W/L, באימון ובשימוש")
    ap.add_argument(
        "--edge-label",
        default="segment",
        choices=["segment", "drawn"],
        help="segment: הקטע הישר (גרסה 5). drawn: הגישור המצויר (גרסה 5.3)",
    )
    ap.add_argument("--tag", default=None)
    ap.add_argument("--neighbors", default="knn", choices=["knn", "delaunay"], help="knn: גרסה 5. delaunay: גרסה 6א")
    ap.add_argument("--bridge", default="hull", choices=["hull", "clip", "between"], help="צורת הגישור שנשמרת במודל")
    ap.add_argument(
        "--w-chains",
        default=None,
        metavar="TN:TE",
        help="גרסה 6ב: שלב 2 עם תכונות שרשראות W, על גרף הקיר של שלב 1 בספים האלה",
    )
    a = ap.parse_args()
    import synth_plans
    import plan_graph as pg
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    t0 = time.time()
    jobs = []
    for realism, seed0, n, styles_name in TRAIN:
        styles = getattr(synth_plans, styles_name)
        jobs += [
            (seed0 + i * 7 + synth_plans.ALL_STYLES2.index(st), st, realism, not a.no_loci, a.edge_label, a.neighbors)
            for i in range(n)
            for st in styles
        ]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(_extract, jobs, chunksize=2))
    t1 = time.time()
    Xs, yNs, gN, Fs, yEs, gE, Es = [], [], [], [], [], [], []
    for k, (X, yN, E, F, yE, _) in enumerate(res):
        Xs.append(X)
        yNs.append(yN)
        gN.append(np.full(len(yN), k))
        Fs.append(F)
        yEs.append(yE)
        gE.append(np.full(len(yE), k))
        Es.append(E)
    X, yN, gN = np.concatenate(Xs), np.concatenate(yNs), np.concatenate(gN)
    okN = yN >= 0
    # הסתברות out-of-fold לכל צומת, לפי תוכנית
    pn_oof = np.zeros(len(yN))
    for tr, te in GroupKFold(5).split(X[okN], yN[okN], gN[okN]):
        idx = np.nonzero(okN)[0]
        m = _clf().fit(X[idx[tr]], yN[idx[tr]])
        pn_oof[idx[te]] = m.predict_proba(X[idx[te]])[:, 1]
    rest = ~okN
    node_clf = _clf().fit(X[okN], yN[okN])
    if rest.any():
        pn_oof[rest] = node_clf.predict_proba(X[rest])[:, 1]
    # קשתות, עם ההסתברויות של הצמתים
    off = np.cumsum([0] + [len(y) for y in yNs])
    FE, yE, gEc = [], [], []
    for k in range(len(res)):
        E, F = Es[k], Fs[k]
        if not len(E):
            continue
        pa, pb = pn_oof[off[k] + E[:, 0]], pn_oof[off[k] + E[:, 1]]
        FE.append(np.concatenate([F, np.minimum(pa, pb)[:, None], np.maximum(pa, pb)[:, None]], 1))
        yE.append(yEs[k])
        gEc.append(gE[k])
    FE, yE, gEc = np.concatenate(FE), np.concatenate(yE), np.concatenate(gEc)
    okE = yE >= 0
    pe_oof = np.zeros(okE.sum())
    idx = np.nonzero(okE)[0]
    for tr, te in GroupKFold(5).split(FE[okE], yE[okE], gEc[okE]):
        m = _clf().fit(FE[idx[tr]], yE[idx[tr]])
        pe_oof[te] = m.predict_proba(FE[idx[te]])[:, 1]
    edge_clf = _clf().fit(FE[okE], yE[okE])
    stage2, rep2 = None, {}
    if a.w_chains:
        stage2, rep2 = _train_stage2(a, res, yNs, Es, Fs, yEs, pn_oof, pe_oof, okE, FE, edge_clf, off)
    model = pg.GraphModel(
        node_clf,
        edge_clf,
        0.5,
        0.5,
        a.tag or ("v5_noloci" if a.no_loci else "v5"),
        bridge=a.bridge,
        use_loci=not a.no_loci,
        neighbors=a.neighbors,
        stage2=stage2,
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(Path(a.out))
    rep = {
        "what": "Training of the v5 graph classifiers on synthetic plans (labels from the generator's truth).",
        "use_loci": not a.no_loci,
        "edge_label": a.edge_label,
        "neighbors": a.neighbors,
        "bridge": a.bridge,
        "w_chains": a.w_chains,
        **rep2,
        "plans": len(res),
        "train_sets": [{"realism": r, "seed0": s0, "per_style": n, "styles": sn} for r, s0, n, sn in TRAIN],
        "nodes": int(okN.sum()),
        "nodes_wall_share": round(float(yN[okN].mean()), 4),
        "nodes_ignored": int((~okN).sum()),
        "edges": int(okE.sum()),
        "edges_bridge_share": round(float(yE[okE].mean()), 4),
        "node_auc_out_of_fold": round(float(roc_auc_score(yN[okN], pn_oof[okN])), 4),
        "edge_auc_out_of_fold": round(float(roc_auc_score(yE[okE], pe_oof)), 4),
        "seconds": {"extract": round(t1 - t0), "train": round(time.time() - t1)},
        "node_features": pg.NODE_NAMES,
        "edge_features": pg.EDGE_NAMES + ["p_node_min", "p_node_max"],
    }
    Path(a.report).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if not k.endswith("features")}, indent=1))


def _train_stage2(a, res, yNs, Es, Fs, yEs, pn_oof, pe_oof, okE, FE, edge_clf, off):
    """גרסה 6ב: שלב 2. ההסתברויות של שלב 1 (out-of-fold) בונות את גרף הקיר של כל תוכנית, ממנו תכונות השרשרת."""
    import plan_graph as pg
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    t1n, t1e = map(float, a.w_chains.split(":"))
    pe_all = np.zeros(len(okE))
    pe_all[okE] = pe_oof
    if (~okE).any():
        pe_all[~okE] = edge_clf.predict_proba(FE[~okE])[:, 1]
    offE = np.cumsum([0] + [len(y) for y in yEs])
    CFs, X2s = [], []
    for k, (X, yN, E, F, yE, ex) in enumerate(res):
        N = len(yN)
        pn1, pe1 = pn_oof[off[k] : off[k + 1]], pe_all[offE[k] : offE[k + 1]]
        ink = np.exp(X[:, 0].astype(float)) if N else np.zeros(0)
        CF = pg.chain_features(N, E, pn1, pe1, t1n, t1e, ex["anchors"], ink, ex["boxes"], ex["s"])
        CFs.append(CF)
        X2s.append(pg.node2_matrix(X.astype(float), pn1, CF))
    X2 = np.concatenate(X2s)
    yN = np.concatenate(yNs)
    gN = np.concatenate([np.full(len(y), k) for k, y in enumerate(yNs)])
    okN = yN >= 0
    idx = np.nonzero(okN)[0]
    pn2_oof = np.zeros(len(yN))
    for tr, te in GroupKFold(5).split(X2[okN], yN[okN], gN[okN]):
        m = _clf().fit(X2[idx[tr]], yN[idx[tr]])
        pn2_oof[idx[te]] = m.predict_proba(X2[idx[te]])[:, 1]
    node2 = _clf().fit(X2[okN], yN[okN])
    if (~okN).any():
        pn2_oof[~okN] = node2.predict_proba(X2[~okN])[:, 1]
    FE2, yE2, gE2 = [], [], []
    for k, (X, yN_k, E, F, yE, ex) in enumerate(res):
        if not len(E):
            continue
        FE2.append(
            pg.edge2_matrix(F.astype(float), E, pn2_oof[off[k] : off[k + 1]], pe_all[offE[k] : offE[k + 1]], CFs[k])
        )
        yE2.append(yE)
        gE2.append(np.full(len(yE), k))
    FE2, yE2, gE2 = np.concatenate(FE2), np.concatenate(yE2), np.concatenate(gE2)
    ok2 = yE2 >= 0
    idx = np.nonzero(ok2)[0]
    pe2_oof = np.zeros(ok2.sum())
    for tr, te in GroupKFold(5).split(FE2[ok2], yE2[ok2], gE2[ok2]):
        m = _clf().fit(FE2[idx[tr]], yE2[idx[tr]])
        pe2_oof[te] = m.predict_proba(FE2[idx[te]])[:, 1]
    edge2 = _clf().fit(FE2[ok2], yE2[ok2])
    CFa = np.concatenate(CFs)
    anchored = CFa[:, 0] > 0
    rep = {
        "stage1_thresholds": [t1n, t1e],
        "stage2_node_auc_out_of_fold": round(float(roc_auc_score(yN[okN], pn2_oof[okN])), 4),
        "stage2_edge_auc_out_of_fold": round(float(roc_auc_score(yE2[ok2], pe2_oof)), 4),
        "anchors_total": int(sum(len(r[5]["anchors"]) for r in res)),
        "plans_with_anchor": int(sum(len(r[5]["anchors"]) > 0 for r in res)),
        "nodes_in_anchored_chain": int(anchored.sum()),
        "wall_share_in_anchored_chain": round(float(yN[okN & anchored].mean()), 4) if (okN & anchored).any() else None,
        "wall_share_outside": round(float(yN[okN & ~anchored].mean()), 4) if (okN & ~anchored).any() else None,
        "chain_features": pg.CHAIN_NAMES,
    }
    return {"node": node2, "edge": edge2, "t1_node": t1n, "t1_edge": t1e}, rep


if __name__ == "__main__":
    main()

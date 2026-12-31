"""eval_synth במקביל, תוכנית אחרי תוכנית לפי סגנון, עם תיאור גרסה שאפשר להעביר בין תהליכים.

  --spec v4                       plan_cv הנוכחי (גרסה 4)
  --spec file:<path>              עותק קפוא, למשל baselines/plan_cv_v3.py
  --spec v5[:<model>]:<tn>:<te>[:clip|:between]   גרסה 5 עם המודל (ברירת מחדל models/plan_graph_v5.pkl), הספים,
                                       וצורת הגישור: clip (5.1), between (5.2). בלי: המעטפת המלאה (5)

  python 07_plan_measure/src/eval_parallel.py --spec v5::0.5:0.5 --n 8 --realism 2 --seed0 80000 --out ...
התוצאה זהה ל-eval_synth.py על אותה גרסה (אותן תוכניות, אותם מדדים), רק מהירה יותר.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def resolve(spec: str):
    import plan_cv

    if spec == "v4":
        return plan_cv
    if spec.startswith("file:"):
        path = spec[5:]
        name = "cv_" + Path(path).stem
        m = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(m)
        sys.modules[name] = mod
        m.loader.exec_module(mod)
        return mod
    if spec.startswith("v5"):
        from plan_graph import MODEL_PATH, GraphModel

        parts = spec.split(":")
        path, tn, te = (parts[1], parts[2], parts[3]) if len(parts) >= 4 else ("", "0.5", "0.5")
        bridge = parts[4] if len(parts) >= 5 and parts[4] else "hull"
        G = GraphModel.load(Path(path) if path else MODEL_PATH).with_thresholds(float(tn), float(te), bridge)
        return types.SimpleNamespace(structure_mask=functools.partial(plan_cv.structure_mask, graph=G))
    raise ValueError(spec)


def _job(a):
    spec, n, seed0, style, realism, read_rate, w_keep = a
    import plan_graph

    if w_keep is not None:  # ניסוי הרגישות של גרסה 6: כל תוויות ה-W שנקראו נשארות
        plan_graph.W_KEEP = w_keep
    from eval_synth import run

    return run(n, seed0=seed0, styles=[style], realism=realism, cv=resolve(spec), read_rate=read_rate, return_rows=True)


def run_parallel(spec: str, n: int, seed0: int, realism: int, read_rate=None, jobs: int = 16, w_keep=None) -> dict:
    from eval_synth import aggregate
    from synth_plans import ALL_STYLES, ALL_STYLES2, STYLES

    styles = ALL_STYLES2 if realism >= 2 else ALL_STYLES if realism else STYLES
    with ProcessPoolExecutor(max_workers=min(jobs, len(styles))) as ex:
        parts = list(ex.map(_job, [(spec, n, seed0, st, realism, read_rate, w_keep) for st in styles]))
    return aggregate([r for p in parts for r in p], styles)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="v4")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--realism", type=int, default=2)
    ap.add_argument("--read-rate", type=float, default=None)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--w-keep", type=float, default=None, help="חלק תוויות ה-W שנשארות (ברירת מחדל plan_graph.W_KEEP)")
    a = ap.parse_args()
    t = time.time()
    res = run_parallel(a.spec, a.n, a.seed0, a.realism, a.read_rate, a.jobs, a.w_keep)
    print(
        a.spec,
        {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["all"].items()},
        f"{time.time() - t:.0f} s",
    )
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")

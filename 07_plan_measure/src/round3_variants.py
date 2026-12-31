"""סבב 3: הגרסאות שנבדקו לפני שנבחרה גרסה 4, על שני הסטים הסינתטיים של סבב 2 (סינתטי בלבד).

כל גרסה היא גרסה 3 (core_m=0.4, open_group_m=0.06), עם שינוי אחד או שניים. הקוד הוא src/plan_cv.py הנוכחי,
והפרמטרים של גרסה 3 נקבעים במפורש, כי ברירות המחדל השתנו בגרסה 4.
  v3        - גרסה 3
  g0        - בלי מסלול הקבוצות של אבנים פתוחות (open_group_m=None)
  c03, c025 - גישור ליבה קטן יותר (core_m 0.3 או 0.25, כלומר עד 0.6 או 0.5 מ')
  g0c03     - שני השינויים יחד: זו גרסה 4
  lines03, lines04 - גישור רק לאורך קו ישר בין שתי אבנים (core_mode="lines")
גרסה 2 נמדדת מהעותק הקפוא ב-baselines.

  python 07_plan_measure/src/round3_variants.py      # כותב results/round3_variants.json (כמה דקות)
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan_cv  # noqa: E402
from eval_synth import ALL_STYLES2, run  # noqa: E402

V3 = {"core_m": 0.4, "open_group_m": 0.06}
VARIANTS = {
    "v3": ("v3", {}),
    "g0": ("v3, no group path", {"open_group_m": None}),
    "c03": ("v3, core_m 0.3", {"core_m": 0.3}),
    "c025": ("v3, core_m 0.25", {"core_m": 0.25}),
    "g0c03": ("v3, no group path + core_m 0.3 (= v4)", {"open_group_m": None, "core_m": 0.3}),
    "lines03": ("v3, core_mode lines, core_m 0.3", {"core_mode": "lines", "core_m": 0.3}),
    "lines04": ("v3, core_mode lines, core_m 0.4", {"core_mode": "lines"}),
}
SETS = {"round2": 1000, "round2_new_seeds": 20000}
METRICS = ("iou_true_scale_mean", "walls_continuous_share_mean", "stray_m2_median", "dirty_rate", "precision_mean")


def _shim(kw: dict):
    """מודול עם structure_mask שהפרמטרים שלו קבועים, כמו ש-eval_synth מצפה."""
    return types.SimpleNamespace(structure_mask=functools.partial(plan_cv.structure_mask, **{**V3, **kw}))


def _v2():
    spec = importlib.util.spec_from_file_location("plan_cv_v2", HERE.parent / "baselines" / "plan_cv_v2.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["plan_cv_v2"] = m
    spec.loader.exec_module(m)
    return m


def _one(job):
    key, kw, seed0, n = job
    cv = _v2() if kw is None else _shim(kw)
    res = run(n, seed0=seed0, styles=ALL_STYLES2, realism=2, cv=cv)["all"]
    return {m: round(res[m], 4) for m in METRICS if m in res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None, help="רק חלק מהגרסאות, לבדיקה")
    ap.add_argument("--jobs", type=int, default=8, help="תהליכים במקביל. כל הרצה של 64 תוכניות לוקחת כ-8 דקות")
    ap.add_argument("--out", default=str(HERE.parent / "results" / "round3_variants.json"))
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    todo = [("v2", "v2", None)] + [(k, lab, kw) for k, (lab, kw) in VARIANTS.items()]
    if a.only:
        todo = [t for t in todo if t[0] in a.only]
    jobs = [(key, kw, seed0, a.n) for key, _, kw in todo for seed0 in SETS.values()]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(_one, jobs))
    got = {(j[0], j[2]): r for j, r in zip(jobs, res)}
    out = {
        "what": "Round-3 variants tried on the synthetic round-2 sets before choosing v4 (aggregates only). "
        "set 'round2' = eval_synth --realism 2 (seed0 1000), 'round2_new_seeds' = seed0 20000. "
        "Written by src/round3_variants.py.",
        "variants": {},
    }
    for key, lab, _ in todo:
        out["variants"][key] = {"label": lab, **{name: got[(key, seed0)] for name, seed0 in SETS.items()}}
        print(key, out["variants"][key], flush=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

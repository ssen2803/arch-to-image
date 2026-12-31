#!/usr/bin/env bash
# גרסה 6: הרצות ההערכה (results/v6_criteria.md). שימוש: run_evals.sh <name> <spec> [w_keep]
# כותב results/v6_runs/<name>_{200000,240000}.json, ובלי w_keep גם רגרסיה (read08 ברמות 0 ו-1).
cd "$(git rev-parse --show-toplevel)"
PY=".venv/Scripts/python.exe -X utf8"
OUT=07_plan_measure/results/v6_runs
name=$1; spec=$2; wk=$3
extra=""; suf=""
if [ -n "$wk" ]; then extra="--w-keep $wk"; suf="_wkeep$wk"; fi
for s0 in 200000 240000; do
  $PY 07_plan_measure/src/eval_parallel.py --spec "$spec" --n 8 --realism 2 --seed0 $s0 --jobs 8 $extra --out $OUT/${name}_${s0}${suf}.json
done
if [ -z "$wk" ] && [ "$4" != "noreg" ]; then
  $PY 07_plan_measure/src/eval_parallel.py --spec "$spec" --n 8 --realism 1 --read-rate 0.8 --seed0 1000 --jobs 8 --out $OUT/${name}_reg_realism1_read08.json
  $PY 07_plan_measure/src/eval_parallel.py --spec "$spec" --n 10 --realism 0 --read-rate 0.8 --seed0 1000 --jobs 8 --out $OUT/${name}_reg_base_read08.json
fi
echo "finished $name"

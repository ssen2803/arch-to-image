#!/bin/bash
# 29.12.2026. הרשת הרגילה לומדת מה שהיישום רואה (plain_v4), ואחר כך קירות שבורים ועבים כמו בחפירות אמיתיות (plain_v5).
# כל הבחירות על מבני הפיתוח, ואז המבחן פעם אחת. קריטריונים: results/app_v4/criteria_2.md, criteria_3.md
# אפשר לעצור ולהריץ שוב: אימון ממשיך מאותו מקום, ומה שכבר נמדד לא נמדד שוב. כשש שעות על RTX 3050.
cd "$(git rev-parse --show-toplevel)/06_layout_prior" || exit 1; P="../.venv/Scripts/python.exe -W ignore -X utf8"; T="$P src/train_facts4.py --regress --minutes 120 --keep 30"
copies() { for h in $1_h1 $1_h2 $1_h3 $1_h4 $1; do [ -f runs/$h.pt ] && echo "$h:walls:160 $h:walls:160:worn"; done; }
[ -f runs/plain_v4_s0.pt ] || $T || exit 1
$P src/app_test.py dev $(copies plain_v4_s0) regress_s0:walls:160 regress_s0:walls:160:worn
[ -f runs/plain_v5_s0.pt ] || $T --view worn --base plain_v4_s0 || exit 1
$P src/app_test.py dev $(copies plain_v5_s0) && $P src/app_test.py network || exit 1
B=$($P -c "import json; print(json.load(open('results/app_v4/choice_3.json'))['net'])" | tr -d '\r'); D=facts_v3_s0
$P src/app_test.py dev $(for s in 900 800 700 600 500 400; do echo $B+$D@$s; done) $D:walls:128 $D:closed:128 $D:hull:128 $D:walls:160 $D:closed:160 $B:closed:160 $B+$D@800:closed:160
$P src/app_test.py choose && $P src/app_test.py extend before single app && $P src/app_test.py score && $P src/app_test.py real

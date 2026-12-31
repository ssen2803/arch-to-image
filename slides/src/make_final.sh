#!/bin/bash
# Everything that is handed in, from the result files: final deck (HTML, PDF, PPTX), figures of the README, README.md and results/interim.md.
#   bash make_final.sh          needs Node 22+, Chrome, and PowerPoint for the PPTX
set -e; cd "$(dirname "$0")"; P="../../.venv/Scripts/python.exe -W ignore -X utf8"
$P ../../tools/index_code.py          # src/README.md of every stage: what each file does
$P build_decks.py tests
$P build_decks.py final
# a slide with a real excavation is only in the PDF and in the PowerPoint, so they are made from a page outside the repository
whole=../../.work/final_whole.html; page=(); [ -f "$whole" ] && page=(--page "$whole")
node export.mjs final --shots build/final "${page[@]}"
$P final_assets.py readme build/final
node export.mjs final "${page[@]}"
[ "$1" = nopptx ] || pwsh -NoProfile -File make_pptx.ps1 -Name final
$P build_decks.py readme
$P check_talk.py || echo "The Hebrew script says numbers that changed. Correct it before the talk."

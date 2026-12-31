#!/bin/bash
# הלילה של 28.12: אחרי הציורים, אימון facts_v3 (240 דק'), אימון הרשת הרגילה (240 דק'), בחירת עותק על בתי הפיתוח, ואז המבחן. כל שלב ממשיך מהמקום שבו נעצר.
cd "$(git rev-parse --show-toplevel)/06_layout_prior"; P="../.venv/Scripts/python.exe -W ignore -X utf8"; Q=../08_reconstruction/out/queue28l.log
[ "$1" = now ] || until grep -aq "FIG_DONE" $Q; do sleep 5; done
echo "START $(date +%H:%M)"
$P -c "import sys; sys.path.insert(0, 'src'); import eval_dig as E; E.arm('llm', ['jordan'], 5)"; ollama stop gemma4:26b; sleep 3; echo "LLM_CHECK $(date +%H:%M)"
$P src/train_facts3.py --minutes 240 || $P src/train_facts3.py --minutes 240; echo "V3_DONE $(date +%H:%M)"
$P src/train_facts3.py --regress --minutes 240 || $P src/train_facts3.py --regress --minutes 240; echo "REGRESS_DONE $(date +%H:%M)"
$P src/dev_dig.py facts_v3_s0 facts_v3_s0_h3 facts_v3_s0_h2 facts_v3_s0_h1; $P src/dev_dig.py choose; echo "CHOICE_DONE $(date +%H:%M)"
$P src/eval_dig.py extend nearest regress before diffusion; $P src/real_dig.py run extend nearest regress before diffusion; echo "ARMS_DONE $(date +%H:%M)"
$P src/eval_dig.py llm; ollama stop gemma4:26b; echo "LLM_DONE $(date +%H:%M)"
$P src/eval_dig.py score; $P src/real_dig.py score; echo "ALL_DONE $(date +%H:%M)"

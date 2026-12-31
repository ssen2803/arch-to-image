#!/bin/bash
# המשך של night3.sh אחרי עצירה ב-22:20: אותם שלבים, בלי בדיקת מודל השפה שכבר עברה. כל שלב ממשיך מהמקום שבו נעצר.
cd "$(git rev-parse --show-toplevel)/06_layout_prior" || exit 1; P="../.venv/Scripts/python.exe -W ignore -X utf8"
echo "RESUME $(date +%H:%M)"
$P src/train_facts3.py --minutes 240 || $P src/train_facts3.py --minutes 240; echo "V3_DONE $(date +%H:%M)"
$P src/train_facts3.py --regress --minutes 240 || $P src/train_facts3.py --regress --minutes 240; echo "REGRESS_DONE $(date +%H:%M)"
$P src/dev_dig.py facts_v3_s0 facts_v3_s0_h3 facts_v3_s0_h2 facts_v3_s0_h1; $P src/dev_dig.py choose; echo "CHOICE_DONE $(date +%H:%M)"
$P src/eval_dig.py extend nearest regress before diffusion; $P src/real_dig.py run extend nearest regress before diffusion; echo "ARMS_DONE $(date +%H:%M)"
$P src/eval_dig.py llm; ollama stop gemma4:26b; echo "LLM_DONE $(date +%H:%M)"
$P src/eval_dig.py score; $P src/real_dig.py score; echo "ALL_DONE $(date +%H:%M)"

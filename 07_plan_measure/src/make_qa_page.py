"""דף בקרה מקומי לשכבות הבקרה של התוכניות האמיתיות.

הדף נכתב לתיקייה המוגנת, ליד התמונות, ונפתח בדפדפן מהדיסק. שום דבר לא נשלח לרשת.
לכל תוכנית שאלות כן/לא, שלא דורשות ידע בארכיאולוגיה:
  1. התיבה הכחולה יושבת על סרגל קנה המידה?
  2. רוב הקירות (הרצועות העבות) צבועים באדום?
  3. כמעט אין אדום על טקסט, רשת או קווקוו?
  4. (מסבב 3) אבנים שיושבות ברצף אחד מסומנות כרצועה אדומה אחת, בלי קטיעות?
התשובות נשמרות בדפדפן, וכפתור מוריד אותן: בסבב 1 כ-qa_human.json, ומסבב 2 כ-qa_human_round{N}.json.
מסבב 2, עם --before, הדף מציג לפני ואחרי, ואת התשובות מהסבב הקודם מתוך תיקיית ה"לפני" (או מ---prev).
--v0/--v1 קובעים את מספרי הגרסאות שעל התמונות, כשהן לא הסבב פחות 1 והסבב (סבב 4: גרסה 4 מול גרסה 5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PAGE = """<!DOCTYPE html>
<html lang="he" dir="rtl"><head><meta charset="utf-8"><title>בקרת תוכניות</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f6f6f6;color:#1f1f1f}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:2}
.card{background:#fff;margin:16px;padding:12px;border-radius:8px;display:grid;grid-template-columns:minmax(0,3fr) minmax(260px,1fr);gap:16px}
.card img{max-width:100%;max-height:80vh;border:1px solid #ddd;cursor:zoom-in}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:8px}.pair figure{margin:0}.pair figcaption{font-size:13px;color:#5f5f5f}
.prev{font-size:13px;background:#fff6e5;padding:6px;border-radius:4px;margin:6px 0}
.card img.big{max-height:none;cursor:zoom-out}
.q{margin:10px 0}.q b{display:block;margin-bottom:4px}
.q label{margin-left:12px}.meta{font-size:13px;color:#5f5f5f;line-height:1.6}
button{font-size:15px;padding:6px 14px}
</style></head><body>
<header><b>__TITLE__</b><span id="progress"></span><button id="dl">הורדת התשובות (__FILE__)</button></header>
<main id="list"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById('data').textContent);
const KEY = '__KEY__';
const QS = [['bar','1. התיבה הכחולה יושבת על סרגל קנה המידה?'],
            ['walls','2. רוב הקירות (הרצועות העבות) צבועים באדום?'],
            ['clean','3. כמעט אין אדום על טקסט, רשת או קווקוו?']].concat(__EXTRA_QS__);
let st = {}; try { st = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { st = {}; }
function save() { localStorage.setItem(KEY, JSON.stringify(st)); progress(); }
function progress() {
  const done = DATA.filter(d => QS.every(([k]) => st[d.stem] && st[d.stem][k])).length;
  document.getElementById('progress').textContent = done + ' / ' + DATA.length + ' נבדקו';
}
function el(tag, text) { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; return e; }
const list = document.getElementById('list');
for (const d of DATA) {
  const card = el('section'); card.className = 'card';
  const img = el('img'); img.src = d.stem + '.overlay.png'; img.alt = d.stem;
  img.onclick = () => img.classList.toggle('big');
  let left = img;
  if (d.before) {
    left = el('div'); left.className = 'pair';
    for (const [src, cap] of [[d.before, 'לפני (גרסה __V0__)'], [d.stem + '.overlay.png', 'אחרי (גרסה __V1__): עליה עונים']]) {
      const f = el('figure'); const im = el('img'); im.src = src; im.alt = cap; im.onclick = () => im.classList.toggle('big');
      f.appendChild(im); f.appendChild(el('figcaption', cap)); left.appendChild(f);
    }
  }
  const side = el('div');
  side.appendChild(el('h3', d.stem));
  const meta = el('div'); meta.className = 'meta';
  for (const line of d.meta) meta.appendChild(el('div', line));
  side.appendChild(meta);
  if (d.prev) { const pv = el('div', d.prev); pv.className = 'prev'; side.appendChild(pv); }
  for (const [k, q] of QS) {
    const box = el('div'); box.className = 'q'; box.appendChild(el('b', q));
    for (const [v, t] of [['yes','כן'],['no','לא'],['unsure','לא בטוח']]) {
      const lab = el('label'); const r = el('input'); r.type = 'radio'; r.name = d.stem + '_' + k; r.value = v;
      r.checked = !!(st[d.stem] && st[d.stem][k] === v);
      r.onchange = () => { st[d.stem] = st[d.stem] || {}; st[d.stem][k] = v; save(); };
      lab.appendChild(r); lab.appendChild(document.createTextNode(' ' + t)); box.appendChild(lab);
    }
    side.appendChild(box);
  }
  const note = el('textarea'); note.rows = 2; note.style.width = '100%'; note.placeholder = 'הערה (לא חובה)';
  note.value = (st[d.stem] && st[d.stem].note) || '';
  note.oninput = () => { st[d.stem] = st[d.stem] || {}; st[d.stem].note = note.value; save(); };
  side.appendChild(note);
  card.appendChild(left); card.appendChild(side); list.appendChild(card);
}
document.getElementById('dl').onclick = () => {
  const blob = new Blob([JSON.stringify(st, null, 1)], {type: 'application/json'});
  const a = el('a'); a.href = URL.createObjectURL(blob); a.download = '__FILE__'; a.click();
};
progress();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", default="data/restricted/approved/plan_masks")
    ap.add_argument("--before", default=None, help="תיקייה עם הגרסה הקודמת: מוצגת לצד הנוכחית, עם התשובות הקודמות")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--v0", type=int, default=None, help="מספר הגרסה של ה'לפני' (ברירת מחדל: הסבב פחות 1)")
    ap.add_argument("--v1", type=int, default=None, help="מספר הגרסה של ה'אחרי' (ברירת מחדל: מספר הסבב)")
    ap.add_argument("--prev", default=None, help="קובץ התשובות הקודמות, כשהוא לא בתיקיית ה'לפני'")
    ap.add_argument("--prev-ver", type=int, default=None, help="על איזו גרסה ניתנו התשובות הקודמות (ברירת מחדל: v0)")
    a = ap.parse_args()
    d = Path(a.masks)
    before = Path(a.before) if a.before else None
    # התשובות מהסבב הקודם: qa_human_round{N-1}.json, ובסבב 2 qa_human.json של סבב 1
    pf = Path(a.prev) if a.prev else None
    if before and pf is None:
        for cand in (f"qa_human_round{a.round - 1}.json", "qa_human.json"):
            if (before / cand).exists():
                pf = before / cand
                break
    prev = json.loads(pf.read_text(encoding="utf-8")) if pf else {}
    v0 = a.v0 if a.v0 is not None else a.round - 1
    v1 = a.v1 if a.v1 is not None else a.round
    pv = a.prev_ver if a.prev_ver is not None else v0
    he = {"yes": "כן", "no": "לא", "unsure": "לא בטוח"}
    vlm = json.loads((d / "qa_vlm.json").read_text(encoding="utf-8")) if (d / "qa_vlm.json").exists() else {}
    rows = []
    for pj in sorted(d.glob("*.plan.json")):
        p = json.loads(pj.read_text(encoding="utf-8"))
        stem = pj.name.replace(".plan.json", "")
        if p.get("status") != "ok" or not (d / f"{stem}.overlay.png").exists():
            continue
        v = vlm.get(stem, {})
        row = {"stem": stem}
        if before and (before / f"{stem}.overlay.png").exists():
            row["before"] = f"../{before.name}/{stem}.overlay.png"
        if stem in prev:
            q = prev[stem]
            row["prev"] = (
                f"התשובות שלך על גרסה {pv}: סרגל {he.get(q.get('bar'), '-')}, קירות {he.get(q.get('walls'), '-')}, "
                f"נקי {he.get(q.get('clean'), '-')}"
                + (f", רציפות {he.get(q.get('continuous'), '-')}" if q.get("continuous") else "")
                + (f" | הערה: {q['note']}" if q.get("note") else "")
            )
        meta = [
            f"קנה מידה: {p['px_per_m']} פיקסלים למטר (סרגל של {p['bar_m']} מ')",
            f"עובי קיר חציוני: {p['thickness_median_m']} מ' | סביר: {'כן' if p['plausible_thickness'] else 'לא'}",
        ]
        if a.round == 1:
            meta.append(
                f"בקרת המודל המקומי: סרגל={v.get('blue_box_is_scale_bar', '-')}, קירות={v.get('red_covers_walls', '-')}, "
                f"אדום מיותר={v.get('red_on_non_walls', '-')}"
            )
        elif before and (before / pj.name).exists():
            # בסבב 2 לא מוצגת חוות הדעת של השופט המקומי: בסבב 1 הוא הסכים איתך על הקירות רק ב-5 מתוך 14
            old = json.loads((before / pj.name).read_text(encoding="utf-8"))
            if "built_m2" in old and "built_m2" in p:
                meta.append(f'שטח מסומן: {old["built_m2"]:.1f} מ"ר בגרסה {v0}, {p["built_m2"]:.1f} מ"ר בגרסה {v1}')
        rows.append({**row, "meta": meta})
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    name = "qa.html" if a.round == 1 else f"qa_round{a.round}.html"
    fname = "qa_human.json" if a.round == 1 else f"qa_human_round{a.round}.json"
    title = "בקרת תוכניות" if a.round == 1 else f"בקרת תוכניות, סבב {a.round}: לפני ואחרי"
    # מסבב 3: שאלה רביעית, בדיוק על ההערה מסבב 2 ("אין התאמה בין רציפות האבנים להגדרת קיר")
    extra = (
        "[['continuous','4. אבנים שיושבות ברצף אחד מסומנות כרצועה אדומה אחת, בלי קטיעות?']]" if a.round >= 3 else "[]"
    )
    page = (
        PAGE.replace("__TITLE__", title)
        .replace("__FILE__", fname)
        .replace("__KEY__", f"plan_qa_round{a.round}" + (f"_v{v1}" if a.v1 is not None else ""))
        .replace("__EXTRA_QS__", extra)
        .replace("__V0__", str(v0 if before else 1))
        .replace("__V1__", str(v1 if before else 2))
    )
    (d / name).write_text(page.replace("__DATA__", data), encoding="utf-8")
    print(f"נכתב {d / name} עם {len(rows)} תוכניות")


if __name__ == "__main__":
    main()

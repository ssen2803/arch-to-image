"""דו"ח שחזור בקובץ אחד: הציור, מה נחפר ומה הוצע, העובדות עם הציטוטים, והמקורות של המראה.

הקובץ עומד בפני עצמו: התמונות בתוכו, בלי קוד ובלי פנייה לרשת. אפשר לפתוח אותו בכל דפדפן ולהדפיס ל-PDF.
"""
import base64, html, io, re, time
from pathlib import Path
from PIL import Image
import labels as L
LAND = '#b2a0cd'          # render3d.SRC[6]. מוצג רק כשיש לאתר מפת גבהים
COLORS = (('#285aaa', 'נחפר'), ('#3c966e', 'כתוב בדו"ח'), ('#eb821e', 'הצעת המודל'), ('#d9bd68', 'כלל עם מקור: גובה, גג, פתחים'), ('#b9c4b4', 'אווירה מומצאת: דמויות, צמחים'), (LAND, 'פני השטח, ממפת גבהים'))
CSS = '''body{margin:0;background:#f6f2ea;color:#2b2620;font:16px/1.6 "Segoe UI",Arial,sans-serif}main{max-width:960px;margin:0 auto;padding:32px 24px 60px}h1{font-size:30px;margin:0}h2{font-size:21px;margin:36px 0 10px;border-top:1px solid #ddd3c2;padding-top:18px}h3{font-size:17px;margin:22px 0 6px}p{margin:0 0 10px}.mut{color:#6d6459;font-size:14px}
.tag{display:inline-block;background:#a13a2a;color:#fff;font-size:14px;padding:3px 10px;border-radius:5px;margin:10px 0}figure{margin:0 0 18px;break-inside:avoid}img{width:100%;display:block;border-radius:6px;border:1px solid #ddd3c2}figcaption{font-size:14px;color:#6d6459;padding-top:5px;white-space:pre-line}.tall{max-height:340px;object-fit:contain}.two{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.key span{display:inline-block;margin-left:18px;font-size:14px}.key i{display:inline-block;width:13px;height:13px;border-radius:3px;margin-left:6px;vertical-align:-1px}table{width:100%;border-collapse:collapse;font-size:15px}td,th{text-align:right;padding:6px 8px;border-bottom:1px solid #ddd3c2;vertical-align:top}th{font-size:13px;color:#6d6459}td.q{direction:ltr;text-align:left;font-size:13px;color:#6d6459}.no{color:#a13a2a;font-weight:600}li{margin-bottom:6px}a{color:#1f5f5b}
@media print{body{background:#fff}main{padding:0}h2{break-after:avoid}tr{break-inside:avoid}}@media(max-width:640px){.two{grid-template-columns:1fr}}'''
E = html.escape
def picture(p, width=1400):
    im = Image.open(p).convert('RGB'); im.thumbnail((width, width), Image.LANCZOS); b = io.BytesIO(); im.save(b, 'JPEG', quality=88, optimize=True); return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()
def links(t): return re.sub(r'(https://[^\s)&]+)', r'<a href="\1">\1</a>', E(t))
def fig(p, cap): return f'<figure><img{" class=tall" if p.name == "rooms.png" else ""} src="{picture(p)}" alt="{E(cap)}"><figcaption>{E(cap)}</figcaption></figure>'
def table(head, rows): return '<table><thead><tr>' + ''.join(f'<th>{h}</th>' for h in head) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(r) + '</tr>' for r in rows) + '</tbody></table>'
def td(x, c=''): return f'<td{f" class={c}" if c else ""}>{E(str(x))}</td>'
def page(s, D, title, source=None, now=None):
    """s: המצב של האתר כמו שהשרת מחזיר. D: התיקייה שלו."""
    easy = bool((s.get('check') or {}).get('ruled')); whole = bool((s.get('check') or {}).get('whole'))          # easy: ההצעה שנבנתה היא הכלל הפשוט, בלי הרשתות. whole: רואים בתוכנית את המבנה כולו, ולכן אף קיר לא הוצע
    o = [f'<!doctype html><html lang="he" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>דו"ח שחזור: {E(title)}</title><style>{CSS}</style></head><body><main>', f'<p class="mut">דו"ח שחזור · הופק ב-{time.strftime("%d.%m.%Y", now or time.localtime())}</p><h1>{E(title)}</h1><p class="tag">שחזור היפותטי: {"הקירות מהתוכנית, הגובה והגג משוערים" if whole else "אחת מכמה אפשרויות"}</p>']
    if source: o.append(f'<p class="mut">{E(source)}</p>')
    key = '<p class="key">' + ''.join(f'<span><i style="background:{c}"></i>{E(t)}</span>' for c, t in COLORS if (s['plan'] or t != 'נחפר') and (c != LAND or (s.get('place') or {}).get('map'))) + '</p>'; new = {}; P = sorted(s['paints'], key=lambda q: -q['t'])
    for q in P: new.setdefault(q['file'], q)
    if P:
        o.append('<h2>הציור, ועל מה הוא נשען</h2>' + key)
        for q in new.values(): a = fig(D / q['file'], q['cap']); o.append(f'<div class="two">{a}{fig(D / q["src"]["file"], "אותו מבט, צבוע לפי המקור של כל חלק")}</div>' if q['src'] else a)
    B = {b['file']: b for b in s['built']}
    if B: o.append('<h2>מה נמצא, ומה הוצע</h2>' + ''.join(f'<p>{E(t)}</p>' for t in s['notes']) + ('' if P else key) + '<div class="two">' + ''.join(fig(D / f, B[f]['cap']) for f in ('found.png', 'rgb.png', 'rooms.png', 'section.png', 'sure.png', 'src.png') if f in B) + '</div>' + (fig(D / 'layouts.png', B['layouts.png']['cap']) if 'layouts.png' in B else '') + (fig(D / 'ruled.png', B['ruled.png']['cap']) if easy and 'ruled.png' in B else ''))
    F = [f for f in s['facts'] if not f['off']]
    if F: o.append('<h2>מה כתוב בדו"חות</h2>' + table(('עובדה', 'דו"ח', 'ציטוט'), [(td(f['text']), td(f['src']), f'<td>{E(f["he"])}<div class="q mut">{E(f["quote"])}</div></td>' if f.get('he') else td(f['quote'], 'q')) for f in F]) + (f'<p class="mut">הדו"ח בעברית תורגם לאנגלית במודל שפה מקומי, והעובדות נקראו מהתרגום. בכל משפט נבדק שהמספרים והכיוונים לא השתנו. משפטים שלא עברו את הבדיקה ולא השתתפו: {len(s.get("lost") or [])}.</p>' if any(f.get('he') for f in F) else ''))
    off = [f for f in s['facts'] if f['off']]
    if off: o.append(f'<p class="mut">עובדות שהמשתמש ביטל: {E("; ".join(f["text"] for f in off))}.</p>')
    c = s['check']
    if c and (c['facts'] or s['features']):
        yes = lambda ok: f'<td{"" if ok else " class=no"}>{"כן" if ok else "לא"}</td>'
        o.append('<h2>האם המבנה מתאים למה שכתוב</h2>' + table(('עובדה', 'בדו"ח', 'במבנה', 'מתאים?'), [(td(q['what']), td(q['asked']), td(q['quote'], 'q') if q.get('quote') else td(q.get('built', '')), yes(q['ok'])) for q in c['facts']] + [(td(L.FEAT.get(f['name'], f['name'])), td('מוזכר'), td('נבנה' + (' (הנחנו: ' + ', '.join(f['assumed']) + ')' if f.get('assumed') else '') if f['placed'] else 'לא נבנה'), yes(f['placed'])) for f in s['features']]))
    used = {}
    for q in new.values():
        k = q['info'].get('period', 'neutral'); v = next((v for v in L.VIEW if k.endswith('_' + v)), None); g = used.setdefault(k[:-len(v) - 1] if v else k, {})
        for u in q['info'].get('used') or []: g.setdefault(u['what'], u)
    if any(used.values()):
        o.append('<h2>על מה נשען המראה</h2><p>חומרי הבנייה, הלבוש, הצמחים ובעלי החיים באים מגיליון של התקופה, ולא מהדו"ח.</p>')
        for k, g in used.items():
            if g: o.append(f'<h3>{E("תקופה " + s["periods"][k]["label"] if k in s["periods"] else "עתיק כללי")}</h3>' + table(('פרט', 'דרגה', 'מקור'), [(td(u['what']), td(L.GRADE[u['grade']]), f'<td class="mut">{links(u.get("source") or "")}{"<br>" if u.get("source") and u.get("unknown") else ""}{E(u.get("unknown") or "")}</td>') for u in g.values()]))
    w = s.get('place')
    if w: o.append(f'<h2>המיקום</h2><p>{E("לפי מה שהוזן" if w["by"] == "user" else "לפי הדו" + chr(34) + "ח")}: <bdi>{E(w["quote"])}</bdi> ({w["lat"]:.3f} צפון, {w["lon"]:.3f} מזרח).</p>')
    o.append('<h2>מה הדו"ח הזה לא אומר</h2><ul><li>' + ('הקירות הם אלה שבתוכנית. איזה חלל היה חצר פתוחה, ואיזה חדר היה גבוה יותר, הן הצעות ולא ממצאים.' if whole else 'התוכנית המלאה היא הארכה ישרה של הקירות שנמצאו, לפי כלל פשוט, ולא ממצא.' if easy else 'התוכנית המלאה היא הצעה של מודל, ולא ממצא. מודל כזה טועה, ולכן מוצגת גם מפה שאומרת כמה כל קיר סביר.') + '</li><li>הגובה, הגג והפתחים נקבעו לפי כללים. אם הדו"ח לא מזכיר אותם, הם לא ממצא.</li><li>הדמויות, הצמחים ובעלי החיים הם אווירה. הם מתאימים לתקופה לפי המקורות שלמעלה, ולא נמצאו באתר.</li><li>השחזור לא נבדק בידי ארכאולוג.</li></ul>')
    o.append('<p class="mut">הקובץ נוצר במחשב המקומי ולא נשלח לשום מקום. הוא כולל ציטוטים מהדו"ח ותמונות שנגזרו מהתוכנית, ולכן כדי לפרסם אותו צריך אישור של בעלי הזכויות בהם.</p></main></body></html>')
    return ''.join(o)
MODEL_CSS = '''.model{position:relative}.model canvas{display:block;width:100%;height:min(64vh,620px);border-radius:8px;border:1px solid #ddd3c2;background:linear-gradient(#dfe6e8,#f3efe6);cursor:grab}.model canvas:active{cursor:grabbing}.model canvas:focus-visible{outline:3px solid #7fb5b0;outline-offset:1px}
.mbar{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;padding:10px 0 4px;font-size:14px}.mgrp{display:inline-flex;align-items:center;gap:8px;flex-wrap:wrap}.mgrp label{display:inline-flex;align-items:center;gap:5px}.mgrp i{width:13px;height:13px;border-radius:3px;display:inline-block}.mbar button{padding:6px 12px}.mbar input[type=range]{width:170px;display:inline-block;margin:0}.mnum{min-width:62px}.msay{min-height:1.6em;margin:0 0 8px;font-size:14px;color:#6d6459}.msay.now{font-size:19px;font-weight:600;color:#2b2620}'''
def model_page(b, title, source='', lang='he', note=''):
    """המודל בקובץ אחד שנפתח בכל דפדפן, בלי רשת."""
    he = lang == 'he'; js = (Path(__file__).parent / 'viewer.js').read_text(encoding='utf-8'); tag = 'שחזור היפותטי: אחת מכמה אפשרויות' if he else 'Hypothetical reconstruction: one of several options'
    return f'<!doctype html><html lang="{lang}" dir="{"rtl" if he else "ltr"}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{E(title)}</title><style>{CSS}{MODEL_CSS}main{{max-width:1180px}}.model canvas{{height:72vh}}button{{font:inherit;border-radius:7px;border:1px solid #1f5f5b;background:transparent;color:#1f5f5b;cursor:pointer}}button[aria-pressed=true]{{background:#1f5f5b;color:#fff}}button:focus-visible,input:focus-visible{{outline:3px solid #7fb5b0;outline-offset:1px}}</style></head><body><main><h1>{E(title)}</h1><p class="tag">{tag}</p><div id="model"></div>{f"<p>{links(note)}</p>" if note else ""}{f"<p class=mut>{links(source)}</p>" if source else ""}</main><script id="data" type="application/octet-stream">{base64.b64encode(b).decode()}</script><script>{js}\nMODEL(document.getElementById("model"),Uint8Array.from(atob(document.getElementById("data").textContent),c=>c.charCodeAt(0)),"{lang}").then(v=>window.model=v)</script></body></html>'

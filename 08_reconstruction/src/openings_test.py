"""האם הפתחים נשארים בציור, והאם התיקון לא מכער אותו. קריטריונים: results/openings/criteria.md. כל שלב נקטע וממשיך.

  python src/openings_test.py measure     # סופר פתחים לפני התיקון ואחריו, בכל הציורים של האתרים
  python src/openings_test.py raw         # ששת הציורים בלי התיקון, עם דמויות
  python src/openings_test.py pairs       # זוגות בסדר אקראי לשופטים: out/openings/judge_K/
  python src/openings_test.py decide      # קורא את התשובות (out/openings/votes_K.json) ומחליט
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from painters import JUDGES, read, write
R = Path(__file__).resolve().parents[1]; O = R / 'out/openings'; RES = R / 'results/openings'; SINCE = time.mktime((2026, 12, 29, 23, 55, 0, 0, 0, -1)); LEAST = 3
SITE = ('demo_dig', 'butler_xix_plan', 'demo_church', 'demo_farm', 'site_20261228_153902', 'trial_many'); WHO = ('held', 'raw')
SIX = (('butler_xix_plan', 'byzantine_hauran', 'house'), ('butler_xix_plan', 'byzantine_hauran', 'front'), ('demo_church', 'byzantine_hauran', 'house'), ('demo_dig', 'byzantine_negev', 'front'), ('demo_farm', 'early_roman_galilee', 'house'), ('site_20261228_153902', 'mamluk_village', 'site'))
key_of = lambda p, v: p + ('' if v == 'site' else '_' + v)
def paintings():
    """כל ציור שנוצר אחרי הרישום: (אתר, תקופה, מבט)."""
    from from_report import SITES; from paint_period import VIEWS; o = []
    for n in SITE:
        for f in sorted((SITES / n).glob('paint_*.json')):
            k = f.stem[6:]; v = next((v for v in VIEWS if k.endswith('_' + v)), 'site'); q = read(f)
            if v != 'land' and 'openings' in q and f.stat().st_mtime > SINCE: o.append((n, k if v == 'site' else k[:-len(v) - 1], v))
    return o
def look(n, p, v):
    from from_report import SITES; from paint_period import shot; s = shot(n, v, p); D = SITES / n; k = key_of(p, v); a = lambda f: Image.open(D / f'{f}_{k}.png').convert('RGB')
    assert np.abs(np.asarray(s.im, float) - np.asarray(a('rgb'), float)).mean() < 2, f'{n} {k}: האתר השתנה מאז הציור'; return s, a('base'), a('paint')
def measure():
    from fidelity import openings; rows = read(O / 'rows.json', {})
    for n, p, v in paintings():
        k = f'{n}/{key_of(p, v)}'
        if k in rows: continue
        s, base, paint = look(n, p, v); a, b = openings(s.im, base, s.o), openings(s.im, paint, s.o); rows[k] = dict(openings=a['openings'], raw=a['there'], held=b['there'], raw_added=a['added'], held_added=b['added']); write(O / 'rows.json', rows); print(k, rows[k], flush=True)
def raw():
    from detail import refine; from paint import pipe; q = None
    for n, p, v in SIX:
        f = O / f'{n}_{key_of(p, v)}.png'
        if f.exists(): continue
        t = time.time(); s, base, _ = look(n, p, v); q = q or pipe(); f.parent.mkdir(parents=True, exist_ok=True); refine(q, base, s.T, s.cam, s.sun, s.W, marks=s.S.marks, dress=s.dress).save(f); s.im.save(f.with_name(f.stem + '_model.png')); print(f.stem, round(time.time() - t), 's', flush=True)
def pairs(seed=11):
    """לכל שופט תיקייה משלו: התלת-ממד ושני ציורים, A ו-B, בסדר אקראי. המפתח נשמר בנפרד."""
    from from_report import SITES; r = np.random.default_rng(seed); key = {}
    for j in range(1, JUDGES + 1):
        D = O / f'judge_{j}'; D.mkdir(exist_ok=True)
        for i, m in enumerate(r.permutation(len(SIX)), 1):
            n, p, v = SIX[m]; k = key_of(p, v); a = r.permutation(WHO).tolist(); key[f'{j}/{i}'] = dict(view=f'{n}_{k}', A=a[0], B=a[1]); file = dict(held=SITES / n / f'paint_{k}.png', raw=O / f'{n}_{k}.png')
            for c, f in (('model', O / f'{n}_{k}_model.png'), ('A', file[a[0]]), ('B', file[a[1]])): Image.open(f).convert('RGB').resize((1152, 768), Image.LANCZOS).save(D / f'{i}_{c}.jpg', quality=93)
    write(O / 'key.json', key); print('pairs', len(key))
def verdict(rows, key, votes):
    """rows: ציור -> כמה פתחים נשמרו ונוספו, לפני ואחרי. key: שופט/זוג -> מה כל אות. votes: אותם מפתחות -> dict(nicer, changed)."""
    q = [r for r in rows.values() if r['openings'] >= LEAST]; n = sum(r['openings'] for r in q); share = {w: sum(r[w] for r in q) / n for w in WHO}; worst = min(r['held'] / r['openings'] for r in q); added = {w: sum(r[w + '_added'] for r in q) / len(q) for w in WHO}
    nicer = [key[k].get(v['nicer']) for k, v in votes.items()]; changed = {w: 0 for w in WHO}
    for u in {v['view'] for v in key.values()}:
        c = [key[k].get(v['changed']) for k, v in votes.items() if key[k]['view'] == u]
        for w in WHO: changed[w] += c.count(w) > len(c) / 2
    ok = {'O-1': share['held'] >= .9 and worst >= .75, 'O-2': added['held'] <= 1 and added['held'] <= added['raw'], 'O-3': nicer.count('raw') <= len(key) / 3, 'O-4': changed['raw'] > changed['held']}
    return dict(paintings=len(q), openings=n, share={w: round(s, 3) for w, s in share.items()}, worst=round(worst, 3), added={w: round(s, 2) for w, s in added.items()}, nicer={w: nicer.count(w) for w in WHO} | {'same': nicer.count(None)}, changed_views=changed, **{'pass': ok}, stays=ok['O-1'] and ok['O-3'] and ok['O-4'])
def decide():
    key, rows = read(O / 'key.json'), read(O / 'rows.json'); V = {f'{j}/{i}': q for j in range(1, JUDGES + 1) for i, q in read(O / f'votes_{j}.json').items()}; assert set(V) == set(key), 'חסרות תשובות'
    q = dict(verdict(rows, key, V), rows=rows, answers=[dict(key[k], judge=k[0], **v) for k, v in V.items()]); write(RES / 'results.json', q); print('RESULT', json.dumps({k: v for k, v in q.items() if k not in ('answers', 'rows')}))
if __name__ == '__main__':
    os.environ.setdefault('RECON_SITES', str(R.parent / 'data/restricted/app_sites')); sys.path.append(str(R.parent / '06_layout_prior/src')); import speed; speed.fast(); dict(measure=measure, raw=raw, pairs=pairs, decide=decide)[sys.argv[1]]()

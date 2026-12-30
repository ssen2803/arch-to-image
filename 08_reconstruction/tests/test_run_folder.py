"""הרצה של תיקייה: ההתאמה בין טקסט לתוכנית, וסיכום שאין בו שום דבר מתוך הדו"ח."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
import run_folder as rf
SECRET = 'Room L.117 of the northern building, map ref. 123456/654321'
def folder(tmp):
    (tmp / 't').mkdir(); (tmp / 'p').mkdir()
    for n in ('A-1', 'A-10', 'A-2'): (tmp / 't' / f'{n}.txt').write_text(SECRET, encoding='utf-8')
    for n in ('A-1_fig2.jpg', 'A-10.jpg', 'A-3.jpg', 'A-10.txt'): Image.new('RGB', (60, 40), 'white').save(tmp / 'p' / n) if n.endswith('jpg') else (tmp / 'p' / n).write_text('x')
    return rf.pairs(tmp / 't', tmp / 'p')
def test_a_plan_goes_with_the_report_of_its_name(tmp_path):
    assert [(n, t.stem, p.name) for n, t, p in folder(tmp_path)] == [('A-10', 'A-10', 'A-10.jpg'), ('A-1_fig2', 'A-1', 'A-1_fig2.jpg')]          # A-1 לא תופס את A-10, ולתמונה בלי טקסט אין אתר
def test_sites_are_made_once_and_the_summary_has_only_numbers(tmp_path, monkeypatch):
    P = folder(tmp_path); monkeypatch.setattr(rf, 'SITES', tmp_path / 's'); S = rf.make(P, 'x'); (S[0] / 'report_1.txt').write_text('changed'); assert rf.make(P, 'x') == S and (S[0] / 'report_1.txt').read_text() == 'changed' and json.loads((S[0] / 'about.json').read_text(encoding='utf-8'))['title'] == 'A-10'
    w = lambda D, f, o: (D / f).write_text(json.dumps(o), encoding='utf-8'); w(S[0], 'plan.json', dict(ok=True, north='up', thickness=.8)); w(S[0], 'facts_1.json', dict(facts=[dict(kind='period', name='Byzantine', quote=SECRET)], rejected=[SECRET])); w(S[0], 'check.json', dict(facts=[dict(ok=True, what=SECRET), dict(ok=False)], completed=True, dug_m2=20., added_m2=12.)); (S[0] / 'rgb.png').write_bytes(b'x'); w(S[0], 'facts.json', dict(facts=[dict(kind='room', n=3, quote=SECRET), dict(kind='room', quote=SECRET)])); w(S[0], 'built.json', dict(links=[dict(quote=SECRET, rooms=3, area=9.)], rows=[dict(ok=True)])); w(S[1], 'plan.json', dict(ok=False, north='none')); w(S[1], 'facts_1.json', dict(facts=[], rejected=[]))
    r = rf.summary(S, ['', 'NO_SCALE']); assert r['plans'] == 2 and r['scale'] == r['built'] == r['completed'] == r['period_declared'] == 1 and r['sheet_chosen'] == 0 and r['facts'] == dict(total=1, median=.5, rejected=1, checked_in_building=2, hold=1) and r['problems'] == dict(NO_SCALE=1) and [r[k] for k in ('rooms_described', 'rooms_linked', 'counted_all_storeys', 'count_fits')] == [4, 3, 1, 1]
    def leaves(v): return [y for x in v.values() for y in leaves(x)] if isinstance(v, dict) else [v]
    assert all(v is None or isinstance(v, (int, float)) for v in leaves(r)) and 'L.117' not in json.dumps(r)
def test_a_step_that_was_done_is_kept_and_a_failure_has_a_short_name(tmp_path, monkeypatch, capsys):
    D = tmp_path / 'one'; D.mkdir(); (tmp_path / 'bad.py').write_text(f"import sys; print({SECRET!r}); sys.exit('NO_SCALE')"); assert rf.phase([D], 'build', lambda d: False, tmp_path / 'bad.py') == {D: 'NO_SCALE'}
    (tmp_path / 'src').mkdir(); (tmp_path / 'src/broken.py').write_text(f"def f():\n    raise ValueError({SECRET!r})\nf()"); assert rf.phase([D], 'other', lambda d: False, tmp_path / 'src/broken.py') == {D: 'FAILED ValueError broken.py:2'}          # סוג השגיאה והשורה, בלי הנוסח שלה
    rf.phase([D], 'build', lambda d: True, tmp_path / 'none.py'); out = capsys.readouterr().out; assert 'NO_SCALE' in out and 'kept' in out and 'L.117' not in out and SECRET in (D / 'build.log').read_text(encoding='utf-8')

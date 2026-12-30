"""שער, קשת מונומנטלית ורחוב עמודים (gate.py), ומה שהדו"ח אומר עליהם."""
import sys
from pathlib import Path
import numpy as np, pytest
sys.path[:0] = [str(Path(__file__).parents[1] / d) for d in ('src', 'app')]
import gate, labels, scene as sc
C = sc.CELL
def arch(turned=False, posts=True, towers=False):
    """שלושה מעברים, 2, 5 ו-2 מ', בין ארבעה גושים של 3 מ' ובעומק 3 מ'. עמודים מדרום."""
    w = np.zeros((80, 160), bool); x = 20; at = []
    for wide in (2, 5, 2, 0): w[30:42, x:x + 12] = True; at.append(x + 6); x += 12 + 4 * wide
    if posts:
        for v in at: w[48:52, v - 2:v + 2] = True
    if towers: w[14:42, 2:20] = True; w[18:38, 6:16] = False; w[14:42, x:x + 18] = True; w[18:38, x + 4:x + 14] = False
    return w.T if turned else w
def solid(S, x, y, z): j, i = int(y / S.res), int(x / S.res); return bool(((S.mat[:, j, i] > 0) & (S.lo[:, j, i] < z) & (S.hi[:, j, i] > z)).any())
@pytest.mark.parametrize('turned', [False, True])
def test_the_passages_of_a_gate_are_found_in_the_plan(turned):
    q = gate.parts(arch(turned)); assert q['turned'] == turned and [round(v['w'], 1) for v in sorted(q['lanes'], key=lambda v: v['at'])] == [2, 5, 2] and not q['rooms'] and not q['tower'].any()
    assert gate.posts(arch(turned)).sum() == 4 * 16
def test_towers_are_the_blocks_that_stand_out_and_their_rooms_are_not_passages():
    q = gate.parts(arch(posts=False, towers=True)); assert len(q['lanes']) == 3 and len(q['rooms']) == 2 and q['tower'].any() and not q['tower'][60:80].any()
def test_a_house_is_not_a_gate():
    w = np.zeros((80, 80), bool); w[10:70, 10:70] = True; w[13:67, 13:67] = False; w[40:43, 13:67] = True; w[40:43, 30:34] = False; w[67:70, 38:42] = False; assert gate.parts(w) is None
def test_heights_come_from_the_text_and_a_ruin_does_not_make_the_gate_lower():
    q = gate.parts(arch(towers=True)); T = [dict(name='arch', v=[5.0, 6.2]), dict(name='tower', v=[4.0])]; top, mid, far = gate.heights(q, T); wide = max(zip(top, q['lanes']), key=lambda t: t[1]['w'])[0]
    assert wide == (6.2, sc.TEXT) and all(s == sc.RULE for (_, s), v in zip(top, q['lanes']) if v['w'] < 3) and mid[0] == pytest.approx(9.2) and far == (pytest.approx(11.2), sc.RULE)
    assert gate.heights(q, [dict(name='tower', v=[14.0])])[2] == (14.0, sc.TEXT)
@pytest.mark.parametrize('turned', [False, True])
def test_one_walks_through_the_gate_under_an_arch(turned):
    w = arch(turned); S = sc.Scene(60, 60, .125, 8); q = gate.parts(w); info = gate.gate(S, q, 5, 5, np.zeros_like(w), [dict(name='arch', v=[5.0, 6.2])]); v = max(q['lanes'], key=lambda v: v['w']); a, b = 5 + v['at'] * C, 5 + 36 * C; at = (b, a) if turned else (a, b)
    assert not solid(S, *at, 1.) and not solid(S, *at, 6.) and solid(S, *at, 6.6) and solid(S, *at, info['top'] - .5)          # פתוח עד ראש הקשת, ומעליה קיר
    side = (at[0], at[1] + 2.3) if turned else (at[0] + 2.3, at[1]); assert not solid(S, *side, 2.) and solid(S, *side, 5.9)          # הקשת נמוכה יותר ליד הקיר
    assert info['peak'] > 9 and info['columns'] == 4 and [v['text'] for v in info['lanes']].count(True) == 1 and info['tower'] is None
    for p in info['mouths'][0]: assert not solid(S, *p, 1.)
def test_the_front_is_where_the_square_the_columns_or_the_towers_are():
    q, t, bare = gate.parts(arch()), gate.parts(arch(posts=False, towers=True)), gate.parts(arch(posts=False)); assert gate.facing(q) == 180 and gate.facing(t) == 0 and gate.facing(bare) == 180 and gate.facing(q, (0, -1)) == 0
    assert gate.facing(gate.parts(arch(True))) == 90 and gate.facing(gate.parts(arch(True)), (-1, 0)) == 270
def street(turned=False):
    """שתי שורות של שבעה עמודים, ומאחורי כל אחת קיר."""
    w = np.zeros((140, 120), bool); w[10:130, 10:13] = w[10:130, 100:103] = True
    for y in range(14, 130, 18): w[y:y + 3, 30:33] = w[y:y + 3, 80:83] = True
    return w.T if turned else w
@pytest.mark.parametrize('turned', [False, True])
def test_the_walks_of_a_street_lie_between_the_columns_and_the_shops(turned):
    W, M, along = gate.walks(street(turned)); W, M = (W.T, M.T) if turned else (W, M); assert along != turned and W[60, 14:30].all() and W[60, 84:99].all() and not W[60, 40:75].any() and M[60, 34:79].all() and not (W & M).any()
def test_a_courtyard_with_two_columns_is_not_a_street():
    w = np.zeros((80, 80), bool); w[10:70, 10:13] = w[10:70, 60:63] = True; w[30:33, 30:33] = w[50:53, 30:33] = True; assert gate.walks(w) is None
def test_the_road_goes_on_to_the_edges_of_the_scene():
    S = sc.Scene(60, 60, .125, 4); m = gate.road(S, gate.walks(street()), 10., 10.); y, x = np.where(m); assert y.min() == 0 and y.max() == S.n[0] - 1 and np.ptp(x) * S.res == pytest.approx(47 * C, abs=.6)
SAY = dict(gate='The Northern Gate of the city. The gate was built in the Roman period. It had three arched passages. The central arch is 5.0 m wide and 6.2 m high. South of the gate lay a large paved square, with one tall column in its middle.', street='A section of the Cardo. The street is 22 m wide. Two rows of columns separated the open street from the walks.')
def scene_of(kind, w, more=()):
    from from_report import build; from report import merge, skipped
    import straight as st
    U = merge([*skipped(SAY[kind], [], 1), *more])[0]; t = np.pad(w, ((0, 200 - w.shape[0]), (0, 200 - w.shape[1]))); return build((t, st.area(t), np.zeros_like(t)), U, C=np.stack([t, t]), crisp=True, use=dict(name=kind)), U
def test_a_gate_is_built_from_the_plan_and_the_text_with_its_square_and_its_road():
    (S, info), _ = scene_of('gate', arch()); f = next(f for f in info['features'] if f['name'] == 'square'); x0, y0, x1, y1 = f['pools'][0]; c = np.s_[int((y0 + 2) / S.res):int((y1 - 2) / S.res), int((x0 + 2) / S.res):int((x1 - 2) / S.res)]
    assert len(info['lanes']) == 3 and info['front'] == 180 and f['placed'] and 'גובה העמוד' in f['assumed'] and (S.gm[c] == sc.COURT).mean() > .95 and solid(S, (x0 + x1) / 2, (y0 + y1) / 2, 9.)
    a, b = S.foot['ways']; assert {a[1][1], b[1][1]} == {0., 150.} and S.gm[4, int(b[1][0] / S.res)] == sc.PATH          # הדרך מגיעה אל קצה הסצנה בצד שמאחורי השער
def test_towers_that_were_built_are_marked_as_built():
    """שער שכם: בטבלה של העמוד היה כתוב שהמגדלים לא נבנו."""
    said = [dict(kind='feature', name='tower', v=[], quote='between two towers', src=1, by='word')]; got = {t: next(f for f in scene_of('gate', arch(towers=t), said)[0][1]['features'] if f['name'] == 'tower') for t in (True, False)}; assert got[True]['placed'] and got[True]['assumed'] == ['הגובה'] and not got[False]['placed']
def test_a_street_has_roofed_walks_and_goes_on():
    w = street(); w[40:43, 100:118] = w[70:73, 100:118] = w[40:73, 115:118] = True; w[44:69, 100:103] = False; (S, info), _ = scene_of('street', w); o = 75 - 200 * .125; at = lambda i, j, z: solid(S, o + j * C, o + i * C, z); assert info['street'] and info['columns'] == 14 and not S.foot['gates'] and at(60, 22, info['top'] - .1) and not at(60, 22, 2.) and not at(60, 55, info['top'] - .1) and info['top'] > 5 and at(56, 109, info['top'] - .1) and not at(56, 109, 2.)          # גם חנות בלי קיר קדמי
    x = int((o + 55 * C) / S.res); assert (S.gm[:, x] == sc.COURT).mean() > .95 and not (S.mat[:, :, x] > 0).any(0)[:int((o - 1) / S.res)].any()          # הרחוב מרוצף עד הקצה, ושום דבר לא עומד עליו
def test_a_kind_that_does_not_fit_the_plan_is_built_like_a_house():
    w = np.zeros((80, 80), bool); w[10:70, 10:70] = True; w[13:67, 13:67] = False; w[67:70, 38:42] = False; (S, info), _ = scene_of('gate', w); assert info.get('lanes') is None and info['rooms'] == 1 and info['peak'] < 4
def test_the_ground_is_level_under_courts_and_squares(monkeypatch):
    import terrain; from from_report import build; from report import merge, skipped; import straight as st; got = []
    monkeypatch.setattr(terrain, 'near', lambda place, size, built, **k: got.append(built) or None); w = np.pad(arch(), ((0, 120), (0, 40))); build((w, st.area(w), np.zeros_like(w)), merge(skipped(SAY['gate'], [], 1))[0], use=dict(name='gate'), place=(31.78, 35.23)); m = got[0]; k = m.shape[0] / 150; assert m[int((50 + 60 * C) * k), int((50 + 60 * C) * k)]          # מדרום לשער, בכיכר
def test_a_row_of_columns_in_a_court_carries_a_roof():
    """כנסיית הקבר: שורות העמודים בחצר הגדולה עמדו לבדן, כמו גדמים."""
    w = np.zeros((90, 140), bool); w[5:8, 5:135] = w[82:85, 5:135] = w[5:85, 5:8] = w[5:85, 132:135] = True
    for x in range(16, 128, 12): w[22:25, x:x + 3] = True
    import straight as st; court = st.area(w) & ~w; m, row = gate.porticoes(w, court); assert m[15, 60] and not m[50, 60] and row[23, 24] and not row[15, 24] and not (m & w).any() and not gate.porticoes(w, np.zeros_like(w))[0].any()
    w[22:25, 40:128] = False; assert not gate.porticoes(w, court)[0].any()          # שלושה עמודים הם לא שורה
def test_the_page_says_what_the_text_gave_and_what_is_a_rule():
    c = dict(how='plan', whole=True, dug_m2=100, use='gate', gate=dict(lanes=[dict(w=5, high=6.2, text=True), dict(w=2, high=4, text=False)], tower=12., tower_text=True)); t = ' '.join(labels.notes(c)); assert '2 מעברים' in t and 'רק ל-1' in t and 'הגובה שכתוב בדו"ח' in t and 'חצר' not in t
    assert 'לא נמצא מעבר' in ' '.join(labels.notes(dict(c, gate=None))) and 'הרחוב ממשיך' in ' '.join(labels.notes(dict(c, use='street', gate=None, street=True)))
    church = dict(how='plan', whole=True, dug_m2=100, use='church', hall='gable'); assert 'לפי המודל' not in ' '.join(labels.notes(church)) and 'חלל רחב מאוד' in ' '.join(labels.notes(dict(church, courts=1)))
    assert labels.fact(dict(kind='height', name='arch', v=[5.2, 6.25])) == "גובה · קשת ברוחב 5.2 מ' · 6.25 מ'"

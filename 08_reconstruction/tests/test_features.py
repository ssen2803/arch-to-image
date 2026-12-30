import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
import features as fe, scene as sc
Q = 'A winepress with a treading floor (3.0 × 3.0 m) was found c. 25 m west of the building.'
def test_place_and_dims_from_quote():
    assert fe.place(Q) == (25., (-1, 0)) and fe.dims(Q) == (3., 3.) and fe.place('a winepress north-east of the building') == (None, (.7, -.7)) and fe.place('a winepress was found') == (None, None)
def test_objects_land_where_the_report_says():
    S = sc.Scene(80, 60, .125); full = np.zeros((128, 128), bool); full[24:88, 24:104] = True; court = np.zeros_like(full); court[44:68, 50:80] = True
    log = fe.put(S, [dict(kind='feature', name='winepress', quote=Q), dict(kind='feature', name='cistern', quote='A rock-cut cistern was found in the courtyard.'), dict(kind='feature', name='mosaic', quote='a mosaic')], full, court, 40, 10)
    src = (S.src == sc.TEXT).any(0); y, x = np.where(src); X, Y = x * .125, y * .125; west = X < 46
    assert abs((46 - X[west].mean()) - 25) < .6 and abs(Y[west].mean() - 24) < .6                       # 25 מ' מערבית לקיר, מול אמצע הבית
    assert (X[~west] > 52.5).all() and (X[~west] < 60).all() and (Y[~west] > 21).all() and (Y[~west] < 27).all() and [l['placed'] for l in log] == [True, True, False]
def test_oven_and_cistern_do_not_overlap():
    S = sc.Scene(80, 60, .125); full = np.zeros((128, 128), bool); full[24:88, 24:104] = True; court = np.zeros_like(full); court[44:68, 50:80] = True; put = lambda n, q: fe.put(S, [dict(kind='feature', name=n, quote=q)], full, court, 40, 10)[0]['placed']; area = lambda: int((S.src == sc.TEXT).any(0).sum())
    assert put('cistern', 'A cistern was found in the courtyard.'); a = area(); assert put('oven', 'An oven was found in the courtyard.'); b = area(); T = sc.Scene(80, 60, .125); fe.oven(T, (40., 30.), 0.); assert b - a == int((T.src == sc.TEXT).any(0).sum()) > 50 and not put('oven', 'An oven was found.')
POOLS = 'Two large rock-cut pools lay beside the court: the northern pool, about 20 x 12 m, north of it, and the southern pool, about 18 x 14 m, south of it.'
def yard(turn=0.):
    """בית של 20 × 16 מ' בסצנה של 80 × 80 מ', עם חצר בחצי המערבי."""
    S = sc.Scene(80, 80, .125); S.turn = turn; w = np.zeros((128, 128), bool); w[32:96, 24:104] = True; full = w.copy(); w[35:93, 27:101] = False; court = np.zeros_like(w); court[35:93, 27:60] = True; S.add(np.kron(w, np.ones((2, 2), bool)), 0., 3., sc.WALL, sc.RULE, (192, 192)); return S, full, court
def test_pools_are_cut_beside_the_building_with_the_size_that_was_written():
    S, full, court = yard(); log = fe.put(S, [dict(kind='feature', name='pool', quote=POOLS)], full & ~court | court, court, 24, 24); assert [l['placed'] for l in log] == [True] and len(log[0]['pools']) == 2 and 'מרחק' in log[0]['assumed']
    wet = S.gm == sc.WATER; y, x = np.where(wet); n, s = y < 256, y > 384; assert abs(wet.sum() / 64 - (20 * 12 + 18 * 14)) < 8 and (n | s).all(); size = lambda m: sorted((np.ptp(x[m]) / 8, np.ptp(y[m]) / 8)); assert np.allclose(size(n), (12, 20), atol=.4) and np.allclose(size(s), (14, 18), atol=.4)
    assert abs(x[n].mean() / 8 - (24 + 43.5 * .25)) < .5 and not wet[(S.mat > 0).any(0)].any() and (S.g[wet] < -1).all() and y[n].max() / 8 < 32 - 1 and y[s].min() / 8 > 48 + 1          # מול החצר, ומחוץ לקירות
    rim = (S.src == sc.TEXT).any(0); assert rim.any() and np.isclose(S.hi[S.src == sc.TEXT], .5).all()
def test_a_pool_follows_the_north_of_a_turned_scene():
    S, full, court = yard(90.); fe.put(S, [dict(kind='feature', name='pool', quote='A pool, 12 x 8 m, lies 5 m north of the building.')], full, court, 24, 24); y, x = np.where(S.gm == sc.WATER); d = fe.spin(0, -1, -90.); assert abs(d[0]) > .9 and (x.mean() / 8 - 40) * d[0] > 15 and abs(y.mean() / 8 - 40) < 1; edge = (x.min() / 8 - 50) if d[0] > 0 else (30 - x.max() / 8); assert abs(edge - 5) < .5 and np.ptp(y) > np.ptp(x)
def test_a_pool_without_a_size_or_without_room_is_not_built():
    for q in ('A church above the pools.', 'A pool, 90 x 70 m, lies north of the building.', 'Two pools lie north and south of the building.'):
        S, full, court = yard(); log = fe.put(S, [dict(kind='feature', name='pool', quote=q)], full, court, 24, 24); assert not log[0]['placed'] and not (S.gm == sc.WATER).any() and not (S.src == sc.TEXT).any(), q
def test_a_square_lies_on_its_side_of_the_gate_and_does_not_cover_a_pool():
    S = sc.Scene(100, 100, .25, 4); m = np.zeros((80, 80), bool); m[36:44, 20:60] = True; S.add(np.ones((8, 40), bool), 0., 5., sc.WALL, sc.EXC, (196, 180)); U = [dict(kind='feature', name=n, quote=q) for n, q in (('square', 'South of the gate lay a large paved square, with one tall column in its middle.'), ('pool', 'North of the building was a pool, 12 x 8 m.'))]; log = {f['name']: f for f in fe.put(S, U, m, np.zeros_like(m), 40., 40.)}
    x0, y0, x1, y1 = log['square']['pools'][0]; assert log['square']['placed'] and y0 >= 51 and x1 - x0 > 10 and S.gm[int((y0 + 2) * 4), int((x0 + 2) * 4)] == sc.COURT and S.hi[:, int((y0 + y1) * 2), int((x0 + x1) * 2)].max() > 10
    assert log['pool']['pools'][0][3] < 50 and fe.spot(S, (0, 1), (10., 8.), None, (50., 50.), np.array([45., 49., 55., 51.]), [[40., 45., 60., 60.]]) is None
def test_the_square_in_front_of_the_gate_is_where_the_front_looks():
    m = np.zeros((80, 80), bool); m[20:60, 36:44] = True; got = {}
    for az in (90, 270): S = sc.Scene(100, 100, .25, 4); S.add(np.ones((40, 8), bool), 0., 5., sc.WALL, sc.EXC, (180, 196)); got[az] = fe.put(S, [dict(kind='feature', name='square', quote='A large square, paved with slabs, lay in front of the gate.')], m, np.zeros_like(m), 40., 40., az)[0]['pools'][0]
    assert got[90][0] >= 51 and got[270][2] <= 49 and got[90][3] - got[90][1] > got[90][2] - got[90][0] - 20

"""המודל לדפדפן: אותם פנים כמו בסצנה, ופחות מלבנים מתאים."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parents[1] / 'src'))
import mesh, scene as sc

def box():
    """חדר של 4 על 3 מטרים: קיר שנחפר עד 0.6, כלל מעליו, וגג."""
    S = sc.Scene(8., 8., .125, 4); m = np.zeros(S.n, bool); m[16:40, 16:48] = True; i = np.zeros_like(m); i[20:36, 20:44] = True; w = m & ~i
    S.add(w, 0., .6, sc.WALL, sc.EXC); S.add(w, .6, 3., sc.WALL, sc.RULE); S.add(i, 2.8, 3., sc.ROOF, sc.RULE); return S, m, i, w
def part(q, **k):
    """המלבנים שמתאימים לתנאים, והשטח שלהם במטרים רבועים."""
    A = q['attr'].astype(int); F = dict(mat=A & 31, src=A >> 5 & 7, base=A >> 8 & 7, cov=A >> 11 & 7, dir=A >> 14 & 7); s = np.all([np.isin(F[n], v) for n, v in k.items()], 0); d = F['dir'][s]; u, v = q['size'][s].astype(float).T; return q[s], float((u * .125 * v * np.where(d < 4, mesh.UNIT, .125)).sum())

def test_a_room_becomes_a_few_large_faces():
    S, m, i, w = box(); q, g, gm, cell = mesh.quads(S); assert cell == .125 and len(q) < 200          # יותר מ-10,000 פנים של תאים
    top = part(q, dir=[4], cov=[0])[1]; assert abs(top - m.sum() * .125 ** 2) < 1e-6          # מלמעלה רואים בדיוק את כל שטח הבית
    side = part(q, dir=[0, 1, 2, 3], cov=[0]); out = 2 * (4 + 3) * 3; room = 2 * (3 + 2) * 2.8; assert abs(side[1] - out - room) < .01          # הקירות מבחוץ, והקירות מבפנים עד הגג
def test_hidden_faces_between_sources_are_kept_and_marked():
    S, m, i, w = box(); q = mesh.quads(S)[0]; lid = part(q, dir=[4], src=[sc.EXC])
    assert abs(lid[1] - w.sum() * .125 ** 2) < 1e-6 and set((lid[0]['attr'] >> 11 & 7).tolist()) == {sc.RULE}          # ראש הקיר שנחפר מוסתר בידי הכלל, ויופיע כשמורידים אותו
    assert not len(part(q, src=[sc.RULE], cov=[sc.RULE])[0]) and set((q['attr'] >> 8 & 7).tolist()) == {sc.EXC, sc.RULE}          # הבסיס של הגג הוא כלל, ושל הקיר ממצא
def test_overlapping_parts_of_one_column_do_not_overlap():
    S = sc.Scene(4., 4., .125, 4); m = np.zeros(S.n, bool); m[8:16, 8:16] = True; S.add(m, 0., 3., sc.WALL, sc.RULE); S.add(m, 1., 5., sc.ROOF, sc.TEXT); lo, hi, mat, *_ = mesh.columns(S, .125); on = mat[:, 10, 10] > 0
    assert on.sum() == 2 and lo[1, 10, 10] == hi[0, 10, 10] and hi[1, 10, 10] == round(5 / mesh.UNIT)
def test_a_turned_wall_is_lit_as_one_wall():
    S = sc.Scene(12., 12., .125, 3); o = sc.Scene(8., 1., .125, 3); o.add(np.ones(o.n, bool), 0., 3., sc.WALL, sc.EXC); S.stamp(o, (6., 6.), 30.); q = mesh.quads(S)[0]; s = part(q, dir=[0, 1, 2, 3])[0]; n = s['n'][:, :2] / 124.; a = np.degrees(np.arctan2(n[:, 1], n[:, 0])) % 180; mid = (np.abs(s['at'][:, 0] * .125 - 6) < 2) & (np.abs(s['at'][:, 1] * .125 - 6) < 2)
    assert mid.sum() > 20 and np.abs(a[mid] - 60).max() < 9          # הקיר מסובב ב-30 מעלות, ולכן הניצב שלו ב-60, למרות שהפנים עצמן הן מדרגות
def test_every_wall_angle_is_lit_evenly():
    """קיר בכל זווית: הסטייה של כיוון התאורה מהניצב האמיתי. בזוויות קטנות כל מדרגה קיבלה פעם את הכיוון של עצמה, ונראו פסים."""
    y, x = np.mgrid[:160, :160] - 80.
    for a in np.radians([0, 4, 9, 20, 33, 45, 70, 86, 90]):
        u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a); w = (np.abs(u) < 50) & (np.abs(v) < 3); z = np.zeros((1, *w.shape), np.int32); hi, mat, g = np.where(w, 150, 0)[None].astype(np.int32), np.where(w, sc.WALL, 0)[None], z[0]; f = mesh.faces(z, hi, mat, (mat > 0).astype(int), g); n = mesh.normals(f, z, hi, mat, g, .125).astype(float); n /= np.linalg.norm(n, axis=1, keepdims=True); d, i, j = f[:3]; k = (d < 4) & (np.abs(u[i, j]) < 36) & (v[i, j] > 0)
        assert (n[k] @ [-np.sin(a), np.cos(a), 0]).min() > np.cos(np.radians(4)), np.degrees(a)
def test_a_sloped_roof_is_lit_as_one_surface():
    """הדופן הנמוכה של כל מדרגה בגג משופע מוארת כמו השיפוע. קצה הגג עצמו נשאר אנכי."""
    S = sc.Scene(8., 8., .125, 3); y, x = np.mgrid[:64, :64]; w = (np.abs(y - 31.5) < 20) & (np.abs(x - 31.5) < 20); up = 4 + (x - 12) * .125 * .45; S.add(w, up - .3, up, sc.TILE, sc.RULE); q = mesh.quads(S)[0]; s, d = q[(q['attr'] & 31) == sc.TILE], (q['attr'] >> 14 & 7)[(q['attr'] & 31) == sc.TILE]; n = s['n'][:, :3] / np.linalg.norm(s['n'][:, :3].astype(float), axis=1, keepdims=True); inner = (s['at'][:, 1] == 13) & (np.abs(s['at'][:, 0] - 32) < 17)
    tops, steps = inner & (d == 4), inner & (d < 2) & (s['size'][:, 1] * mesh.UNIT < .1); flat = np.array([-.45, 0, 1]) / np.hypot(.45, 1); assert tops.sum() > 20 and steps.sum() > 20 and (n[tops] @ flat).min() > .99 and (n[steps] @ flat).min() > .99
    edge = (d < 4) & (s['size'][:, 1] * mesh.UNIT > .2); assert edge.any() and np.abs(n[edge][:, 2]).max() < .3
def test_every_part_of_a_dome_is_known_as_a_dome_and_a_flat_roof_is_not(tmp_path):
    """הדפדפן צובע כיפה באבן של הקירות, ומזהה אותה לפי השיפוע. ראש הכיפה כמעט שטוח, ובלי התיקון נשאר בו כתם בצבע של טיח."""
    S = sc.Scene(16., 16., .125, 3); y, x = np.mgrid[:128, :128]; r = np.hypot(y - 63.5, x - 63.5) * .125; flat = (np.abs(y - 63.5) < 60) & (np.abs(x - 63.5) < 60) & (r > 5.2); up = 5 + np.sqrt(np.clip(5.55 ** 2 - r ** 2, 0, None)) - 2.61; dome = r < 4.9; S.add(flat, 3., 3.3, sc.ROOF, sc.RULE); S.add(dome, 4.5, up.astype(np.float32), sc.ROOF, sc.TEXT)
    bent = sc.curved(S.lo, S.hi, S.mat, S.g); assert bent[r < 4.7].all() and not bent[flat].any()
    q = mesh.quads(S)[0]; top = (q['attr'] >> 14 & 7) == 4; roof = (q['attr'] & 31) == sc.ROOF; src = q['attr'] >> 5 & 7; tilt = np.abs(q['n'][:, :2].astype(int)).sum(1); mid = np.hypot(q['at'][:, 0] + q['size'][:, 0] / 2 - 64, q['at'][:, 1] - 63.5) * .125 < 4.6; a, b = top & roof & (src == sc.TEXT) & mid, top & roof & (src == sc.RULE); assert a.sum() > 50 and (tilt[a] > 0).all() and b.any() and not tilt[b].any()
    import render3d as rd; mesh.save(S, tmp_path / 'm.bin'); assert mesh.unpack((tmp_path / 'm.bin').read_bytes())[0]['dome'] == (rd.dome().cpu().numpy() * 255).round().astype(int).tolist()
def test_a_proposed_wall_says_how_many_proposals_have_it():
    S = sc.Scene(8., 8., .125, 4); w = np.zeros(S.n, bool); w[16:20, 8:56] = True; S.add(w, 0., .6, sc.WALL, sc.MODEL); S.add(w, .6, 3., sc.WALL, sc.RULE); found = np.zeros_like(w); found[40:44, 8:56] = True; S.add(found, 0., 3., sc.WALL, sc.EXC); vote = lambda q: q['attr'].astype(int) >> 17
    q = mesh.quads(S)[0]; assert not vote(q).any() and 'share' not in mesh.unpack(mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3))))[0]
    S.share = np.full(S.n, 1, np.uint8); S.share[:, :32] = 76; q = mesh.quads(S)[0]; base = q['attr'] >> 8 & 7; assert set(vote(q[base == sc.MODEL]).tolist()) == {1, 76} and not vote(q[base == sc.EXC]).any() and mesh.unpack(mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3))))[0]['share'] is True
    S.trust = dict(n=42); assert mesh.unpack(mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3))))[0]['share'] == S.trust
    left = q[(vote(q) == 76) & ((q['attr'] >> 14 & 7) > 3)]; assert (left['at'][:, 0] + left['size'][:, 0]).max() == 32          # הגבול בדיוק במקום שבו המספר משתנה
def test_the_picture_by_source_has_the_same_shades():
    """הגוון של קיר מוצע בתמונה הקבועה: כהה כשכל ההצעות מסכימות, בהיר כשרק אחת. קיר שנחפר נשאר כחול."""
    from render3d import Render, source_image; S = sc.Scene(12, 12, .125, 4)
    for x, src in ((2, sc.MODEL), (6, sc.MODEL), (9, sc.EXC)): m = np.zeros(S.n, bool); m[32:64, x * 8:x * 8 + 8] = True; S.add(m, 0., .5, sc.WALL, src)
    shot = lambda: Render(S).shoot([6., 5.9, 16.], [6., 6., 0.], 50, (240, 240), 1); o = shot(); flat = np.asarray(source_image(o)).astype(int); assert not o['share'].any() and len({tuple(c) for c in sc.shades(np.array([0, 50, 100])).round().astype(int).tolist()}) == 3
    S.share = np.zeros(S.n, np.uint8); S.share[:, :40] = 101; S.share[:, 40:] = 13; o = shot(); a = np.asarray(source_image(o)).astype(int); v = o['share']; assert set(np.unique(v)) == {0, 13, 101} and (v[o['src'] == sc.EXC] == 0).all() and (a[o['src'] == sc.EXC] == flat[o['src'] == sc.EXC]).all()
    assert a[v == 101].mean(0)[1] + 60 < a[v == 13].mean(0)[1]
def test_the_file_opens_and_keeps_its_parts():
    S, m, *_ = box(); sc.pool(S, [(5.5, 5.5), (7.4, 5.5), (7.4, 7.4), (5.5, 7.4)]); h, q = mesh.unpack(mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3)), title='x')); assert h['title'] == 'x' and h['size'] == [64, 64] and h['arrays']['quads'][1] == len(q) and h['top'] == 3.
    w = part(q, mat=[sc.WATER])[0]; assert len(w) and (w['at'][:, 2] == round(-1.6 / mesh.UNIT)).all() and part(q, dir=[0, 1, 2, 3], base=[0])[1] > 8          # פני המים נמוכים, ויש דופן

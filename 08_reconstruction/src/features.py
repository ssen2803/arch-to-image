"""ממצאים שהדו"ח מזכיר -> עצמים בסצנה. המידות, הכיוון והמרחק נקראים מהציטוט עצמו; מה שלא נאמר נשאר ברירת מחדל ונרשם."""
import re
import numpy as np
from scipy import ndimage as ni
import report as rp, scene as sc
from turn import spin
DIR = {'north': (0, -1), 'south': (0, 1), 'east': (1, 0), 'west': (-1, 0), 'northeast': (.7, -.7), 'northwest': (-.7, -.7), 'southeast': (.7, .7), 'southwest': (-.7, .7)}
num = r'(\d+(?:\.\d+)?)'
def place(q):
    """'c. 25 m west of the building' -> (מרחק, כיוון). מה שלא נאמר: None."""
    q = q.lower().replace('-', ''); m = re.search(num + r' ?m (?:to the )?((?:north|south)?(?:east|west)?)(?:ern)? of', q) or re.search(num + r' ?m to the ((?:north|south)?(?:east|west)?)\b', q)
    if m and m[2] in DIR: return float(m[1]), DIR[m[2]]
    m = re.search(r'((?:north|south)?(?:east|west)?) of the (?:building|house|structure)', q); return None, DIR.get(m[1]) if m else None
def dims(q):
    m = re.search(num + r'\s*(?:m\s*)?[×x]\s*' + num, q); return (float(m[1]), float(m[2])) if m else None
def winepress(S, c, d, z):
    """משטח דריכה מטויח בין קירות נמוכים, ובור איסוף קטן שנשפך ממנו. רק מידות המשטח מהדו"ח, הבור הוא כלל."""
    L, W = d; u, v, at = sc.rect(S, c, L + 6, W + 2, 0); a = (np.abs(u) < L / 2) & (np.abs(v) < W / 2); r = (np.abs(u) < L / 2 + .4) & (np.abs(v) < W / 2 + .4) & ~a; S.add(a, z - .5, z + .25, sc.ROOF, sc.TEXT, at); S.add(r, z - .5, z + .7, sc.WALL, sc.TEXT, at)
    t = u - L / 2 - 1.4; p = (np.abs(t) < .7) & (np.abs(v) < .7); q = (np.abs(t) < 1.) & (np.abs(v) < 1.) & ~p & (t > -.95); S.add(q, z - .5, z + .3, sc.WALL, sc.RULE, at); y, x = np.where(p); y, x = y + at[0], x + at[1]; S.g[y, x] = z - .7; S.gm[y, x] = sc.COURT
def cistern(S, c, z, src=sc.TEXT):
    """פי בור מים: טבעת אבן נמוכה סביב פתח. גודל הפתח הוא כלל."""
    u, v, at = sc.rect(S, c, 2., 2., 0); d = np.hypot(u, v); S.add((d < .75) & (d >= .42), z, z + .5, sc.WALL, src, at); y, x = np.where(d < .42); y, x = y + at[0], x + at[1]; S.g[y, x] = z - 1.5; S.gm[y, x] = sc.WATER
def oven(S, c, z):
    """תנור בישול: כיפת חומר נמוכה עם פתח למעלה. הצורה והגודל הם כלל, רק הקיום והחצר מהדו"ח."""
    u, v, at = sc.rect(S, c, 2., 2., 0); d = np.hypot(u, v)
    h = .95 * np.sqrt(np.clip(1 - (d / .75) ** 2, 0, 1)); S.add((d < .75) & (d >= .2), z, z + h, sc.EARTH, sc.TEXT, at); S.add(d < .2, z, z + .35, sc.WOOD, sc.TEXT, at)          # מקטע אחד לעמודה: קימור רציף ולא מדרגות
def spot(S, side, size, far, c, box, taken=(), gap=1.5):
    """המלבן (x0, y0, x1, y1) של בריכה או כיכר ליד המבנה, או None כשאין שם מקום פנוי. side: הכיוון בסצנה. box: הפינות של המבנה. c: המרכז של החצר או של המבנה, ומולו המלבן. far: המרחק מהמבנה, ובלעדיו gap. taken: מלבנים שכבר נתפסו.
    הצד הארוך מקביל לקיר של המבנה, וזו הנחה."""
    d = np.array(side, float); on = np.abs(d) > .6 * np.abs(d).max(); half = np.array(size[::-1] if on[0] and not on[1] else size) / 2; g = far or gap; p = np.array(c, float)
    for i in np.flatnonzero(on): p[i] = box[i + 2] + g + half[i] if d[i] > 0 else box[i] - g - half[i]
    lo, hi = p - half, p + half; H, W = np.array(S.n) * S.res; k = lambda v: int(round(v / S.res))
    e = min(gap, 1.); clash = any(lo[0] < q[2] and q[0] < hi[0] and lo[1] < q[3] and q[1] < hi[1] for q in taken); return None if clash or min(lo) < 3 or hi[0] > W - 3 or hi[1] > H - 3 or (S.mat[:, k(lo[1] - e):k(hi[1] + e), k(lo[0] - e):k(hi[0] + e)] > 0).any() else [float(v) for v in (*lo, *hi)]
def pool(S, q):
    """בריכה חצובה בקרקע במלבן q, מוקפת קיר נמוך. גובה המים הוא הנחה: 1.6 מ' מתחת למקום הנמוך ביותר בשפה."""
    lo, hi = q[:2], q[2:]; k = lambda v: int(round(v / S.res)); m = np.zeros(S.n, bool); m[k(lo[1]):k(hi[1]), k(lo[0]):k(hi[0])] = True; rim = np.zeros(S.n, bool); rim[k(lo[1] - .5):k(hi[1] + .5), k(lo[0] - .5):k(hi[0] + .5)] = True; rim &= ~m; S.add(rim, S.g - .5, S.g + .5, sc.WALL, sc.TEXT); S.g[m] = S.g[rim].min() - 1.6; S.gm[m] = sc.WATER
def square(S, q, column):
    """כיכר מרוצפת במלבן q. column: עמוד גבוה על כן באמצע. הגובה שלו הוא כלל."""
    k = lambda v: int(round(v / S.res)); w = np.s_[k(q[1]):k(q[3]), k(q[0]):k(q[2])]; S.gm[w][~(S.mat[(slice(None), *w)] > 0).any(0)] = sc.COURT
    if not column: return
    c = ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2); z = float(S.g[k(c[1]), k(c[0])]); u, v, at = sc.rect(S, c, 6., 6., 0); d, e = np.hypot(u, v), np.maximum(np.abs(u), np.abs(v))
    for m, a, b, src in ((e < 1.9, 0., .3, sc.TEXT), (e < 1.5, .3, .6, sc.TEXT), (e < 1.1, .6, 2., sc.TEXT), (d < .55, 2., 11., sc.RULE), (d < .8, 11., 11.7, sc.RULE)): S.add(m, z + a - (.5 if a == 0 else 0), z + b, sc.WALL, src, at)
def pads(S, U, region, court, x0, y0, front=None):
    """איפה יעמדו הבריכות והכיכר שהדו"ח מתאר: [(הציטוט, הבריכה או הכיכר, מלבן או None)]. נקרא גם לפני שהשטח מקבל את הגבהים שלו, כדי שהמקום שלהן יהיה ישר. front: לאן החזית פונה, אזימוט, ושם הכיכר שכתוב עליה רק שהיא לפני השער."""
    ys, xs = np.where(region); mid = np.array([xs.min() + xs.max(), ys.min() + ys.max()]) / 2 * sc.CELL + (x0, y0); half = np.array([np.ptp(xs), np.ptp(ys)]) / 2 * sc.CELL; v, u = np.where(court); c = (u.mean() * sc.CELL + x0, v.mean() * sc.CELL + y0) if len(u) else mid; o, turn = [], -getattr(S, 'turn', 0.); F = [f for f in U if f['kind'] == 'feature' and (f['name'] == 'pool' and rp.pools(f['quote']) or f['name'] == 'square' and rp.square(f['quote']))]; box = bounds(S, mid - half, mid + half) if F else None; got = lambda: [q for *_, q in o if q]
    for f in F:
        if f['name'] == 'pool': [o.append((f['quote'], p, spot(S, spin(*DIR[p['side']], turn), p['size'], p['far'], c if p['court'] else mid, box, got()))) for p in rp.pools(f['quote'])]; continue
        p = rp.square(f['quote']); d = np.array(spin(*DIR[p['side']], turn) if p['side'] else (np.sin(np.radians(180 if front is None else front)), -np.cos(np.radians(180 if front is None else front)))); d = d * (np.abs(d) > .6 * np.abs(d).max()); long = float((box[2:] - box[:2])[int(abs(d[0]) > abs(d[1]))]); o.append((f['quote'], p, next((q for deep in ([p['size'][1]] if p['size'] else [26., 18., 12.]) if (q := spot(S, d, (p['size'][0] if p['size'] else long + 4., deep), None, mid, box, got(), 0.))), None)))
    return o
def bounds(S, lo, hi, margin=3.):
    """(x0, y0, x1, y1) במטרים של מה שכבר בנוי במלבן שבין lo ל-hi, כולל הקירות החיצוניים."""
    k = lambda v: max(0, int(round(v / S.res))); i, j = (k(v - margin) for v in lo); y, x = np.where((S.mat[:, j:k(hi[1] + margin), i:k(hi[0] + margin)] > 0).any(0)); return np.array([x.min() + i, y.min() + j, x.max() + i + 1, y.max() + j + 1]) * S.res if len(x) else np.r_[lo, hi]
def court_spot(S, court, x0, y0):
    """הנקודה הפנויה ביותר בחצר, רחוק מקירות ומהמדרגות."""
    f = int(round(sc.CELL / S.res)); m = np.kron(court, np.ones((f, f), bool)); i, j = int(y0 / S.res), int(x0 / S.res); free = m & ~(S.mat[:, i:i + m.shape[0], j:j + m.shape[1]] > 0).any(0); t = ni.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1]; y, x = np.unravel_index(t.argmax(), t.shape); return (x0 + x * S.res, y0 + y * S.res), float(t.max() * S.res)
def put(S, U, region, court, x0, y0, front=None):
    """מוסיף את העצמים ומחזיר מה נכנס, מה הונח ומה לא נתמך."""
    log = []; ys, xs = np.where(region); mid = np.array([xs.min() + xs.max(), ys.min() + ys.max()]) / 2 * sc.CELL + (x0, y0); half = np.array([np.ptp(xs), np.ptp(ys)]) / 2 * sc.CELL; H, W = np.array(S.n) * S.res; at = lambda c: float(S.g[int(c[1] / S.res), int(c[0] / S.res)])
    P = pads(S, U, region, court, x0, y0, front)
    for f in (f for f in U if f['kind'] == 'feature'):
        q, n = f['quote'], f['name']; mine = [(p, v) for w, p, v in P if w == q and ('far' in p) == (n == 'pool')] if n in ('pool', 'square') else []
        if n == 'cistern' and court.any() and 'court' in q.lower() or n == 'oven' and court.any() and 'court' in q.lower():
            c, r = court_spot(S, court, x0, y0)
            if r > .9: (cistern if n == 'cistern' else oven)(S, c, at(c)); log.append(dict(name=n, placed=True, assumed=['מקום בחצר', 'גודל הפתח' if n == 'cistern' else 'צורה וגודל'])); continue
        elif n == 'winepress':
            r, d = place(q); s = dims(q); assumed = [t for t, v in (('מרחק', r), ('כיוון', d), ('מידות', s)) if v is None]; r, d, s = r or 20., np.array(spin(*(d or (-1, 0)), -getattr(S, 'turn', 0.))), s or (4., 4.); d /= np.hypot(*d); edge = min(half[i] / abs(d[i]) for i in (0, 1) if abs(d[i]) > 1e-6); c = mid + d * (edge + r)
            free = lambda c: not (S.mat[:, int((c[1] - s[1]) / S.res):int((c[1] + s[1]) / S.res), int((c[0] - s[0]) / S.res):int((c[0] + s[0]) / S.res)] > 0).any()          # באתר של כמה מבנים המקום יכול להיות תפוס
            if all((8, 8) < c) and c[0] < W - 8 and c[1] < H - 8 and free(c): winepress(S, c, s, at(c)); log.append(dict(name=n, placed=True, at=[float(v) for v in c], assumed=assumed)); continue
        elif mine:
            made = [v for _, v in mine if v]
            for p, v in mine: v and (pool(S, v) if n == 'pool' else square(S, v, p['column']))
            log.append(dict(name=n, placed=bool(made), pools=made, assumed=['מרחק'] * any(p['far'] is None for p, _ in mine) + ['הכיוון של הצד הארוך', 'גובה המים'] if n == 'pool' else ['המידות'] * any(p['size'] is None for p, _ in mine) + ['גובה העמוד'] * any(p['column'] for p, _ in mine))); continue
        elif n == 'stairs': log.append(dict(name=n, placed=True, assumed=['צד החצר'])); continue
        log.append(dict(name=n, placed=False))
    return log

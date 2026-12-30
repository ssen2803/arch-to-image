"""רינדור סצנת עמודות על ה-GPU: צבע מואר, עומק, נורמלים, חומר ומקור. כל פיקסל הוא קרן שמתקדמת עד הפגיעה הראשונה."""
import numpy as np, torch
from PIL import Image
from scipy import ndimage as ni
from torch.nn import functional as F
import scene as sc
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; LEAP = 2.          # מטרים: כמה מדלגים כשהקרן גבוהה מכל מה שסביבה
COL = torch.tensor([[150, 185, 215], [196, 168, 126], [208, 184, 146], [222, 206, 176], [202, 182, 146], [104, 72, 46], [150, 62, 48], [92, 108, 60], [96, 76, 56], [70, 104, 112], [220, 200, 164], [92, 124, 56], [172, 128, 92], [150, 118, 82], [208, 184, 146], [204, 176, 104], [136, 106, 76], [148, 142, 88], [226, 216, 196], [214, 190, 152]]) / 255.
ROUGH = [1.]          # כמה נדבכי האבן בולטים בקיר. קיר מטויח: מתחת ל-1
LEAD = [False]          # הגג המשופע מכוסה לוחות עופרת, ולא רעפים
def look_of(s):
    """צבעי החומרים לפי הגיליון. stone: הקיר, colors: חומרים אחרים בשמם, rough: כמה רואים את נדבכי האבן (קיר מטויח: מעט)."""
    if s['stone']: w = torch.tensor(s['stone']) / 255.; COL[sc.WALL] = COL[sc.RUBBLE] = w; COL[sc.LINTEL] = w * 1.05
    for k, v in {**({'GROUND': s['land']['ground']} if s.get('land', {}).get('ground') else {}), **s.get('colors', {})}.items(): COL[getattr(sc, k)] = torch.tensor(v) / 255.
    COL[sc.PATH] = COL[sc.GROUND] * .55 + torch.tensor([.88, .80, .67]) * .45; ROUGH[0], LEAD[0] = s.get('rough', 1.), bool(s.get('lead'))          # שביל: אותה קרקע, מהודקת ומאובקת

def dome():
    """כיפה של כנסייה: האבן של הקירות, מעט אפורה וכהה יותר. בצבע של גג טיח היא יצאה כמעט לבנה בשמש, והצייר הפך אותה לכיפת זהב. גג שכבר כהה יותר, כמו לוחות אבן בחורן, נשאר בצבע שלו."""
    d = .72 * COL[sc.WALL] + .10; return d if d.sum() < COL[sc.ROOF].sum() else COL[sc.ROOF]
WAYS = ((-1, 0), (1, 0), (0, -1), (0, 1))          # לאן פונות הפנים: x, y
def straight(w, a, b, way, k=9, r=4, far=3, deep=8):
    """כיוון הקיר בתאים (a, b), שהפנים שלהם פונות ל-WAYS[way]. w: תאים מלאים (1) וריקים (0) בגובה אחד.
    קיר אלכסוני בנוי ממדרגות, ולכן הכיוון נמדד בחלון רחב. קיר דק מתעבה קודם פנימה, כדי שהחלון לא יראה את הצד השני שלו.
    ליד פינה החלון רואה שני קירות. לכן לוקחים ממוצע של נקודות שכנות, עד far צעדים של r תאים, ומשקל גבוה יש למקום שבו הכיוון ברור ומתאים לפנים.
    erfinv: בקיר ישר מידת הבהירות זהה בכל זווית. בלי זה הפינה, שהיא באלכסון, נראית ברורה יותר מהקיר."""
    x, y = WAYS[way]; e = r * (far + 1); q = F.pad(w[None, None], (deep,) * 4, mode='replicate'); q = F.max_pool2d(q, (1, deep + 1) if x else (deep + 1, 1), 1); q = q[0, 0][deep:-deep, deep:] if x > 0 else q[0, 0][deep:-deep, :-deep] if x else q[0, 0][deep:, deep:-deep] if y > 0 else q[0, 0][:-deep, deep:-deep]
    q = F.pad(F.avg_pool2d(F.avg_pool2d(q[None, None], k, 1, k // 2), k, 1, k // 2), (e,) * 4, mode='replicate')[0, 0]; G = torch.erfinv(torch.stack([q[r:-r, :-2 * r] - q[r:-r, 2 * r:], q[:-2 * r, r:-r] - q[2 * r:, r:-r]], -1).clamp(-.99, .99)); a, b = a + e - r, b + e - r; g = G[a, b]; m = g.norm(dim=-1).clamp(min=1e-6); o = torch.zeros_like(g); v = torch.tensor([x, y], dtype=G.dtype, device=G.device); own = g @ v > .3 * m
    for i in range(-far, far + 1):
        for j in range(-far, far + 1):
            if i * i + j * j <= far * far: c = G[a + i * r, b + j * r]; n = c.norm(dim=-1).clamp(min=1e-6); o += c * (torch.where(own, c @ v > .3 * n, (c * g).sum(-1) > .5 * n * m) * (n / m).clamp(max=4) ** 24 / n)[:, None]          # own שקרי: מדרגה של קיר שכמעט מקביל לרשת, ולא קיר בפני עצמו
    return torch.where((o.norm(dim=-1) > 1e-6)[:, None], o, g)
def ways(low, high, h, a, b, way, k=9):
    """כיוון הקיר בתאים (a, b) בגובה h מעל הקרקע. low, high: בין אילו גבהים כל עמודה מלאה.
    עמודה שנגמרת ממש ליד h נחשבת קודם מלאה. אם אז גם המקום שלפני הקיר נראה מלא (גג נמוך שנגמר שם), היא נחשבת ריקה."""
    x, y = WAYS[way]; N = torch.tensor([[x, y]], dtype=torch.float32, device=low.device).repeat(len(a), 1); left = torch.ones(len(a), dtype=torch.bool, device=low.device)
    for t in (-.124, .126):
        w = ((low <= h - t) & (high > h + t)).float(); ok = left & (w[a, b] > .5) & (w[(a + y).clamp(0, w.shape[0] - 1), (b + x).clamp(0, w.shape[1] - 1)] < .5)
        if ok.any(): q = straight(w, a[ok], b[ok], way, k); N[ok] = torch.where(q.norm(dim=-1, keepdim=True) > 1e-4, q, N[ok])
        left = left & ~ok
        if not left.any(): break
    return N
SUN = -.62, .45, .62          # מאיפה השמש, אם לא נאמר אחרת
class Render:
    def __init__(self, S):
        t = lambda a: torch.from_numpy(a).to(DEV); self.S, self.res = S, S.res; self.lo, self.hi, self.mat, self.src, self.g, self.gm = map(t, (S.lo, S.hi, S.mat, S.src, S.g, S.gm)); self.share = None if S.share is None else t(S.share); self.zmax = float(max(S.hi.max(), S.g.max())) + .05; self.zmin = float(S.g.min()) - .5
        s = max(1, int(.5 / S.res)); h = torch.maximum(self.g, torch.where(self.mat > 0, self.hi, torch.full_like(self.hi, -1e5)).amax(0))[None, None]; b = F.avg_pool2d(h, s, s); self.blur = F.avg_pool2d(F.pad(b, (6,) * 4, mode='replicate'), 13, 1); self.bs = s; self.leap = LEAP; k = max(1, int(LEAP / S.res)); self.roof = F.max_pool2d(F.max_pool2d(h, k, k, ceil_mode=True), 3, 1, 1)[0, 0]; self.ks = k; self.crown = h[0, 0]; self.under = t(sc.under(S.lo, S.hi, S.mat, S.g, S.res).astype(np.float32)); self.curve = torch.from_numpy(sc.curved(S.lo, S.hi, S.mat, S.g)).to(DEV); self.far = [dict({k: v for k, v in q.items() if k != 'urban'}, z=t(q['z']), mat=t(q['mat']), top=t(q['z'] - q['base']), tall=t(ni.maximum_filter(q['z'] - q['base'], max(1, int(4.5 / q['res']) | 1)))) for q in S.far or ()]          # טבעות השטח שמחוץ לסצנה, מהעדינה לגסה
        lot = getattr(S, 'lot', None); self.lane = None if lot is None or not lot.any() else t(np.kron(ni.distance_transform_edt(lot[::8, ::8] == 0) * 8 * S.res < 6, np.ones((8, 8), bool))[:S.n[0], :S.n[1]].copy())          # הסמטאות של העיר המומצאת (city.py): קירות בהירים משני הצדדים מחזירים אור לצל. בלי זה הן יצאו שחורות, ורק בחלק הקרוב של העיר
    def idx(self, p): return (p[..., 1] / self.res).long().clamp(0, self.g.shape[0] - 1), (p[..., 0] / self.res).long().clamp(0, self.g.shape[1] - 1)
    def floor(self, p, i, j):
        """חומר הקרקע. מעבר לקצה הסצנה ממשיכים כתמי העשב כמו בראי. בלי זה השורה האחרונה נמרחת עד האופק, ורואים את זה במבט מגובה העיניים."""
        a, b = ((p[..., k] / self.res).long() % (2 * n) for k, n in ((1, self.g.shape[0]), (0, self.g.shape[1]))); q = self.gm[torch.minimum(a, 2 * self.g.shape[0] - 1 - a), torch.minimum(b, 2 * self.g.shape[1] - 1 - b)]; return torch.where(self.inside(p), self.gm[i, j], torch.where(q == sc.GRASS, q, torch.full_like(q, sc.GROUND)))
    def solid(self, p):
        i, j = self.idx(p); z = p[..., 2]; return ((self.lo[:, i, j] <= z) & (z < self.hi[:, i, j])).any(0) & self.inside(p) | (z < self.g[i, j])
    def march(self, o, d, far, where=True):
        """מרחק עד הפגיעה הראשונה, או inf. o, d: (N, 3). where=False: רק אם יש פגיעה (לצל), בלי המקום המדויק.
        הקרן עוברת מתא לתא, ובכל תא נבדק כל הקטע שלה בתוכו. כשנבדקו רק נקודות לאורך הקרן, קצות הקירות יצאו גליים, ושולי הצללים יצאו כמו מסור."""
        n = len(o); T, D = torch.full((n,), float('inf'), device=DEV), torch.zeros(n, device=DEV); far_from = lambda v: torch.where(v.abs() < 1e-6, torch.full_like(v, 1e-6), v); dz = far_from(d[:, 2]); a, b = (self.zmax - o[:, 2]) / dz, (self.zmin - o[:, 2]) / dz; t = torch.minimum(a, b).clamp(min=0); end = torch.maximum(a, b).clamp(max=far); H, W = self.g.shape; r = self.res; E = 3e-4
        if self.far:          # רק בתוך הסצנה: מעבר לה השטח בא מהמפה
            for k, L in ((0, W * r), (1, H * r)): v = far_from(d[:, k]); p, q = -o[:, k] / v, (L - 1e-3 - o[:, k]) / v; t = torch.maximum(t, torch.minimum(p, q)); end = torch.minimum(end, torch.maximum(p, q))
        live = torch.arange(n, device=DEV)[t < end]; t = t[live]
        while len(live):
            u, w = o[live], d[live]; v = far_from(w); drop = w[:, 2].clamp(max=0) * self.leap; ahead = (v[:, :2] > 0).float(); new = torch.ones(len(live), dtype=torch.bool, device=DEV)
            for _ in range(24):
                p = u + w * (t + E)[:, None]; c = torch.floor(p[:, :2] / r); i, j = c[:, 1].long().clamp(0, H - 1), c[:, 0].long().clamp(0, W - 1); jump = p[:, 2] + drop > self.roof[i // self.ks, j // self.ks]          # כשכל מה שבמרחק LEAP נמוך מהקרן, מדלגים
                out = torch.maximum((((c + ahead) * r - u[:, :2]) / v[:, :2]).amin(1), t + 2 * E); low = u[:, 2] + torch.minimum(w[:, 2] * t, w[:, 2] * out); k = (new & ~jump & (low < self.crown[i, j])).nonzero()[:, 0]
                if len(k):
                    x, y, h, e, f = i[k], j[k], u[k, 2], t[k], out[k]; ok = (c[k, 0] >= 0) & (c[k, 0] < W) & (c[k, 1] >= 0) & (c[k, 1] < H); lo, hi = torch.cat([self.lo[:, x, y], torch.full_like(h, -1e5)[None]]), torch.cat([self.hi[:, x, y], self.g[x, y][None]]); a, b = (lo - h) / v[k, 2], (hi - h) / v[k, 2]; a, b = torch.maximum(torch.minimum(a, b), e), torch.minimum(torch.maximum(a, b), f)
                    ok = torch.cat([(hi[:-1] > lo[:-1]) & ok, torch.ones_like(ok)[None]]) & (b - a > E / 2); a = torch.where(ok, a, torch.full_like(a, float('inf'))); near, q = a.min(0); h = torch.isfinite(near); k, near, z = k[h], near[h], b.gather(0, q[None])[0][h]; m = (near + z) / 2; T[live[k]] = m; D[live[k]] = m - e[h]; new[k] = False
                t = torch.where(jump, t + self.leap, out)
            k = new & (t < end[live]); live, t = live[k], t[k]
        if where:
            h = torch.isfinite(T); q, w, x = o[h], d[h], T[h]; a, b = x - D[h], x
            for _ in range(9): c = (a + b) / 2; s = self.solid(q + w * c[:, None]); b = torch.where(s, c, b); a = torch.where(s, a, c)
            T[h] = b
        return T
    def land(self, p, hole=True):
        """השטח שמחוץ לסצנה: גובה, חומר, וגודל התא. בתוך הסצנה הגובה הוא מינוס אינסוף, כי שם הסצנה עצמה קובעת. hole=False: בלי החור, לחישוב השיפוע ליד הקצה."""
        x, y = p[..., 0], p[..., 1]; z = torch.full_like(x, -1e5); m = torch.zeros_like(x, dtype=torch.long); c = torch.ones_like(x)
        for q in self.far[::-1]:
            n = q['z'].shape[0]; u, v = (x - q['at']) / q['res'] - .5, (y - q['at']) / q['res'] - .5; ok = (u >= 0) & (v >= 0) & (u < n - 1) & (v < n - 1); j, i = u.floor().long().clamp(0, n - 2), v.floor().long().clamp(0, n - 2); a, b = (v - i).clamp(0, 1), (u - j).clamp(0, 1); Z = q['z']; mix = lambda Z: (Z[i, j] * (1 - b) + Z[i, j + 1] * b) * (1 - a) + (Z[i + 1, j] * (1 - b) + Z[i + 1, j + 1] * b) * a; z = torch.where(ok, mix(Z), z); m = torch.where(ok, torch.where(mix(q['top']) > .25, torch.full_like(m, sc.LEAF), q['mat'][(i + (a > .5)), (j + (b > .5))].long()), m); c = torch.where(ok, torch.full_like(c, q['res']), c)
        box = (x >= 0) & (y >= 0) & (x < self.g.shape[1] * self.res) & (y < self.g.shape[0] * self.res); return torch.where(box, torch.full_like(z, -1e5), z) if hole else z, m, c
    def shady(self, p):
        """עץ בשטח שמחוץ לסצנה הוא בליטה בלי גזע. החלק התחתון שלה כהה, כמו הצל שמתחת לכתר."""
        x, y = p[..., 0], p[..., 1]; o = torch.ones_like(x)
        for q in self.far[::-1]:
            g = torch.stack([(x - q['at']) / q['res'], (y - q['at']) / q['res']], -1) / q['z'].shape[0] * 2 - 1; ok = (g.abs() < 1).all(-1); a, b = (F.grid_sample(q[k][None, None].float(), g[None, None], align_corners=False, padding_mode='border')[0, 0, 0] for k in ('top', 'tall')); o = torch.where(ok, a / b.clamp(min=.1), o)
        return .4 + .6 * ((o - .15) / .45).clamp(0, 1)
    def beyond(self, o, d, end, far=14000.):
        """מרחק עד הפגיעה בשטח שמחוץ לסצנה. הצעד גדל עם המרחק ועם הגובה מעל השטח. end: המרחק שבו הקרן כבר פגעה בתוך הסצנה, ואין מה לחפש אחריו."""
        n = len(o); T, D = (torch.full((n,), float('inf'), device=DEV) for _ in range(2)); live = torch.arange(n, device=DEV); t = torch.zeros(n, device=DEV); top = max(float(q['z'].max()) for q in self.far); into, out = torch.zeros(n, device=DEV), torch.full((n,), float('inf'), device=DEV)
        for k, L in ((0, self.g.shape[1] * self.res), (1, self.g.shape[0] * self.res)): v = torch.where(d[:, k].abs() < 1e-6, torch.full_like(t, 1e-6), d[:, k]); a, b = -o[:, k] / v, (L - o[:, k]) / v; into = torch.maximum(into, torch.minimum(a, b)); out = torch.minimum(out, torch.maximum(a, b))
        z = self.land(o)[0]
        while len(live):
            u, w, x0, x1 = o[live], d[live], into[live], out[live]
            for _ in range(16): e = torch.maximum((t * .004).clamp(.4, 40.), (u[:, 2] + w[:, 2] * t - z - 5) * .5); e = torch.where((t >= x0) & (t < x1), x1 - t + .02, torch.where((t < x0) & (x0 < x1), torch.minimum(e, x0 - t + .02), e)); t = t + e; p = u + w * t[:, None]; z = self.land(p)[0]; h = (p[:, 2] < z) & torch.isinf(T[live]); T[live[h]] = t[h]; D[live[h]] = e[h]          # מעל הסצנה עצמה קופצים ישר לקצה שלה
            k = torch.isinf(T[live]) & (t < far) & (t < end[live]) & ~((o[live, 2] + d[live, 2] * t > top) & (d[live, 2] >= 0)); live, t, z = live[k], t[k], z[k]
        h = torch.isfinite(T); q, w, b = o[h], d[h], T[h]; a = b - D[h]
        for _ in range(8): c = (a + b) / 2; p = q + w * c[:, None]; s = p[:, 2] < self.land(p)[0]; b = torch.where(s, c, b); a = torch.where(s, a, c)
        T[h] = b; return T
    clear = 0.          # עד המרחק הזה, במטרים, אין אובך. במבט מגובה על שכונה כולה, אובך שנמדד מהמצלמה מחוויר את כל התמונה
    def shoot(self, eye, look, fov=35., size=(1216, 832), ss=2, sun=SUN, step=None, win=None, out=None):
        """size: (רוחב, גובה). מחזיר תמונות בגודל המבוקש; הצבע מוחלק, השאר דגימה אחת לפיקסל.
        win: חלון (x0, y0, x1, y1) מתוך אותה תמונה, מצולם מחדש ברזולוציה out."""
        x0, y0, x1, y1 = win or (0, 0, *size); Wd, Ht = (v * ss for v in (out or size)); step = step or self.res * .9; e, l = (torch.tensor(v, dtype=torch.float32, device=DEV) for v in (eye, look)); f = F.normalize(l - e, dim=0); r = F.normalize(torch.linalg.cross(f, torch.tensor([0., 0., 1.], device=DEV)), dim=0); u = torch.linalg.cross(r, f); r = -r if False else r
        v, w = torch.meshgrid((.5 - (y0 + (torch.arange(Ht, device=DEV) + .5) / Ht * (y1 - y0)) / size[1]) * size[1] / size[0] * 2, ((x0 + (torch.arange(Wd, device=DEV) + .5) / Wd * (x1 - x0)) / size[0] - .5) * 2, indexing='ij'); t = np.tan(np.radians(fov / 2)); d = F.normalize(f + w[..., None] * t * -r + v[..., None] * t * u, dim=-1).reshape(-1, 3); s = F.normalize(torch.tensor(sun, device=DEV), dim=0); O = []
        for q in d.split(400_000):
            o = e.expand(len(q), 3); T = self.march(o, q, 3000.); T = torch.where(self.inside(o + q * T[:, None].clamp(max=1e6)), T, torch.full_like(T, float('inf'))) if self.far else T; E = self.beyond(o, q, T) if self.far else None; out_ = torch.zeros_like(T, dtype=torch.bool) if E is None else E < T; T = T if E is None else torch.minimum(T, E); hit = torch.isfinite(T); p = o + q * torch.where(hit, T, torch.zeros_like(T))[:, None]; i, j = self.idx(p); z = p[:, 2]; eps = step * .25; lo, hi = self.lo[:, i, j], self.hi[:, i, j]; ins = (lo - eps <= z) & (z < hi + eps) & (self.mat[:, i, j] > 0) & self.inside(p); k = ins.float().argmax(0); a = torch.arange(len(q), device=DEV); any_ = ins.any(0); m = torch.where(any_, self.mat[k, i, j], self.floor(p, i, j)).long(); sr = torch.where(any_, self.src[k, i, j], torch.full_like(i, self.S.gs)); sr = torch.where(~any_ & (m == sc.PATH), torch.full_like(sr, sc.MOOD), sr); m[~hit] = 0; sr[~hit] = 0
            up = torch.tensor([0., 0., 1.], device=DEV); flat = (~any_) | (((hi[k, a] - z).abs() < self.res * .6) & ~self.solid(p + up * self.res)); N = F.normalize(F.pad(self.facing(p, q, i, j, any_ & ~flat), (0, 1)) + 1e-5 * -q, dim=-1); lf = (m == sc.LEAF) | (m == sc.VINE); N = torch.where(flat[:, None], up, N); c = (hi[k, a] + lo[k, a]) / 2; N = torch.where(lf[:, None], F.normalize(N * .8 + up * ((z - c) / (hi[k, a] - c + .05))[:, None].clamp(-1, 1), dim=-1), N); N = torch.where(((N * q).sum(-1) > 0)[:, None] & ~flat[:, None], -N, N)
            
            if E is not None:          # פגיעה בשטח שמחוץ לסצנה: חומר, מקור ושיפוע מהמפה
                gi = lambda a, b: self.g[(i + a).clamp(0, self.g.shape[0] - 1), (j + b).clamp(0, self.g.shape[1] - 1)]; w8 = 16 * self.res; N = torch.where((~any_)[:, None], F.normalize(torch.stack([-(gi(0, 8) - gi(0, -8)) / w8, -(gi(8, 0) - gi(-8, 0)) / w8, torch.ones_like(z)], -1), dim=-1), N)
                _, fm, fc = self.land(p); ex, ey = torch.zeros_like(p), torch.zeros_like(p); ex[:, 0] = fc; ey[:, 1] = fc; w = lambda v: self.land(v, False)[0].clamp(min=-4e4); gx, gy = (w(p + ex) - w(p - ex)) / (2 * fc), (w(p + ey) - w(p - ey)) / (2 * fc); fn = F.normalize(torch.stack([-gx.clamp(-3, 3), -gy.clamp(-3, 3), torch.ones_like(gx)], -1), dim=-1); steep = out_ & (fm == sc.WALL) & (gx * gx + gy * gy > 1); fn = torch.where(steep[:, None], F.normalize(torch.stack([-gx, -gy, torch.zeros_like(gx)], -1) + 1e-6, dim=-1), fn); m = torch.where(out_, fm, m); sr = torch.where(out_, torch.where((fm == sc.GROUND) | (fm == sc.GRASS), torch.full_like(m, sc.MAP), torch.full_like(m, sc.MOOD)), sr); N = torch.where(out_[:, None], fn, N); flat = torch.where(out_, ~steep, flat)          # קיר של בית רחוק (city.py) הוא קיר, עם נדבכים
            # off: קיר שעומד בזווית לרשת בנוי ממדרגות של תא (רבע מטר). קרן הצל יוצאת מלפניהן, אחרת כל מדרגה מטילה פס כהה, והצייר הופך את הפסים לעמודים
            # nook: פתח נמוך בתוך קיר (חלון חריץ): התחתית, וגם הצדדים (הנקודה שלפני הפגיעה נמצאת בין קיר שמתחתיה לקיר שמעליה). כהה, אחרת השמש הופכת את החלון למשולש או לכתם בהיר
            bow = any_ & (m == sc.ROOF) & self.curve[i, j] & (hi[k, a] - z < 2.2 * self.res); flat = flat | bow; tl = (m == sc.TILE) | bow; hx = self.crown[i, (j + 2).clamp(max=self.g.shape[1] - 1)] - self.crown[i, (j - 2).clamp(min=0)]; hy = self.crown[(i + 2).clamp(max=self.g.shape[0] - 1), j] - self.crown[(i - 2).clamp(min=0), j]; N = torch.where((tl & flat & ~out_)[:, None], F.normalize(torch.stack([-hx.clamp(-.5, .5), -hy.clamp(-.5, .5), torch.full_like(hx, 4 * self.res)], -1), dim=-1), N); off = torch.where(any_ & ~flat & ((m == sc.WALL) | (m == sc.RUBBLE) | (m == sc.LINTEL)), .3, .06); P = p + N * off[:, None] + s * .02; sh = torch.isinf(self.march(P, s.expand(len(q), 3), 60., False)).float(); ao = (1 - (self.around(p) - z).clamp(0, 3) / 5.); ao = ao if self.lane is None else torch.where(self.lane[i, j], ao * .3 + .7, ao); ao, sh = (ao, sh) if E is None else (torch.where(out_, torch.ones_like(ao), ao), torch.where(out_, self.shade(p, s), sh)); nook = any_ & flat & ((lo > z + .05) & (lo < z + 1.2) & (self.mat[:, i, j] > 0)).any(0) | any_ & self.slit(p - q * step); shade = self.tex(p, N, m, flat) * torch.where(nook, .28, 1.); shade = shade if E is None else torch.where(out_ & (m == sc.LEAF), shade * self.shady(p), shade); clay = any_ & flat & (m == sc.TILE) & ~out_
            if clay.any(): N[clay], v = self.shingles(p[clay], N[clay], i[clay], j[clay]); shade[clay] = shade[clay] * v
            al = torch.where((bow & ~out_)[:, None], dome().to(DEV), COL.to(DEV)[m]) * shade[:, None]; lam = (N * s).sum(-1).clamp(min=0) * sh; L = lam[:, None] * torch.tensor([1.0, .93, .80], device=DEV) * .95 + (ao * (.36 + .1 * N[:, 2]))[:, None] * torch.tensor([.86, .95, 1.1], device=DEV); C = (al * L).clamp(0, 1) ** .92; hz = (1 - torch.exp(-(T - self.clear).clamp(0, 3000) / 1400) if E is None else 1 - torch.exp(-T.clamp(max=20000) / 9000))[:, None]; sky = torch.tensor([.80, .86, .91], device=DEV); C = torch.where(hit[:, None], C * (1 - hz) + sky * hz, sky - .12 * q[:, 2:].clamp(0, 1)); sh_ = torch.zeros_like(sr) if self.share is None else torch.where(sr == sc.MODEL, self.share[i, j].long(), torch.zeros_like(sr)); O.append([x.float() for x in (C, T * (q @ f), N, m, sr, sh_, sh)])
        C, Z, N, m, sr, sh_, sh = (torch.cat(x) for x in zip(*O)); C = F.avg_pool2d(C.reshape(Ht, Wd, 3).permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0); g = lambda x: x.reshape(Ht, Wd, *x.shape[1:])[ss // 2::ss, ss // 2::ss].cpu().numpy(); return dict(rgb=(C.cpu().numpy() * 255).astype(np.uint8), depth=g(Z), normal=g(N), mat=g(m).astype(np.uint8), src=g(sr).astype(np.uint8), share=g(sh_).astype(np.uint8), lit=g(sh) > .5)          # lit: השמש מגיעה לשם
    def around(self, p):
        """הגובה הממוצע סביב הנקודה, רציף. דגימה של התא הקרוב נתנה פסי צל ברוחב חצי מטר על רצפת החצר."""
        n = torch.tensor([self.blur.shape[-1], self.blur.shape[-2]], device=DEV) * self.bs * self.res; return F.grid_sample(self.blur, (p[:, :2] / n * 2 - 1)[None, None], align_corners=False, padding_mode='border')[0, 0, 0]
    def slit(self, p):
        """האם הנקודה בתוך חלון חריץ: קיר עד 1.2 מ' מתחתיה, וקיר עד 1.2 מ' מעליה. בדלת אין קיר מתחת."""
        i, j = self.idx(p); z = p[:, 2]; lo, hi, m = self.lo[:, i, j], self.hi[:, i, j], self.mat[:, i, j]; w = (m == sc.WALL) | (m == sc.LINTEL) | (m == sc.RUBBLE); a = torch.where(w & (lo > z), lo, torch.full_like(lo, 1e4)).amin(0); b = torch.where(w & (hi <= z + .05), hi, torch.full_like(hi, -1e4)).amax(0); return a - b < 1.3
    def facing(self, p, d, i, j, on, k=9):
        """לאן פונה הקיר בכל נקודה (on), לפי מה שעומד סביבה בגובה שלה. כך גם קיר מעל גג נמוך, או מתחת לגג של אכסדרה, יודע לאן הוא פונה. d: כיוון הקרן, וממנו יודעים דרך איזה צד של התא היא נכנסה."""
        N = torch.zeros(len(i), 2, device=DEV); l = ((p[:, 2] - self.g[i, j]) / .25).round().clamp(min=1).long(); t = [torch.where(d[:, k] > 0, f, 1 - f) / d[:, k].abs().clamp(min=1e-6) for k, f in ((0, p[:, 0] / self.res - j), (1, p[:, 1] / self.res - i))]; way = torch.where(t[0] < t[1], (d[:, 0] < 0).long(), 2 + (d[:, 1] < 0).long())
        for v in torch.unique((l * 4 + way)[on]).tolist():
            s = on & (l * 4 + way == v); a, b = i[s], j[s]; y, x = max(0, int(a.min()) - 2 * k), max(0, int(b.min()) - 2 * k); c = np.s_[y:int(a.max()) + 2 * k + 1, x:int(b.max()) + 2 * k + 1]; N[s] = ways(self.under[c] - self.g[c], self.crown[c] - self.g[c], v // 4 * .25, a - y, b - x, v % 4, k)
        return N
    def inside(self, p): return (p[..., 0] >= 0) & (p[..., 1] >= 0) & (p[..., 0] < self.g.shape[1] * self.res) & (p[..., 1] < self.g.shape[0] * self.res)
    def shade(self, p, s):
        """צל קצר של עצים על השטח שמחוץ לסצנה."""
        d = torch.zeros(len(p), dtype=torch.bool, device=DEV)
        for k in range(1, 13): q = p + s * (k * 1.); d |= q[:, 2] < self.land(q)[0] - .15
        return (~d).float()
    def shingles(self, p, N, i, j):
        """רעפי חרס: שורות חופפות, כל חצי מטר במורד הגג, וטורים של רעפים מעוגלים, כל 0.4 מ'. בגג עופרת: לוחות חלקים ברוחב 0.8 מ', ותפר בולט ביניהם. מחזיר את הנורמל המוטה ואת הבהירות.
        הטורים רק בגג ישר. בגג המעוגל של אפסיס הם היו מתכנסים, ולכן יש בו רק שורות, לפי הגובה."""
        n, w = self.g.shape; c = lambda a, b: self.crown[a.clamp(0, n - 1), b.clamp(0, w - 1)]; rake = lambda i, j: F.normalize(torch.stack([c(i, j - 2) - c(i, j + 2), c(i - 2, j) - c(i + 2, j)], -1), dim=-1); g = rake(i, j); a = torch.atan2(g[:, 1], g[:, 0]); a = (a * 180 / np.pi * 4).round() / 4 * np.pi / 180; d = torch.stack([a.cos(), a.sin()], -1); at = lambda k: (g * rake(i + (d[:, 0] * k).round().long(), j - (d[:, 1] * k).round().long())).sum(-1) > .9995; l, q = at(-4), at(4)
        even = l & q | l & at(-8) | q & at(8)          # לרוחב הגג, בשתי נקודות: בגג ישר השיפוע פונה לאותו כיוון
        z = F.grid_sample(F.avg_pool2d(self.crown[None, None], 7, 1, 3), (p[:, :2] / torch.tensor([w, n], device=DEV) / self.res * 2 - 1)[None, None], align_corners=False, padding_mode='border')[0, 0, 0]; row = torch.where(even, (p[:, :2] * d).sum(-1) / N[:, 2].clamp(min=.4) / .5, -z / .21); col = (p[:, 1] * d[:, 0] - p[:, 0] * d[:, 1]) / .4
        if LEAD[0]: f = torch.frac(col / 2).remainder(1); h = torch.frac(torch.sin(torch.floor(col / 2) * 127.1 + torch.floor(row / 4) * 311.7) * 43758.5453).abs(); side = torch.stack([-d[:, 1], d[:, 0], torch.zeros_like(a)], -1); tilt = torch.where(even & (f < .14), torch.where(f < .07, .7, -.7), 0.); return F.normalize(N + side * tilt[:, None], dim=-1), torch.where(even, .94 + .12 * h, torch.ones_like(h))
        h = torch.frac(torch.sin(torch.floor(col) * 127.1 + torch.floor(row) * 311.7) * 43758.5453).abs(); lip = (torch.frac(row).remainder(1) < .16).float(); tilt = torch.where(even, .45 * torch.sin(2 * np.pi * col), torch.zeros_like(col)); side = torch.stack([-d[:, 1], d[:, 0], torch.zeros_like(a)], -1); return F.normalize(N + side * tilt[:, None], dim=-1), torch.where(even, .9 + .2 * h, torch.ones_like(h)) - .18 * lip
    def tex(self, p, N, m, flat):
        """נדבכי אבן בקירות (0.32 מ' גובה, 0.55 מ' אורך) וכתמי גוון בקרקע ובגג.
        האבנים נמדדות לאורך הציר שהקיר קרוב אליו, ולא לאורך הקיר עצמו: הסצנה רחבה, ולכן סטייה של מעלה בכיוון הקיר הזיזה את האבנים ביותר ממטר, והנדבך נשבר.
        משקוף הוא אבן אחת, בלי מישקים.
        על הדופן הצרה של מדרגת רשת אין מישק אנכי: כל הדופן באותו מקום לאורך הציר, ומישק שנפל עליה צבע את כולה."""
        h = lambda a, b: torch.frac(torch.sin(a * 127.1 + b * 311.7) * 43758.5453).abs()
        def soft(x, y):                                                    # רעש חלק: משבצות חדות הפכו בציור לאבני ריצוף
            a, b = torch.floor(x), torch.floor(y); f, g = x - a, y - b; f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g); return (h(a, b) * (1 - f) + h(a + 1, b) * f) * (1 - g) + (h(a, b + 1) * (1 - f) + h(a + 1, b + 1) * f) * g
        u = torch.where(N[:, 1].abs() > N[:, 0].abs(), p[:, 0], p[:, 1]); r = torch.floor(p[:, 2] / .32); c = u / .55 + .5 * (r % 2); k = torch.floor(c); joint = ((torch.frac(p[:, 2] / .32) < .09) | (torch.frac(c).abs() < .05) & ((u / self.res - (u / self.res).round()).abs() > .02)).float(); st = .9 + .2 * h(k, r) - .22 * joint; no = .4 * soft(p[:, 0] * 1.5, p[:, 1] * 1.5) + .6 * soft(p[:, 0] * .22, p[:, 1] * .22); w = ((m == sc.WALL) | (m == sc.LINTEL) | (m == sc.RUBBLE)) & ~flat; st = torch.where(m == sc.WALL, .96 + (st - .96) * ROUGH[0], torch.where(m == sc.LINTEL, 1.02, st)); land = (m == sc.GROUND) | (m == sc.GRASS) | (m == sc.PATH); no = torch.where(land, no + 1.1 * (soft(p[:, 0] * .06 + 7, p[:, 1] * .06) - .5), no); fine = soft(p[:, 0] * 4.3 + 3, p[:, 1] * 4.3) + .7 * soft(p[:, 0] * 9.7, p[:, 1] * 9.7 + 5) - .85; no = torch.where(land | (m == sc.ROOF) | (m == sc.EARTH), no + .8 * fine, no); return torch.where(w, st, .93 + .12 * no)

def project(P, eye, look, fov, size):
    """נקודות (n, 3) -> (x, y בפיקסלים, עומק לאורך ציר המבט, כמו depth של shoot). ההפך של shoot."""
    P, e = np.asarray(P, float).reshape(-1, 3), np.asarray(eye, float); f = np.asarray(look, float) - e; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f); q = P - e; z = q @ f; t = np.tan(np.radians(fov / 2)); return np.c_[(q @ -r / z / t / 2 + .5) * size[0], (.5 - q @ u / z / t * size[0] / size[1] / 2) * size[1], z]
def orbit(c, dist, az, el): a, b = np.radians(az), np.radians(el); return [c[0] + dist * np.cos(b) * np.sin(a), c[1] - dist * np.cos(b) * np.cos(a), c[2] + dist * np.sin(b)]
def depth_image(Z):
    """עומק בנוסח MiDaS: הפוך (קרוב = בהיר), מנורמל לאחוזונים 2-98."""
    h = np.isfinite(Z); v = np.where(h, 1 / np.maximum(Z, .1), 0); a, b = np.percentile(v[h], [1, 99.5]); return Image.fromarray((np.clip((v - a) / (b - a), 0, 1) * 255).astype(np.uint8)).convert('RGB')
SRC = np.array([[225, 230, 235], [40, 90, 170], [235, 130, 30], [235, 215, 150], [205, 215, 200], [60, 150, 110], [178, 160, 205]], np.uint8)
def source_image(o):
    """צבע לפי מקור, מוכפל בהצללה: כחול נחפר, כתום המודל השלים (כהה יותר ככל שיותר הצעות מסכימות), צהוב כלל, אפור-ירוק אווירה, ירוק כתוב בדו"ח, סגול נמדד במפת גבהים."""
    g = o['rgb'].mean(-1, keepdims=True) / 255; v = o['share'] if 'share' in o else np.zeros_like(o['src']); c = np.where((v > 0)[..., None], sc.shades(v.astype(float) - 1), SRC[o['src']]); return Image.fromarray((c * np.clip(.45 + .75 * g, 0, 1)).astype(np.uint8))

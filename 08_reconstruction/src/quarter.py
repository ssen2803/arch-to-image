"""שכונה שלמה: שער המזרח של אום אל-ג'ימאל (examples/east_gate). הדגמה של אתר עם כמה מבנים, שלכל אחד מהם תיעוד
בדרגה אחרת.

המקומות וקווי המתאר הועתקו ביד מהמפה של 1905, והקירות של ארבעה מבנים באים מהתוכניות המפורטות (Butler 1913, נחלת הכלל).
  כחול: קיר שנמדד בתוכנית מפורטת.   סגול: ידוע רק קו המתאר, מהמפה.   כתום: חדרים וחצרות שהמודל הציע בתוך קו המתאר.
  ירוק: גובה, גג או מגדל לפי החתכים והטקסט של הספר.   צבע חול: כלל (גובה, גג, פתחים).

  python src/quarter.py inside              הצעות המודל לבתים שידוע רק קו המתאר שלהם -> out/quarter/inside.npz
  python src/quarter.py view [az el name]   סצנה ותמונה, צבועה גם לפי מקור
  python src/quarter.py paint [az el name zoom]  אותו מבט מצויר (כרטיס מסך פנוי, כ-20 דקות)
"""

import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import scene as sc, straight as st

E, O = R / "examples/east_gate", R / "out/quarter"
M = json.loads((E / "map.json").read_text(encoding="utf-8"))
PX = M["scale"]
RES = 0.125
X0, Y0, X1, Y1 = 520, 1090, 1310, 2130  # החלון של הסצנה, בפיקסלים של המפה
SHAPE = int((Y1 - Y0) * PX / 0.25), int((X1 - X0) * PX / 0.25)  # אותו חלון בתאים של 0.25 מ'
OUTLINES = ("house14", "house15", "house16", "west", "north", "convent")
CHURCHES = ("masechos", "southeast")
at = lambda P: (np.array(P, float) - (X0, Y0)) * PX  # מפה -> מטרים בסצנה
ring = lambda m, n=3: m & ~ni.binary_erosion(m, iterations=n)
solid = lambda m, r=9: ni.binary_fill_holes(ni.binary_closing(np.pad(m, 20), np.ones((r, r))))[20:-20, 20:-20]


# ---------------------------------------------------------------- מפה, תוכניות וסיבוב
def draw(P, shape, wide=0, k=4):
    """מצולע, או קו בעובי wide, בתאים -> מסכה."""
    im = Image.new("L", (shape[1] * k, shape[0] * k))
    d = ImageDraw.Draw(im)
    q = [tuple(p) for p in np.asarray(P, float) * k]
    if wide:
        d.line(q, fill=255, width=int(round(wide * k)), joint="curve")
        r = wide * k / 2
        for x, y in q:
            d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    else:
        d.polygon(q, fill=255)
    return np.asarray(im.resize(shape[::-1], Image.BOX)) > 127


def polygon(P, wide=0):
    return draw(at(P) / 0.25, SHAPE, wide / 0.25)


def local(c, turn, shape, grid=0.25, size=SHAPE):
    """לכל תא של הסצנה: (שורה, עמודה) בתוכנית שמרכזה בנקודה c (מטרים) אחרי סיבוב של turn מעלות נגד השעון."""
    a = np.radians(turn)
    y, x = np.mgrid[: size[0], : size[1]]
    k = grid / 0.25
    dx, dy = (x + 0.5) * k - c[0] / 0.25, (y + 0.5) * k - c[1] / 0.25
    return dx * np.sin(a) + dy * np.cos(a) + shape[0] / 2 - 0.5, dx * np.cos(a) - dy * np.sin(a) + shape[1] / 2 - 0.5


def put(m, c, turn):
    return ni.map_coordinates(ni.gaussian_filter(m.astype(np.float32), 0.35), local(c, turn, m.shape), order=1) > 0.46


def take(m, c, turn, shape):
    """ההפך של put: מה שיש בסצנה, ברשת של התוכנית."""
    a = np.radians(turn)
    v, u = np.mgrid[: shape[0], : shape[1]]
    u, v = u + 0.5 - shape[1] / 2, v + 0.5 - shape[0] / 2
    return (
        ni.map_coordinates(
            m.astype(np.float32),
            [c[1] / 0.25 - u * np.sin(a) + v * np.cos(a) - 0.5, c[0] / 0.25 + u * np.cos(a) + v * np.sin(a) - 0.5],
            order=1,
        )
        > 0.5
    )


def plan(n):
    z = np.load(E / f"{n}.npz")
    return z["standing"], z["restored"]


def place(n):
    p = M["plans"][n]
    return at([p["at"]])[0], p["turn"]


def upright(P):
    """מצולע במפה -> אותו מצולע מיושר לצלע הארוכה שלו: (מסכה, מרכז במטרים, הזווית שמחזירה אותו למקום)."""
    P = at(P)
    d = np.diff(np.vstack([P, P[:1]]), axis=0)
    a = d[np.hypot(*d.T).argmax()]
    t = np.radians((np.degrees(np.arctan2(a[1], a[0])) + 45) % 90 - 45)
    B = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    Q = P @ B
    lo, hi = Q.min(0), Q.max(0)
    shape = tuple(int(np.ceil(v / 0.25)) + 8 for v in (hi - lo)[::-1])
    return draw((Q - (lo + hi) / 2) / 0.25 + np.array(shape[::-1]) / 2, shape), (lo + hi) / 2 @ B.T, -np.degrees(t)


# ---------------------------------------------------------------- מה שהמודל מציע
def fill(m, full, w, free, n):
    """n הצעות לחדרים בתוך קו מתאר ידוע, באותו קוד שרץ ביישום. מבנה שגדול מהרשת של המודל מושלם בריבועים חופפים
    (mosaic.py). הספר ממספר את הבתים לפי חצרות, ולכן נבחרת ההצעה הראשונה שיש בה חצר. מחזיר (קיר, פנים, חצר),
    ובכמה הצעות יש חצר."""
    import from_plan as fp
    from mosaic import Mosaic

    F = np.zeros((22, 8), np.float32)
    block = np.pad(~full & ~w, 40, constant_values=True), 40, 40
    Z = (
        fp.complete(
            Mosaic(m, tile=fp.SIDE), w, free, F, 4, 1, 3, block=block, side=int(np.ceil(max(full.shape) / 16 + 1) * 16)
        )
        if max(full.shape) > 112
        else fp.complete(m, w, free, F, int(n), 1, 3, block=block)
    )
    box = np.s_[fp.PAD : fp.PAD + w.shape[0], fp.PAD : fp.PAD + w.shape[1]]
    mine = lambda a, s: fp.local(a, s, w.shape)[box] & full
    court = lambda z: mine(z[1][2], z[3]).sum() / 16  # רק מה שבתוך קו המתאר
    _, p, _, s = next((z for z in Z if court(z) > 20), max(Z, key=court))
    return [mine(a, s) for a in p], (sum(court(z) > 20 for z in Z), len(Z))


def inside(n=24, only=None):
    """המודל מציע קירות פנימיים וחצרות לכל בית שידוע רק קו המתאר שלו. הרשת: זו שהחדרים שלה הכי דומים לבתים
    אמיתיים כשידוע רק קו המתאר (ring_test.py). only: רק מבנה אחד, והשאר נשארים כפי שנשמרו."""
    import from_plan as fp, from_report as fr, mean_start

    c = R / "results/quarter/rings.json"
    if c.exists():
        name, side = json.loads(c.read_text(encoding="utf-8"))["choice"].rsplit(":", 1)
        fp.SIDE = int(side)
        m = mean_start.load(name, fp.SIDE)
    else:
        m = fr.completer()
    f = O / "inside.npz"
    o = dict(np.load(f)) if only else {}
    O.mkdir(parents=True, exist_ok=True)
    for k in only.split(",") if only else OUTLINES:
        t = time.time()
        full, c, turn = upright(M["outline"][k])
        w, free = ring(full), np.zeros_like(full)
        if k == "convent":
            C = [take(put(solid(np.logical_or(*plan(q))), *place(q)), c, turn, full.shape) for q in CHURCHES]
            w = w | np.any([ring(q) for q in C], 0)
            free = (np.any(C, 0) | take(polygon(M["court"][k]["poly"]), c, turn, full.shape)) & ~w
        q, have = fill(m, full, w, free, n)
        o[k], o[k + "_at"] = np.stack([q[0] | w & full, q[1], q[2], ring(full)]), np.array([*(c / PX + (X0, Y0)), turn])
        print(
            k,
            [round(v * 0.25, 1) for v in full.shape[::-1]],
            "m, court",
            q[2].sum() / 16,
            "m2, with a court",
            *have,
            f"{time.time() - t:.0f}s",
            flush=True,
        )
        np.savez_compressed(f, **o)


# ---------------------------------------------------------------- הסצנה
class Town:
    """הסצנה, ומה שצריך כדי להוסיף לה מבנה: מסכות של כל הסצנה ברשת של 0.25 מ'."""

    def __init__(self, seed=0):
        import period

        self.S = sc.Scene((X1 - X0) * PX, (Y1 - Y0) * PX, RES, 8)
        self.s = period.sheets()["byzantine_hauran"]
        self.info = {}
        self.rng = np.random.default_rng(seed)
        self.f = int(round(0.25 / RES))

    def fine(self, m):
        q = sc.up(m, self.f)
        return np.pad(q, [(0, max(0, n - k)) for n, k in zip(self.S.n, q.shape)])[: self.S.n[0], : self.S.n[1]]

    def free(self):
        return ~(self.S.mat > 0).any(0)

    def stamp(self, o, c, turn):
        self.S.stamp(o, c, turn, self.free())

    def house(self, o, n, w, full, court=None, known=None, high=1, upper=0, src=None, **k):
        """בית בתוך סצנה ישרה o של אותו מבנה. src: המקור של הגובה ושל הגג, כשהם לא כלל."""
        y, x = np.where(w | full)
        y0, x0 = max(0, y.min() - 2), max(0, x.min() - 2)
        b = np.s_[y0 : y.max() + 3, x0 : x.max() + 3]
        old = o.src.copy()
        self.info[n] = sc.house(
            o,
            w[b],
            (full if court is None else full | court)[b],
            x0 * 0.25,
            y0 * 0.25,
            known=None if known is None else known[b],
            high=high,
            upper=upper[b] if isinstance(upper, np.ndarray) else upper,
            seed=len(self.info),
            roof=self.s["roof"],
            yard=None if court is None else court[b],
            corbel=True,
            crisp=True,
            **k,
        )
        if src:
            o.src[(o.src == sc.RULE) & (old == 0)] = src

    def church(self, n):
        """כנסייה לפי התוכנית, החתך והחזית של Butler. הגג: לוחות אבן שטוחים, או גג עץ דו-שיפועי."""
        S, h = self.S, M["heights"][n]
        a, b = plan(n)
        m = solid(a | b)
        row, col = local(*place(n), m.shape, RES, S.n)
        g = lambda q: ni.map_coordinates(ni.gaussian_filter(q.astype(np.float32), 0.6), [row, col], order=1) > 0.5
        w, full = g(a | b), g(m)
        porch = full & (row >= h["front"])
        body = full & ~porch
        edge = body & (ni.distance_transform_edt(np.pad(body, 1))[1:-1, 1:-1] * RES < 0.85)
        T = sc.TEXT
        put_ = lambda q, lo, hi, mat, src=T: S.add(q, lo, hi, mat, src)
        mid = np.where(m[h["front"] - 6])[0]
        mid = (mid.min() + mid.max()) / 2
        off = np.abs(col - mid) * 0.25
        put_(w, 0.0, 0.6, sc.WALL, sc.EXC)
        put_(porch & w, 0.6, h["porch"] - 0.35, sc.WALL)
        put_(porch, h["porch"] - 0.35, h["porch"], sc.ROOF)
        if "roof" in h:
            put_(body & w & ~edge, 0.6, h["roof"] - 0.3, sc.WALL)
            put_(body & ~edge, h["roof"] - 0.3, h["roof"], sc.ROOF)
            wall = edge
            top = h["top"]
        else:
            nave = body & (row >= h["chord"])
            apse = body & ~nave
            top = h["eaves"]
            half = off[nave].max()
            rise = (h["ridge"] - top) * (1 - off / half).clip(0)
            end = nave & ((row < h["chord"] + 3) | (row > h["front"] - 3))
            wall = edge & nave
            put_(body & w & ~edge, 0.6, top, sc.WALL)
            put_(nave, top, top + rise, np.where(end, sc.WALL, sc.TILE).astype(np.uint8))
            put_(nave, top + rise, top + rise + 0.18, sc.TILE)
            d = np.hypot(row - h["chord"], col - mid) * 0.25
            r = np.quantile(d[apse], 0.98)
            put_(apse & edge, 0.6, h["apse"] - 0.6, sc.WALL)
            put_(apse, h["apse"] - 0.6, h["apse"] - 0.6 + 2.0 * (1 - (d / r) ** 2).clip(0.04), sc.ROOF)
        put_(wall & w, 0.6, top, sc.WALL)
        put_(wall & ~w, 2.6, top, sc.WALL)
        sc.slits(S, wall & w, body, np.zeros_like(body), (0, 0), top - 0.8, self.rng)
        self.info[n] = dict(peak=h.get("ridge", top), front=[float(v) for v in self.point(n, h["front"] + 14, mid)])

    def point(self, n, row, col):
        c, t = place(n)
        a = np.radians(t)
        H, W = plan(n)[0].shape
        u, v = (col + 0.5 - W / 2) * 0.25, (row + 0.5 - H / 2) * 0.25
        return c[0] + u * np.cos(a) + v * np.sin(a), c[1] - u * np.sin(a) + v * np.cos(a)


def some(w, full, share, r):
    """חלק מהחדרים, לקומה עליונה. אילו: הגרלה בין החדרים שקירות מקיפים אותם, כי הספר אומר רק שברוב הגושים יש
    יותר מקומה אחת (עמ' 195)."""
    L = sc.rooms(w, full)
    i = [j for j in np.unique(L) if j]
    i = [j for j in i if sc.carries(L == j, w)] or i
    return np.isin(L, r.permutation(i)[: round(share * len(i))]) if i else np.zeros_like(w)


PAD = 6  # שוליים סביב כל מבנה בסצנה הישרה שלו, בתאים של 0.25 מ'


def block(shape):
    return sc.Scene((shape[1] + 2 * PAD) * 0.25, (shape[0] + 2 * PAD) * 0.25, RES, 8)


def drawn(T, n, wings, more=None):
    """מבנה שיש לו תוכנית מפורטת, אגף אחרי אגף. wings: {שם: (תחום בשורות ועמודות, תחום החצר, אפשרויות)}. מה
    ש-Butler השלים בשרטוט מסומן "כתוב בספר", ולא כהצעה של המודל."""
    a, b = (np.pad(m, PAD) for m in plan(n))
    o = block(plan(n)[0].shape)
    full = st.area(a | b)
    cut = lambda q: np.s_[q[0] + PAD : q[1] + PAD, q[2] + PAD : q[3] + PAD]
    for name, (q, court, k) in wings.items():
        m, yard, w, f = np.zeros_like(full), None, a | b, full.copy()
        m[cut(q)] = True
        if "shut" in k:
            w[cut(k["shut"])] = True
            f |= ni.binary_erosion(m, iterations=1)  # קיר שסוגר אגף שנקטע בקצה השרטוט
        if court:
            yard = np.zeros_like(full)
            yard[cut(court)] = True
            yard &= full
        own = st.area(w & m) & f & m
        f = own | ni.binary_opening(
            f & m & ~own, np.ones((7, 7))
        )  # רצועה דקה שמחוץ לקיר היא מה שנשאר מהחיתוך, ולא חלק מהאגף
        T.house(
            o,
            name,
            w & m,
            f & m,
            yard,
            a & m,
            stairs=bool(court),
            **{"high": 2, **{i: v for i, v in k.items() if i != "shut"}},
        )
    o.src[o.src == sc.MODEL] = sc.TEXT
    more and more(o)
    T.stamp(o, *place(n))


def tower(T, o):
    """המגדל של בית XVII, לפי הטקסט."""
    q = np.zeros([n // T.f for n in o.n], bool)
    q[117 + PAD : 138 + PAD, PAD : 19 + PAD] = True
    t = np.kron(q, np.ones((T.f, T.f), bool))
    low, h = T.info["house17"]["top"], M["heights"]["house17"]["tower"]
    e = t & ~ni.binary_erosion(t, iterations=5)
    o.add(t & ~e, low, h - 0.3, sc.WALL, sc.TEXT)
    o.add(e, low, h + 0.5, sc.WALL, sc.TEXT)
    o.add(t & ~e, h - 0.3, h, sc.ROOF, sc.TEXT)
    [sc.slits(o, e, t, np.zeros_like(t), (0, 0), v, T.rng) for v in np.arange(low + 2.9, h, 3.0)]


def build(seed=0, life=True):
    """קודם המבנים שיש להם תוכנית מפורטת, אחריהם מה שהמודל השלים, ולבסוף החומה, השער, הגדרות והסביבה."""
    T = Town(seed)
    S = T.S
    z = np.load(O / "inside.npz")
    for n in CHURCHES:
        T.church(n)
    top = lambda n: dict(upper=np.ones([v + 2 * PAD for v in plan(n)[0].shape], bool), src=sc.TEXT)
    drawn(
        T,
        "house17_18",
        dict(
            house18_east=((0, 34, 80, 203), None, top("house17_18")),
            house18=((28, 153, 66, 203), (34, 105, 74, 172), {}),
            house17=((28, 153, 0, 71), (101, 146, 20, 66), {}),
        ),
        lambda o: tower(T, o),
    )
    drawn(
        T,
        "house19",
        dict(
            house19=((0, 34, 0, 54), None, top("house19")),
            house19_room=((30, 51, 0, 18), None, dict(src=sc.TEXT)),
            house19_south=((0, 18, 50, 93), None, dict(high=1, shut=(0, 18, 90, 93))),
        ),
    )
    for n in OUTLINES:
        w, q, c, k = (np.pad(m, PAD) for m in z[n])
        at_, turn = at([z[n + "_at"][:2]])[0], z[n + "_at"][2]
        o = block(z[n].shape[1:])
        if n == "convent":
            big = np.any(
                [take(put(solid(np.logical_or(*plan(v))), *place(v)), at_, turn, w.shape) for v in CHURCHES], 0
            )
            keep = ~ni.binary_erosion(big, iterations=2)
            c |= take(polygon(M["court"][n]["poly"]), at_, turn, w.shape)
            w, q, c, k = (m & keep for m in (w, q, c, k))
        # הקווים מהמפה לא זזים, הקירות שהמודל הציע הופכים לקווים ישרים, ופתחים בהם נסגרים
        w, q, c = st.straight((w, q, c), k, free=np.zeros_like(k))
        T.house(o, n, w, q, c, k, upper=some(w, q, 0.5, T.rng), stairs=n != "convent")
        o.src[o.src == sc.EXC] = sc.MAP
        T.stamp(o, at_, turn)
    # החומה, השער, המגדלים, הגדרות ובור המים
    for q in M["wall"]:
        m = T.fine(polygon(q, 1.2)) & T.free()
        S.add(m, 0.0, 0.6, sc.WALL, sc.MAP)
        S.add(m, 0.6, 3.6, sc.WALL, sc.RULE)
    A, B = at([M["gate"]["a"]])[0], at([M["gate"]["b"]])[0]
    u = (B - A) / np.hypot(*(B - A))
    v = np.array([u[1], -u[0]])
    v = v if v[0] < 0 else -v
    box = lambda c, d, a0, a1, b0, b1: T.fine(
        draw(np.array([c + p * d + q * v for p, q in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]) / 0.25, SHAPE)
    )  # v: פנימה, אל תוך העיר
    for c, d in ((A, -u), (B, u)):
        m = box(c, d, 0, 3.4, -0.8, 3.4)
        f = m & T.free()
        S.add(f, 0.0, 0.6, sc.WALL, sc.MAP)
        S.add(f, 0.6, 7.0, sc.WALL, sc.RULE)
        hi = np.where(S.mat > 0, S.hi, 0).max(0)
        S.add(m & ~f, np.maximum(hi, 0.6), 7.0, sc.WALL, sc.RULE)
    m = box((A + B) / 2, u, -np.hypot(*(B - A)) / 2, np.hypot(*(B - A)) / 2, -0.6, 0.7)
    S.add(m & T.free(), 3.6, 5.8, sc.WALL, sc.RULE)
    for q in M["yards"]:
        m = T.fine(polygon(q, 0.55)) & T.free()
        S.add(m, 0.0, 0.5, sc.RUBBLE, sc.MAP)
        S.add(m, 0.5, 1.3, sc.RUBBLE, sc.RULE)
    c = M["cistern"]
    sc.pool(
        S,
        at(
            [
                (c["at"][0] + c["half"][0] * np.cos(k), c["at"][1] + c["half"][1] * np.sin(k))
                for k in np.linspace(0, 2 * np.pi, 40, endpoint=False)
            ]
        ),
    )
    sc.pool(S, at(M["reservoir"]["poly"]))
    S.foot = dict(foot=(S.mat > 0).any(0) | (S.gm == sc.WATER), yard=S.gm == sc.COURT)
    life and around(T, seed)
    return T  # גם המים: אבנים וצמחים צפו בבריכה, והצייר צייר מהם סירה


def around(T, seed):
    """סביבה: רחובות, אנשים, חלקות מחוץ לחומה, אבנים וצמחייה. הרחוב שלפני הכנסיות כתוב בספר, וכל השאר אווירה.
    בעלי חיים רק מחוץ לחומה: לפי הספר מעט מאוד מהם הוחזקו בתוך העיר (עמ' 195)."""
    import town

    S, r, foot = T.S, np.random.default_rng([seed, 9]), T.S.foot
    k = int(round(1 / RES))
    built = foot["foot"][::k, ::k]
    free = ~ni.binary_dilation(built, iterations=3)
    edge = np.vstack([np.array(q, float) for q in M["wall"]])
    out = draw(at(np.vstack([edge, [[440, 2600], [1700, 2600], [1700, 900], [1284, 900]]])), built.shape)
    inn = ~out
    far = ni.distance_transform_edt(inn)
    land = T.s["land"]
    town.env(
        S,
        r,
        built,
        free & (far == 0),
        out & (ni.distance_transform_edt(out) < 40),
        nplots=9,
        groups=5,
        herds=3,
        fields=free & (ni.distance_transform_edt(out) > 14),
        land=land,
    )
    town.env(
        S,
        r,
        built,
        free & inn,
        inn & ni.binary_dilation(built, iterations=9),
        nplots=0,
        groups=34,
        herds=0,
        land=dict(land, grass=0.0, wild=[40, 0.15]),
    )
    im = Image.new("L", S.n[::-1])
    d = ImageDraw.Draw(im)
    for q in M["streets"]:
        p = at(q)
        p = np.vstack([p[0]] + [np.linspace(a, b, max(2, int(np.hypot(*(b - a))))) for a, b in zip(p, p[1:])])
        p = ni.gaussian_filter1d(p, 4, axis=0, mode="nearest") / RES
        d.line([tuple(v) for v in p], fill=1, width=int(3.2 / RES), joint="curve")
    town.tread(S, r, np.asarray(im).astype(np.float32), ~foot["foot"] & ~foot["yard"])
    town.wear(S, r, foot["foot"], foot["yard"], [], stones=1500, tufts=900)


def camera(az, el, box, size):
    """box: (x0, y0, x1, y1) בפיקסלים של המפה, מה שהמצלמה חייבת לראות."""
    from from_report import frame

    x0, y0, x1, y1 = box or BOX
    return frame(
        [(*p, z) for p in at([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) for z in (0, 8)],
        az=float(az),
        el=float(el),
        size=size,
        margin=0.97,
    )


BOX = 690, 1370, 1000, 2010
SUN = -0.62, 0.45, 0.62


def view(az=235.0, el=38.0, name="view", w=1200, h=800, box=None):
    """סצנה ושתי תמונות: צבע מואר, ואותו מבט צבוע לפי מקור."""
    import figures, render3d

    t = time.time()
    T = build()
    size = int(w), int(h)
    print(
        {k: v.get("peak") for k, v in T.info.items()},
        "K full",
        int((T.S.mat > 0).all(0).sum()),
        f"{time.time() - t:.0f}s",
        flush=True,
    )
    render3d.look_of(T.s)
    q = figures.shot(T.S, *camera(az, el, box, size), 40, size, 1, SUN, T.s["people"][0].get("dress"))
    Image.fromarray(q["rgb"]).save(O / f"{name}.png")
    render3d.source_image(q).save(O / f"{name}_src.png")
    print("done", f"{time.time() - t:.0f}s")


def paint(az=235.0, el=38.0, name="view", zoom=2, box=None, size=(1536, 1024)):
    """אותו מבט מצויר, באותם כלים שהיישום מצייר בהם (paint_period.py). רק כשכרטיס המסך פנוי.
    zoom: התמונה מצוירת בגודל כפול ומוקטנת. מגובה כזה בית הוא כ-100 פיקסלים, ומודל שעובד בתאים של 8 פיקסלים
    מחק את גג הרעפים ואת השביל, והפך קצה של קיר לבקתה."""
    import figures, torch, render3d
    from detail import group, refine
    from fidelity import hold
    from paint_view import LESS, PAINTER, SEED, STRENGTH, Painters, content, tiled, whole
    from writing import Reader

    t = time.time()
    T = build()
    s = T.s
    eye, look = camera(az, el, box, size)
    cam = eye, look, 40
    big = tuple(v * int(zoom) for v in size)
    render3d.look_of(s)
    dress = s["people"][0].get("dress") or figures.DRESS
    save = lambda im, n: im.resize(size, Image.LANCZOS).save(O / f"{name}{n}.png")
    G = render3d.Render(figures.without(T.S))
    G.clear = 0.8 * float(np.linalg.norm(np.subtract(look, eye)))
    bare = whole(G.shoot(*cam, big, 1, SUN))
    q, _ = figures.draw(bare, cam, big, T.S.marks, dress, SUN)
    torch.cuda.empty_cache()
    save(Image.fromarray(q["rgb"]), "")
    save(render3d.source_image(q), "_src")
    print("shot", f"{time.time() - t:.0f}s", flush=True)
    f = content(
        f"an ancient walled town in {s['place']}",
        s["period"],
        ", ".join(v["prompt"] for v in s["buildings"] if v["prompt"]),
        s["people"][0]["prompt"],
        s["stone_word"],
        s["ground_word"],
    )
    p = Painters()
    empty = Image.fromarray(bare["rgb"])
    g = tiled(p.get(PAINTER), empty, bare["depth"], f, STRENGTH, SEED, 1.0, mat=bare["mat"], read=Reader(), less=LESS)
    save(g, "_base")
    print("tiles", f"{time.time() - t:.0f}s", flush=True)
    W = group(T.S.marks, cam, big, q["depth"], s["people"][0]["prompt"], [])
    g = refine(p.get("sd15"), hold(empty, g, bare), G, cam, SUN, W, marks=T.S.marks, dress=dress)
    g.save(O / f"{name}_big.png")
    save(g, "_paint")
    print("painted", len(W), "windows", f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    import speed

    speed.fast()
    a = sys.argv[1:]
    dict(inside=inside, view=view, paint=paint)[a[0]](*a[1:])

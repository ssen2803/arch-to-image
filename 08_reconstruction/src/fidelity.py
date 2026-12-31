"""האם הציור שומר על קווי המבנה ועל הפתחים? קריטריונים: results/fidelity/criteria.md,
results/openings/criteria.md. נקטע וממשיך."""

import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).parent))
import scene as sc

R = Path(__file__).parents[1]
V = R / "out/views"
O = R / "results/fidelity"
VIEWS = ["all", "south", "north", "house"]
SOFT = (sc.LEAF, sc.VINE, sc.TRUNK, sc.CLOTH, sc.WOOD)


def structure(z):
    """קווי המבנה ב-768×512: קפיצת עומק של 4% או שינוי כיוון משטח, רחוק מצמחים ואנשים."""
    d, n, m = z["depth"][::2, ::2], z["normal"][::2, ::2], z["mat"][::2, ::2]
    d = np.where(np.isfinite(d), d, 1e4)
    e = np.zeros(d.shape, bool)
    for ax in (0, 1):
        e |= np.abs(np.diff(d, axis=ax, append=d.take([-1], ax))) > 0.02 * d
        e |= (n * np.roll(n, -1, ax)).sum(-1) < 0.6
    e[-1] = e[:, -1] = False
    soft = ni.binary_dilation(np.isin(m, SOFT), iterations=4)
    return e & ~soft, ~soft


def lines(im, frac=0.06):
    a = np.asarray(im.convert("RGB").resize((768, 512), Image.LANCZOS), float)
    g = [ni.gaussian_gradient_magnitude(a[..., c], 1.0) for c in range(3)]
    g = np.max(g, 0)
    thin = (g >= ni.maximum_filter1d(g, 3, axis=0)) | (g >= ni.maximum_filter1d(g, 3, axis=1))
    q = np.where(thin, g, 0)
    return q >= np.partition(q.ravel(), -int(frac * q.size))[-int(frac * q.size)]


def cover(e, l, r=2):
    return float((ni.distance_transform_edt(~l) <= r)[e].mean())


def score(e, im):
    l = lines(im)
    s = [cover(e, np.roll(l, d, (0, 1))) for d in ((40, 0), (-40, 0), (0, 40), (0, -40))]
    c = cover(e, l)
    return dict(cover=c, chance=float(np.mean(s)), score=c - float(np.mean(s)))


def built(m, least=60):
    """איפה יש בתמונה (768×512) בניין: חומרי המבנה, בלי כתמים קטנים, ושלושה פיקסלים סביבם. צמח נמוך, אבן וגדר
    של שדה אינם קווי מבנה."""
    n, _ = ni.label(np.isin(m[::2, ::2], HOUSE))
    k = np.bincount(n.ravel())
    k[0] = 0
    return ni.binary_dilation(k[n] >= least, iterations=3)


def kept(o, render, painting):
    """כמה מקווי המבנה נשמרו בציור הזה, ביחס לרינדור של אותו מבט: 1 = כולם. None כשאין במבט מספיק קווי מבנה.
    o: התוצאה של Render.shoot ב-1536×1024.
    עד 30.12 נספרו גם צמחים נמוכים על הקרקע. בחווה בגליל זה הוריד את הציון ל-0.71, אף שכל קווי הבית נשארו."""
    e = structure(o)[0] & built(o["mat"])
    base = score(e, render)["score"] if e.any() else 0
    return None if e.sum() < 500 or base < 0.1 else round(float(np.clip(score(e, painting)["score"] / base, 0, 1)), 3)


HOUSE = (sc.WALL, sc.ROOF, sc.EARTH, sc.LINTEL, sc.TILE, sc.COURT, sc.WOOD)
GROWS = (sc.CLOTH, sc.FLEECE, sc.LEAF, sc.VINE, sc.TRUNK)
TAU, FLAT, ROOM = 1.4, 1.08, 0.03
LUMA = (0.299, 0.587, 0.114)


def tone(im):
    return np.asarray(im.convert("RGB"), float) @ LUMA + 4


def local(t, k):
    """הגוון השכיח סביב כל פיקסל, בחלון של k פיקסלים."""
    s = max(2, k // 20)
    return ni.zoom(
        ni.median_filter(t[::s, ::s], size=k // s | 1),
        [n / m for n, m in zip(t.shape, t[::s, ::s].shape)],
        order=1,
        mode="nearest",
    )


def walls(o):
    """איפה המבנה בתמונה, כולל מה שרואים דרך פתח, ובלי גדרות, צמחים, אנשים ובעלי חיים."""
    h = np.isin(o["mat"], HOUSE)
    mood = o["src"] == sc.MOOD if "src" in o else np.zeros_like(h)
    m, near = h & ~mood, np.isin(o["mat"], GROWS) | mood & h
    return ni.binary_closing(np.pad(m, 20), iterations=9)[20:-20, 20:-20] & ~ni.binary_dilation(near, iterations=3)


def blot(p, r, b):
    """כתם כהה בציור, במקום שבתלת-ממד יש קיר חלק: חלון שהומצא. קווים דקים בין אבנים אינם כתם."""
    g = lambda t: ni.gaussian_filter(t, 2.5)
    m = (g(p) < 0.84) & (g(r) > 0.9) & b
    return ni.binary_dilation(m, iterations=5) & b & (g(r) > 0.85)


def stamp(im, holes, ok, like=None, reach=140, pad=5, least=90):
    """מכסה כל כתם ב-holes בחתיכה מאותה תמונה (מערך שברים), שכולה מתוך ok: זו ששוליה הכי דומים לשולי הכתם,
    ושגם like (כיוון הקיר והאור בתלת-ממד) הכי דומה בה. כתם קטן, או כזה שאין לו חתיכה, נשאר."""
    out = im.copy()
    L, _ = ni.label(holes)
    like = np.zeros((*holes.shape, 1)) if like is None else like
    for i, c in enumerate(ni.find_objects(L), 1):
        if (L[c] == i).sum() < least:
            continue
        (y0, x0), (y1, x1) = (max(0, s.start - pad) for s in c), (min(n, s.stop + pad) for s, n in zip(c, holes.shape))
        m = L[y0:y1, x0:x1] == i
        foot = ni.binary_dilation(m, iterations=pad - 1)
        a, b = max(0, y0 - reach), max(0, x0 - reach)
        at = np.argwhere(fftconvolve(~ok[a : y1 + reach, b : x1 + reach] * 1.0, foot[::-1, ::-1] * 1.0, "valid") < 0.5)
        at = at[(at % 2 == 0).all(1)] + (a, b)  # כל המקומות שהחתיכה נכנסת בהם כולה, בקפיצות של שני פיקסלים
        if not len(at):
            continue
        ry, rx = np.nonzero(foot & ~ni.binary_dilation(m))
        fy, fx = (v[:: max(1, len(v) // 160)] for v in np.nonzero(foot))
        e = 0.004 * np.hypot(*(at - (y0, x0)).T)
        for k in range(0, len(at), 512):
            Y, X = at[k : k + 512, :1], at[k : k + 512, 1:]
            e[k : k + 512] += np.abs(im[Y + ry, X + rx] - im[y0 + ry, x0 + rx]).mean((1, 2)) + np.abs(
                like[Y + fy, X + fx] - like[y0 + fy, x0 + fx]
            ).mean((1, 2))
        y, x = at[e.argmin()]
        w = (ni.gaussian_filter(ni.binary_dilation(m, iterations=3) * 1.0, 0.8) * foot)[..., None]
        out[y0:y1, x0:x1] = out[y0:y1, x0:x1] * (1 - w) + im[y : y + m.shape[0], x : x + m.shape[1]] * w
    return out


def invented(p, r, b, o):
    """שלושת הקלטים של stamp: איפה הצייר המציא חלון על קיר חלק, מאיפה אפשר לקחת קיר במקומו, ומה צריך להיות
    דומה. סביב פתח אמיתי לא נוגעים."""
    near, c = local(r, 41), blot(p / local(p, 41), ni.gaussian_filter(r, 0.6) / local(r, 41), b)
    real = ni.binary_dilation(np.abs(np.log(ni.gaussian_filter(r, 1.5) / near)) > 0.2, iterations=3)
    side = b & ~real & (np.abs(o["normal"][..., 2]) < 0.35) & (o["mat"] == sc.WALL)
    m = ni.binary_fill_holes(ni.binary_closing(c, iterations=3)) & side
    n, _ = ni.label(m)
    by = np.unique(n[ni.binary_dilation(real, iterations=2)])
    return (
        m & ~np.isin(n, by[by > 0]),
        side & ~ni.binary_dilation(m, iterations=2),
        np.dstack([o["normal"] * 200, ni.gaussian_filter(r, 4)]),
    )


def hold(render, painting, o):
    """הציור, אחרי שהפתחים של התלת-ממד נכתבו בו מחדש, כמו שהקירות שנמצאו נכתבים מחדש בהשלמה. הניגוד של כל
    נקודה במבנה מול סביבתה נשאר עד פי TAU מהניגוד בתלת-ממד: חלון שנעלם חוזר, וכתם כהה שהומצא מתבהר. חלון
    שהומצא על קיר חלק מכוסה בחתיכה מאותו קיר (stamp), אחרת נשאר ממנו צל. הטקסטורה והצבע נשארים של הציור."""
    r, p, b = tone(render), tone(painting), walls(o)
    g = np.ones(p.shape)
    for k in (121, 41):
        cr, cp = ni.gaussian_filter(r, 0.6) / local(r, k), p * g / local(p * g, k)
        t = np.where(blot(cp, cr, b), FLAT, TAU) if k == 41 else TAU
        g = g * np.where(b, np.clip(cp, cr / t, cr * t) / cp, 1.0)
    g = ni.gaussian_filter(g, 0.5)[..., None]
    q = (
        tint(
            np.asarray(render.convert("RGB"), float) + 4,
            (np.asarray(painting.convert("RGB"), float) * g + 4 * g).clip(4, 259),
            b,
            b & (o["mat"] == sc.WOOD),
        )
        - 4
    )
    return Image.fromarray(stamp(q, *invented(p, r, b, o)).clip(0, 255).round().astype(np.uint8))


def tint(r, q, b, wood, k=41):
    """הגוון בלי הבהירות: ליד פתח כהה מודל הציור משאיר כתם סגלגל. לכן הסטייה של כל נקודה במבנה מהגוון שסביבה
    מוגבלת לזו שבתלת-ממד, ועוד ROOM. דלת עץ (wood) רחבה מהחלון k, וההגבלה ציירה בה אליפסה. לכן היא מקבלת את
    הגוון של התלת-ממד עצמו."""
    h = lambda a: a / (a @ LUMA)[..., None]
    near = lambda a: np.stack([local(a[..., c], k) for c in range(3)], -1)
    u, v = h(q), h(r)
    m = near(u)
    far = ni.maximum_filter(np.abs(v - near(v)), (3, 3, 1)) + ROOM
    w = ni.gaussian_filter(wood.astype(float), 0.7)[..., None]
    return (
        h(np.where((b & ~wood)[..., None], m + np.clip(u - m, -far, far), u) * (1 - w) + v * w) * (q @ LUMA)[..., None]
    )


def spots(t, o, b, low, least=25):
    """כתמים כהים בתוך קיר: [(הכתם, הקיר שסביבו)]. low: כמה כהה ביחס לסביבה."""
    up = np.abs(o["normal"][..., 2]) < 0.35
    w = b & up & np.isin(o["mat"], (sc.WALL, sc.LINTEL))
    out = []
    for k in (121, 41):  # דלת גדולה כהה רק ביחס לסביבה רחבה, ולכן קודם היא
        L, n = ni.label((t < low * local(t, k)) & b)
        for i, c in enumerate(ni.find_objects(L), 1):
            h, v = (q.stop - q.start for q in c)
            a = int((L[c] == i).sum())
            if (
                a < least
                or max(h, v) > 1.6 * k
                or a < 0.35 * h * v
                or any(q.start < 6 or q.stop > m - 6 for q, m in zip(c, t.shape))
            ):
                continue
            c = tuple(slice(q.start - 6, q.stop + 6) for q in c)
            m = L[c] == i
            ring = ni.binary_dilation(m, iterations=5) & ~ni.binary_dilation(m, iterations=1)
            q = ring & w[c]
            if q.sum() >= 0.6 * ring.sum() and not any(
                c[0].start < d[0].stop and d[0].start < c[0].stop and c[1].start < d[1].stop and d[1].start < c[1].stop
                for d, *_ in out
            ):
                out.append((c, m, q))
    return out


def openings(render, painting, o):
    """כמה מהפתחים שרואים בתלת-ממד רואים גם בציור, וכמה נוספו. פתח: כתם כהה בקיר, שמה שרואים דרכו רחוק מהקיר
    ב-12 ס"מ לפחות. נשמר: נשארה לו לפחות חצי מהכהות שלו."""
    r, p, b = tone(render), tone(painting), walls(o)
    d = np.where(np.isfinite(o["depth"]), o["depth"], 1e4)
    c = lambda t, s: float(t[s[0]][s[1]].mean() / t[s[0]][s[2]].mean())
    real = [s for s in spots(r, o, b, 0.62) if np.median(d[s[0]][s[1]]) - np.median(d[s[0]][s[2]]) > 0.12]
    deep = ni.binary_erosion(b & ~ni.binary_dilation(r < 0.7 * local(r, 121), iterations=4), iterations=6)
    new = [
        s
        for s in spots(p, o, b, 0.75)
        if c(r, s) > 0.85 and deep[s[0]][s[1]].all() and (o["mat"][s[0]][s[1]] == sc.WALL).mean() > 0.8
    ]
    return dict(openings=len(real), there=sum(1 - c(p, s) >= 0.5 * (1 - c(r, s)) for s in real), added=len(new))


if __name__ == "__main__":
    from paint import paint, pipe
    from paint_view import PROMPT
    from render3d import depth_image

    p = pipe()
    f = O / "rows.json"
    D = json.loads(f.read_text()) if f.exists() else {}
    (V / "fid").mkdir(exist_ok=True)
    for v in VIEWS:
        z = dict(np.load(V / f"{v}.npz"))
        rgb = Image.open(V / f"{v}_rgb.png").resize((768, 512), Image.LANCZOS)
        dep = depth_image(z["depth"][::2, ::2])
        e, _ = structure(z)
        D[f"{v}/render"] = score(e, rgb)
        for s in range(3):
            for c in ("depth", "init", "text"):
                k = f"{v}/{c}/{s}"
                if k in D:
                    continue
                im = (
                    paint(p, rgb, dep, PROMPT[v], 0.999 if c == "text" else 0.6, s, 1.0 if c == "depth" else 0.0)
                    if c != "text"
                    else paint(p, Image.new("RGB", rgb.size, (128, 128, 128)), dep, PROMPT[v], 1.0, s, 0.0)
                )
                im.save(V / f"fid/{v}_{c}_{s}.png")
                D[k] = score(e, im)
                f.write_text(json.dumps(D, indent=0))
                print(time.strftime("%H:%M:%S"), k, round(D[k]["score"], 3), flush=True)
    m = lambda v, c: float(np.mean([D[f"{v}/{c}/{s}"]["score"] for s in range(3)]))
    T = {v: dict(render=D[f"{v}/render"]["score"], **{c: m(v, c) for c in ("depth", "init", "text")}) for v in VIEWS}
    keep = float(np.mean([t["depth"] / t["render"] for t in T.values()]))
    r = dict(views=T, keep=keep, FA=keep >= 0.7, FB=all(t["depth"] - t["text"] >= 0.2 for t in T.values()))
    (O / "results.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))

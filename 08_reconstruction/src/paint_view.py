"""ציור מבט ב-1536x1024. A: אריחים ישירות מהרינדור. B: ציור כללי ב-768x512 ואז חידוד באריחים, כדי שהסגנון יהיה אחיד."""

import argparse, re, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).parent))
from paint import paint, pipe, room
from fidelity import stamp
from render3d import depth_image
import scene as sc

V = Path(__file__).parents[1] / "out/views"
BASE = "aerial view of an ancient Byzantine village in the Negev desert, limestone houses with flat plastered roofs, parapets, inner courtyards, narrow streets"
PROMPT = dict(
    all=BASE + ", stone basilica churches with gabled roof, two open water reservoirs, vineyards",
    south=BASE + ", stone basilica church with gabled roof beside two open water reservoirs, villagers in tunics",
    north=BASE + ", stone basilica church with gabled roof and atrium, orchard with stone fence, villagers in tunics",
    house=BASE + ", villagers in tunics",
)
# מי מצייר את התמונה כולה, וכמה חופש הוא מקבל. ההכרעה: results/painters/criteria.md. LESS: החופש במקום שאין בו
# מה להוסיף (freedom)
PAINTER, STRENGTH, LESS = "sd15", 0.5, 0.35
# הרעש של 0 מצייר בכל אריח שריד של סימן מים מאתר תמונות, תמיד באותו מקום. ב-1 עד 5 הוא לא מופיע, ולמילים שאסור
# לצייר אין השפעה
SEED = 1


class Painters:
    """שני מודלי הציור, אחד אחד על הכרטיס, כי שניהם יחד לא נכנסים ל-6GB. get('xl') מפנה את מי שטעון. את
    הדמויות מצייר תמיד SD 1.5 (detail.refine)."""

    def __init__(self):
        self.who = self.p = None

    def get(self, who):
        if who != self.who:
            import gc, paint as sd15, paint_xl as xl

            self.p = self.who = None
            gc.collect()
            torch.cuda.empty_cache()
            self.p, self.who = (xl if who == "xl" else sd15).pipe(), who
        return self.p


def tiles(w, h, t=768, o=256):
    f = lambda n: sorted({*range(0, max(1, n - t), t - o), n - t})
    return [(x, y) for y in f(h) for x in f(w)]


def content(
    place,
    period,
    build="flat plastered roofs, parapets",
    people="villagers in long tunics",
    stone="limestone",
    ground="smooth sandy earth",
    view="aerial view",
    kind="houses",
    top="clay tile",
    floor="",
):
    """תיאור לכל אריח: כל מה שנראה בו בסצנה, ורק זה. שיח קטן שלא הוזכר הפך בציור של כנסייה לבקתה, כי מכל
    המילים נשאר "גג רעפים". kind: מה המבנים שבסצנה. top: במה מכוסה הגג המשופע. floor: במה מרוצפים הרחוב
    והכיכר.
    באריח שאין בו בניין כתוב "שטח פתוח" ולא "בית עתיק": המילה בית לבדה הביאה לקרקע ריקה בקתה, אנשים וסלעים.
    כשהתיאור לא נכנס למודל (fits), מוותרים קודם על פרטי הבנייה מהסוף, ואז על הצמחים שאינם הראשון, הגדר, הקרקע
    והצמח הראשון."""
    away = re.sub(r"^an? .+? in ", "open land in ", place)
    town = re.sub(r"^an? .+? in ", "an ancient town in ", place)

    def f(m, fits=lambda t: True):
        s = lambda *k: float(np.isin(m, k).mean())
        o = [("pale clear sky", 0)] if s(sc.AIR) > 0.1 else []
        built = s(sc.WALL, sc.ROOF, sc.LINTEL, sc.EARTH)  # (מילים, מתי מוותרים עליהן: הגבוה קודם, 0 אף פעם)
        if built > 0.06:
            o += [
                (f"{period} {stone} {kind}{' with inner courtyard' if s(sc.COURT) > 0.004 and not floor else ''}", 0),
                *((w, 9 + i if i else 0) for i, w in enumerate(build.split(", "))),
            ]
        elif built > 0.01:
            o.append((f"{period} {stone} {kind}", 0))
        if s(CITY) > 0.04:
            o.append(
                (
                    f"{period} {stone} town houses with flat roofs"
                    if built <= 0.06
                    else "crowded town houses with flat roofs around",
                    0 if built <= 0.06 else 2,
                )
            )
        if s(sc.TILE) > 0.002:
            o.append((f"basilica with gabled {top} roof", 0))
        if floor and s(sc.COURT) > 0.05:
            o.append((floor, 1))
        if s(sc.WATER) > 0.01:
            o.append(("open water reservoir", 0))
        if s(sc.RUBBLE) > 0.004:
            o.append(("low dry stone fence", 7))
        grow = [
            (s(k), w)
            for k, low, w in (
                (sc.VINE, 0.001, "rows of vines"),
                (sc.GRAIN, 0.004, "ripe wheat field"),
                (sc.SOIL, 0.004, "ploughed field"),
                (sc.LEAF, 0.0004, "trees and shrubs"),
            )
            if s(k) > low
        ]
        o += [(w, 8 if i else 3) for i, (_, w) in enumerate(sorted(grow, reverse=True))]
        if s(sc.CLOTH) > 0.00005:
            o.append((people, 0))
        if s(sc.GROUND, sc.GRASS, sc.PATH) > 0.5:
            o.append((ground, 5))
        say = lambda: (
            f"{view} of {place if built > 0.03 else town if s(CITY) > 0.04 else away}, " + ", ".join(w for w, _ in o)
        )
        while not fits(say()) and any(k for _, k in o):
            o.remove(max(o, key=lambda q: q[1]))
        return say()

    return f


CITY = 40  # בית מומצא של העיר שמסביב (city.tagged). הוא לא "כנסייה" ולא "שער", ולכן יש לו מילים משלו
LAND = sc.AIR, sc.GROUND, sc.GRASS, sc.PATH, sc.SOIL, sc.GRAIN, sc.COURT, sc.WATER
OPEN = *LAND, sc.LEAF, sc.TRUNK


def field(mat, big=400):
    """שטח פתוח, עם הצמחים והאבנים הקטנות (עד big פיקסלים) שעליו."""
    n, _ = ni.label(~np.isin(mat, OPEN))
    size = np.bincount(n.ravel())
    size[0] = 0
    return size[n] <= big


def quiet(mat, big=400, near=24, edge=6):
    """איפה אין כמעט מה להוסיף לתמונה: קרקע, שדה, חצר, מים, שמיים וצמחים, גם כשיש עליהם אבנים קטנות (עד big
    פיקסלים), במרחק near פיקסלים מכל דבר אחר. וגם גג שטוח, בלי edge הפיקסלים שליד המעקה.
    בעוצמה מלאה הצייר ריצף שם אבנים, הוסיף חורבות ובקתות, והפך גג כהה לבור עם קשתות."""
    return ~ni.binary_dilation(~field(mat, big), iterations=near) | ni.binary_erosion(
        np.isin(mat, (sc.ROOF, sc.EARTH)), iterations=edge
    )


def freedom(mat, less, k=9, town=None):
    """כמה חזק מותר לצייר בכל פיקסל: less במקומות השקטים, בקירות ובפתחים שבהם (עד 2k פיקסלים), ו-1 (בלי הגבלה)
    בכל השאר: רעפים, גדרות והקרקע שליד הקירות.
    בעוצמה מלאה הצייר הוסיף על קיר חלק קשתות וחלונות מדומים, ומחק חלונות אמיתיים.
    town: איפה יש בתים של העיר המומצאת. לידם אין שום מקום חופשי: בחצרות הקטנות שלהם הצייר הפך עצים לאבנים
    עגולות, והוסיף חורבות."""
    w = np.pad(np.isin(mat, (sc.WALL, sc.LINTEL, sc.WOOD)), 2 * k)
    w = ni.binary_closing(w, iterations=k)[2 * k : -2 * k, 2 * k : -2 * k]
    w = w if town is None else w | ni.binary_dilation(town, iterations=24)
    return np.where(quiet(mat) | (mat != sc.TILE) & w, less, 1.0).astype(np.float32)


def whole(o, big=400, pad=6):
    """צילום של סצנה (Render.shoot) בלי האבנים והצמחים הקטנים (עד big פיקסלים) שקצה התמונה חותך. במקומם באה
    הקרקע שלידם. מחצי אבן הצייר עשה סימן לבן שנראה כמו אות.
    רק אווירה נעלמת, אף פעם לא משהו שנחפר, שכתוב בדו"ח או ששוחזר."""
    land = np.isin(o["mat"], LAND)
    n, _ = ni.label((o["src"] == sc.MOOD) & ~land)
    size = np.bincount(n.ravel())
    size[0] = big + 1
    e = np.unique(np.r_[n[0], n[-1], n[:, 0], n[:, -1]])
    cut = np.isin(n, e[size[e] <= big])
    if not cut.any():
        return o
    if "lit" in o:
        n, _ = ni.label(cut | land & ~o["lit"])
        size = np.bincount(n.ravel())
        e = np.unique(n[cut])
        cut |= np.isin(n, e[size[e] <= 3 * big])  # גם הצל שלהם, אם הוא רק שלהם
    near = ni.binary_dilation(cut, iterations=pad)
    hole = cut | near & land
    at = np.nonzero(hole)
    i = ni.distance_transform_edt(~land | near, return_distances=False, return_indices=True)[(slice(None), *at)]
    q = {k: v.copy() if isinstance(v, np.ndarray) and v.shape[:2] == cut.shape else v for k, v in o.items()}
    for k, v in q.items():
        if v is not o[k]:
            v[at] = o[k][tuple(i)]
    q["rgb"] = (
        stamp(q["rgb"].astype(float), hole, land & ~near & o.get("lit", True), least=1).round().astype(o["rgb"].dtype)
    )
    return q


# גג של בית מומצא שנצבע ברעפים: כמה אדום יותר מהתלת-ממד (Cr), פי כמה מחוספס מגג רגיל של העיר, וכמה פיקסלים
# כאלה באריח
RED, ROWS, SPILL = 3.0, 2.0, 400


def spilled(q, im, roofs, s=4):
    """כמה פיקסלים של גגות העיר המומצאת (roofs) הצייר הפך לרעפים. q: הציור, im: התלת-ממד. המילים "גג רעפים" של
    הכנסייה גלשו לבתים שבאותו אריח."""
    a, b = (np.asarray(x.convert("YCbCr"), np.float32) for x in (q, im))
    m = ni.binary_erosion(roofs, iterations=2) & (b[..., 0] > 70)
    if m.sum() < SPILL:
        return 0
    n = ni.gaussian_filter(m.astype(np.float32), s) + 1e-6
    g = lambda x: ni.gaussian_filter(x * m, s) / n
    d = g((a - b)[..., 2])
    y = a[..., 0]
    e = np.sqrt(np.maximum(g((y - g(y)) ** 2), 0))
    return int((m & (d - np.median(d[m]) > RED) & (e > ROWS * np.median(e[m]))).sum())


# חורבה שהצייר המציא בשדה קיבלה כאן 3.2. שדות בלי המצאה, גם עם הרבה שיחים, קיבלו עד 2.3
# (results/painters/notes.md)
NEW = 2.8


def strange(q, im, land, w=64):
    """כמה קווים חזקים יש בציור (q) בשטח פתוח (land), מעבר למה שיש שם בתלת-ממד (im), בחלון של w פיקסלים שרובו
    שטח פתוח. ככה נראה מבנה שהצייר המציא. קווים של צמחים (ירוק) לא נספרים."""
    if not land.any():
        return 0.0

    def lines(x, plants):
        v = np.asarray(x.convert("RGB"), np.float32)
        g = ni.gaussian_filter(np.asarray(x.convert("L"), np.float32), 1.5)
        e = np.hypot(ni.sobel(g, 0), ni.sobel(g, 1)) / 8
        return ni.uniform_filter(
            e
            if plants
            else np.where(ni.binary_dilation(ni.gaussian_filter(v[..., 1] - v[..., 0], 1) > 2, iterations=3), 0, e),
            w,
        )

    return float(
        np.where(
            ni.uniform_filter(land.astype(np.float32), w) > 0.72,
            lines(q, False) - ni.maximum_filter(lines(im, True), 24),
            0,
        ).max()
    )


def tiled(p, im, Z, prompt, strength, seed, scale, t=None, o=None, mat=None, read=None, less=None, tag=None):
    """prompt: מחרוזת, או פונקציה מהחומרים שבאריח לתיאור. tag: החומרים שהתיאור נכתב לפיהם, כשהם לא mat
    (city.tagged). t, o: גודל האריח והחפיפה, לפי הגודל שהמודל רגיל אליו. read: writing.Reader, שמוצא כתב
    שהצייר המציא ומבקש ציור אחר של האריח."""
    t = t or getattr(p, "tile", 768)
    o = o or (256 if t == 768 else t // 2)
    w, h = im.size
    fits = room(p)
    A = np.zeros((h, w, 3))
    B = np.zeros((h, w, 1))
    r = np.minimum(np.arange(t) + 1, np.arange(t)[::-1] + 1) / o
    r = np.clip(r, 0, 1)
    m = np.minimum.outer(r, r)[..., None] ** 1.5
    level = freedom(mat, less, town=None if tag is None else tag == CITY) if less and mat is not None else None

    def one(at, more=0):
        x, y = at
        c = np.s_[y : y + t, x : x + t]
        r = im.crop((x, y, x + t, y + t))
        a = None if mat is None else mat[c]
        b = a if tag is None else tag[c]
        say = lambda m: prompt(m, fits) if callable(prompt) else prompt
        draw = lambda a, b, far=0: paint(
            p,
            r,
            depth_image(Z[c]),
            say(b),
            strength,
            seed + more + far,
            scale,
            gabled=a is not None and bool((a == sc.TILE).mean() > 0.002),
            **({} if level is None else dict(level=level[c])),
        )
        q = draw(a, b)
        if a is None:
            return q

        def again(q, what, bad, most, part, draw):
            """הציור נבדק, ואם הוא פסול מציירים שוב עם רעש אחר, כי עם אותו רעש חוזרת אותה טעות. מהציור החדש
            נלקח רק החלק שנפסל (part)."""
            best = was = bad(q), q
            for far in (30, 60):
                if best[0] < most:
                    break
                z = draw(far)
                best = min(best, (bad(z), z), key=lambda v: v[0])
            if best is was:
                return q
            k = ni.gaussian_filter(part.astype(np.float32), 3)[..., None]
            print(what, "באריח", at, round(was[0], 1), "->", round(best[0], 1), flush=True)
            return Image.fromarray((np.asarray(q) * (1 - k) + np.asarray(best[1]) * k).round().astype(np.uint8))

        town = b == CITY
        open_ = field(a) & ~np.isin(a, (sc.AIR, sc.COURT, sc.WATER)) & ~ni.binary_dilation(town, iterations=24)
        land = open_ & np.isin(a, (sc.GROUND, sc.GRASS, sc.PATH))
        if (
            town.any() and (a == sc.TILE).any() and " tile" in say(b)
        ):  # המילים "גג רעפים" גלשו לבתי העיר, ולכן הם מצוירים שוב בלעדיהן. לגג עופרת אין מילים כאלה
            flat = lambda m: np.where(m == sc.TILE, sc.ROOF, m)
            q = again(
                q,
                "רעפים על בתי העיר",
                lambda q: spilled(q, r, town & np.isin(a, (sc.ROOF, sc.EARTH))),
                SPILL,
                town,
                lambda far: draw(flat(a), flat(b), far),
            )
        # גם המילים על המבנה גולשות: ליד שער עם קשתות צמחה בשדה חורבה עם קשתות
        bare = np.where(np.isin(b, (sc.WALL, sc.ROOF, sc.LINTEL, sc.EARTH, sc.TILE, sc.COURT, CITY)), sc.GROUND, b)
        return again(q, "מבנה מומצא בשדה", lambda q: strange(q, r, land), NEW, open_, lambda far: draw(bare, bare, far))

    Q = {at: one(at) for at in tiles(w, h, t, o)}
    for (x, y), q in (read.fix(Q, one) if read else Q).items():
        A[y : y + t, x : x + t] += np.asarray(q, float) * m
        B[y : y + t, x : x + t] += m
    return Image.fromarray((A / B).clip(0, 255).astype(np.uint8))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("views", nargs="+")
    a.add_argument("--mode", default="AB")
    a.add_argument("--s1", type=float, default=0.6)
    a.add_argument("--s2", type=float, default=0.4)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--tag", default="")
    a = a.parse_args()
    p = pipe()
    for v in a.views:
        rgb = Image.open(V / f"{v}_rgb.png")
        Z = np.load(V / f"{v}.npz")["depth"]
        t = time.time()
        if "A" in a.mode:
            tiled(
                p,
                rgb,
                Z,
                content("an ancient village in the Negev desert", "Byzantine"),
                0.5,
                a.seed,
                1.0,
                mat=np.load(V / f"{v}.npz")["mat"],
            ).save(V / f"{v}_A{a.tag}.png")
            print(v, "A", round(time.time() - t), "s", flush=True)
            t = time.time()
        if "B" in a.mode:
            g = paint(p, rgb.resize((768, 512), Image.LANCZOS), depth_image(Z[::2, ::2]), PROMPT[v], a.s1, a.seed)
            g.save(V / f"{v}_g{a.tag}.png")
            mix = Image.blend(g.resize(rgb.size, Image.LANCZOS), rgb, 0.25)
            tiled(p, mix, Z, PROMPT[v], a.s2, a.seed, 1.0).save(V / f"{v}_B{a.tag}.png")
            print(v, "B", round(time.time() - t), "s", flush=True)

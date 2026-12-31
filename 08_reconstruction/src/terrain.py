"""פני השטח סביב האתר: המיקום לפי נקודת הציון שבדו"ח, והגבהים ממפת Copernicus DEM (30 מ') ששמורה במחשב.
המפה מודדת את השטח של היום, ולא של התקופה. הצמחים שעליה הם אווירה, לפי גיליון התקופה. NOTICE: מה שתנאי
השימוש במפה מבקשים לכתוב ליד כל מה שנוצר ממנה."""

import json, re
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy import ndimage as ni
import scene as sc
from hebrew import text_of
from turn import spin

DEM = Path(__file__).resolve().parents[2] / "data/external/dem"
NOTICE = (
    "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 "
    "provided under COPERNICUS by the European Union and ESA; all rights reserved. The organisations in charge of the "
    "Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-30."
)
A, F = 6378137.0, 1 / 298.257222101
E2 = F * (2 - F)
LAT0, LON0 = np.radians([31 + 44 / 60 + 3.817 / 3600, 35 + 12 / 60 + 16.261 / 3600])
K0, FE, FN = 1.0000067, 219529.584, 626907.39  # רשת ישראל החדשה, EPSG:2039


def arc(p):
    return A * (
        (1 - E2 / 4 - 3 * E2**2 / 64 - 5 * E2**3 / 256) * p
        - (3 * E2 / 8 + 3 * E2**2 / 32 + 45 * E2**3 / 1024) * np.sin(2 * p)
        + (15 * E2**2 / 256 + 45 * E2**3 / 1024) * np.sin(4 * p)
        - 35 * E2**3 / 3072 * np.sin(6 * p)
    )


def itm(E, N):
    """רשת ישראל החדשה -> קו רוחב וקו אורך (WGS84). מרקטור רוחבי הפוך, ואז הזזת הדאטום של EPSG:1073."""
    m = (arc(LAT0) + (N - FN) / K0) / (A * (1 - E2 / 4 - 3 * E2**2 / 64 - 5 * E2**3 / 256))
    e = (1 - np.sqrt(1 - E2)) / (1 + np.sqrt(1 - E2))
    p = (
        m
        + (1.5 * e - 27 * e**3 / 32) * np.sin(2 * m)
        + (21 * e**2 / 16 - 55 * e**4 / 32) * np.sin(4 * m)
        + 151 * e**3 / 96 * np.sin(6 * m)
    )
    w = 1 - E2 * np.sin(p) ** 2
    n, r, t, q = A / np.sqrt(w), A * (1 - E2) / w**1.5, np.tan(p) ** 2, E2 / (1 - E2)
    c = q * np.cos(p) ** 2
    d = (E - FE) / (n * K0)
    lat = p - n * np.tan(p) / r * (d**2 / 2 - (5 + 3 * t + 10 * c - 4 * c**2 - 9 * q) * d**4 / 24)
    lon = LON0 + (d - (1 + 2 * t + c) * d**3 / 6 + (5 - 2 * c + 28 * t) * d**5 / 120) / np.cos(p)
    n = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    x, y, z = n * np.cos(lat) * np.cos(lon) - 48, n * np.cos(lat) * np.sin(lon) + 55, n * (1 - E2) * np.sin(lat) + 52
    h = np.hypot(x, y)
    p = np.arctan2(z, h * (1 - E2))
    for _ in range(4):
        p = np.arctan2(z + E2 * A / np.sqrt(1 - E2 * np.sin(p) ** 2) * np.sin(p), h)
    return float(np.degrees(p)), float(np.degrees(np.arctan2(y, x)))


NUM = r"(\d{3,7})(?:\s*[-–]\s*(\d{1,7}))?\s*/\s*(\d{3,7})(?:\s*[-–]\s*(\d{1,7}))?"


def grid(a, b):
    """17115-20 -> אמצע הטווח במטרים. מספר קצר הוא אותו מספר ביחידות גסות יותר."""
    b = a[: len(a) - len(b)] + b if b and len(b) < len(a) else b or a
    k = 10 ** max(0, 6 - len(a))
    return (int(a) + int(b)) / 2 * k


def locate(t):
    """נקודת הציון הראשונה בטקסט: (קו רוחב, קו אורך, הציטוט). None כשאין. הרשת הישנה מזוהה לפי הערך הצפוני."""
    for m in re.finditer(
        r"(?:map\s+ref(?:erence|s)?|grid\s+ref(?:erence)?|\bN\.?I\.?G\b|\bO\.?I\.?G\b|\bITM\b)[^0-9]{0,40}" + NUM,
        t,
        re.I,
    ):
        E, N = grid(m[1], m[2]), grid(m[3], m[4])
        if N >= 880000:
            E, N = E + 50000, N - 500000
        elif N < 340000:
            E, N = E + 50000, N + 500000
        if 125000 < E < 310000 and 370000 < N < 810000:
            return *itm(E, N), m[0]
    m = re.search(r"(\d{2}\.\d{2,7})\s*°?\s*N?\s*[,;/ ]\s*(\d{2}\.\d{2,7})\s*°?\s*E?", t)
    if m and 28 < float(m[1]) < 38 and 33 < float(m[2]) < 43:
        return float(m[1]), float(m[2]), m[0]
    return None


def file(la, lo):
    return DEM / f"Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM.tif"


def typed(t):
    """מיקום שהמשתמש הקליד: נקודת ציון בלי המילים שלפניה, או קו רוחב וקו אורך."""
    return locate(t) or locate("map ref. " + t)


def site(O):
    """מיקום האתר שבתיקייה O: מה שהמשתמש קבע, ואם לא קבע, נקודת הציון הראשונה שבדו"חות. map: האם יש לאזור הזה
    מפת גבהים במחשב."""
    u = O / "place.json"
    q, by = (
        (locate_user(u), "user")
        if u.exists()
        else (
            next(
                filter(None, (locate(text_of(p, O, i)) for i, p in enumerate(sorted(O.glob("report_*.txt")), 1))), None
            ),
            "report",
        )
    )
    return (
        None
        if q is None
        else dict(lat=q[0], lon=q[1], quote=q[2], by=by, map=file(int(np.floor(q[0])), int(np.floor(q[1]))).exists())
    )


def locate_user(u):
    d = json.loads(u.read_text(encoding="utf-8"))
    return d["lat"], d["lon"], d["quote"]


def of(O):
    """(קו רוחב, קו אורך) כשהמיקום ידוע ויש לו מפה, אחרת None."""
    q = site(O)
    return (q["lat"], q["lon"]) if q and q["map"] else None


@lru_cache(4)
def tile(la, lo):
    from PIL import Image

    p = file(la, lo)
    return (
        ni.gaussian_filter(np.asarray(Image.open(p), np.float32), 0.8, mode="nearest") if p.exists() else None
    )  # החלקה קלה: מבנים של היום הם רעש במפה


def heights(lat, lon, x, y):
    """גובה במטרים מעל פני הים בנקודות שנמצאות x מטר מזרחה ו-y מטר דרומה מהאתר. None כשחסר קובץ."""
    p = np.radians(lat)
    w = 1 - E2 * np.sin(p) ** 2
    la = lat - np.degrees(y / (A * (1 - E2) / w**1.5))
    lo = lon + np.degrees(x / (A / np.sqrt(w) * np.cos(p)))
    o = np.zeros(la.shape, np.float32)
    I, J = np.floor(la).astype(int), np.floor(lo).astype(int)
    for a, b in set(zip(I.ravel().tolist(), J.ravel().tolist())):
        t = tile(a, b)
        if t is None:
            return None
        m = (I == a) & (J == b)
        n = t.shape[0]
        o[m] = ni.map_coordinates(t, [(a + 1 - la[m]) * n, (lo[m] - b) * t.shape[1]], order=1, mode="nearest")
    return o


def surface(place, x, y, height=heights, c=30.0):
    """גובה חלק ביחס למרכז האתר, בנקודות (x, y) במטרים. place: (קו רוחב, קו אורך), ואחריהם הזווית של הסצנה
    ביחס לצפון כשיש כזאת (turn.py). הדגימה תמיד על אותה רשת של 30 מ' סביב המרכז, ולכן חלקים שכנים נפגשים בלי
    מדרגה."""
    k = int(np.ceil(max(np.abs(x).max(), np.abs(y).max()) / c)) + 3
    Y, X = (np.mgrid[: 2 * k + 1, : 2 * k + 1] - k) * c
    h = height(*place[:2], *spin(X, Y, place[2] if len(place) > 2 else 0.0))
    return (
        None
        if h is None
        else ni.map_coordinates(h - h[k, k], [y / c + k, x / c + k], order=3, mode="nearest").astype(np.float32)
    )


def crown(r, X, Y, R):
    """צורה של עץ או שיח מלמעלה, בין 0 ל-1: כמה גושים צמודים עם ראש שטוח. כיפה חלקה או ראש מחודד נראו לצייר
    מרחוק כמו מגדל, והוא צייר מגדל."""
    a, k = r.uniform(0, 2 * np.pi, 5), r.uniform(0.35, 0.65, 5) * R
    q = [(0.0, 0.0, 0.7, 1.0)] + [
        (np.cos(t) * s, np.sin(t) * s, *r.uniform((0.42, 0.7), (0.6, 0.95))) for t, s in zip(a, k)
    ]
    return np.max(
        [h * np.sqrt(np.clip(1 - (((X - x) ** 2 + (Y - y) ** 2) / (p * R) ** 2) ** 2, 0, 1)) for x, y, p, h in q], 0
    )


# תא ורוחב במטרים: טבעת קרובה עם עצים ושדות, מדרונות עם עצים, ואופק
RINGS = ((0.5, 1000.0), (2.0, 4000.0), (12.0, 24000.0))


def rings(place, size, land=None, seed=0, height=heights):
    """מפות גובה סביב סצנה ברוחב size, ביחס לגובה האתר, עם חומר לכל תא. None כשאין מפה למקום."""
    r = np.random.default_rng(seed)
    O = []
    wild, grass, crops = (
        (land or {}).get("wild", (90, 0.25)),
        (land or {}).get("grass", 0.0),
        (land or {}).get("fields", {}),
    )
    for res, wide in RINGS:
        n = int(wide / res)
        mid = (np.mgrid[:n, :n] + 0.5) * res - wide / 2
        z = surface(place, mid[1], mid[0], height)
        if z is None:
            return None
        gy, gx = np.gradient(z, res)
        steep = np.hypot(gx, gy)
        f = sum(
            ni.zoom(r.standard_normal((n // s + 2,) * 2), s, order=1)[:n, :n] * a
            for s, a in ((int(60 / min(res, 6)), 1.0), (int(14 / min(res, 6)), 0.5))
        )
        f = f / f.std() + 0.35 * r.standard_normal((n, n))
        m = np.full((n, n), sc.GROUND, np.uint8)
        m[f > np.quantile(f, 1 - grass) if grass else np.zeros_like(f, bool)] = sc.GRASS
        base = z.copy()
        if res < 1:
            away = np.maximum(abs(mid[0]), abs(mid[1])) - size / 2
            for kind, share in crops.items():  # שדות פתוחים רק בשטח מתון
                code = dict(grain=sc.GRAIN, ploughed=sc.SOIL).get(kind)
                for _ in range(int(14 * share) if code else 0):
                    y, x = r.integers(int(60 / res), n - int(60 / res), 2)
                    a = r.uniform(0, np.pi)
                    L, w = r.uniform(35, 80), r.uniform(20, 40)
                    u, v = (
                        (mid[1] - mid[1][y, x]) * np.cos(a) + (mid[0] - mid[0][y, x]) * np.sin(a),
                        (mid[0] - mid[0][y, x]) * np.cos(a) - (mid[1] - mid[1][y, x]) * np.sin(a),
                    )
                    g = (abs(u) < L / 2) & (abs(v) < w / 2) & (away > 12)
                    if g.sum() * res**2 > 300 and steep[g].mean() < 0.09:
                        m[g] = code
            N = int(wild[0] / size**2 * wide**2)
            e = int(3 / res)
            P = np.c_[r.integers(e, n - e, (N, 2)), r.random((N, 3))]
            b = np.isin(m, (sc.GRAIN, sc.SOIL))
            rough = ni.gaussian_filter(r.standard_normal((n, n)).astype(np.float32), 1.0)
            rough *= 0.16 / rough.std()
            gy, gx = np.mgrid[-e : e + 1, -e : e + 1] * res
            q = ni.zoom(r.standard_normal((n // 90 + 2,) * 2), 90, order=1)[:n, :n]  # עצים גדלים בקבוצות
            for y, x, s, t, c in P:
                y, x = int(y), int(x)
                if b[y, x] or away[y, x] < 2 or c > 0.55 + 0.5 * q[y, x]:
                    continue
                R, H = (
                    np.multiply(r.uniform(1.5, 2.6), (1, r.uniform(1.3, 1.7)))
                    if t < wild[1]
                    else (0.6 + 0.5 * s, 0.5 + 0.5 * s)
                )
                f = crown(r, gx, gy, R) if t < wild[1] else np.sqrt(np.clip(1 - (gx**2 + gy**2) / R**2, 0, 1))
                d = f > 0
                w = (slice(y - e, y + e + 1), slice(x - e, x + e + 1))
                top = z[y, x] + H * (0.25 + 0.75 * f) * (1 + rough[w])
                z[w] = np.where(d, np.maximum(z[w], top), z[w])
                m[w][d] = sc.LEAF
        elif res < 5:  # עץ הוא תא אחד או קבוצה קטנה של תאים. באותה צפיפות כמו בטבעת הקרובה, ובאותן קבוצות
            q = ni.zoom(r.standard_normal((n // 22 + 2,) * 2), 22, order=1)[:n, :n]
            one = r.random((n, n)) < wild[0] / size**2 * res**2 * np.clip(0.55 + 0.5 * q, 0, 1)
            tall = one & (r.random((n, n)) < wild[1])
            two = tall & (r.random((n, n)) < 0.6)
            tall |= np.roll(two, 1, 0) | np.roll(two, 1, 1) | np.roll(two, (1, 1), (0, 1))
            H = np.where(tall, 2.4 + 1.6 * r.random((n, n)), 0.8 * one)
            m[one | tall] = sc.LEAF
            z += H
        else:
            far = r.random((n, n)) < 0.02 + 0.1 * min(1.0, wild[0] / 230)
            m[far] = sc.LEAF
            z += 2.5 * far
        O.append(dict(z=z, base=base, mat=m, res=res, at=size / 2 - wide / 2))
    return O


def near(place, size, built, height=heights):
    """הקרקע בתוך הסצנה: שיפוע אמיתי, ומשטח ישר מתחת למבנה וסביבו: 3 מ', ואז מעבר של 14 מ'. על מדרון תלול
    המעבר ארוך יותר, אחרת ליד המבנה עומדת גדה תלולה וכהה. הוא נגמר לפני קצה הסצנה, כי שם הקרקע חייבת להתאים
    לשטח שמסביב."""
    k = built.shape[0]
    s = size / k
    y, x = (np.mgrid[:k, :k] + 0.5) * s - size / 2
    z = surface(place, x, y, height)
    if z is None:
        return None
    d = ni.distance_transform_edt(~built) * s
    b = np.argwhere(built)
    room = min(b.min(), (k - 1 - b).min()) * s if len(b) else 0
    L = float(np.clip(4.5 * abs(z[d < 25]).max(), 14, max(14, room - 4)))
    w = np.clip((d - 3) / L, 0, 1)
    return z * w * w * (3 - 2 * w)


def light(eye, look):
    """כיוון השמש במבט אל הנוף: נמוכה, ובאלכסון שמאיר את שני הצדדים שהמצלמה רואה. השמש נשארת בין זריחה לשקיעה
    (75 עד 285 מעלות)."""
    a = np.degrees(np.arctan2(eye[0] - look[0], look[1] - eye[1])) % 360
    d = min((45, 135, 225, 315), key=lambda v: abs((v - a + 180) % 360 - 180) + 0.01 * abs(v - 200))
    a = np.radians(np.clip(d + 9 * np.sign(d - 180), 75, 285))
    return float(np.sin(a) * 0.766), float(-np.cos(a) * 0.766), 0.42


def vista(P, far=None, fov=40, size=(1536, 1024)):
    """מצלמה נמוכה שרואה את המבנה ואת האופק שמאחוריו: (עין, נקודת מבט). הכיוון נבחר לפי הרכס הבולט ביותר
    שעדיין נשארים מעליו שמיים, ואינו תלוי בתקופה."""
    from from_report import frame

    P = np.array(P, float)
    c = P.mean(0)
    half = np.degrees(np.arctan(np.tan(np.radians(fov / 2)) * size[1] / size[0]))
    off = lambda a: min(abs(a - 205), 360 - abs(a - 205))

    def ground(x, y):
        o = np.full(np.shape(x), -1e3)
        for q in [q for q in far if q["res"] < 1][::-1]:
            i, j = ((np.array([y, x]) - q["at"]) / q["res"]).astype(int)
            n = len(q["z"])
            k = (i >= 0) & (j >= 0) & (i < n) & (j < n)
            o = np.where(k, q["z"][i.clip(0, n - 1), j.clip(0, n - 1)], o)
        return o

    def ridge(a, e=(*c[:2], 25.0)):
        """זווית הרכס מעל האופק, כמו שרואים אותו מהנקודה e בכיוון שאליו המצלמה מביטה, בממוצע ובשיא. גם מדרון
        קרוב נחשב."""
        q = far[-1]
        b = np.radians(a + 180 + np.linspace(-20, 20, 27))
        d = np.arange(90, 9000, 30.0)
        i = lambda v: np.clip(((v - q["at"]) / q["res"]).astype(int), 0, len(q["z"]) - 1)
        up = np.degrees(
            np.arctan((q["z"][i(e[1] - np.cos(b)[:, None] * d), i(e[0] + np.sin(b)[:, None] * d)] - e[2]) / d).max(1)
        )
        return float(up.mean()), float(up.max())

    def worth(a):
        mean, top = ridge(a)
        return mean - 0.012 * off(a) - 2 * max(0.0, top - 8)

    az = 205.0 if not far else max(np.arange(0, 360, 15.0), key=worth)
    top = max(0.0, ridge(az)[1]) if far else 0.0
    for margin in (0.5, 0.42, 0.35, 0.3):  # מתרחקים עד שגם המבנה כולו וגם השמיים שמעל הרכס נכנסים לתמונה
        for el in np.arange(np.clip(19.5 - top, 9, 15), 41, 3):  # מעלים את המצלמה עד ששום מדרון לא מסתיר את המבנה
            e, l = (np.array(v) for v in frame(P, az=az, el=el, fov=fov, margin=margin))
            w = np.linspace(0, 0.75, 40)[:, None]
            q = e + (l - e) * w
            if not far or (q[:, 2] > ground(q[:, 0], q[:, 1]) + 3).all():
                break
        h = (l - e)[:2] / np.hypot(*(l - e)[:2])
        angle = lambda q: np.degrees(np.arctan2(q[:, 2] - e[2], (q[:, :2] - e[:2]) @ h))
        foot, sky = angle(P).min() - 1.5, (max(0.0, ridge(az, e)[1]) if far else 0.0) + 2.5
        if sky - foot <= 2 * half:
            break
    t = np.radians(min(max(sky - half, angle(c[None])[0] + 4), foot + half))
    n = np.linalg.norm(l - e)
    return e.tolist(), (e + n * np.r_[h * np.cos(t), np.sin(t)]).tolist()

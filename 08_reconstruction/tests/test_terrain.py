"""מיקום מהדו"ח ושטח אמיתי סביב המבנה. הבדיקות רצות על שטח מלאכותי, בלי קובצי גבהים."""

import json, sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import scene as sc, terrain as t

HILL = lambda la, lo, x, y: (300 + 0.1 * x - 0.05 * y + 40 * np.sin(x / 300.0) * np.cos(y / 400.0)).astype(np.float32)


def metres(a, b):
    return np.hypot((a[0] - b[0]) * 110900, (a[1] - b[1]) * 94500)


def test_grid_to_latitude_and_longitude():
    # ראשית הרשת, עד כדי הזזת הדאטום
    assert metres(t.itm(219529.584, 626907.39), (31 + 44 / 60 + 3.817 / 3600, 35 + 12 / 60 + 16.261 / 3600)) < 120
    a, b, c = t.itm(200000, 600000), t.itm(201000, 600000), t.itm(200000, 601000)
    assert abs(metres(a, b) - 1000) < 6 and abs(metres(a, c) - 1000) < 6


@pytest.mark.parametrize(
    "text,E,N",
    [
        ("The site (map ref. NIG 17115–20/63335–40; OIG 12115–20/13335–40) lies", 171175, 633375),
        ("(map ref. 1216/1334)", 171600, 633400),
        ("Map ref. 171150-200 / 633350-400.", 171175, 633375),
        ("(OIG 11440/1032600)", 164400, 532600),
    ],
)
def test_map_reference_is_found(text, E, N):
    assert metres(t.locate(text)[:2], t.itm(E, N)) < 1


def test_sizes_and_dates_are_not_a_location():
    for s in (
        "A building of 12/14 m was found.",
        "Loci 100/200 and 3.5 x 4.2 m.",
        "Permit A-5512/2009.",
        "map ref. 9999/9999",
        "",
    ):
        assert t.locate(s) is None, s
    assert (
        t.locate("at 32.3270 N, 36.3700 E")[:2] == (32.327, 36.37)
        and t.typed("171150/633350")[:2] == t.itm(171150, 633350)
        and t.typed("hello") is None
    )


def test_user_location_wins_and_missing_map_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "DEM", tmp_path)
    assert t.site(tmp_path) is None
    (tmp_path / "report_1.txt").write_text("A site (map ref. 17115/63335).", encoding="utf-8")
    q = t.site(tmp_path)
    assert q["by"] == "report" and not q["map"] and t.of(tmp_path) is None
    (tmp_path / "place.json").write_text(json.dumps(dict(lat=30.88, lon=34.63, quote="x")), encoding="utf-8")
    t.file(30, 34).write_bytes(b"")
    q = t.site(tmp_path)
    assert q["by"] == "user" and q["map"] and t.of(tmp_path) == (30.88, 34.63)


def test_ground_is_level_at_the_building_and_meets_the_surroundings():
    b = np.zeros((600, 600), bool)
    b[270:330, 260:340] = True
    g = t.near((31.0, 35.0), 150.0, b, HILL)
    assert abs(g[b]).max() < 1e-6 and np.ptp(g) > 10
    a, mid, far = t.rings((31.0, 35.0), 150.0, None, 0, HILL)
    n = a["z"].shape[0]
    i = np.array([n // 2 - 151, n // 2 + 150])
    edge = a["base"][i][:, n // 2 - 100 : n // 2 + 100 : 20]
    own = g[[0, -1]][:, 300 - 200 : 300 + 200 : 40]
    assert abs(edge - own).max() < 0.15, abs(edge - own).max()
    assert far["z"].shape[0] * far["res"] == 24000 and all((q["mat"] == sc.LEAF).any() for q in (a, mid, far))
    share = [(q["z"] - q["base"] > 1.5).mean() for q in (a, mid)]
    assert 0.3 < share[1] / share[0] < 3  # עצים באותה צפיפות משני צידי הגבול שבין הטבעות


def test_beside_a_building_on_a_steep_hill_there_is_no_cliff():
    b = np.zeros((600, 600), bool)
    b[270:330, 260:340] = True
    slope = lambda k: lambda la, lo, x, y: (300 + k * x).astype(np.float32)
    steep = lambda g: np.hypot(*np.gradient(g, 0.25)).max()
    g = t.near((31.0, 35.0), 150.0, b, slope(0.3))
    assert steep(g) < 0.65 and abs(g[:, 0] + 0.3 * 74.875).max() < 0.1 and abs(g[b]).max() < 1e-6
    d = t.ni.distance_transform_edt(~b) * 0.25
    w = np.clip((d - 3) / 14, 0, 1)
    x = (np.arange(600) + 0.5) * 0.25 - 75
    assert np.allclose(
        t.near((31.0, 35.0), 150.0, b, slope(0.05)), 0.05 * x * w * w * (3 - 2 * w), atol=0.01
    )  # על שיפוע מתון שום דבר לא השתנה


def test_no_map_means_no_terrain():
    none = lambda *a: None
    assert (
        t.near((31.0, 35.0), 150.0, np.zeros((60, 60), bool), none) is None
        and t.rings((31.0, 35.0), 150.0, None, 0, none) is None
    )


@pytest.mark.parametrize("steep", [(500, 700), (300, 2500), (700, 300)])
def test_in_the_hills_the_building_is_whole_and_there_is_sky(steep):
    """נמצא ב-29.12 בציור הראשון של נוף אמיתי: מדרון קרוב מילא את התמונה, ותחתית הבית נחתכה."""
    top, away = steep
    hill = lambda la, lo, x, y: (
        300
        + top * np.exp(-(x**2 + (y + away) ** 2) / (2 * (0.45 * away) ** 2))
        + 90 * np.exp(-((x - 4000) ** 2 + y**2) / 2e6)
    ).astype(np.float32)  # הר תלול מצפון, ורכס נמוך ורחוק במזרח
    far = t.rings((31.0, 35.0), 150.0, None, 0, hill)
    B = np.array([(75 + a, 75 + b, h) for a in (-8, 8) for b in (-6, 6) for h in (0, 3.5)], float)
    e, l = (np.array(v) for v in t.vista(B, far))
    f = l - e
    f /= np.linalg.norm(f)
    h = np.r_[f[1], -f[0], 0]
    h /= np.linalg.norm(h)
    up = np.cross(h, f)
    up *= np.sign(up[2])
    k = np.tan(np.radians(20))
    q = B - e
    z = q @ f
    assert (
        (z > 1).all() and (abs(q @ h / z) < k).all() and (abs(q @ up / z) < k / 1.5).all() and (q @ up / z).mean() < 0
    )  # המבנה כולו בפנים, ומתחת לאמצע
    y, x = np.mgrid[: len(far[-1]["z"]), : len(far[-1]["z"])]
    p = np.c_[x.ravel() * 12.0 + far[-1]["at"], y.ravel() * 12.0 + far[-1]["at"], far[-1]["base"].ravel()] - e
    d = p @ f
    p = p[(d > 90) & (abs(p @ h) < k * d)]
    assert (p @ up / (p @ f)).max() < k / 1.5  # הרכס נגמר לפני הקצה העליון


def test_the_view_shows_measured_land_and_sky():
    from render3d import Render

    HILL = lambda la, lo, x, y: (300 + 0.03 * x + 250 * np.exp(-(x**2 + (y + 5000) ** 2) / 2e6)).astype(
        np.float32
    )  # רכס במרחק 5 ק"מ מצפון
    S = sc.Scene(150, 150, 0.25, 4)
    m = np.ones((40, 40), bool)
    S.add(m, 0.0, 4.0, sc.WALL, sc.EXC, (280, 280))
    S.g = t.near((31.0, 35.0), 150.0, (S.mat > 0).any(0), HILL).astype(np.float32)
    S.far = t.rings((31.0, 35.0), 150.0, dict(wild=(20, 0.3), grass=0.2), 0, HILL)
    S.gs = sc.MAP
    e, l = t.vista([(70, 70, 0), (80, 80, 4)], S.far)
    o = Render(S).shoot(e, l, 40, (150, 100), 1)
    share = lambda k, v: float((o[k] == v).mean())
    assert (
        share("src", sc.EXC) > 0.01 and share("src", sc.MAP) > 0.3 and 0.02 < 1 - np.isfinite(o["depth"]).mean() < 0.5
    )
    # המצלמה בדרום, מביטה אל הרכס
    assert np.nanmax(np.where(np.isfinite(o["depth"]), o["depth"], np.nan)) > 2500 and e[1] > 100


def test_the_edge_of_the_scene_is_not_drawn_as_a_dark_line():
    """נמצא ב-29.12: כשהאתר נמצא על מדרון, הצל חושב כאילו מעבר לקצה הסצנה הגובה אפס, ולאורך הקצה נוצר פס כהה
    שנראה כמו קיר."""
    from render3d import Render

    S = sc.Scene(60, 60, 0.25, 4)
    S.g = np.tile((np.arange(240) + 0.5) * 0.25 * 0.2 - 6, (240, 1)).astype(np.float32)
    r = Render(S)
    p = __import__("torch").tensor([[59.8, 30.0, 0.0], [0.2, 30.0, 0.0], [30.0, 30.0, 0.0]], device=r.g.device)
    a = r.around(p).cpu().numpy()
    assert abs(a - (p[:, 0].cpu().numpy() * 0.2 - 6)).max() < 0.5


def test_skipping_empty_space_finds_the_same_points():
    """קרניים שמדלגות מעל שטח ריק פוגעות באותו מקום כמו קרניים שהולכות צעד צעד."""
    import render3d as R, torch

    r = np.random.default_rng(3)
    S = sc.Scene(80, 80, 0.25, 4)
    for _ in range(14):
        m = np.zeros(S.n, bool)
        y, x = r.integers(10, 300, 2)
        m[y : y + r.integers(2, 16), x : x + r.integers(2, 16)] = True
        m &= (np.mgrid[:320, :320] * 0.25).max(0) < 79
        k = np.argwhere(m)
        S.add(
            np.ones(np.ptp(k, 0) + 1, bool), r.choice([0.0, 2.0]), r.uniform(2.5, 7), sc.WALL, sc.EXC, tuple(k.min(0))
        )
    S.g = (1.5 * np.sin(np.mgrid[:320, :320][0] / 40.0)).astype(np.float32)
    T = R.Render(S)
    n = 4000
    o = torch.tensor(np.c_[r.uniform(-20, 100, (n, 2)), r.uniform(9, 30, n)], dtype=torch.float32, device=R.DEV)
    d = torch.nn.functional.normalize(
        torch.tensor(np.c_[r.normal(0, 1, (n, 2)), r.uniform(-0.6, 0.02, n)], dtype=torch.float32, device=R.DEV), dim=-1
    )
    a = T.march(o, d, 200.0, 0.2)
    T.leap = 0.2
    T.roof = torch.full_like(T.roof, 1e9)
    b = T.march(o, d, 200.0, 0.2)
    both = torch.isfinite(a) & torch.isfinite(b)
    assert (
        both.float().mean() > 0.5
        and (torch.isfinite(a) != torch.isfinite(b)).float().mean() < 0.01
        and ((a - b).abs()[both] < 0.05).float().mean() > 0.985
    )  # השאר: קרן שנוגעת בפינה


def test_the_sun_is_on_the_side_that_is_seen():
    for a in range(0, 360, 15):
        b = np.radians(a)
        s = np.array(t.light((100 * np.sin(b), -100 * np.cos(b), 20.0), (0.0, 0.0, 0.0)))
        az = np.degrees(np.arctan2(s[0], -s[1])) % 360
        assert 74.9 < az < 285.1 and s[2] > 0 and (s[:2] @ [np.sin(b), -np.cos(b)] > 0.2 or min(a, 360 - a) < 60), (
            a,
            az,
        )  # מצפון אין שמש, ושם האור בא מהצד


def test_a_far_tree_is_a_group_of_lumps():
    """כיפה חלקה ורחוקה נראתה לצייר כמו מגדל. בצמרת יש כמה פסגות, והיא לא עגולה."""
    y, x = np.mgrid[-30:31, -30:31] / 10.0
    q = [t.crown(np.random.default_rng(k), x, y, 2.0) for k in range(6)]
    r = np.hypot(x, y)
    peaks = [((c > 0.3) & (c >= np.max([np.roll(c, s, a) for s in (-1, 1) for a in (0, 1)], 0))).sum() for c in q]
    assert sum(n > 1 for n in peaks) >= 4
    for c in q:
        d = c > 0
        assert 0.9 < c.max() <= 1 and c[r > 2.4].max() == 0 and r[d].max() - r[~d].min() > 0.15

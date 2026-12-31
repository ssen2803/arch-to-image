import sys
from pathlib import Path
import numpy as np, pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import scene as sc
from paint_view import content


def test_empty_ground_does_not_ask_for_houses():
    m = np.full((100, 100), sc.GROUND)
    t = content("a farm", "byzantine")(m)
    assert "house" not in t and "earth" in t
    m[:30] = sc.WALL
    assert "courtyard" not in content("a farm", "byzantine")(m)
    m[:3] = sc.COURT
    assert "courtyard" in content("a farm", "byzantine")(m)
    m[40:45, 40:45] = sc.WATER
    assert content("a farm", "byzantine")(m).count("limestone houses") == 1 and "reservoir" not in content(
        "a farm", "byzantine"
    )(np.where(m == sc.WATER, sc.GROUND, m))


def test_everything_in_the_tile_is_named_and_nothing_else():
    """שיח קטן שלא הוזכר הפך בציור של כנסייה לבקתה עם גג משופע. מה שאין באריח לא מוזכר."""
    m = np.full((200, 200), sc.GROUND)
    f = content("a church", "byzantine", kind="church")
    assert not any(w in f(m) for w in ("limestone church", "shrubs", "fence", "vines", "field", "tile roof")) and f(
        m
    ).endswith("smooth sandy earth")
    m[:5, :5] = sc.LEAF
    assert "trees and shrubs" in f(m)
    m[50:56, :40] = sc.RUBBLE
    assert "low dry stone fence" in f(m) and "limestone church" not in f(m)
    m[100:110, :60] = sc.WALL
    assert "byzantine limestone church" in f(m) and "parapets" not in f(m)  # פינה של בניין: שם בלבד
    m[120:, :] = sc.WALL
    m[60:70] = sc.SOIL
    t = f(m)
    assert all(w in t for w in ("parapets", "fence", "ploughed field", "trees and shrubs"))
    assert "parapets" not in f(m, lambda q: "parapets" not in q) and "shrubs" in f(
        m, lambda q: "parapets" not in q
    )  # כשאין מקום מוותרים קודם על פרטי הבנייה


def test_a_church_is_not_painted_as_a_house_with_a_flat_roof(monkeypatch):
    """גג רעפים מופיע בתיאור, ונמחק מהרשימה של מה שאסור לצייר. בלי גג כזה הרשימה לא משתנה."""
    import paint
    from PIL import Image

    m = np.full((768, 768), sc.GROUND)
    m[:300] = sc.WALL
    f = content("an ancient church", "byzantine", "small windows", kind="church")
    assert "houses" not in f(m) and "limestone church, small windows" in f(m) and "gabled" not in f(m)
    said = []
    monkeypatch.setattr(
        paint,
        "run_with_retry",
        lambda p, seed, **k: said.append((k["prompt"], k["negative_prompt"])) or (k["image"], seed),
    )
    import paint_view as pv

    im = Image.new("RGB", (768, 768))
    z = np.full((768, 768), 50.0)
    pv.tiled(None, im, z, f, 0.5, 0, 1.0, mat=m)
    m[100:200] = sc.TILE
    pv.tiled(None, im, z, f, 0.5, 0, 1.0, mat=m)
    assert (
        "tiled red roof" in said[0][1]
        and "tiled red roof" not in said[1][1]
        and "pitched" not in said[1][1]
        and "car, road" in said[1][1]
        and "gabled clay tile roof" in said[1][0]
    )
    pv.tiled(
        None,
        im,
        z,
        content("an ancient church", "byzantine", "small windows", kind="church", top="grey lead"),
        0.5,
        0,
        1.0,
        mat=m,
    )
    assert (
        "gabled grey lead roof" in said[2][0] and "tiled red roof" in said[2][1] and "pitched" not in said[2][1]
    )  # גג עופרת: משופע, אבל לא רעפים אדומים


def test_a_ruin_that_the_painter_invented_in_the_field_is_painted_again(monkeypatch):
    """בציור של שער שכם צמחה בשדה חורבה עם קשתות, כי גם המילים על השער חלות על כל האריח. אז השדה מצויר שוב
    בלעדיהן, והשער נשאר מהציור הראשון."""
    import paint_view as pv
    from PIL import Image

    r = np.random.default_rng(0)
    im = np.clip(np.array([176, 160, 112]) + r.normal(0, 2, (768, 768, 1)), 0, 255).astype(np.uint8)
    m = np.full((768, 768), sc.GROUND)
    m[600:, 400:] = sc.WALL
    im[600:, 400:] = (205, 190, 160)
    m[100:130, 600:612] = sc.LEAF
    im[100:130, 600:612] = (60, 90, 40)
    im = Image.fromarray(im)
    z = np.full((768, 768), 50.0)
    f = content("an ancient city gate in the Judean hills", "late roman", "3 arched passages", kind="city gate")
    said = []
    stones = np.where(
        (np.add.outer(np.arange(120), np.arange(160)) // 9 % 2 == 0)[..., None], [225, 210, 180], [70, 60, 50]
    ).astype(np.uint8)

    def paint(p, im, d, prompt, *a, **k):
        said.append((prompt, a[1]))
        q = np.asarray(im).copy()
        q[600:, 400:] = (190, 170, 140) if len(said) == 1 else (90, 90, 200)
        if a[1] in ruin:
            q[200:320, 200:360] = stones
        return Image.fromarray(q)

    monkeypatch.setattr(pv, "paint", paint)
    run = lambda: np.asarray(pv.tiled(None, im, z, f, 0.5, 0, 1.0, mat=m)).astype(int)
    plain = np.asarray(im).astype(int)
    ruin = ()
    run()
    assert len(said) == 1 and "3 arched passages" in said[0][0]  # שדה רגיל עם שיח: ציור אחד
    ruin, said[:] = (0,), []
    q = run()
    assert (
        [v[1] for v in said] == [0, 30]
        and "gate" not in said[1][0]
        and "arched" not in said[1][0]
        and "open land" in said[1][0]
    )
    assert (
        np.abs(q[190:330, 190:370] - plain[190:330, 190:370]).max() <= 1
        and np.abs(q[620:, 420:] - [190, 170, 140]).max() <= 1
    )  # החורבה נעלמה, והשער מהציור הראשון
    ruin, said[:] = (0, 30, 60), []
    q = run()
    assert (
        len(said) == 3 and np.abs(q[210:310, 210:350] - stones[10:110, 10:150]).max() <= 1
    )  # אף ציור לא יצא טוב: נשאר אחד מהם, והבדיקה נגמרת


def test_the_field_check_measures_only_what_the_3d_picture_does_not_have():
    """ערוגות, אבנים ושיחים שיש גם בתלת-ממד הם לא המצאה, וגם לא קיר של בניין או שטח קטן בין בתים."""
    import paint_view as pv
    from PIL import Image

    a = np.full((300, 300, 3), 170, np.uint8)
    b = a.copy()
    b[100:220, 80:240] = np.where((np.add.outer(np.arange(120), np.arange(160)) // 9 % 2 == 0)[..., None], 225, 70)
    a, b = Image.fromarray(a), Image.fromarray(b)
    land = np.ones((300, 300), bool)
    assert (
        pv.strange(b, a, land) > 2 * pv.NEW
        and pv.strange(b, b, land) == 0
        and pv.strange(a, a, land) == 0
        and pv.strange(b, a, ~land) == 0
    )
    yard = ~land
    yard[140:180, 140:180] = True
    assert pv.strange(b, a, yard) == 0  # חצר קטנה בין קירות
    green = np.full((300, 300, 3), (176, 160, 112), np.uint8)
    green[(np.add.outer(np.arange(300), np.arange(300)) % 17 < 6) & (np.arange(300) % 19 < 8)] = (60, 90, 40)
    assert pv.strange(Image.fromarray(green), a, land) < pv.NEW  # שדה מלא שיחים, שבתלת-ממד הם דלילים יותר


def test_tile_roofs_do_not_spill_over_to_the_invented_houses(monkeypatch):
    """בציור של סנט פטרוס כמה בתים רחוקים קיבלו גגות רעפים, כי המילים על גג הכנסייה חלות על כל האריח. אז הבתים
    מצוירים שוב בלעדיהן, והכנסייה נשארת."""
    import paint_view as pv
    from PIL import Image

    r = np.random.default_rng(0)
    brown = np.clip(np.array([156, 116, 72]) + r.normal(0, 2, (768, 768, 1)), 0, 255).astype(np.uint8)
    im = Image.fromarray(brown.repeat(1, 2))
    m = np.full((768, 768), sc.EARTH)
    m[600:, :300] = sc.TILE
    tag = np.where(m == sc.TILE, m, pv.CITY)
    z = np.full((768, 768), 50.0)
    f = content("an ancient church", "byzantine", "small windows", kind="church")
    said = []
    rows = np.where((np.arange(200) // 5 % 2 == 0)[:, None, None], [214, 104, 52], [120, 46, 20]).astype(np.uint8)

    def paint(p, im, d, prompt, *a, gabled=False, **k):
        said.append((prompt, gabled, a[1]))
        q = np.asarray(im).copy()
        q[600:, :300] = (180, 90, 60)
        if spill and a[1] in spill:
            q[50:250, 400:600] = rows
        return Image.fromarray(q)

    monkeypatch.setattr(pv, "paint", paint)
    spill = ()
    pv.tiled(None, im, z, f, 0.5, 0, 1.0, mat=m, tag=tag)
    assert len(said) == 1 and said[0][1]
    spill, said[:] = (0,), []
    q = np.asarray(pv.tiled(None, im, z, f, 0.5, 0, 1.0, mat=m, tag=tag)).astype(int)
    assert (
        len(said) == 2
        and "gabled clay tile roof" in said[0][0]
        and "tile" not in said[1][0]
        and "basilica" not in said[1][0]
        and not said[1][1]
    )
    assert (
        np.abs(q[60:240, 410:590] - np.asarray(im)[60:240, 410:590].astype(int)).max() <= 1
        and np.abs(q[620:, :280] - [180, 90, 60]).max() <= 1
    )  # הבתים בלי רעפים, והכנסייה כמו בציור הראשון
    assert said[1][2] != said[0][2]  # עם אותו רעש חוזרת אותה דוגמה
    spill, said[:] = (0, 30), []
    q = np.asarray(pv.tiled(None, im, z, f, 0.5, 0, 1.0, mat=m, tag=tag)).astype(int)
    assert [v[2] for v in said] == [0, 30, 60] and np.abs(
        q[60:240, 410:590] - np.asarray(im)[60:240, 410:590].astype(int)
    ).max() <= 1  # גם הניסיון השני יצא עם רעפים
    said.clear()
    pv.tiled(None, im, z, f, 0.5, 0, 1.0, mat=m)
    assert len(said) == 1  # בשדות אין בתים מומצאים, ולכן אין מה לבדוק
    said.clear()
    g = content("an ancient church", "crusader", "small windows", kind="church", top="grey lead")
    pv.tiled(None, im, z, g, 0.5, 0, 1.0, mat=m, tag=tag)
    assert len(said) == 1 and "grey lead roof" in said[0][0]  # בגג עופרת אין מילים על רעפים, ולכן אין מה שיגלוש


def test_person_has_body_and_head():
    S = sc.Scene(4, 4, 0.0625)
    sc.person(S, 2, 2, np.random.default_rng(0))
    assert (S.mat == sc.WOOD).any() and (S.mat == sc.CLOTH).any() and 1.5 < S.hi.max() < 1.8


def test_no_prompt_is_cut_by_the_text_encoder():
    import glob, pytest, period, detail as de
    from paint import NEG, STYLE

    d = glob.glob(
        str(
            Path.home()
            / ".cache/huggingface/hub/models--stable-diffusion-v1-5--stable-diffusion-v1-5/snapshots/*/tokenizer"
        )
    )
    if not d:
        pytest.skip("no tokenizer")
    from transformers import CLIPTokenizer
    from paint import room
    from types import SimpleNamespace

    t = CLIPTokenizer.from_pretrained(d[0], local_files_only=True)
    fits = room(SimpleNamespace(tokenizer=t))
    n = lambda s: len(t(s)["input_ids"])
    m = np.full((100, 100), sc.GROUND)
    m[:30] = sc.WALL
    m[30:32] = sc.LEAF
    m[33:35] = sc.VINE
    m[39:43] = sc.GRAIN
    m[43:47] = sc.SOIL
    m[36, :50] = sc.CLOTH
    m[37:39] = sc.COURT
    w = lambda s, k: [q["prompt"] for q in s[k] if q["prompt"]]
    for k, s in [
        (f"{k} {m}", period.told(s, m and [dict(kind="material", name=m)]))
        for k, s in [*period.sheets().items(), ("neutral", period.NEUTRAL)]
        for m in ("", *period.STONE)
    ]:
        people = ", ".join(w(s, "people")[:1]) or "villagers"
        assert (
            n(
                content(
                    f"an ancient farm in {s['place']}",
                    s["period"],
                    ", ".join(w(s, "buildings")[:4]) or "stone walls, flat roofs",
                    people,
                    s.get("stone_word", "stone"),
                    s.get("ground_word", "smooth sandy earth"),
                )(m, fits)
                + ", "
                + STYLE
            )
            <= 77
        ), k
        g = np.full((100, 100), sc.GROUND)
        g[:30] = sc.WALL
        g[5:20] = sc.TILE
        g[30:32] = sc.LEAF
        g[33:35] = sc.VINE
        g[36, :50] = sc.CLOTH
        b = [v for v in w(s, "buildings") if not any(q in v for q in ("roof", "stairs", "basilica"))]
        assert (
            n(
                content(
                    f"an ancient church in {s['place']}",
                    s["period"],
                    ", ".join(b[:4]) or "stone walls",
                    people,
                    s.get("stone_word", "stone"),
                    s.get("ground_word", "smooth sandy earth"),
                    kind="church",
                )(g, fits)
                + ", "
                + STYLE
            )
            <= 77
        ), k
        assert n(de.describe("person", 3, people) + ", " + STYLE) <= 77 and max(n(NEG), n(de.PEOPLE), n(de.HERD)) <= 77


def test_every_view_of_every_period_fits_the_painter():
    """התיאור כמו שהוא נבנה בפועל (paint_period.words), לכל תקופה, לכל סוג מבנה ולכל מבט: עד 77 סימנים."""
    import glob

    d = glob.glob(
        str(
            Path.home()
            / ".cache/huggingface/hub/models--stable-diffusion-v1-5--stable-diffusion-v1-5/snapshots/*/tokenizer"
        )
    )
    if not d:
        pytest.skip("no tokenizer")
    from transformers import CLIPTokenizer
    import period
    from paint import STYLE
    from paint_period import NOUN, SEEN, VIEWS, words
    from paint_view import content
    from paint import room
    from types import SimpleNamespace

    t = CLIPTokenizer.from_pretrained(d[0], local_files_only=True)
    fits = room(SimpleNamespace(tokenizer=t))
    m = np.full((100, 100), sc.GROUND)
    m[:30] = sc.WALL
    m[30:32] = sc.LEAF
    m[33:35] = sc.VINE
    m[36, :50] = sc.CLOTH
    m[37:39] = sc.COURT
    info = dict(features=[dict(name=k, placed=True) for k in SEEN])
    long = {}
    for k, s in [*period.sheets().items(), ("neutral", period.NEUTRAL)]:
        for use in (None, *NOUN):
            for v in VIEWS:
                q = words(period.told(s, []), info, use and dict(name=use), v, v == "court")[0]
                c, full = content(*q)(m, fits), content(*q)(m)
                long[k, use, v] = len(t(c + ", " + STYLE)["input_ids"])
                assert (
                    c.startswith(dict(land="wide landscape", front="eye-level").get(v, "aerial"))
                    and q[4] in c
                    and (c == full or long[k, use, v] > 60)
                    and (v != "court" or SEEN["cistern"] in c)
                )  # האנשים והבאר נשארים, ומקצרים רק כשחייבים
    assert max(long.values()) <= 77, sorted(long.items(), key=lambda q: -q[1])[:5]


def test_a_tile_without_a_building_is_open_land():
    """ "בית עתיק" באריח שיש בו רק קרקע הביא לציור בקתה, אנשים וסלעים."""
    m = np.full((200, 200), sc.GROUND)
    f = content("an ancient walled town in a dark basalt plain", "byzantine")
    assert f(m).startswith("aerial view of open land in a dark basalt plain") and "town" not in f(m)
    m[:20] = sc.WALL
    assert f(m).startswith("aerial view of an ancient walled town in a dark basalt plain")
    assert content("a farm", "byzantine")(np.full((9, 9), sc.GROUND)).startswith("aerial view of a farm,")


def test_quiet_places_are_ground_plants_and_flat_roofs():
    from paint_view import quiet

    m = np.full((400, 400), sc.GROUND, np.uint8)
    m[:, :60] = sc.WALL
    m[200:206, 200:206] = sc.RUBBLE
    m[100:140, 200:240] = sc.LEAF
    m[300:, 200:] = sc.WALL
    m[310:390, 210:390] = sc.ROOF
    e = quiet(m, big=400, near=24, edge=6)
    assert all(
        (quiet(np.where(m == sc.GROUND, k, m)) == e).all() for k in (sc.SOIL, sc.GRAIN)
    )  # גם שדה חרוש: בלי זה הצייר ריצף אותו באבנים
    # אבן קטנה ועץ נחשבים חלק מהקרקע, וליד קיר הקרקע מצוירת כרגיל
    assert not e[:, :84].any() and e[:270, 90:].all()
    # גג שטוח, בלי הפס שליד המעקה
    assert e[317:383, 217:383].all() and not e[300:316, 200:].any() and not e[310:390, 210:215].any()


def test_the_empty_ground_starts_later_and_the_solver_does_not_undo_it(monkeypatch):
    """רשת שרואה בכל מקום 5 במקום תמונה של 0. על הקרקע הריקה היא מתחילה להשפיע רק כשהרעש יורד ל-less. בלי
    איפוס הזיכרון של UniPC ההחזרה לא שינתה כמעט כלום, וזה קרה באמת."""
    import paint, torch
    from types import SimpleNamespace
    from PIL import Image
    from diffusers import UniPCMultistepScheduler

    def run(q, seed, **k):
        s = p.scheduler
        s.set_timesteps(60)
        s.set_begin_index(30)
        T = s.timesteps[30:]
        z, e = torch.zeros(1, 4, 16, 16), torch.randn(1, 4, 16, 16, generator=torch.Generator().manual_seed(0))
        x = s.add_noise(z, e, T[:1])
        seen.clear()
        for i, t in enumerate(T):
            a, b = s._sigma_to_alpha_sigma_t(s.sigmas[30 + i])
            x = s.step((x - 5 * a) / b, t, x, return_dict=False)[0]
            if "callback_on_step_end" in k:
                old = s.last_sample.clone()
                x = k["callback_on_step_end"](p, i, t, dict(latents=x))["latents"]
                s.last_sample = old if forgets else s.last_sample
            a, b = s._sigma_to_alpha_sigma_t(s.sigmas[31 + i])
            seen.append((float(t), ((x - b * e) / a)[0, 0, 0, [0, 15, 8]].tolist()))
        return k["image"], seed

    calm = np.ones((128, 128))
    calm[:, :56] = 0.35
    calm[:, 56:80] = 0.42
    im = Image.new("RGB", (128, 128))
    monkeypatch.setattr(paint, "run_with_retry", run)
    got = []
    for forgets in (False, True):
        seen = []
        p = SimpleNamespace(
            scheduler=UniPCMultistepScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")
        )
        assert paint.paint(p, im, im, "x", 0.5, level=calm) is im and "add_noise" not in vars(p.scheduler)
        k = sum(t > 350 for t, _ in seen[1:])
        assert k > 5 and all(abs(c[0]) < 1e-3 for _, c in seen[:k])
        got.append(seen[k + 1][1])
        assert np.allclose(seen[-1][1], 5, atol=0.05)
        n = sum(t > 420 for t, _ in seen[1:])
        assert (
            2 < n < k and all(abs(c[2]) < 1e-3 for _, c in seen[:n]) and abs(seen[n + 1][1][2]) > 0.01
        )  # k צעדים שאחריהם הנקודות הוחזרו. קיר (.42) משתחרר לפני הקרקע (.35)
    assert got[0][1] > 1.5 and got[0][0] < 0.45 * got[0][1] and got[1][0] > 0.99 * got[1][1]
    said = []
    monkeypatch.setattr(
        paint, "run_with_retry", lambda q, seed, **k: said.append("callback_on_step_end" in k) or (k["image"], seed)
    )
    [
        paint.paint(p, im, im, "x", s, level=c)
        for s, c in ((0.5, None), (0.5, np.ones((128, 128))), (0.3, calm), (0.5, calm))
    ]
    assert said == [False, False, False, True]


def test_a_wall_and_its_openings_get_less_freedom_than_a_tiled_roof():
    from paint_view import freedom

    m = np.full((300, 300), sc.GROUND, np.uint8)
    m[60:240, 60:240] = sc.WALL
    m[150:180, 100:112] = sc.COURT
    m[60:100, 60:240] = sc.TILE
    e = freedom(m, 0.35)  # בפתח רואים חצר
    # הקרקע שליד הקיר נשארת חופשית
    assert np.allclose([e[10, 10], e[200, 200], e[165, 105], e[70, 150], e[250, 150]], [0.35, 0.35, 0.35, 1, 1])


def test_low_plants_do_not_stand_right_in_front_of_the_camera():
    """במבט מגובה העיניים צמח נמוך וקרוב נראה כמו ערימת קוביות. עץ, שיח גבוה, אבן וצמח רחוק נשארים, והסצנה
    עצמה לא משתנה."""
    import figures
    from paint_period import mown

    S = sc.Scene(60, 60, 0.125)
    r = np.random.default_rng(0)
    from town import lump

    for x, h, mat in (
        (8, 0.3, sc.GRASS),
        (12, 0.3, sc.LEAF),
        (16, 0.3, sc.RUBBLE),
        (20, 1.4, sc.LEAF),
        (50, 0.3, sc.LEAF),
    ):
        lump(S, r, 10, x, 0.5, h, 0.9, mat)
    o = mown(figures.without(S), (10, 10, 1.7))
    there = lambda q, x: bool((q.mat[:, 72:88, int(x * 8) - 6 : int(x * 8) + 6] > 0).any())
    assert [there(o, x) for x in (8, 12, 16, 20, 50)] == [False, False, True, True, True] and all(
        there(S, x) for x in (8, 12, 16, 20, 50)
    )
    assert mown(figures.without(sc.Scene(4, 4, 0.125)), (1, 1, 1)).mat.max() == 0


def test_a_field_in_front_of_the_eye_level_camera_is_not_shown():
    """חלקה מגודרת היא אווירה, והיא מסתירה את הדלתות. במבט מהחזית היא יורדת כולה, גם החלק הרחוק שלה. חלקה
    רחוקה, אבן בודדת וקיר של הבניין מאותו חומר נשארים."""
    import figures
    from paint_period import mown

    S = sc.Scene(80, 80, 0.125)
    y, x = np.mgrid[:640, :640] * 0.125
    far = lambda cx, a, b: np.maximum(np.abs(x - cx) - a, np.abs(y - 20) - b)
    for cx in (25, 65):
        d = far(cx, 14, 8)
        S.add((d < 0) & (d > -0.5), 0.0, 0.8, sc.RUBBLE, sc.MOOD)
        S.add(d < -1, 0.0, 0.7, sc.GRAIN, sc.MOOD)
    S.add(far(8, 0.5, 0.5) < 0, 0.0, 0.3, sc.RUBBLE, sc.MOOD)
    S.add((np.abs(y - 36) < 0.4) & (x < 20), 0.0, 0.6, sc.RUBBLE, sc.EXC)
    o = mown(figures.without(S), (5, 20, 1.7))
    there = lambda q, cx, cy: bool(
        (q.mat[:, int(cy * 8) - 3 : int(cy * 8) + 3, int(cx * 8) - 3 : int(cx * 8) + 3] > 0).any()
    )
    at = ((11.2, 20), (25, 20), (38.7, 20), (51.2, 20), (65, 20), (8, 20), (10, 36))
    assert [there(S, *p) for p in at] == [True] * 7 and [there(o, *p) for p in at] == [
        False,
        False,
        False,
        True,
        True,
        True,
        True,
    ]


def test_a_small_stone_cut_by_the_edge_is_left_out_and_nothing_else():
    from paint_view import whole

    mat = np.full((120, 160), sc.GROUND, np.uint8)
    src = np.full((120, 160), sc.MOOD, np.uint8)
    rgb = np.full((120, 160, 3), 100, np.uint8)
    z = np.full((120, 160), 50.0)
    put = lambda y, x, m, q, c: [
        a.__setitem__((slice(*y), slice(*x)), v) for a, v in ((mat, m), (src, q), (rgb, c), (z, 40.0))
    ]
    put((50, 60), (150, 160), sc.RUBBLE, sc.MOOD, 240)
    put((50, 60), (70, 80), sc.RUBBLE, sc.MOOD, 230)
    put((0, 40), (0, 40), sc.LEAF, sc.MOOD, 20)
    put((100, 120), (60, 70), sc.WALL, sc.EXC, 200)
    put((110, 120), (100, 104), sc.WALL, sc.TEXT, 210)
    o = dict(rgb=rgb, depth=z, mat=mat, src=src, far=7)
    q = whole(o)
    same = np.ones(mat.shape, bool)
    same[40:70, 140:] = False
    assert (
        (q["mat"][:, 140:] == sc.GROUND).all()
        and (q["rgb"][:, 140:] == 100).all()
        and (q["depth"][:, 140:] == 50).all()
        and q["far"] == 7
    )  # האבן שבקצה נעלמה
    assert (
        all((q[k][same] == o[k][same]).all() for k in ("rgb", "depth", "mat", "src"))
        and (o["rgb"][50:60, 150:] == 240).all()
    )  # אבן שלמה, שיח גדול, קיר שנחפר וקיר שכתוב בדו"ח נשארו, והמקור לא השתנה
    assert whole(q) is q

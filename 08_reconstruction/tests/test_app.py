import html, json, re, shutil, subprocess, sys, threading, urllib.request, urllib.error
from http.server import ThreadingHTTPServer
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))
import server as s


def bare(t):
    """טקסט בלי רווחים ובלי ירידות שורה. כך סידור השורות בקוד של הדף לא משנה את מה שבודקים בו."""
    return re.sub(r"\s+", "", t)


@pytest.fixture
def web(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "OUT", tmp_path)
    ran = []
    monkeypatch.setattr(s, "start", lambda *a: ran.append(a) or True)
    h = ThreadingHTTPServer(("127.0.0.1", 0), s.H)
    monkeypatch.setattr(s, "PORT", h.server_port)
    threading.Thread(target=h.serve_forever, daemon=True).start()

    def go(path, body=None, **head):
        q = urllib.request.Request(
            f"http://127.0.0.1:{h.server_port}{path}",
            None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json", **head},
        )
        try:
            r = urllib.request.urlopen(q, timeout=60)
            return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    yield go, ran, tmp_path
    h.shutdown()


def test_every_element_the_page_script_asks_for_exists():
    """שם שהוחלף בחלק מהמקומות עוצר את כל הסקריפט, והעמוד נשאר ריק. זה קרה, ושום בדיקה אחרת לא תפסה את זה."""
    s = (Path(__file__).resolve().parents[1] / "app/index.html").read_text(encoding="utf-8")
    have, s = set(re.findall(r'\bid="([\w-]+)"', s)), bare(s)
    ask = set(re.findall(r"\$\('([\w-]+)'\)", s)) | {
        i for L in re.findall(r"of ?\[((?:'[\w-]+',?)+)\]\)\$\(", s) for i in re.findall(r"'([\w-]+)'", L)
    }
    assert len(ask) > 60 and "split" in ask and not ask - have


def test_the_server_gives_every_file_the_page_asks_for(web):
    """הסמל של הלשונית היה חסר, ובמסוף של הדפדפן נשארה שגיאה בכל פתיחה."""
    go, _, _ = web
    c, b = go("/")
    files = set(re.findall(r'<(?:link|img|script)[^>]*\b(?:href|src)="([^":]+)"', b.decode()))
    assert c == 200 and "icon.svg" in files
    assert all(go("/" + f)[0] == 200 for f in files) and b"<svg" in go("/icon.svg")[1]


def test_new_site_runs_facts_and_can_be_read(web):
    go, ran, d = web
    c, b = go("/api/new", dict(reports=["A cistern was found.", " "]))
    n = json.loads(b)["name"]
    assert c == 200 and ran == [(n, "facts", {})]
    assert json.loads(go("/api/site/" + n)[1])["facts"] == []
    (d / n / "facts_1.json").write_text('{"facts": []}', encoding="utf-8")
    c, b = go("/api/site/" + n)
    q = json.loads(b)
    assert c == 200 and [f["name"] for f in q["facts"]] == ["cistern"] and q["declared"] == []
    k = q["facts"][0]["key"]
    assert go("/api/drop", dict(name=n, keys=[k, "made up"]))[0] == 200 and json.loads(
        (d / n / "drop.json").read_text(encoding="utf-8")
    ) == [k]
    assert (
        go("/api/run", dict(name=n, step="paint"))[0] == 400
        and go("/api/run", dict(name=n, step="build", size=[900, 2]))[0] == 400
        and go("/api/run", dict(name=n, step="rm"))[0] == 400
    )


def test_a_site_that_was_not_read_offers_to_read_it(web):
    """אתר שהוכן מראש, או אתר שהקריאה שלו נכשלה: הדף מציע לקרוא, והבקשה מגיעה לשרת."""
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."], plan=dict(data=png())))[1])["name"]
    ran.clear()
    look = lambda: json.loads(go("/api/site/" + n)[1])
    q = look()
    assert q["read"] is False and q["source"] is None
    assert go("/api/run", dict(name=n, step="facts"))[0] == 200 and ran == [(n, "facts", {})]
    (d / n / "facts_1.json").write_text('{"facts": []}', encoding="utf-8")
    assert look()["read"] is True and "ok" not in look()["plan"]
    page = bare(go("/")[1].decode())
    assert all(
        k in page
        for k in (
            'id="again"',
            "$('again').onclick=()=>go('facts')",
            "s.read&&!(s.plan&&s.plan.ok==null)",
            "$('from').textContent=s.source",
        )
    )


def test_outside_requests_and_paths_are_blocked(web):
    go, ran, d = web
    (d / "secret.png").write_bytes(b"x")
    assert (
        go("/api/sites", None, Host="evil.example")[0] == 403
        and go("/api/new", dict(reports=["x"]), Origin="http://evil.example")[0] == 403
        and go("/api/new", dict(reports=["x"]), **{"Content-Type": "text/plain"})[0] == 403
    )
    assert (
        go("/img/../secret.png")[0] == 404
        and go("/img/%2e%2e/secret.png")[0] == 404
        and go("/api/drop", dict(name="../x", keys=[]))[0] == 404
        and not ran
    )


def test_second_server_on_the_same_port_is_refused(monkeypatch, capsys):
    h = s.Server(("127.0.0.1", 0), s.H)
    monkeypatch.setattr(s, "PORT", h.server_port)
    try:
        assert s.main([]) == 1 and "already running" in capsys.readouterr().out
    finally:
        h.server_close()


def test_a_talk_shows_only_the_demo_sites(web, monkeypatch):
    """בהצגה לפני קהל הרשימה לא כוללת אתרים אחרים שבמחשב. אתר שנפתח בזמן ההצגה כן מופיע."""
    go, ran, d = web
    names = lambda: [q["name"] for q in json.loads(go("/api/sites")[1])]
    for n in ("demo_dig", "iaa_01"):
        (d / n).mkdir()
        (d / n / "report_1.txt").write_text("A wall.", encoding="utf-8")
    monkeypatch.setattr(s, "HIDE", set())
    monkeypatch.setattr(s, "Server", lambda *a: type("S", (), dict(serve_forever=lambda self: None))())
    s.main([])
    assert names() == ["demo_dig", "iaa_01"]
    s.main(["--demo"])
    assert names() == ["demo_dig"]
    n = json.loads(go("/api/new", dict(reports=["A cistern was found."]))[1])["name"]
    assert names() == ["demo_dig", n]


def test_relations_replace_the_size_question(web):
    go, ran, d = web
    c, b = go("/api/new", dict(reports=["A large room with a small room on the north of it."]))
    n = json.loads(b)["name"]
    (d / n / "layout.json").write_text(
        json.dumps(dict(how="relate", spaces=[dict(what="חדר גדול", quote="A large room")])), encoding="utf-8"
    )
    q = json.loads(go("/api/site/" + n)[1])
    assert q["layout"]["how"] == "relate" and q["layout"]["spaces"][0]["what"] == "חדר גדול"


def png(size=(60, 40)):
    import base64, io
    from PIL import Image

    b = io.BytesIO()
    Image.new("L", size, 255).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def test_plan_image_can_come_with_or_without_text(web):
    go, ran, d = web
    c, b = go("/api/new", dict(reports=[], plan=dict(data=png())))
    n = json.loads(b)["name"]
    assert c == 200 and ran == [(n, "facts", {})] and (d / n / "plan_image.png").exists()
    q = json.loads(go("/api/site/" + n)[1])
    assert (
        q["facts"] == []
        and q["plan"]["image"] is None
        and "ok" not in q["plan"]
        and n in [q["name"] for q in json.loads(go("/api/sites")[1])]
    )
    (d / n / "plan.json").write_text(json.dumps(dict(ok=True, bar_m=10, bar_found=True, north="up", fits=True)))
    (d / n / "plan_walls.png").write_bytes(b"x")
    q = json.loads(go("/api/site/" + n)[1])
    assert (
        q["plan"]["ok"] and q["plan"]["image"]["file"] == "plan_walls.png" and go(f"/img/{n}/plan_walls.png")[0] == 200
    )
    assert go(f"/img/{n}/plan_image.png")[0] == 404  # רק קבצים ברשימה מוגשים


def test_bad_plan_is_refused_before_anything_is_saved(web):
    go, ran, d = web
    import base64

    for p in (
        dict(data="data:image/png;base64," + base64.b64encode(b"<svg/>").decode()),
        dict(data="not base64!"),
        dict(data=png(), bar_m=-3),
        dict(data=png(), bar_m=9e9),
        dict(data=png(), north="sideways"),
        dict(data=png(), bar_m="nan"),
        dict(),
        "x",
    ):
        assert go("/api/new", dict(reports=["A wall."], plan=p))[0] == 400, p
    assert not ran and not list(d.iterdir()) and go("/api/new", dict(reports=[]))[0] == 400


def test_scale_and_north_can_be_corrected(web):
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."], plan=dict(data=png())))[1])["name"]
    ran.clear()
    assert go("/api/plan", dict(name=n, bar_m=5, north="left"))[0] == 200 and ran == [(n, "facts", {})]
    assert (
        json.loads((d / n / "plan_user.json").read_text())
        == dict(bar_m=5.0, width_m=None, gap=None, north="left", buildings=None, whole=False, split=None, marks=[])
        and go("/api/plan", dict(name=n, width_m=0.01))[0] == 400
        and go("/api/plan", dict(name="nope", bar_m=5))[0] == 404
    )
    m = json.loads(go("/api/new", dict(reports=["A wall."]))[1])
    assert (
        m["name"] != n and go("/api/plan", dict(name=m["name"], bar_m=5))[0] == 404
    )  # אתר בלי תוכנית, שנפתח באותה שנייה
    assert (
        go("/api/plan", dict(name=n, bar_m=5, whole=True))[0] == 200
        and json.loads((d / n / "plan_user.json").read_text())["whole"] is True
    )
    (d / n / "check.json").write_text(
        json.dumps(dict(how="plan", facts=[], completed=False, whole=True, courts=1, dug_m2=52.0, added_m2=0.0))
    )
    t = " ".join(json.loads(go("/api/site/" + n)[1])["notes"])
    assert "לא נוסף אף קיר" in t and "חצר" in t and "30 מטר" not in t


def test_other_drawings_beside_the_plan_are_named_and_the_user_can_leave_them_out(web):
    """המערכת אומרת מה מצויר ליד התוכנית. המשתמש בוחר אם למדוד רק את התוכנית."""
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=[], plan=dict(data=png())))[1])["name"]
    assert (
        go("/api/plan", dict(name=n, bar_m=5, split="plan"))[0] == 200
        and json.loads((d / n / "plan_user.json").read_text())["split"] == "plan"
        and go("/api/plan", dict(name=n, bar_m=5, split="both"))[0] == 400
    )
    (d / n / "plan.json").write_text(
        json.dumps(dict(ok=True, north="up", section=True, others=["section", "detail"], split=False))
    )
    q = json.loads(go("/api/site/" + n)[1])["plan"]
    assert q["others"] == ["section", "detail"] and q["section"] and not q["split"]
    page = bare(go("/")[1].decode())
    assert 'id="othernote"' in page and 'id="split"' in page and bare("section: 'חתך (מבט מהצד)'") in page


def test_number_of_buildings_can_be_set(web):
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=[], plan=dict(data=png())))[1])["name"]
    ran.clear()
    assert go("/api/plan", dict(name=n, bar_m=5, buildings="many", gap=1.5))[0] == 200 and ran == [(n, "facts", {})]
    q = json.loads((d / n / "plan_user.json").read_text())
    assert (q["buildings"], q["gap"]) == ("many", 1.5) and all(
        go("/api/plan", dict(name=n, **b))[0] == 400 for b in (dict(buildings="two"), dict(gap=0.1), dict(gap=99))
    )
    (d / n / "plan.json").write_text(json.dumps(dict(ok=True, count=3, lone=1, north="up", fits=True)))
    (d / n / "parts.png").write_bytes(b"x")
    q = json.loads(go("/api/site/" + n)[1])
    assert q["plan"]["count"] == 3 and q["plan"]["parts"]["file"] == "parts.png" and go(f"/img/{n}/parts.png")[0] == 200
    (d / n / "check.json").write_text(
        json.dumps(dict(how="plan", facts=[], completed=True, dug_m2=50.0, added_m2=30.0, buildings=3, left=1, lone=1))
    )
    t = " ".join(json.loads(go("/api/site/" + n)[1])["notes"])
    assert "מבנים בתוכנית: 3" in t and "לא הושלמו: 1" in t and "שברי קיר" in t


def test_walls_can_be_corrected_with_a_brush(web):
    """מה שהמשתמש סימן נשמר, חוזר לדף אחרי טעינה מחדש, ונבדק לפני שהוא נשמר."""
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=[], plan=dict(data=png())))[1])["name"]
    ran.clear()
    k = dict(tool="wall", r=0.012, pts=[[0.1, 0.2], [0.30004, 0.2]])
    assert go("/api/plan", dict(name=n, bar_m=5, marks=[k]))[0] == 200 and ran == [(n, "facts", {})]
    q = json.loads(go("/api/site/" + n)[1])["plan"]["marks"]
    assert q == [dict(k, pts=[[0.1, 0.2], [0.3, 0.2]])]
    for b in (
        [dict(k, tool="fire")],
        [dict(k, r=5)],
        [dict(k, pts=[])],
        [dict(k, pts=[[1, 2, 3]])],
        [dict(k, pts=[[99, 0]])],
        [dict(k, pts=[[float("nan"), 0]])],
        "x",
        [dict(tool="wall")],
        [k] * 1001,
        [dict(k, tool="dug")],
    ):
        assert go("/api/plan", dict(name=n, bar_m=5, marks=b))[0] == 400, b
    assert json.loads(go("/api/site/" + n)[1])["plan"]["marks"] == q
    ring = dict(tool="dug", r=0.012, pts=[[0.1, 0.2], [0.3, 0.2], [0.3, 0.4]])
    assert (
        go("/api/plan", dict(name=n, bar_m=5, marks=[k, ring]))[0] == 200
        and json.loads(go("/api/site/" + n)[1])["plan"]["marks"][1] == ring
    )  # השטח שנחפר, מוקף בקו


def test_a_period_the_model_never_learned_is_flagged(web):
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."]))[1])["name"]
    P = json.loads(go("/api/site/" + n)[1])["periods"]
    assert (
        {k for k, v in P.items() if not v["learned"]}
        == {"mamluk_village", "iron_age_judah", "crusader_jerusalem", "hellenistic_judea", "ottoman_hills"}
        and len(P) == len({v["label"] for v in P.values()}) == 13
        and not any(re.search("[a-z]", v["label"]) for v in P.values())
    )  # לכל גיליון שם ברור בעברית


def test_changes_after_the_build_are_flagged(web):
    import os

    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."], plan=dict(data=png())))[1])["name"]
    look = lambda: json.loads(go("/api/site/" + n)[1])["stale"]
    assert not look()
    (d / n / "rgb.png").write_bytes(b"x")
    os.utime(d / n / "rgb.png", (2e9, 2e9))
    assert not look()
    os.utime(d / n / "rgb.png", (1e9, 1e9))
    assert look()


def test_the_second_picture_is_the_front_when_the_front_is_known(tmp_path):
    import paint_period as pp

    assert pp.second(tmp_path) == "house"
    for built, view in (
        (dict(hall="gable"), "house"),
        (dict(front=None), "house"),
        (dict(front=0.0), "front"),
        (dict(front=270.0), "front"),
    ):
        (tmp_path / "built.json").write_text(json.dumps(built), encoding="utf-8")
        assert pp.second(tmp_path) == view


def test_another_proposal_is_built_with_the_same_data(web):
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."]))[1])["name"]
    pick = lambda i, step="build": go("/api/run", dict(name=n, step=step, pick=i))[0]
    assert pick(1) == 400  # עוד לא נבנה דבר
    (d / n / "check.json").write_text(
        json.dumps(dict(how="sketch", facts=[], options=8, option=0, of=77, estimate=[12, 9])), encoding="utf-8"
    )
    (d / n / "layouts.png").write_bytes(b"x")
    ran.clear()
    assert (
        pick(5) == 200
        and ran == [(n, "build", dict(size=[12.0, 9.0]))]
        and json.loads((d / n / "pick.json").read_text()) == dict(i=5, of=77)
    )
    for bad in (8, -1, "2", 1.5, True):
        assert pick(bad) == 400
    assert pick(1, "paint") == 400 and json.loads((d / n / "pick.json").read_text())["i"] == 5
    (d / n / "check.json").write_text(
        json.dumps(dict(how="sketch", facts=[], options=8, option=5, of=77)), encoding="utf-8"
    )
    q = json.loads(go("/api/site/" + n)[1])
    assert "נבנתה הצעה 6" in q["built"][0]["cap"] and any("נבנתה הצעה 6 מתוך 8" in t for t in q["notes"])
    (d / n / "check.json").write_text(
        json.dumps(
            dict(
                how="plan",
                completed=True,
                dug_m2=9,
                added_m2=4,
                facts=[],
                options=8,
                simple=8,
                option=8,
                ruled=True,
                of=77,
            )
        ),
        encoding="utf-8",
    )
    (d / n / "plan_image.png").write_bytes(b"x")
    (d / n / "ruled.png").write_bytes(b"x")
    assert (
        pick(8) == 200 and pick(9) == 400 and go("/img/" + n + "/ruled.png")[1] == b"x"
    )  # ההצעה שבלי הרשתות באה אחרי השמונה
    q = json.loads(go("/api/site/" + n)[1])
    w = {b["file"]: b["cap"] for b in q["built"]}
    assert (
        "זו ההצעה שנבנתה" in w["ruled.png"]
        and w["layouts.png"].startswith("8 ")
        and w["layouts.png"].endswith("שבלי הרשתות.")
        and any("בלי הרשתות" in t for t in q["notes"])
        and not any("הצעה 9" in t for t in q["notes"])
    )


def test_location_comes_from_the_report_or_from_the_user(web, monkeypatch):
    go, ran, d = web
    monkeypatch.setattr(s.terrain, "DEM", d / "dem")
    (d / "dem").mkdir()
    n = json.loads(go("/api/new", dict(reports=["A site (map ref. NIG 17115–20/63335–40) was dug."]))[1])["name"]
    place = lambda: json.loads(go("/api/site/" + n)[1])["place"]
    q = place()
    assert q["by"] == "report" and "17115" in q["quote"] and not q["map"] and abs(q["lat"] - 31.79) < 0.01
    (d / n / "plan.npz").write_bytes(b"x")
    assert go("/api/run", dict(name=n, step="paint", view="land"))[0] == 400  # אין מפת גבהים לאזור
    s.terrain.file(31, 34).write_bytes(b"")
    ran.clear()
    assert go("/api/run", dict(name=n, step="paint", view="land"))[0] == 200 and ran[0][2]["view"] == "land"
    assert (
        go("/api/place", dict(name=n, text="abc"))[0] == 400
        and go("/api/place", dict(name=n, text="30.88, 34.63"))[0] == 200
        and place()["by"] == "user"
        and go("/api/place", dict(name=n, text=""))[0] == 200
        and place()["by"] == "report"
        and go("/api/place", dict(name="nope", text="x"))[0] == 404
    )


def test_the_kind_of_building_comes_from_the_report_or_from_the_user(web):
    import os

    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A church was exposed. The church had a nave."]))[1])["name"]
    (d / n / "facts_1.json").write_text(json.dumps(dict(facts=[])), encoding="utf-8")
    look = lambda: json.loads(go("/api/site/" + n)[1])
    q = look()
    assert q["use"] == dict(said="church", user="") and any("כנסייה" in f["text"] for f in q["facts"])
    (d / n / "rgb.png").write_bytes(b"x")
    os.utime(d / n / "rgb.png", (1e9, 1e9))
    assert not look()["stale"]
    pick = lambda v: go("/api/use", dict(name=n, use=v))[0]
    assert (
        pick("synagogue") == 200
        and look()["use"]["user"] == "synagogue"
        and look()["stale"]
        and pick(None) == 200
        and look()["use"]["user"] is None
        and pick("") == 200
        and look()["use"]["user"] == ""
        and pick("castle") == 400
    )
    say = lambda **c: " ".join(s.labels.notes(dict(how="plan", dug_m2=1, added_m2=0, completed=True, **c)))
    assert (
        "גג דו-שיפועי" in say(use="church", hall="gable", hall_from="rule")
        and 'כתוב בדו"ח' in say(use="synagogue", hall="flat", hall_from="text")
        and "לא נמצא" in say(use="church", hall=None)
        and "אולם" not in say(use="farm", hall=None)
        and "אולם" not in say()
    )


def test_what_stood_around_comes_from_the_report_or_from_the_user(web):
    import os

    go, ran, d = web
    n = json.loads(
        go("/api/new", dict(reports=["The church was built inside the ancient city. The church had a nave."]))[1]
    )["name"]
    (d / n / "facts_1.json").write_text(json.dumps(dict(facts=[])), encoding="utf-8")
    look = lambda: json.loads(go("/api/site/" + n)[1])
    q = look()
    assert q["around"] == dict(said="city", user="") and any("בתוך עיר" in f["text"] for f in q["facts"])
    (d / n / "rgb.png").write_bytes(b"x")
    os.utime(d / n / "rgb.png", (1e9, 1e9))
    assert not look()["stale"]
    pick = lambda v: go("/api/around", dict(name=n, around=v))[0]
    assert (
        pick("fields") == 200
        and look()["around"]["user"] == "fields"
        and look()["stale"]
        and pick("") == 200
        and look()["around"]["user"] == ""
        and pick("sea") == 400
        and pick(None) == 400
    )
    m = json.loads(go("/api/new", dict(reports=["A farm on a hill."]))[1])["name"]
    assert json.loads(go("/api/site/" + m)[1])["around"] == dict(said="", user="")


def test_painting_comes_with_the_view_of_its_sources(web):
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."]))[1])["name"]
    [
        (d / n / f).write_bytes(b"x")
        for f in ("paint_mamluk_village.png", "paint_neutral_house.png", "src_neutral_house.png")
    ]
    q = {p["file"]: p["src"] for p in json.loads(go("/api/site/" + n)[1])["paints"]}
    assert (
        q["paint_mamluk_village.png"] is None
        and q["paint_neutral_house.png"]["file"] == "src_neutral_house.png"
        and go(f"/img/{n}/src_neutral_house.png")[0] == 200
    )


def test_site_has_a_name_and_examples_open_as_new_sites(web):
    go, ran, d = web
    n = json.loads(go("/api/new", dict(title="  חורבת דוגמה  ", reports=["A wall."]))[1])["name"]
    m = json.loads(go("/api/new", dict(reports=["A wall."]))[1])["name"]
    t = {q["name"]: q["title"] for q in json.loads(go("/api/sites")[1])}
    assert t[n] == "חורבת דוגמה" and ":" in t[m] and json.loads(go("/api/site/" + n)[1])["title"] == "חורבת דוגמה"
    X = json.loads(go("/api/examples")[1])
    assert {x["id"] for x in X} == {"dig", "dig_he", "house_xix", "southeast_church"} and all(
        x["title"] and x["note"] and x["source"] for x in X
    )
    ran.clear()
    k = json.loads(go("/api/example", dict(id="house_xix"))[1])["name"]
    assert (
        ran == [(k, "facts", {})]
        and (d / k / "plan_image.png").exists()
        and json.loads((d / k / "plan_user.json").read_text())["width_m"] == 26.87
        and go("/api/example", dict(id="../x"))[0] == 404
    )


def test_build_and_paint_in_one_go(web, monkeypatch):
    go, ran, d = web
    n = json.loads(
        go("/api/new", dict(reports=["A house of the Byzantine period in the Negev Highlands. It is 10 x 12 m."]))[1]
    )["name"]
    done = []
    code = [0]

    class P:
        returncode = 0

    monkeypatch.setattr(s.subprocess, "run", lambda c, **k: (done.append(c), setattr(P, "returncode", code[0]))[1] or P)
    s.JOB.update(name=n, state="running")
    s.run(n, "all", dict(size=[10.0, 12.0]))
    assert (
        [c[5].split("\\")[-1].split("/")[-1] for c in done] == ["from_report.py", "paint_period.py", "paint_period.py"]
        and [c[-1] for c in done[1:]] == ["site", "second"]
        and s.JOB["state"] == "done"
        and (s.JOB["at"], s.JOB["of"]) == (3, 3)
    )
    done.clear()
    code[0] = 1
    s.run(n, "all", {})
    assert len(done) == 1 and s.JOB["state"] == "error" and s.JOB["error"] == "FAILED"  # בנייה שנכשלה: לא מציירים
    done.clear()
    s.run(n, "facts", {})
    assert [c[0] for c in done][-1] == "ollama"
    s.JOB.update(name=None, step=None, state="idle", error=None, at=1, of=1)  # הזיכרון מתפנה גם אחרי כישלון
    ran.clear()
    assert go("/api/run", dict(name=n, step="all"))[0] == 200 and ran[0][1] == "all"


def test_the_reason_of_a_failure_is_told(web, monkeypatch):
    """כשמודל השפה נפל, המשתמש צריך לדעת מה לעשות. הסיבה נקראת מהיומן, ולכל סיבה יש משפט בדף."""
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."]))[1])["name"]
    page = bare((Path(s.__file__).parent / "index.html").read_text(encoding="utf-8"))
    for text, why in (
        ("urllib.error.HTTPError: HTTP Error 500: Internal Server Error", "LLM"),
        ("urllib.error.URLError: <urlopen error [WinError 10061]>", "LLM"),
        ("TimeoutError: timed out", "LLM"),
        ("NO_SCALE", "NO_SCALE"),
        ("TOO_BIG", "TOO_BIG"),
        ("NO_WALLS", "NO_WALLS"),
        ("COARSE", "COARSE"),
        ("NO_SIZE", "NO_SIZE"),
        ("KeyError: 3", "FAILED"),
    ):

        def fell(c, stdout=None, **k):
            stdout and (stdout.write(text), stdout.flush())
            return type("P", (), dict(returncode=1))

        monkeypatch.setattr(s.subprocess, "run", fell)
        s.JOB.update(name=n, state="running")
        s.run(n, "facts", {})
        assert s.JOB["error"] == why and why + ":'" in page
    s.JOB.update(name=None, step=None, state="idle", error=None, at=1, of=1)


def test_the_time_a_step_takes_is_learned_on_this_computer(web, monkeypatch):
    """לפני הריצה הראשונה אין הערכה. אחריה מוצג החציון, לפי אורך הדו"ח, וכישלון לא נספר."""
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall was found. " * 1600]))[1])["name"]
    clock = [1000.0]
    took = [120.0]
    code = [0]  # שני חלקים

    class P:
        returncode = 0

    def fake(c, **k):
        clock[0] += took[0]
        P.returncode = code[0]
        return P

    monkeypatch.setattr(s.subprocess, "run", fake)
    monkeypatch.setattr(s.time, "time", lambda: clock[0])
    s.run(n, "facts", {})
    assert (
        s.JOB["usual"] is None
        and json.loads((d / "_times.json").read_text()) == dict(facts=[60.0])
        and s.usual(n, "facts") == "כשתי דקות"
    )
    m = json.loads(go("/api/new", dict(reports=["A wall."]))[1])["name"]
    assert s.usual(m, "facts") == "כדקה"  # דו"ח קצר: חלק אחד
    code[0] = 1
    took[0] = 900.0
    s.run(n, "build", dict(size=[5.0, 5.0]))
    assert s.usual(n, "build") is None
    code[0] = 0
    took[0] = 95.0
    s.run(n, "build", dict(size=[5.0, 5.0]))
    s.run(n, "build", dict(size=[5.0, 5.0]))
    assert s.JOB["usual"] == "כדקה וחצי" and json.loads(go("/api/site/" + n)[1])["job"]["usual"] == "כדקה וחצי"
    [(d / n / f"facts_{i}.json").write_text('{"facts": []}', encoding="utf-8") for i in (1,)]
    took[0] = 8.0
    s.run(n, "facts", {})
    assert (
        s.usual(n, "measure") == "כ-10 שניות" and s.usual(m, "facts") == "כדקה"
    )  # הטקסט כבר נקרא: רק מדידה של התוכנית
    assert [s.labels.took(v) for v in (3, 47, 55, 100, 125, 160, 260, 640)] == [
        "כ-10 שניות",
        "כ-50 שניות",
        "כדקה",
        "כדקה וחצי",
        "כשתי דקות",
        "כשתי דקות וחצי",
        "כ-4 דקות",
        "כ-11 דקות",
    ]
    s.JOB.update(name=None, step=None, state="idle", error=None, at=1, of=1, usual=None)
    assert n in [q["name"] for q in json.loads(go("/api/sites")[1])] and "_times" not in go("/api/sites")[1].decode()


def test_two_periods_must_be_chosen_before_painting_in_one_go(web):
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["Mamluk and Byzantine periods."]))[1])["name"]
    F = [
        dict(kind="period", name=p, v=[], quote=q, loc="", src=1)
        for p, q in (("Mamluk", "Mamluk"), ("Early Roman", "Early Roman"))
    ]
    (d / n / "facts_1.json").write_text(json.dumps(dict(facts=F)), encoding="utf-8")
    c, b = go("/api/run", dict(name=n, step="all"))
    assert (
        c == 400
        and json.loads(b)["error"] == "choose"
        and go("/api/run", dict(name=n, step="all", period="mamluk_village"))[0] == 200
    )


def test_report_is_one_file_without_code_and_escapes_the_text(web):
    from PIL import Image

    go, ran, d = web
    n = json.loads(
        go("/api/new", dict(title="<b>אתר</b>", reports=["A cistern <script>alert(1)</script> was found."]))[1]
    )["name"]
    D = d / n
    [
        Image.new("RGB", (90, 60), c).save(D / f)
        for f, c in (
            ("rgb.png", "red"),
            ("src.png", "blue"),
            ("paint_neutral.png", "green"),
            ("src_neutral.png", "white"),
        )
    ]
    (D / "facts_1.json").write_text(
        json.dumps(
            dict(
                facts=[
                    dict(
                        kind="feature",
                        name="cistern",
                        v=[],
                        quote="A cistern <script>alert(1)</script> was found",
                        loc="",
                        src=1,
                    )
                ]
            )
        ),
        encoding="utf-8",
    )
    (D / "check.json").write_text(json.dumps(dict(how="sketch", sized=False, facts=[])), encoding="utf-8")
    (D / "features.json").write_text(
        json.dumps([dict(name="mosaic", placed=False, why="סיבה <i>"), dict(name="tower", placed=False)]),
        encoding="utf-8",
    )
    (D / "paint_neutral.json").write_text(
        json.dumps(
            dict(
                period="neutral",
                why="",
                used=[dict(what="צמר", grade="regional", source="Book, https://example.org/a?b=1&c=2", unknown="צבע")],
            )
        ),
        encoding="utf-8",
    )
    c, b = go("/api/export/" + n)
    t = b.decode()
    assert c == 200
    assert (
        "<script" not in t
        and "&lt;b&gt;" in t
        and t.count("data:image/jpeg") == 4
        and 'src="/' not in t
        and "בור מים" in t
        and "לא נבנה: סיבה &lt;i&gt;<" in t
        and ">לא נבנה<" in t
        and "מאתר אחר מהתקופה" in t
        and "המחשה בלבד" in t
        and 'href="https://example.org/a' in t
        and go("/api/export/nope")[0] == 404
    )


def test_the_colour_of_the_ground_is_in_the_key_only_when_there_is_a_height_map(web, monkeypatch):
    import export, render3d
    from PIL import Image

    go, ran, d = web
    monkeypatch.setattr(s.terrain, "DEM", d / "dem")
    (d / "dem").mkdir()
    n = json.loads(go("/api/new", dict(reports=["A site (map ref. NIG 17115–20/63335–40) was dug."]))[1])["name"]
    Image.new("RGB", (9, 6)).save(d / n / "src.png")
    key = lambda: "פני השטח, ממפת גבהים</span>" in go("/api/export/" + n)[1].decode()
    assert not key()
    s.terrain.file(31, 34).write_bytes(b"")
    assert key() and export.LAND == "#%02x%02x%02x" % tuple(render3d.SRC[6])


def test_a_hebrew_report_is_read_from_its_translation(web):
    """העובדות נקראות מהתרגום, המשתמש רואה את המשפט המקורי בעברית, ומשפט שלא תורגם בביטחון מוצג לו ולא משתתף."""
    import zlib
    from PIL import Image

    go, ran, d = web
    he = ["בחצר נחצב בור מים.", "נמצאה <b>גת</b> גדולה."]
    n = json.loads(go("/api/new", dict(reports=[" ".join(he)]))[1])["name"]
    D = d / n
    assert json.loads(go("/api/site/" + n)[1])["facts"] == []
    (D / "english_1.json").write_text(
        json.dumps(
            dict(
                of=zlib.crc32((D / "report_1.txt").read_bytes()),
                parts=[
                    [he[0], "A cistern was hewn in the courtyard.", True],
                    [he[1], "A winepress of 7 m was found.", False],
                ],
            )
        ),
        encoding="utf-8",
    )
    (D / "facts_1.json").write_text('{"facts": []}', encoding="utf-8")
    q = json.loads(go("/api/site/" + n)[1])
    assert (
        [(f["name"], f["he"]) for f in q["facts"]] == [("cistern", he[0])]
        and q["lost"] == [he[1]]
        and q["facts"][0]["quote"].startswith("A cistern")
    )
    Image.new("RGB", (90, 60), "red").save(D / "rgb.png")
    t = go("/api/export/" + n)[1].decode()
    assert he[0] in t and "תורגם לאנגלית במודל שפה מקומי" in t and "ולא השתתפו: 1" in t


def test_rooms_named_in_the_report_are_shown_on_the_plan(web):
    """המשפט המקורי בעברית ליד המספר שבתמונה, החתך, והבדיקה של מספר החדרים בכל הקומות."""
    import zlib
    from PIL import Image

    go, ran, d = web
    he = "בצפון שלושה חדרים קטנים."
    en = "Three small rooms lay on the north"
    n = json.loads(go("/api/new", dict(reports=[he]))[1])["name"]
    D = d / n
    (D / "english_1.json").write_text(
        json.dumps(dict(of=zlib.crc32((D / "report_1.txt").read_bytes()), parts=[[he, en + ".", True]])),
        encoding="utf-8",
    )
    (D / "facts_1.json").write_text(
        json.dumps(dict(facts=[dict(kind="room", v=[], quote=en, loc="N", n=3, word="small", src=1)])), encoding="utf-8"
    )
    (D / "check.json").write_text(json.dumps(dict(how="sketch", facts=[])), encoding="utf-8")
    [Image.new("RGB", (90, 60), "red").save(D / f) for f in ("rgb.png", "rooms.png", "section.png")]
    (D / "built.json").write_text(
        json.dumps(
            dict(
                links=[dict(quote=en, rooms=3, area=21.5)],
                rows=[dict(what="חדרים בכל הקומות", asked="14", built="13", ok=False)],
            )
        ),
        encoding="utf-8",
    )
    q = json.loads(go("/api/site/" + n)[1])
    c = {b["file"]: b["cap"] for b in q["built"]}
    assert (
        [f["he"] for f in q["facts"]] == [he]
        and list(c) == ["rgb.png", "rooms.png", "section.png"]
        and he in c["rooms.png"]
        and '21.5 מ"ר יחד' in c["rooms.png"]
        and q["check"]["facts"][-1]["ok"] is False
    )
    # השרת מגיש רק קבצים מרשימה, וכל תמונה שהדף מציג צריכה להיות בה
    assert all(go(f"/img/{n}/{f}")[0] == 200 for f in c)
    t = go("/api/export/" + n)[1].decode()
    assert t.count("data:image/jpeg") == 3 and "חדרים בכל הקומות" in t and "class=no" in t


def test_health_says_what_is_missing(web, monkeypatch, tmp_path):
    go, ran, d = web
    monkeypatch.setenv("HF_HOME", str(tmp_path / "none"))
    monkeypatch.setattr(s.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError()))
    q = s.health()
    assert q["llm"] == "off" and q["painter"] == "none" and q["ready"] is False


def reviewed(go, d):
    """אתר בנוי עם תוכנית וציור אחד, ובלי בדיקה."""
    n = json.loads(go("/api/new", dict(reports=["A cistern was found."]))[1])["name"]
    im = s.Image.new("RGB", (40, 30), "white")
    for f in ("plan_image.png", "plan_walls.png", "rgb.png", "found.png", "paint_neutral.png"):
        im.save(d / n / f)
    (d / n / "facts_1.json").write_text('{"facts": []}', encoding="utf-8")
    a = dict(how="plan", facts=[], completed=True, dug_m2=50.0, added_m2=30.0, options=8)
    (d / n / "check.json").write_text(json.dumps(a), encoding="utf-8")
    return n


def test_who_knows_the_site_can_say_what_fits(web):
    go, ran, d = web
    n = reviewed(go, d)
    get = lambda: json.loads(go("/api/site/" + n)[1])["review"]
    say = lambda **a: go("/api/review", dict(dict(name=n, answers=dict(walls="part"), role="dug", note=" a <b> "), **a))
    assert get() == dict(ask=["scale", "walls", "what", "plan", "look", "paint"], old=False)
    assert say()[0] == 200
    q = get()
    assert (q["answers"], q["role"], q["note"], q["old"]) == (dict(walls="part"), "dug", "a <b>", False)
    # מה שלא ברשימה נדחה, והתשובות הקודמות נשארות
    for a in (dict(role=None), dict(role="me"), dict(answers=dict(roof="yes")), dict(answers=dict(walls="maybe"))):
        assert say(**a)[0] == 400
    assert say(answers=["walls"])[0] == say(answers=dict(walls=["yes"]))[0] == 400 and get() == q
    # בנייה חדשה אחרי הבדיקה: התשובות נשארות, והדף אומר שהן על גרסה קודמת
    t = (d / n / "review.json").stat().st_mtime + 5
    s.os.utime(d / n / "rgb.png", (t, t))
    assert get()["old"] is True
    assert say(answers={}, note=" ", role=None)[0] == 200 and not (d / n / "review.json").exists()


def test_without_proposed_walls_nobody_is_asked_about_them(web):
    """מבנה שמצויר שלם, או תוכנית גדולה שלא הושלמה."""
    go, ran, d = web
    n = reviewed(go, d)
    (d / n / "paint_neutral.png").unlink()
    for more in (dict(completed=True, whole=True), dict(completed=False)):
        a = dict(how="plan", facts=[], dug_m2=50.0, added_m2=0.0, **more)
        (d / n / "check.json").write_text(json.dumps(a), encoding="utf-8")
        assert json.loads(go("/api/site/" + n)[1])["review"]["ask"] == ["scale", "walls", "what", "look"]


def test_the_report_says_what_was_checked_and_by_whom(web):
    go, ran, d = web
    n = reviewed(go, d)
    page = lambda: go("/api/export/" + n)[1].decode()
    nobody = "השחזור לא נבדק בידי ארכאולוג."
    assert nobody in page() and "מה אמר מי שבדק" not in page()
    a = dict(name=n, answers=dict(walls="no", scale="yes"), role="arch", note="<script>x</script>")
    assert go("/api/review", a)[0] == 200
    t = page()
    assert nobody not in t and "<script>x" not in t and "&lt;script&gt;x" in t and "גרסה קודמת" not in t
    assert t.index("קנה המידה והצפון") < t.index("הקירות שנמצאו בתוכנית</td><td class=no>לא מתאים")
    # מי שאינו מהתחום יכול לענות, אבל אז השחזור עדיין לא נבדק בידי ארכאולוג
    assert go("/api/review", dict(a, role="other"))[0] == 200
    assert nobody in page() and "לא מתחום הארכאולוגיה" in page()


def test_who_got_the_report_by_mail_can_answer_without_the_app(web):
    """שאלה בכל שורה, עם מספר. אחרי תשובה של ארכאולוג השאלות יורדות, ותשובה של מי שלא מהתחום לא מורידה אותן."""
    go, ran, d = web
    n = reviewed(go, d)
    ask = json.loads(go("/api/site/" + n)[1])["review"]["ask"]
    here = lambda: go("/api/export/" + n)[1].decode()
    rows = lambda: re.findall(r"<tr><td>(\d)</td><td>([^<]+)</td><td class=blank></td></tr>", here())
    want = [(str(i), html.escape(s.labels.ASKED[k])) for i, k in enumerate(ask, 1)]
    assert rows() == want and len(want) == 6
    assert ", ".join(s.labels.ANSWER.values()) in here()
    say = lambda role: go("/api/review", dict(name=n, answers=dict(walls="no"), role=role, note=""))[0]
    assert say("other") == 200 and rows() == want
    assert say("dug") == 200 and rows() == []


def test_only_counts_of_the_checks_leave_the_computer(tmp_path):
    import reviews

    for i, (role, w) in enumerate((("dug", "yes"), ("arch", "part"), ("other", "yes"))):
        (tmp_path / f"iaa_{i}").mkdir()
        q = dict(answers=dict(walls=w), role=role, note="secret" if i else "", date="1.1.2027")
        (tmp_path / f"iaa_{i}/review.json").write_text(json.dumps(q), encoding="utf-8")
    q = reviews.count(tmp_path, "iaa_")
    assert (q["sites"], q["dug"], q["with_note"], q["others"]) == (2, 1, 1, 1) and "secret" not in str(q)
    assert q["answers"]["walls"] == dict(yes=1, part=1, no=0, unknown=0) and reviews.count(tmp_path, "x")["sites"] == 0


def test_health_finds_the_names_of_the_networks():
    """השרת קורא את השמות מתוך הקוד כטקסט. פעם שינוי של גרשיים הסתיר אותם, והדף היה אומר שהרשתות לא מותקנות."""
    import from_report

    assert s.used() == [from_report.WEIGHTS, from_report.SKETCHER]


def test_periods_read_as_hebrew_and_unknown_names_stay():
    import labels as l

    f = lambda n: l.fact(dict(kind="period", name=n, v=[]))
    assert (
        f("Byzantine period") == "תקופה · ביזנטית"
        and f("Iron Age II") == "תקופה · הברזל 2"
        and f("Late Antique") == "תקופה · Late Antique"
    )


def test_painting_names_read_as_hebrew():
    import labels, period

    S = period.sheets()
    assert labels.painting("iron_age_judah", S, dict(kept=0.974, openings=19, there=18)).endswith(
        "כל האתר · נשמרו בו 97% מקווי המבנה ו-18 מ-19 הפתחים"
    )
    assert labels.painting("iron_age_judah", S, dict(kept=0.974, openings=0, there=0)).endswith(
        "97% מקווי המבנה"
    ) and labels.painting("iron_age_judah", S, dict(kept=None, openings=2, there=2)).endswith("נשמרו בו 2 מ-2 הפתחים")
    assert (
        labels.painting("iron_age_judah", S) == "תקופת הברזל, לפי יהודה · כל האתר"
        and labels.painting("byzantine_negev_house", S) == "תקופה ביזנטית, לפי הר הנגב · המבנה מקרוב"
    )
    high = labels.painting("byzantine_negev_front", S, dict(raised=6))
    assert (
        "המצלמה עלתה 6 מ" in high
        and "בגובה העיניים" not in high
        and labels.painting("byzantine_negev_front", S, dict(raised=0)).endswith("מול הכניסה, בגובה העיניים")
    )
    assert labels.fact(dict(kind="material", v=[], name="basalt")) == "חומר הקירות · בזלת"


def test_the_reason_for_the_period_reads_as_hebrew():
    import labels, period, re

    S = period.sheets()
    U = [dict(kind="period", name="persian", src=1)]
    say = [
        period.choose(U)[2],
        *(
            period.choose([dict(kind="period", name=n, src=1)])[2]
            for n in ("byzantine", "twelfth century CE", "fourth century CE", "fourth century")
        ),
        *(f'הוצהר בדו"ח; פרטי הבנייה מאזור {S[k]["region"]}' for k in S),
    ]
    assert (
        all(not re.search("[a-zA-Z]", labels.why(t, S)) for t in say)
        and labels.why(say[0], S).endswith("פרסית")
        and labels.why('הדו"ח לא מצהיר על תקופה', S) == 'הדו"ח לא מצהיר על תקופה'
    )


def test_the_turning_model_is_served_and_also_stands_alone(web):
    import mesh, numpy as np, scene as sc

    go, ran, d = web
    n = json.loads(go("/api/new", dict(title="<b>בית</b>", reports=["A cistern was found."]))[1])["name"]
    assert json.loads(go("/api/site/" + n)[1])["model"] is None and go("/api/model/" + n)[0] == 404
    S = sc.Scene(6.0, 6.0, 0.125, 3)
    m = np.zeros(S.n, bool)
    m[8:20, 8:30] = True
    S.add(m, 0.0, 3.0, sc.WALL, sc.EXC)
    b = mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3)))
    (d / n / "model.bin").write_bytes(b)
    assert (
        json.loads(go("/api/site/" + n)[1])["model"]["file"] == "model.bin"
        and go("/api/model/" + n) == (200, b)
        and go("/api/model/../x")[0] == 404
    )
    import base64

    c, t = go("/api/model_page/" + n)
    t = t.decode()
    assert (
        c == 200
        and base64.b64encode(b).decode() in t
        and "&lt;b&gt;" in t
        and "http" not in t.split("<script id")[0]
        and "fetch(" not in t
        and 'src="' not in t
    )  # שום דבר לא נטען מבחוץ
    page = bare(go("/")[1].decode())
    assert "constMODEL=" in page and ".mbar{" in page and "/*VIEWER*/" not in page and "/*MODEL_CSS*/" not in page


def test_the_saved_files_name_the_height_map_only_when_the_ground_comes_from_it(web, monkeypatch):
    """בלי השורה הזאת אסור לפרסם שטח שנוצר מהמפה."""
    import mesh, numpy as np, scene as sc

    go, ran, d = web
    monkeypatch.setattr(s.terrain, "DEM", d / "dem")
    (d / "dem").mkdir()
    n = json.loads(go("/api/new", dict(reports=["A site (map ref. NIG 17115–20/63335–40) was dug."]))[1])["name"]
    S = sc.Scene(6.0, 6.0, 0.125, 3)
    S.add(np.ones(S.n, bool), 0.0, 3.0, sc.WALL, sc.EXC)
    (d / n / "model.bin").write_bytes(mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3))))
    named = lambda: ["© DLR e.V. 2010-2014" in go(f"/api/{p}/{n}")[1].decode() for p in ("model_page", "export")]
    assert named() == [False, False]
    s.terrain.file(31, 34).write_bytes(b"")
    assert named() == [True, True]


def test_a_plan_of_the_whole_building_is_not_called_excavated_and_has_no_options():
    import export, mesh, numpy as np, scene as sc

    S = sc.Scene(6.0, 6.0, 0.125, 3)
    m = np.zeros(S.n, bool)
    m[8:20, 8:30] = True
    S.add(m, 0.0, 3.0, sc.WALL, sc.EXC)
    a = mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3)))
    S.whole = True
    b = mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3)))
    assert (
        "whole" not in export.head(a)
        and export.head(b)["whole"] is True
        and export.head(b)["arrays"] == mesh.unpack(b)[0]["arrays"]
    )
    tag = lambda *q: export.model_page(*q).split('class="tag">')[1].split("<")[0]
    assert (
        "אפשרויות" in tag(a, "x")
        and "הקירות מהתוכנית" in tag(b, "x")
        and "options" in tag(a, "x", "", "en")
        and "walls from the plan" in tag(b, "x", "", "en")
    )
    js = bare((Path(export.__file__).parent / "viewer.js").read_text(encoding="utf-8"))
    assert js.count("whole:[") == 2 and "if(v.info.whole)" in js
    # משפטים של הדו"ח נכנסים לקובץ, ולכן כתוב בו שלפרסום צריך אישור
    S.places = [dict(name="L7", says=[dict(src=1, text="A wall.")], more=0, at=[(2.0, 2.0)])]
    p = mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3)))
    assert "בעלי הזכויות" in export.model_page(p, "x") and "permission of its owners" in export.model_page(
        p, "x", "", "en"
    )
    assert "בעלי הזכויות" not in export.model_page(b, "x") + export.model_page(p, "x", free=True)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_a_tall_tree_does_not_stretch_the_cut():
    """המחוון של החתך נגמר בראש המבנה. פעם הוא נגמר בראש העץ הגבוה, ורוב התנועה שלו לא שינתה כלום."""
    import export, mesh, numpy as np, scene as sc

    S = sc.Scene(6.0, 6.0, 0.125, 3)
    m = np.zeros(S.n, bool)
    m[8:20, 8:30] = True
    S.add(m, 0.0, 3.0, sc.WALL, sc.EXC)
    t = np.zeros(S.n, bool)
    t[30:34, 30:34] = True
    S.add(t, 0.0, 15.0, sc.LEAF, sc.MOOD)
    h, q = mesh.unpack(mesh.pack(S, np.zeros((20, 3)), np.zeros((7, 3))))
    assert h["top"] == 15.0
    js = (Path(export.__file__).parent / "viewer.js").read_text(encoding="utf-8")
    assert "v.info.top" not in js and "Math.ceil(v.tall" in js
    f = js[js.index("  function tallest(") :]
    f = f[: f.index("\n  }\n") + 4]
    run = f"{f};const b=Uint8Array.from(Buffer.from('{q.tobytes().hex()}','hex')).buffer;console.log(tallest(b,0,{len(q)},{h['unit']}))"
    got = subprocess.run(["node", "-e", run], capture_output=True, text=True, timeout=60)
    assert got.returncode == 0 and abs(float(got.stdout) - 3.0) < 0.05, got.stderr[-500:]


def test_every_part_that_the_model_page_makes_has_a_style():
    """השמות ב-viewer.js הם השמות שב-MODEL_CSS. בלי העיצוב המספרים מהדו"ח עומדים מתחת למודל, ולא מעל המקום שלהם."""
    import export

    js = bare((Path(export.__file__).parent / "viewer.js").read_text(encoding="utf-8"))
    made = set(re.findall(r"E\('(?:div|span|p|label)',[^,]*,'(\w+)'\)", js))
    made |= set(re.findall(r"classList\.(?:add|toggle)\('(\w+)'\)", js))
    assert {"mbar", "mpins", "pcard", "far"} <= made
    assert not [k for k in made if not re.search(rf"\.{k}\b", export.MODEL_CSS)]


def test_report_files_are_opened_on_this_computer(web):
    """txt, docx ו-pdf נפתחים לטקסט. העמודים של ה-PDF מוגשים רק לפי מזהה, ונשארים רק הקבצים האחרונים."""
    import base64
    from test_open_file import TEXT, body, make_pdf, word

    go, ran, d = web
    send = lambda name, b: go("/api/open", dict(name=name, data="data:x;base64," + base64.b64encode(b).decode()))
    f = make_pdf(
        d / "a.pdf", [body(TEXT), [("image", 60, 300, 400, 380), (60, 280, 9, "Fig. 1. Plan of the building.")]]
    ).read_bytes()
    c, b = send("report.PDF", f)
    q = json.loads(b)
    assert (
        c == 200
        and q["pages"] == 2
        and q["plan"] == 2
        and "flagstones" in q["text"]
        and len(q["pictures"][1]) == 1
        and re.fullmatch("[a-f0-9]{16}", q["id"])
    )
    c, b = go(f"/leaf/{q['id']}/t_1.png")
    assert c == 200 and b[:4] == b"\x89PNG"
    c, b = go(f"/leaf/{q['id']}/p_2.png")
    assert c == 200 and b[:4] == b"\x89PNG"
    assert (
        all(
            go(f"/leaf/{q['id']}/{x}")[0] == 404
            for x in ("p_3.png", "t_9.png", "file.pdf", "text.json", "../a.pdf", "%2e%2e/a.pdf")
        )
        and go("/leaf/../a.pdf")[0] == 404
        and go("/leaf/0123456789abcdef/t_1.png")[0] == 404
    )
    assert json.loads(send("a.docx", word(d / "a.docx", "<w:p><w:r><w:t>One wall.</w:t></w:r></w:p>").read_bytes())[1])[
        "text"
    ] == "One wall." and json.loads(send("a.txt", "קיר אחד.".encode())[1]) == dict(text="קיר אחד.", cut=False, id=None)
    import io, zipfile
    from PIL import Image

    w = word(d / "b.docx", "<w:p><w:r><w:t>One wall.</w:t></w:r></w:p>")
    k = io.BytesIO()
    Image.new("L", (400, 300), 9).save(k, "PNG")
    z = zipfile.ZipFile(w, "a")
    z.writestr("word/media/image1.png", k.getvalue())
    z.close()
    m = json.loads(send("b.docx", w.read_bytes())[1])
    assert (
        m["unit"] == "picture"
        and m["plan"] == 1
        and go(f"/leaf/{m['id']}/p_1.png")[0] == 200
        and go(f"/leaf/{m['id']}/p_2.png")[0] == 404
    )
    assert (
        all(
            send(n, b)[0] == 400
            for n, b in (("a.exe", b"MZ"), ("a.pdf", b"not a pdf"), ("a.docx", b"not a zip"), ("noend", b"x"))
        )
        and go("/api/open", dict(name="a.txt", data="%%%"))[0] == 400
        and go("/api/open", dict(name="a.txt"))[0] == 400
    )
    [send("b.pdf", f) for _ in range(s.KEEP + 1)]
    assert (
        len(list((d / "_open").iterdir())) == s.KEEP
        and go(f"/leaf/{q['id']}/t_1.png")[0] == 404
        and not ran
        and json.loads(go("/api/sites")[1]) == []
    )


def test_the_app_knows_which_network_files_it_needs():
    """שם הרשת יכול לכלול גם צעד וסגנון. הם לא קובץ."""
    assert (
        s.networks("facts_v2_s0.pt") == ["facts_v2_s0"]
        and s.networks("plain_v5_s0_h4+facts_v3_s0@700~2,4,a,4.pt")
        == s.networks("plain_v5_s0_h4+facts_v3_s0@800x8.pt")
        == ["plain_v5_s0_h4", "facts_v3_s0"]
        and s.networks("regress_s0x8") == ["regress_s0"]
    )


def test_another_version_of_a_painting(web):
    """גרסה אחרת היא אותו מבט עם רעש התחלתי אחר. מספר לא תקין נדחה, והגרסה כתובה מתחת לציור."""
    go, ran, d = web
    n = json.loads(go("/api/new", dict(reports=["A wall."]))[1])["name"]
    (d / n / "plan.npz").write_bytes(b"x")
    ran.clear()
    paint = lambda **k: go("/api/run", dict(name=n, step="paint", view="house", **k))[0]
    assert (
        paint(seed=3) == 200
        and ran[-1][2]["seed"] == 3
        and s.commands(n, "paint", ran[-1][2])[0][1][-2:] == ["--seed", "3"]
    )
    assert paint() == 200 and "seed" not in ran[-1][2] and "--seed" not in s.commands(n, "paint", ran[-1][2])[0][1]
    assert [paint(seed=v) for v in (0, 6, "2", 1.5, True)] == [400] * 5
    import labels, period

    S = period.sheets()
    k = next(iter(S))
    assert "גרסה 2" in labels.painting(k + "_house", S, dict(seed=2)) and "גרסה" not in labels.painting(
        k + "_house", S, dict(seed=1)
    ) + labels.painting(k + "_house", S, {})


def test_the_numbers_of_the_plan_are_shown_with_what_the_reports_say(web):
    go, ran, d = web
    n = json.loads(
        go(
            "/api/new",
            dict(reports=["A pit (L12) was found. L99 was a floor.", "L12 was sealed."], plan=dict(data=png())),
        )[1]
    )["name"]
    site = lambda: json.loads(go("/api/site/" + n)[1])
    look = lambda: site()["loci"]
    assert look() == [] and site()["apart"] is None
    (d / n / "plan.json").write_text(
        json.dumps(
            dict(
                ok=True,
                bar_m=10,
                bar_found=True,
                north="up",
                fits=True,
                loci=[
                    dict(kind="L", num="12", x=0.25, y=0.5, row=3.0, col=4.0),
                    dict(kind="W", num="7", x=0.1, y=0.1, row=0.0, col=0.0),
                ],
            )
        )
    )
    (d / n / "plan_walls.png").write_bytes(b"x")
    assert look() == [
        dict(
            name="L12",
            at=[[0.25, 0.5]],
            says=[dict(src=1, text="A pit (L12) was found."), dict(src=2, text="L12 was sealed.")],
            more=0,
        )
    ]
    q = site()["apart"]  # ומה כתוב רק באחד מהם
    assert (q["both"], q["pairs"], q["plan"]) == (1, [], [dict(name="W7", at=[[0.1, 0.1]])])
    assert [r["name"] for r in q["report"]] == ["L99"] and "רק על התוכנית: מספר אחד" in q["say"]
    page = bare(go("/")[1].decode())
    assert 'id="locibox"' in page and "spots(s)" in page and 'id="cutnote"hidden' in page and "fix&&p.section" in page

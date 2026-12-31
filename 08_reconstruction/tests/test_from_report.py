import argparse, json, sys
from pathlib import Path
import numpy as np, pytest
from PIL import Image

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
import from_report as fr, render3d as rd

TEXT = "The house stands on the north side of a court. Three large rooms stand on the north of the court. A narrow passage lies on the west of the three large rooms. The large rooms had two storeys. A cistern was found in the court. The building is dated to the Byzantine period, in the Negev."


def fact(kind, quote, **k):
    return dict(kind=kind, v=[], quote=quote, src=1, **k)


def space(i, quote, kind, side="", of="building", anchor=None, n=1):
    return dict(
        id=i, quote=quote, kind=kind, count=n, length_m=None, width_m=None, side=side, of=of, anchor=anchor, between=[]
    )


@pytest.fixture
def site(tmp_path, monkeypatch):
    class Fast:
        def __init__(self, S):
            self.S = S

        def shoot(self, *a, **k):
            z = np.arange(1.0, 65).reshape(8, 8)
            return dict(
                rgb=np.zeros((8, 8, 3), np.uint8),
                depth=z,
                mat=np.zeros((8, 8), np.uint8),
                src=np.zeros((8, 8), np.uint8),
                normal=np.zeros((8, 8, 3)),
            )

    import sure

    monkeypatch.setattr(sure, "load", lambda name="trust": {})
    monkeypatch.setattr(fr, "SITES", tmp_path)
    monkeypatch.setattr(rd, "Render", Fast)
    d = tmp_path / "a"
    d.mkdir()
    (d / "report_1.txt").write_text(TEXT, encoding="utf-8")
    F = [
        fact("period", "dated to the Byzantine period", name="Byzantine"),
        fact("feature", "A cistern was found in the court", name="cistern", where="court"),
        fact("feature", "The large rooms had two storeys", name="upper_story", where=""),
    ]
    (d / "facts_1.json").write_text(json.dumps(dict(facts=F, rejected=0)), encoding="utf-8")
    (d / "rel_1.json").write_text(
        json.dumps(
            dict(
                spaces=[
                    space(1, "the north side of a court", "court"),
                    space(2, "Three large rooms stand on the north of the court", "room", "N", "space", 1, 3),
                    space(3, "A narrow passage lies on the west of the three large rooms", "passage", "W", "space", 2),
                ]
            )
        ),
        encoding="utf-8",
    )
    return d, lambda **k: fr.main(
        argparse.Namespace(
            **dict(dict(name="a", reports=[str(d / "report_1.txt")], size=None, reuse=False, facts_only=False), **k)
        )
    )


def test_text_without_sizes_becomes_a_house_by_its_relations(site):
    d, run = site
    run(facts_only=True)
    q = json.loads((d / "layout.json").read_text(encoding="utf-8"))
    assert q["how"] == "relate" and len(q["spaces"]) == 3 and not (d / "plan.npz").exists()
    run()
    c = json.loads((d / "check.json").read_text(encoding="utf-8"))
    assert c["how"] == "relate" and all(q["ok"] for q in c["facts"]) and c["guessed"] == 4 and not c["sized"]
    J = json.loads((d / "facts.json").read_text(encoding="utf-8"))
    assert J["places"] == ["byzantine_negev"] and J["arched"] is False
    (w, full, court), more = fr.load_plan(d)
    assert w.any() and court.any() and more["crisp"] and more["fence"].any() and more["upper"].any()
    from scipy import ndimage as ni

    L, n = ni.label(full & ~w & ~court)
    up = [bool(more["upper"][L == i].mean() > 0.5) for i in range(1, n + 1)]
    assert n == 4 and sum(up) == 3  # שלושת החדרים בשתי קומות, המעבר לא
    P = {f["name"]: f for f in json.loads((d / "features.json").read_text(encoding="utf-8"))}
    assert P["cistern"]["placed"] and P["upper_story"]["placed"] and P["upper_story"]["assumed"] == []


def test_same_facts_reuse_the_plan_and_a_cancelled_quote_is_ignored(site):
    d, run = site
    run()
    a = (d / "plan.npz").stat().st_mtime_ns
    run(reuse=True)
    assert (d / "plan.npz").stat().st_mtime_ns == a
    (d / "drop.json").write_text(
        json.dumps(["1|room||A narrow passage lies on the west of the three large rooms"]), encoding="utf-8"
    )
    run(reuse=True)
    assert (d / "plan.npz").stat().st_mtime_ns != a and len(
        json.loads((d / "check.json").read_text(encoding="utf-8"))["facts"]
    ) == 2


def test_the_user_can_build_another_proposal(site, monkeypatch):
    d, run = site
    run()
    read = lambda f: json.loads((d / f).read_text(encoding="utf-8"))
    c = read("check.json")
    G = np.load(d / "options.npz")
    P = G["plan"].copy()
    G.close()
    assert c["option"] == 0 and c["options"] == len(P) > 2 and (fr.load_plan(d)[0][0] == P[0][0]).all()
    monkeypatch.setattr(fr, "related", lambda *a: pytest.fail("המודל רץ שוב"))
    (d / "pick.json").write_text(json.dumps(dict(i=2, of=c["of"])))
    run(reuse=True)
    k = read("check.json")
    (w, *_), more = fr.load_plan(d)
    assert (
        k["option"] == 2
        and (w == P[2][0]).all()
        and more["fence"] is not None
        and all(q["ok"] is not None for q in k["facts"])
    )
    a = (d / "plan.npz").stat().st_mtime_ns
    run(reuse=True)
    assert (d / "plan.npz").stat().st_mtime_ns == a  # אותה בחירה לא נכתבת שוב
    for bad in (dict(i=1, of=c["of"] + 1), dict(i=99, of=c["of"])):
        (d / "pick.json").write_text(json.dumps(bad))
        run(reuse=True)
        assert read("check.json")["option"] == 0  # בחירה מתוך הצעות אחרות לא תקפה


def test_share_of_proposals_with_a_wall_within_half_a_metre():
    import from_plan as fp

    V = np.zeros((4, 20, 20), bool)
    V[0, :, 5] = V[1, :, 7] = V[2, :, 12] = True
    q = fp.share(V)
    assert q[9, 5] == 50 and q[9, 3] == 25 and q[9, 12] == 25 and q[9, 17] == 0 and q.dtype == np.uint8


def test_the_agreement_map_moves_with_the_proposal():
    a = np.arange(30.0).reshape(5, 6)
    assert (
        (fr.moved(a, 1, -2)[1:, :4] == a[:4, 2:]).all()
        and fr.moved(a, 1, -2)[0].sum() == 0
        and fr.moved(a, 9, 0).sum() == 0
        and (fr.moved(a, 0, 0) == a).all()
    )


@pytest.fixture
def dig(site, monkeypatch):
    """אתר עם תוכנית חפירה מצוירת. קריאת התוויות וההשלמה מוחלפות, כדי שלא יידרשו מודל השפה וכרטיס המסך."""
    import draw_plan as dp, from_plan as fp
    from scipy import ndimage as ni

    d, run = site
    w = np.zeros((128, 128), bool)
    w[30:70, 30:33] = w[30:33, 30:80] = w[30:60, 54:57] = True
    im, q = dp.draw(
        w, [ni.binary_dilation(np.eye(128, dtype=bool) & False)], [(6, 6), (21, 6), (21, 19), (6, 19)], s=40, seed=1
    )
    im.save(d / "plan_image.png")
    q = dict(q)
    monkeypatch.setattr(fp, "read", lambda p: json.loads(json.dumps(q, default=float)))
    monkeypatch.setattr(fr.subprocess, "run", lambda *a, **k: None)

    def around(r, F, seed=3):
        g, free, _ = r
        s = ((128 - g.shape[0]) // 2, (128 - g.shape[1]) // 2)
        v = fp.put(g, *s)
        t = np.zeros_like(v)
        y, x = np.where(v)
        t[y.min() : y.max() + 1, x.min() : x.max() + 1] = True
        o = t & ~ni.binary_erosion(t, iterations=3) | v
        p = np.roll(o, 4, 1) | v
        return (
            [
                (0.0, (o, t, np.zeros_like(t)), v, s),
                (0.0, (np.roll(o, 1, 1), np.roll(t, 1, 1), np.zeros_like(t)), np.roll(v, 1, 1), (s[0], s[1] + 1)),
            ],
            np.stack([o, o, o, p]),
            None,
        )

    monkeypatch.setattr(fr, "around", around)
    return d, run, q


@pytest.mark.skipif(
    not (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists(), reason="המודל של שלב 07 לא הותקן"
)
def test_the_plan_remembers_whether_the_networks_were_told_anything(dig):
    """הכיול של האחוזים תלוי בזה (sure.helped). בדו"ח הזה אין דבר שהרשתות יודעות לקרוא, ומידות חוץ הן עובדה."""
    d, run, _ = dig
    run(facts_only=True)
    for size, told in ((None, False), ([14.0, 10.0], True)):
        run(size=size)
        z, G = np.load(d / "plan.npz"), np.load(d / "options.npz")
        assert bool(z["told"]) == told and G["told"].tolist() == [told] * len(G["plan"])
        z.close(), G.close()


@pytest.mark.skipif(
    not (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists(), reason="המודל של שלב 07 לא הותקן"
)
def test_excavated_plan_sets_the_walls_and_the_text_does_not_move_them(dig):
    d, run, q = dig
    run(facts_only=True)
    s = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    assert (
        s["ok"]
        and s["bar_found"]
        and s["fits"]
        and (d / "plan_walls.png").exists()
        and json.loads((d / "layout.json").read_text(encoding="utf-8"))["how"] == "plan"
    )
    run()
    c = json.loads((d / "check.json").read_text(encoding="utf-8"))
    z = np.load(d / "plan.npz")
    assert (
        c["options"] == 2
        and c["option"] == 0
        and c["how"] == "plan"
        and c["completed"]
        and c["added_m2"] > 0
        and (z["plan"][0] | ~z["seen"]).all()
        and all((d / f).exists() for f in ("found.png", "sure.png", "layouts.png", "rgb.png"))
    )
    (w, full, court), more = fr.load_plan(d, False)
    assert (more["C"][0] == z["seen"]).all()
    e = fr.load_plan(d)[1]["C"][0]
    assert (e & z["seen"]).sum() > 0.97 * max(e.sum(), z["seen"].sum())
    A = more["share"]
    assert (
        (A[z["seen"]] == 100).all()
        and set(np.unique(A[w]).tolist()) == {75, 100}
        and fr.build((w, full, court), [], share=A).__class__ is tuple
    )
    (d / "pick.json").write_text(json.dumps(dict(i=1, of=c["of"])))
    run(reuse=True)
    assert (fr.load_plan(d, False)[1]["share"][:, 1:] == A[:, :-1]).all()
    (d / "pick.json").unlink()
    run(reuse=True)
    a = (d / "plan.npz").stat().st_mtime_ns
    run(reuse=True)
    assert (d / "plan.npz").stat().st_mtime_ns == a
    (d / "plan_user.json").write_text(json.dumps(dict(bar_m=2 * q["bar_m"])))
    run(reuse=True)
    assert (d / "plan.npz").stat().st_mtime_ns != a and max(
        json.loads((d / "plan.json").read_text(encoding="utf-8"))["size_m"]
    ) > 1.7 * max(s["size_m"])  # תיקון קנה מידה בונה מחדש


@pytest.mark.skipif(
    not (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists(), reason="המודל של שלב 07 לא הותקן"
)
def test_the_app_shows_how_often_such_walls_were_right_once_it_was_measured(dig, monkeypatch):
    """בלי מדידה: אחוז ההצעות. עם מדידה למודל הזה: כמה קירות כאלה היו נכונים, בלי להריץ את המודל שוב."""
    import sure

    d, run, q = dig
    read = lambda: json.loads((d / "check.json").read_text(encoding="utf-8"))
    run(facts_only=True)
    run()
    z = dict(np.load(d / "plan.npz"))
    more = fr.load_plan(d)[1]
    assert read()["trust"] is None and more["trust"] is None and (more["share"] == z["share"]).all()
    old = (d / "sure.png").read_bytes()
    monkeypatch.setattr(
        sure,
        "load",
        lambda name="trust": (
            dict(weights=fr.WEIGHTS, coef=[-2.8, 3.9, 0.6, -1.5], buildings=42) if name == "trust" else {}
        ),
    )
    monkeypatch.setattr(fr, "around", None)
    run(reuse=True)
    more = fr.load_plan(d)[1]
    new = z["plan"][0] & (sure.away(z["seen"]) > sure.NEAR)
    assert (
        more["trust"] == dict(n=42)
        and (more["share"] == sure.percent(z["share"], z["seen"], [-2.8, 3.9, 0.6, -1.5])).all()
        and (np.load(d / "plan.npz")["share"] == z["share"]).all()
        and read()["trust"] == dict(n=42, expect=round(float(more["share"][new].mean())))
        and (d / "sure.png").read_bytes() != old
    )


@pytest.mark.skipif(
    not (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists(), reason="המודל של שלב 07 לא הותקן"
)
def test_the_square_worth_digging_is_marked_once_it_was_tested(dig, monkeypatch):
    """המסגרת זזה עם ההצעה שנבנית, ונעלמת כשאין מבחן שעבר."""
    d, run, q = dig
    base = fr.around
    test = dict(ratio=1.4, n=50)
    read = lambda: (
        json.loads((d / "check.json").read_text(encoding="utf-8")),
        np.load(d / "plan.npz"),
        np.array(Image.open(d / "sure.png")),
    )

    def around(r, F, seed=3):
        r[2]["next"] = (10, 12)
        return base(r, F, seed)

    monkeypatch.setattr(fr, "around", around)
    monkeypatch.setattr(fr, "next_square", lambda: test)
    run(facts_only=True)
    run()
    c, z, im = read()
    y, x = np.where(z["seen"])
    at = z["next"]
    assert c["next"] == test and (at == [y.min() + 10, x.min() + 12]).all()
    ink = lambda im, at: (im[6 * at[0], 6 * (at[1] + 10)] == (28, 36, 44)).all()
    assert ink(im, at)
    (d / "pick.json").write_text(json.dumps(dict(i=1, of=c["of"])))
    run(reuse=True)
    c, z, im = read()
    assert (z["next"] == at + [0, 1]).all() and ink(im, z["next"])
    monkeypatch.setattr(fr, "next_square", lambda: None)
    run(reuse=True)
    c, z, im = read()
    assert c["next"] is None and not (im == (28, 36, 44)).all(-1).any()


@pytest.mark.skipif(
    not (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists(), reason="המודל של שלב 07 לא הותקן"
)
def test_plan_without_a_scale_is_not_built(dig):
    d, run, q = dig
    q["bar_m"] = None
    run(facts_only=True)
    s = json.loads((d / "plan.json").read_text(encoding="utf-8"))
    assert not s["ok"] and s["bar_found"]
    with pytest.raises(SystemExit, match="NO_SCALE"):
        run()
    (d / "plan_user.json").write_text(json.dumps(dict(width_m=20)))
    run(facts_only=True)
    assert json.loads((d / "plan.json").read_text(encoding="utf-8"))["ok"]  # רוחב התמונה מחליף סרגל


def test_a_large_plan_is_completed_without_the_facts(monkeypatch):
    """מעל 60 מ' מוצג רק מה שנמצא. בין 30 ל-60 מ' ההשלמה רצה בלי העובדות, וההסכמה בין ההצעות נמדדת על הרשת
    הגדולה. המדידה של "כמה פעמים קיר כזה היה שם" לא חלה על מבנה כזה."""
    import from_plan as fp, sketch, torch

    F = np.ones((22, 8), np.float32)
    seen = []
    assert (fp.FITS * fp.RES, fp.LIMIT * fp.RES) == (29.5, 60)

    def dug(n):
        g = np.zeros((n, 100), bool)
        g[:3] = g[-3:] = g[:, :3] = True
        return g, g.copy(), {}

    def fill(m, C, F, seeds, gw, bs=16):
        seen.append((len(C), C.shape[-1], bool(F.any())))
        P = np.zeros((len(C), 3, *C.shape[-2:]), bool)
        for j, (p, c) in enumerate(zip(P, C)):
            y, x = np.where(c[0])
            a, b, q, d = y.min(), y.max() + 1, x.min(), x.max() + 1 + j % 2
            p[1, a:b, q:d] = True
            p[0] = p[1]
            p[0, a + 3 : b - 3, q + 3 : d - 3] = False
        return P

    monkeypatch.setattr(sketch, "fill", fill)
    monkeypatch.setattr(fr, "completer", torch.nn.Identity)
    Z, A, H = fr.around(dug(fp.LIMIT + 2), F)
    assert not seen and A is None and H is None and len(Z) == 1 and (Z[0][1][0] == Z[0][2]).all()
    Z, A, H = fr.around(dug(150), F)
    N = 224
    assert (
        H is None
        and seen == [(16, N, False)]
        and len(Z) == 8
        and A.shape == (16, N, N)
        and Z[0][1][0].shape == (N, N)
        and (Z[0][1][0] | ~Z[0][2]).all()
    )
    y, x = (int(v.min()) for v in np.where(Z[0][2]))
    s = fp.share(A)
    assert s[y + 75, x + 98] == 100 and s[y + 75, x + 50] == 0  # הקיר שממול נמצא בכל ההצעות, האמצע ריק


def test_the_front_view_looks_at_the_wall_with_the_gate_and_not_at_the_corner():
    """השער בקיר הצפוני, קרוב לפינה. המצלמה עומדת באלכסון לקיר הזה, בכל מקום שבו השער נמצא ובכל זווית של המבנה."""
    import scene as sc

    for turn in (0, 15, 70):
        S = sc.Scene(60, 60, 0.25)
        y, x = (np.mgrid[:240, :240] + 0.5) * 0.25 - 30
        a = np.radians(turn)
        u, v = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        m = (np.abs(u) < 7) & (np.abs(v) < 4)
        for at in (-6.0, 0.0, 6.0):
            S.foot = dict(
                foot=m & ((np.abs(u) > 6.4) | (np.abs(v) > 3.4)), yard=(np.abs(u) <= 6.4) & (np.abs(v) <= 3.4)
            )
            g = (30 + at * np.cos(a) + 3.7 * np.sin(a), 30 + at * np.sin(a) - 3.7 * np.cos(a))
            d = fr.outward(S, g)
            assert abs((d - turn + 180) % 360 - 180) < 30 and (at or abs((d - turn + 180) % 360 - 180) < 3)
    S.foot = dict(foot=np.zeros(S.n, bool), yard=np.zeros(S.n, bool))
    assert fr.outward(S, (30, 30)) is None


@pytest.mark.skipif(
    not (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists(), reason="המודל של שלב 07 לא הותקן"
)
def test_the_user_can_build_the_proposal_without_the_networks(dig):
    """ההצעה של הכלל הפשוט נשמרת אחרי האחרות ולא נספרת איתן. כשבונים אותה אין אחוזים, כי הם נבדקו רק על הרשתות."""
    import mesh

    d, run, q = dig
    read = lambda: json.loads((d / "check.json").read_text(encoding="utf-8"))
    head = lambda: mesh.unpack((d / "model.bin").read_bytes())[0]
    run(facts_only=True)
    run()
    c = read()
    G = np.load(d / "options.npz")
    P, v = G["plan"].copy(), G["seen"].copy()
    G.close()
    assert (
        c["options"] == 2
        and c["simple"] == 2 == len(P) - 1
        and not c.get("ruled")
        and (d / "ruled.png").exists()
        and not fr.load_plan(d)[1]["ruled"]
        and "share" in head()
        and "ruled" not in head()
        and (P[2][0] | ~v[2]).all()
        and (P[2][0] != P[0][0]).any()
    )
    (d / "pick.json").write_text(json.dumps(dict(i=2, of=c["of"])))
    run(reuse=True)
    k = read()
    (w, *_), more = fr.load_plan(d, False)
    assert (
        k["ruled"]
        and k["option"] == 2
        and "trust" not in k
        and (w == P[2][0]).all()
        and more["ruled"]
        and more["share"] is None
        and not (d / "sure.png").exists()
        and head()["ruled"]
        and "share" not in head()
    )
    (d / "pick.json").unlink()
    run(reuse=True)
    assert read()["option"] == 0 and (d / "sure.png").exists() and not fr.load_plan(d)[1]["ruled"]


@pytest.mark.skipif(
    not (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists(), reason="המודל של שלב 07 לא הותקן"
)
def test_a_building_completed_in_parts_shows_no_number_beside_a_wall(dig, monkeypatch):
    """במבנה של 30 עד 60 מטר ההסכמה בין ההצעות נבדקה ולא הייתה אמינה. אין מפת ביטחון, גם אם נשארה אחת מבנייה
    קודמת, ובמודל אין מספר שאפשר ללחוץ עליו."""
    import mesh, sure

    d, run, q = dig
    run(facts_only=True)
    run()
    assert (d / "sure.png").exists() and fr.load_plan(d)[1]["share"] is not None
    monkeypatch.setattr(sure, "counted", lambda key: False)  # המפתח של מבנה כזה: test_sure.py
    run(reuse=True)
    assert (
        not (d / "sure.png").exists()
        and fr.load_plan(d)[1]["share"] is None
        and json.loads((d / "check.json").read_text(encoding="utf-8"))["trust"] is None
        and "share" not in mesh.unpack((d / "model.bin").read_bytes())[0]
    )


def test_what_the_report_describes_is_marked_on_the_model_in_the_words_of_the_report(tmp_path):
    """מתקן שנבנה מסומן במקום שלו, עם המשפט שממנו הוא בא. בדו"ח בעברית זה המשפט המקורי ולא התרגום."""
    w = np.zeros((128, 128), bool)
    w[30:90, 30:90] = True
    full = w.copy()
    w[32:88, 32:88] = False
    w[32:88, 58:60] = True
    court = np.zeros_like(w)
    court[33:87, 61:87] = True
    he = [
        ["מדרגות עלו מהחצר אל הגג.", "A staircase led from the courtyard to the roof.", True],
        ["נמצא פסיפס.", "A mosaic.", True],
    ]
    U = [fact("feature", he[0][1], name="stairs", where="court"), fact("feature", "A mosaic", name="mosaic", where="")]
    k = dict(C=np.stack([w, w]), crisp=True)
    for said, text in ((None, he[0][1]), ([None], he[0][1]), ([he], he[0][0])):
        S, info = fr.build((w, full, court), U, **k, said=said)
        assert info["stairs"] and [(p["kind"], p["says"]) for p in S.places] == [("stairs", [dict(src=1, text=text)])]
        x, y = (int((v - fr.origin((w, full, court))) / 0.25) for v in S.places[0]["at"][0])
        assert court[y, x] and S.places[0]["guess"] == ["צד החצר"]
        assert [f.get("why") for f in info["features"]] == [None, "המערכת לא יודעת לבנות את זה"]
    assert not fr.build((w, full, court), U, **k, bare=True)[0].places


@pytest.mark.parametrize("angle", [0.0, 20.0])
def test_walls_that_close_no_room_are_built_as_they_are(angle):
    """שני קירות בלי אף חלל סגור, כמו בחפירה קטנה או בהצעה שבלי הרשתות: הם מוצגים כשרידים נמוכים, ומתקן שמחוץ
    להם מקבל מקום."""
    import turn
    from scipy import ndimage as ni

    w = np.zeros((128, 128), bool)
    w[40:43, 40:80] = w[40:70, 40:43] = True
    w = ni.rotate(w.astype(float), angle, reshape=False, order=1) > 0.5
    U = [
        fact("feature", "A winepress was cut 20 m north of the building", name="winepress", where=""),
        fact("feature", "A cistern was found in the court", name="cistern", where="court"),
    ]
    t, more = turn.plan((w, w, np.zeros_like(w)), dict(C=np.stack([w, w]), upper=None, crisp=True))
    assert not t[1].any()
    S, info = fr.build(t, U, C=more["C"], crisp=True, turn=more["turn"])
    assert (
        (S.mat == fr.sc.WALL).any()
        and info["rooms"] == 0
        and info["top"] < 1
        and {f["name"]: f["placed"] for f in info["features"]}["winepress"]
    )

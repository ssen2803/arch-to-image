"""מספרים שכתובים לאורך קיר (along_test.py), בלי מודל השפה."""

import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import along_test as al, from_report as fr, loci, loci_test as lt
import from_plan as fp  # מוסיף את שלב 07 לנתיב
import plan_text as pt, read_plan_vlm as rv, synth_plans as sp

L = lambda kind, num, *box: dict(kind=kind, num=num, box=list(box))


def test_the_number_of_a_standing_wall_is_written_along_it():
    a = sp.make_plan(8900, style="outline", realism=True, along=True)
    b = sp.make_plan(8900, style="outline", realism=True)
    turned = [t for t in a.meta["labels"] if "turn" in t]
    assert len(turned) > 5 and {t["turn"] for t in turned} == {90, 270}
    assert all(t["text"][0] == "W" and t["box"][3] - t["box"][1] > 1.5 * (t["box"][2] - t["box"][0]) for t in turned)
    assert not any("turn" in t for t in b.meta["labels"])
    assert [t["text"] for t in a.meta["labels"]] == [t["text"] for t in b.meta["labels"]]
    g = np.asarray(a.image)
    for t in turned:  # בכל תיבה כזאת יש כיתוב, ולא נייר לבן
        x0, y0, x1, y1 = (int(v) for v in t["box"])
        assert g[y0:y1, x0:x1].min() < 120


def test_a_turned_number_is_found_where_it_is_written(monkeypatch):
    """כל הדרך חוץ ממודל השפה: הקופסאות נמצאות בתמונה המסובבת, ומה שכתוב בהן חוזר למקום שלו בתוכנית."""
    style, truth, g, bar = lt.drawn(8900, 0, along=True)
    aside = [t for t in truth if "turn" in t]
    h, w = g.shape
    seen = []

    def read(r, B, **k):
        turn = 90 if len(seen) == 0 else 270  # aside מסובבת קודם את מה שנקרא מלמעלה למטה, ואז את השני
        seen.append(len(B))
        o = []
        for x0, y0, x1, y1 in B:
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            p = (w - y, x) if turn == 90 else (y, h - x)
            t = next(
                (t for t in aside if t["box"][0] <= p[0] <= t["box"][2] and t["box"][1] <= p[1] <= t["box"][3]), None
            )
            o.append(t["text"] if t and t["turn"] == 360 - turn else "")
        return o

    monkeypatch.setattr(pt, "read_boxes", read)
    first = [L("L", "1", 0, 0, 30, 9)]
    more = pt.single(pt.aside(g, first))
    s = al.score(first, more, truth, [t["text"] for t in truth], bar, g, "")
    assert len(seen) == 2 and s["false"] == 0 and s["along"] == len(aside) and s["along_found"] >= 0.6 * len(aside)


def test_the_score_counts_what_was_added_and_what_was_invented():
    g = np.full((200, 300), 255, np.uint8)
    truth = [dict(text="L101", box=[10, 10, 40, 20]), dict(text="W12", box=[100, 50, 110, 75], turn=90)]
    truth += [dict(text="W7", box=[200, 50, 210, 70], turn=270)]
    first = [L("L", "101", 10, 10, 40, 20)]
    more = [L("W", "12", 100, 50, 110, 75), L("W", "99", 150, 100, 160, 120)]
    s = al.score(first, more, truth, ["L101", "W12"], None, g, "L101 was a floor. W12 closed it. W99 was thick.")
    assert (s["along"], s["along_found"], s["added"], s["false"]) == (2, 1, 2, 1)
    assert (s["first"]["found"], s["both"]["found"], s["both"]["possible"]) == (1, 2, 2)
    assert s["first"]["right"] == s["first"]["joined"] == 1 and (s["both"]["right"], s["both"]["joined"]) == (2, 3)
    assert not al.at(L("W", "12", 100, 90, 110, 115), truth[1])  # אותו מספר במקום אחר


def test_the_three_conditions():
    c = lambda right, joined, found, false: dict(
        along=10,
        along_found=found,
        false=false,
        first=dict(joined=8, right=8, possible=15, found=8),
        both=dict(joined=joined, right=right, possible=15, found=right),
    )
    q = al.summary([c(12, 12, 8, 0)] * 23 + [c(12, 12, 8, 6)])
    assert q["criteria"] == {"A-1": True, "A-2": True, "A-3": True}
    assert q["along"]["share"] == 0.8 and q["along"]["of"] == 240 and q["false_per_plan"] == 0.25
    q = al.summary([c(11, 12, 6, 1)] * 24)
    assert q["criteria"] == {"A-1": False, "A-2": False, "A-3": False}


def test_numbers_that_follow_each_other_like_in_an_excavation():
    a, b = (
        sp.make_plan(8900, style="outline", realism=True, along=True, serial=s).meta["labels"] for s in (True, False)
    )
    assert len(a) == len(b) and [t["text"][0] for t in a] == [t["text"][0] for t in b] and a != b
    for k in "WL":
        n = sorted(int(t["text"][1:]) for t in a if t["text"][0] == k)
        assert len(set(n)) == len(n) and all(1 <= q - p <= 3 for p, q in zip(n, n[1:]))
    names = [t["text"] for t in a]
    text, on = lt.report(names, 5, "en", serial=True)
    off = {k + n for k, n in loci.said(text)} - set(names)
    assert len(off) == len(on) and all(min(abs(int(o[1:]) - int(n[1:])) for n in on if n[0] == o[0]) <= 25 for o in off)


def test_the_report_says_which_of_the_candidates_is_really_there():
    T = ["Wall W604 closed the room. W38 and W16 were thin, and W91 was later. W70 was robbed. W55 was built on W12."]
    C = [L("W", "604", 300, 100, 308, 126), L("W", "409", 301, 100, 308, 125)]  # אותו מספר, וגם הפוך
    C += [L("W", "951", 50, 50, 58, 76)]  # נקרא לא נכון, והדו"ח לא מזכיר אותו
    C += [L("W", "38", 10, 300, 18, 320), L("W", "38", 90, 300, 98, 320)]  # בשני מקומות
    C += [L("W", "16", 200, 300, 208, 320), L("W", "91", 200, 301, 208, 321)]  # שניהם בדו"ח, באותו מקום
    C += [L("W", "70", 400, 10, 408, 30), L("W", "70", 401, 11, 409, 31)]  # פעמיים באותו מקום
    C += [L("W", "55", 400, 200, 408, 220), L("W", "12", 400, 300, 408, 320)]
    first = [L("W", "55", 30, 30, 50, 38), L(None, "12", 70, 70, 84, 78)]  # כבר נקראו, אחד מהם בלי אות
    assert [(c["num"], c["box"][:2]) for c in loci.confirmed(C, first, T)] == [("604", [300, 100]), ("70", [400, 10])]
    assert loci.confirmed(C, first, []) == [] and loci.confirmed([], first, T) == []


def test_the_second_round_counts_only_what_the_report_confirms():
    g = np.full((200, 300), 255, np.uint8)
    truth = [dict(text="L101", box=[10, 10, 40, 20]), dict(text="W12", box=[100, 50, 110, 75], turn=90)]
    truth += [dict(text="W7", box=[200, 50, 210, 70], turn=270), dict(text="W30", box=[250, 50, 260, 70], turn=270)]
    first = [L("L", "101", 10, 10, 40, 20)]
    C = [L("W", "12", 100, 50, 110, 75), L("W", "99", 150, 100, 160, 120), L("W", "15", 200, 50, 210, 70)]
    s = al.score2(
        first, C, truth, ["L101", "W12", "W30"], None, g, "L101 was a floor. W12 closed it. W15 and W30 were thick."
    )
    assert (s["along"], s["asked"], s["found"], s["candidates"], s["added"], s["right"]) == (3, 2, 1, 3, 2, 1)
    assert (s["first"]["right"], s["both"]["right"], s["both"]["joined"]) == (1, 2, 3)


def test_the_conditions_of_the_second_round():
    c = lambda right, added, found, asked, kept=10: dict(
        right=right,
        added=added,
        found=found,
        asked=asked,
        first=dict(joined=10, right=8, possible=15, found=8),
        once=dict(joined=8, right=8, possible=15, found=8),
        both=dict(joined=8 + added, right=8 + right, possible=15, found=8 + found),
        straight=dict(
            first=dict(joined=12, right=10, possible=15, found=10),
            once=dict(joined=10, right=10, possible=15, found=kept),
        ),
    )
    q = al.summary2([c(5, 5, 5, 7)] * 24)
    assert all(q["criteria"].values()) and q["right"] == dict(share=1.0, low=1.0, of=120) and q["found"]["of"] == 168
    assert q["both"]["found"]["share"] > q["first"]["found"]["share"]
    assert q["straight"]["first"]["right"]["share"] == 0.8333 and q["straight"]["once"]["right"]["share"] == 1.0
    q = al.summary2([c(4, 5, 2, 7, kept=9)] * 24)
    assert q["criteria"] == {"B-1": False, "B-2": False, "B-4": True, "B-5": False}
    assert q["places"] == dict(first=18 * 24, once=17 * 24)


def test_reading_a_plan_keeps_the_candidates_apart(tmp_path, monkeypatch):
    seen = dict(scale_bar_total_m=10, north_arrow_direction="up", wall_drawing_style="", contains_section_drawing=False)
    Image.new("L", (400, 200), 255).save(tmp_path / "p.png")
    monkeypatch.setattr(rv, "read_plan", lambda p: seen)
    monkeypatch.setattr(pt, "find_text_boxes", lambda g, *a, **k: [(0, 0, 28, 10), (50, 50, 70, 60)])
    monkeypatch.setattr(pt, "read_boxes", lambda g, B, **k: ["L101", "stones"])
    monkeypatch.setattr(pt, "aside", lambda g, F: [L("W", "7", 200, 0, 210, 28)])
    q = fp.read(tmp_path / "p.png")
    assert [l["num"] for l in q["labels"]] == ["101"] and q["text_boxes"] == [[0, 0, 28, 10], [50, 50, 70, 60]]
    assert [l["num"] for l in q["along"]] == ["7"]

    def silent(*a):
        raise OSError("מודל השפה לא ענה")

    monkeypatch.setattr(pt, "aside", silent)
    q = fp.read(tmp_path / "p.png")
    assert q["along"] == [] and len(q["labels"]) == 1


def test_a_number_along_a_wall_joins_the_report_only_when_the_report_has_it(tmp_path):
    import draw_plan as dp
    from test_from_plan import house

    w, a, b = house()
    im, q = dp.draw(w, [a, b], s=40, solid=True, read=1)
    im.save(tmp_path / "plan_image.png")
    box = next(l["box"] for l in q["labels"] if l["kind"] == "L")
    high = box[3] - box[1]
    q["along"] = [
        dict(L("W", n, box[0], box[3] + k * high, box[0] + high, box[3] + (k + 2) * high), turn=90)
        for n, k in (("777", 2), ("778", 5))
    ]
    (tmp_path / "plan_read.json").write_text(json.dumps(q), encoding="utf-8")
    said = lambda t: (tmp_path / "report_1.txt").write_text(t, encoding="utf-8")
    plan = lambda: json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))
    said("A house was found.")
    g, known, r = fr.plan_of(tmp_path, False)
    was = plan()
    assert not any("turn" in l for l in was["loci"])
    said("A house was found. Wall W777 was thick.")
    g2, known2, r2 = fr.plan_of(tmp_path, False)
    now = plan()
    assert np.array_equal(g, g2) and np.array_equal(known, known2) and np.array_equal(r["floor"], r2["floor"])
    assert now["loci"][:-1] == was["loci"] and {k: now["loci"][-1][k] for k in ("kind", "num", "turn")} == dict(
        kind="W", num="777", turn=90
    )
    assert [j["name"] for j in loci.joined(now["loci"], ["Wall W777 was thick."])] == ["W777"]
    assert "along" in json.loads((tmp_path / "plan_read.json").read_text(encoding="utf-8"))  # דו"ח חדש יכול לאשר עוד


def test_another_report_is_the_control_of_the_real_plans():
    T = dict(a="W12 was thick. W13 was thin.", b="W500 was thick.", c="W12 was thin.")
    C = lambda *n: [L("W", v, 10 + 50 * i, 10, 18 + 50 * i, 30) for i, v in enumerate(n)]
    q = al.real2([("a", [], C("12", "13", "77")), ("b", [], C("78"))], T)
    assert (q["candidates"], q["confirmed"], q["plans_with"], q["by_another_report"]) == (4, 2, 1, 0.5)
    assert q["criteria"] == {"B-3": False}
    assert al.real2([("a", [], C("13", "77"))], T)["criteria"] == {"B-3": True}


def test_a_number_that_was_read_in_two_boxes_side_by_side_is_kept_once():
    w25, stones = L("W", "25", 565, 185, 587, 194), L("W", "25", 464, 195, 649, 225)
    (l,) = pt.once([stones, w25])  # הקופסה של האבנים מתחת למספר, והחיתוך שלה כולל אותו
    assert abs(l["box"][0] + l["box"][2] - 1152) < 6 and abs(l["box"][1] + l["box"][3] - 379) < 6
    above, below = L("L", "749", 758, 577, 869, 611), L("L", "749", 758, 612, 869, 641)
    (l,) = pt.once([above, below])  # המספר כתוב ביניהן, ב-(818, 609)
    assert l["box"][1] < 609 < l["box"][3] and l["box"][3] - l["box"][1] < 25
    tail, whole = L(None, "10", 578, 140, 604, 150), L("L", "710", 560, 130, 590, 138)
    assert pt.once([tail, whole]) == [whole]  # אבנים מתחת לסוף של מספר
    far = [L("L", "5", 0, 0, 10, 8), L("L", "5", 90, 0, 100, 8), L(None, "10", 300, 300, 312, 308), whole]
    assert pt.once(far) == far and [dict(l) for l in far] == far
    near = [L("W", "1", 0, 0, 14, 8), L("W", "12", 16, 0, 36, 8)]
    assert pt.once(near) == near  # שני קירות, ולא מספר שנחתך

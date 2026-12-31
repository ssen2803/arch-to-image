"""מה לא מסכים בין הדו"ח לתוכנית: מספרים שכתובים רק באחד מהם, טעות בספרה אחת, ותוכנית של חפירה אחרת."""

import random, sys
from pathlib import Path
import pytest

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app"), str(R.parent / "07_plan_measure/src")]
import apart_test as at, loci

on = lambda *N: [dict(kind=n[0] if n[0] in "LW" else "", num=n.lstrip("LW"), x=0.1 * i, y=0.5) for i, n in enumerate(N)]
names = lambda q: [v["name"] for v in q]
pairs = lambda q: [(p["report"], p["plan"]) for p in q["pairs"]]


@pytest.mark.parametrize(
    "a, b, want",
    [
        ("244", "224", True),
        ("244", "424", True),
        ("244", "244", False),
        ("244", "422", False),
        ("244", "24", False),
        ("1234", "1243", True),
        ("1234", "4231", False),
        ("12", "21", True),
        ("12", "34", False),
    ],
)
def test_one_slip_of_the_pen(a, b, want):
    assert loci.slip(a, b) is want and loci.slip(b, a) is want


def test_numbers_that_only_one_of_them_mentions():
    L = on("L244", "W39", "W39", "L871", "12", "77")
    q = loci.apart(L, ["L244 was a room. Locus 12 was a pit. W5 was thick.", "In L300 an oven stood. L300 was paved."])
    assert q["both"] == 2 and names(q["report"]) == ["L300", "W5"] and names(q["plan"]) == ["77", "L871", "W39"]
    assert [s["src"] for s in q["report"][0]["says"]] == [2, 2] and len(q["plan"][2]["at"]) == 2
    assert q["pairs"] == [] and at.strange(q) is None  # ארבעה מספרים בדו"ח לא מספיקים כדי לדעת
    assert loci.apart([], []) == dict(both=0, report=[], plan=[], pairs=[])


def test_a_number_without_a_letter_may_be_a_locus_or_a_wall():
    """כשבדו"ח יש גם L39 וגם W39, לא ידוע למי מהם שייך 39 שעל התוכנית, ואף אחד מהם לא מוצג כחסר."""
    q = loci.apart(on("39"), ["L39 was a pit. W39 was built of stone."])
    assert q["report"] == q["plan"] == [] and q["both"] == 1


def test_a_slip_is_shown_as_a_pair():
    q = loci.apart(on("L244", "L105", "W39"), ["L224 was a room. L105 was paved. W93 was thick."])
    assert pairs(q) == [("L224", "L244"), ("W93", "W39")] and q["both"] == 1
    assert pairs(loci.apart(on("244"), ["L224 was a room."])) == [("L224", "244")]  # על התוכנית אין אות
    assert pairs(loci.apart(on("W244"), ["L224 was a room."])) == []  # קיר הוא לא לוקוס


def test_no_pair_when_there_is_more_than_one_candidate():
    assert pairs(loci.apart(on("L101", "L102"), ["L103 was a pit."])) == []
    assert pairs(loci.apart(on("L103"), ["L101 was a pit. L102 was a room."])) == []
    q = loci.apart(on("L101", "L205"), ["L101 was a room. L102 was a pit. L206 was paved."])
    assert pairs(q) == [("L206", "L205")]  # 101 כתוב בשניהם, ולכן הוא לא מועמד של 102


def test_a_plan_of_another_excavation():
    t = "Loci 101, 102, 103, 104, 105, 106, 107 and 108 were rooms."
    other = lambda *N: at.strange(loci.apart(on(*N), [t]))
    assert other("L101", "L102", "L301", "L302", "L303") is False
    assert other("L101", "L301", "L302", "L303", "L304") is True
    assert other("L101", "L102", *[f"L{i}" for i in range(301, 307)]) is False  # רבע מהרשימה הקצרה, בדיוק
    assert other("L301", "L302", "L303", "L304") is None and at.strange(loci.apart(on("L301"), [])) is None


def test_planted_slips_are_counted():
    N = [f"L{i}" for i in range(100, 113)] + [f"W{i}" for i in range(20, 31)]
    for lang in ("en", "he"):
        t, bad = at.report(N, 5, lang)
        s = {k + n for k, n in loci.said(t)}
        assert len(bad) == 4 and set(bad) <= set(N) and not set(bad) & s and set(bad.values()) <= s
        assert len(s & set(N)) >= 10 and len(s - set(N) - set(bad.values())) in (3, 4)
        assert all(loci.slip(n[1:], b[1:]) and n[0] == b[0] and b[1] != "0" for n, b in bad.items())
    q = dict(pairs=[dict(report="L224", plan="L244"), dict(report="W93", plan="39"), dict(report="L7", plan="L8")])
    assert at.judge(q, {"L244": "L224", "W39": "W93", "L500": "L501"}) == dict(slips=3, found=2, extra=1)
    s = at.summary([dict(found=3, slips=4, extra=1), dict(found=2, slips=4, extra=4)])
    assert s["found"]["share"] == 0.625 and s["extra"]["mean"] == 2.5 and s["criteria"] == {"X-1": False, "X-2": False}


def test_every_kind_of_slip_is_planted():
    r = random.Random(0)
    S = {at.slipped("120", r) for _ in range(400)}
    assert "210" in S and "102" in S and "125" in S and not any(v[0] == "0" or v == "120" for v in S)
    assert {at.slipped("11", r) for _ in range(200)} == {f"1{d}" for d in "023456789"} | {f"{d}1" for d in "23456789"}


def test_every_plan_is_compared_with_every_report():
    t = lambda a: " ".join(f"L{i} was a room." for i in range(a, a + 8))
    T = dict(a=t(100), b=t(200), c="L1 was a pit.")
    P = [
        ("a", on(*[f"L{i}" for i in range(100, 106)])),
        ("b", on(*[f"L{i}" for i in range(300, 306)])),
        ("c", on("L1")),
    ]
    s = at.crossed(P, T)
    assert (s["plans"], s["reports"], s["plan_only"], s["without_letter"]) == (3, 3, 6, 0)
    assert s["own"] == dict(asked=2, warned=1, of_report_on_plan=0.375, of_plan_in_report=0.5)
    assert s["other"] == dict(asked=2, warned=2, of_report_on_plan=0.0, of_plan_in_report=0.0)
    assert s["criteria"] == {"X-3": False, "X-4": True}  # אזהרה אחת על שתי תוכניות היא יותר מעשירית


def test_which_places_have_a_number_and_a_size():
    t = (
        "A room (L105; 3.2 × 3.5 m) and a pit (L107; 0.6 x 0.8 m) were found near W12 (2 × 3 m). "
        "L110 was 4 m × 5 m. L111 and L112 measured 2 × 2 m. L113 was 1.2 m deep."
    )
    assert at.sized(t) == {"105": (3.2, 3.5), "107": (0.6, 0.8), "110": (4.0, 5.0)}
    s = at.sizes(
        [t, "L1 was a pit."], [("a", on("L105", "107", "W110")), ("b", on("L1"))], dict(a=t, b="L1 was a pit.")
    )
    assert s == dict(reports=2, places=3, rooms=2, reports_with_rooms=1, plans=2, on_plan=2, rooms_on_plan=1)


def test_second_round_shows_every_candidate_in_one_line():
    L = on("L101", "L102", "L109", "W39", "39", "L590")
    q = loci.apart(L, ["L103 was a pit. W93 was thick. L591 was paved. L777 was a room. L590 was dug."])
    assert at.hints(q) == {"L103": ["L101", "L102", "L109"], "W93": ["39", "W39"]}  # 590 כתוב בשניהם
    assert at.hints(q, most=2) == {"W93": ["39", "W39"]}
    assert at.hints(loci.apart([], [])) == {}
    H = {"L103": ["L101", "L102"], "W93": ["39"], "L8": ["L7"]}
    assert at.judge_hints(H, {"L102": "L103", "W39": "W93", "L5": "L6"}) == dict(slips=3, found=2, extra=1)
    assert at.judge_hints(H, {"L102": "L103", "L101": "L103"}) == dict(slips=2, found=2, extra=2)


def test_second_round_counts_the_lines_of_real_reports():
    a, b = "L103 was a pit. W93 was thick. L5 was paved.", "L1 was a pit."
    s = at.burden([("a", on("L101", "L102", "W39", "L6")), ("b", on("L1")), ("b", [])], dict(a=a, b=b))
    assert (s["plans"], s["lines"], s["per_plan"], s["most"], s["report_only"]) == (3, 3, 1.0, 3, 4)
    assert s["criteria"] == {"X-5": True} and s["with_enough_numbers"] == dict(plans=0, per_plan=None)
    C = [dict(found=3, slips=4, extra=1)]
    assert at.summary(C, names=("X-6", "X-7"))["criteria"] == {"X-6": True, "X-7": True}


def test_what_the_app_says_about_the_differences():
    import export, labels

    say = lambda L, *T: labels.apart(loci.apart(L, T))
    q = say(on("L372", "L161", "W39", "12", "311"), "L161 was a room. A pit was <b>dug</b> in L327. W45 was thick.")
    assert all(
        t in q["say"]
        for t in (
            "וגם על התוכנית: מספר אחד.",
            'רק בדו"ח: 2 מספרים.',
            "רק על התוכנית: 2 מספרים.",
            "עוד 2 מספרים בלי אות",
        )
    )
    assert names(q["plan"]) == ["L372", "W39"]
    h = export.apart(q)
    assert "<b>L327</b>" in h and "<b>L372</b>" in h and "A pit was &lt;b&gt;dug&lt;/b&gt; in L327." in h
    assert ">L327, W45<" in h and ">L372, W39<" in h and "311" not in h
    # אין מספרים על התוכנית: אין מה להשוות. אין מספרים בכלל: לא כתוב כלום
    assert "אי אפשר להשוות" in say([], "L1 was a pit.")["say"] and say([], "A pit was found.")["say"] == ""
    assert "בלי אות" not in say(on("L5"), "L5 was a pit.")["say"]

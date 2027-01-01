"""הקריאה השנייה של המספרים שעל התוכנית (plan_text.numbers, aside) והמבחן שלה (read2_test). בלי מודל השפה."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import read2_test as r2  # מוסיף גם את שלב 07 לנתיב
import plan_text as pt

T = lambda kind, num, *box: dict(kind=kind, num=num, box=list(box))


def tiny(n=4, bridge=170):
    """שורה של n סימנים בגובה 7. הקו שמחבר את שני החצאים של כל סימן בהיר, ובסף הרגיל הסימן נשבר לשניים."""
    g = np.full((60, 120), 255, np.uint8)
    for i in range(n):
        x = 40 + 7 * i
        g[20:23, x : x + 5] = g[24:27, x : x + 5] = 0
        g[21, x + 1 : x + 4] = g[25, x + 1 : x + 4] = 255
        g[23, x + 1 : x + 4] = bridge
    return g


def test_small_digits_that_break_in_two_are_found_only_by_the_second_search():
    g = tiny()
    assert pt.find_text_boxes(g) == []
    (b,) = pt.closer(g, [])
    assert pt.inside((40, 20, 66, 27), b) == 1 and b[2] - b[0] <= 30 and b[3] - b[1] <= 9
    assert pt.closer(g, [b]) == []  # קופסה שכבר נקראה לא נקראת שוב


def test_a_number_that_was_cut_gives_way_to_the_whole_one():
    L = [T("L", "11", 10, 10, 20, 20), T("L", "114", 10, 10, 30, 20)]
    assert pt.single(L) == [L[1]]
    whole, wide = T("W", "923", 197, 665, 223, 673), T("W", "923", 204, 670, 246, 690)
    assert pt.single([wide, whole]) == [whole]  # אותו מספר בקופסה רחבה שנוגעת בו: מקום אחד, הצמוד
    apart = [T("L", "5", 0, 0, 10, 10), T("L", "5", 50, 0, 60, 10)]
    assert pt.single(apart) == apart  # אותו מספר בשני מקומות רחוקים נשאר בשניהם
    near = [T("W", "12", 0, 0, 20, 10), T("L", "7", 18, 0, 30, 10)]
    assert len(pt.single(near)) == 2  # שני מספרים שונים שנוגעים זה בזה


def test_a_line_read_with_the_number_is_dropped_only_in_the_second_search():
    B, X = [(0, 0, 9, 9)] * 5, ["-W37", "L105.", "-12", "+12.34", "W114/529"]
    assert pt.found(B, X) == []
    assert [(l["kind"], l["num"]) for l in pt.found(B, X, True)] == [("W", "37"), ("L", "105")]


def test_a_number_along_a_wall_is_read_and_put_back_in_its_place(monkeypatch):
    flat = tiny()
    for k in (1, 3):
        g = np.ascontiguousarray(np.rot90(flat, -k))  # הכיתוב לאורך קיר, ו-aside מסובב אותו בחזרה
        seen = []
        monkeypatch.setattr(pt, "read_boxes", lambda r, B, **k: seen.append(r.shape) or ["W12"] * len(B))
        one = T("L", "9", 0, 0, 12, 8)
        (l,) = pt.single(pt.aside(g, [one]))
        y, x = np.where(g < 255)
        x0, y0, x1, y1 = l["box"]
        assert (
            (l["kind"], l["num"]) == ("W", "12") and x0 <= x.min() and x.max() < x1 and y0 <= y.min() and y.max() < y1
        )
        assert (x1 - x0) * (y1 - y0) < 2 * (np.ptp(x) + 1) * (np.ptp(y) + 1)
        assert pt.aside(g, [T("W", "12", *l["box"])]) == []  # מה שכבר נקרא לא מחפשים שוב
        monkeypatch.setattr(pt, "read_boxes", lambda r, B, **k: ["100"] * len(B))
        assert pt.aside(g, [one]) == []  # שורה של אבנים נקראת לפעמים כמספר בלי אות
    assert pt.aside(flat, []) == []


def test_only_what_looks_like_a_number_is_read():
    L = [T("L", "9", 0, 0, 30, 10), T("W", "12", 0, 0, 28, 11)]
    number, stone, big, line = (0, 0, 28, 10), (0, 0, 12, 10), (0, 0, 90, 30), (0, 0, 99, 9)
    assert pt.alike([number, stone, big, line], L) == [number]
    assert pt.alike([number, stone, big, line], []) == [number, big]  # בלי אף מספר לא ידוע מה הגובה


def test_the_three_readings_grow_and_the_first_stays_as_it_was(monkeypatch):
    monkeypatch.setattr(pt, "read_boxes", lambda g, B, **k: ["W77"] * len(B))
    first = [T("L", "9", 0, 0, 12, 8)]
    Q = r2.readings(tiny(), first, [])
    assert Q["first"] == first == [T("L", "9", 0, 0, 12, 8)]
    assert {l["num"] for l in Q["second"]} == {"9", "77"} == {l["num"] for l in Q["turned"]}


def test_the_gain_is_measured_on_the_same_plans():
    c = lambda a, b: dict(
        first=dict(right=a, joined=a, found=a, possible=10),
        second=dict(right=b, joined=b, found=b, possible=10),
        turned=dict(right=b, joined=2 * b, found=b, possible=10),
    )
    q = r2.summary([c(7, 9), c(8, 9), c(6, 8)])
    assert q["second"]["more"]["share"] == round(5 / 30, 4) and q["second"]["more"]["range"][0] > 0
    assert q["turned"]["more"] == dict(share=0.0, range=[0.0, 0.0])
    assert q["criteria"] == {"M-1": True, "M-2": True, "M-1 turned": False}
    assert not r2.summary([c(7, 7), c(8, 9), c(8, 7)])["criteria"]["M-2"]


def test_numbers_that_were_added_are_checked_against_the_other_reports_too():
    import loci

    said = {
        "A": loci.told(["Locus 10 is a room. W3 is thick. W4 is thin. L11 was a pit. L12 was dug."]),
        "B": loci.told(["Locus 50 was a pit. W3 was robbed."]),
        "C": loci.told(["L60 was a floor."]),
    }
    n = lambda *N: [T(k[0] if k[0] in "LW" else None, k.lstrip("LW"), 0, 0, 1, 1) for k in N]
    a = [("A", dict(first=n("L10"), second=n("L10", "W3", "L11", "999"), turned=n("L10", "W3", "L11", "999", "W8")))]
    q = r2.real(a, said)
    assert q["shared"] == dict(first=1, second=3, turned=3) and q["by_plan"] == [(1, 3, 3)]
    assert q["added"]["second"] == dict(numbers=3, in_own_report=0.6667, in_other_reports=0.1667)
    assert q["criteria"] == {"M-3": True, "M-4": False}
    assert "A" not in str({k: v for k, v in q.items() if k != "criteria"})  # שום שם של חפירה

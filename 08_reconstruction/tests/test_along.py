"""מספרים שכתובים לאורך קיר (along_test.py), בלי מודל השפה."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import along_test as al, loci_test as lt
import read2_test  # noqa: F401  מוסיף את שלב 07 לנתיב
import plan_text as pt, synth_plans as sp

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
    more = pt.aside(g, first)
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

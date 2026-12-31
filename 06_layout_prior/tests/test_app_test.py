"""הביטחון שהיישום מראה: בכמה מההצעות יש קיר באותו מקום, וכמה פעמים הוא נמצא שם באמת."""

import sys
from pathlib import Path
import numpy as np

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import app_test as A


def test_trust_counts_the_proposals_that_have_the_wall():
    line = lambda c: np.pad(np.ones((40, 1), bool), ((40, 48), (c, 127 - c)))
    found, real = line(20), line(20) | line(60)
    P = np.zeros((4, 3, 128, 128), bool)
    P[:, 0] = found
    for i, c in ((0, 60), (1, 61), (2, 62), (0, 90)):
        P[i, 0] |= line(c)
    q = A.trust(P, (0, 0), 0, found, real)
    assert q.tolist() == [
        [40, 0],
        [0, 0],
        [40, 40],
        [0, 0],
    ]  # הקיר ב-60: שלוש הצעות, ונכון. ב-90: רק אחת, ושגוי. הקיר שנמצא לא נספר
    assert A.trust(np.roll(P, 5, 3), (0, 5), 0, found, real).tolist() == q.tolist()  # ההזזה של הרשת חוזרת למקום


def table(monkeypatch, tmp_path, v5):
    """מבני הפיתוח, בקיצור: ציון נקי ושבור לכל עותק. מריץ את הבחירה ומחזיר אותה."""
    monkeypatch.setattr(A, "O", tmp_path)
    J = {}
    for n, (clean, worn) in {"plain_v4_s0_h1": (0.60, 0.50), "plain_v4_s0": (0.62, 0.49), "plain_v5_s0": v5}.items():
        for k, s in (("", clean), (":worn", worn)):
            J[f"{n}:walls:160{k}"] = {
                u: {"real": s, "by threshold": {str(t): s - abs(t - (0.3 if k else 0.2)) for t in A.TH}}
                for u in ("bare", "facts")
            }
    A.write("dev.json", J)
    A.network()
    return A.read("choice_3.json")


def test_the_new_network_must_help_on_broken_walls_and_not_hurt_on_clean_ones(monkeypatch, tmp_path):
    q = table(monkeypatch, tmp_path, (0.615, 0.55))
    assert (
        q["net"] == "plain_v5_s0"
        and q["old"] == "plain_v4_s0"
        and q["threshold"] == {"plain_v4_s0": 0.2, "plain_v5_s0": 0.2}
    )
    assert (
        q["threshold_both"]["plain_v4_s0"] == q["threshold_both"]["plain_v5_s0"]
        and 0.2 <= q["threshold_both"]["plain_v5_s0"] <= 0.3
    )  # אותו כלל לשתי הרשתות
    assert table(monkeypatch, tmp_path, (0.60, 0.60))["net"] == "plain_v4_s0"  # נקי ירד ביותר מ-0.01
    assert table(monkeypatch, tmp_path, (0.70, 0.505))["net"] == "plain_v4_s0"  # שבור לא עלה ב-0.02


def test_two_plans_of_one_report_are_not_two_witnesses():
    """שמונה תוכניות: ארבע מדו"ח אחד שבו השיטה עוזרת, וארבע מדו"חות אחרים שבהם היא לא. כשכל תוכנית נספרת לבדה
    הרווח צר מדי."""
    import real_dig as RD

    a, b = np.array([0.4] * 4 + [-0.05] * 4), np.zeros(8)
    one, many = RD.gap(a, b, [0] * 4 + [1, 2, 3, 4]), RD.gap(a, b, range(8))
    assert (
        one["diff"] == many["diff"] == 0.175
        and one["plans"] == 8
        and one["reports"] == 5
        and many["lo"] > 0 > one["lo"]
        and one["wins"] == 4
    )
    assert RD.gap([0.5, np.nan], [0.25, 0.1], [0, 1])["plans"] == 1 and not RD.gap([np.nan], [1.0], [0])["lo"] > 0


def fake(monkeypatch, tmp_path, good):
    """רשתות מדומות על שישה מבנים. good(שם): האם הרשת הזאת מוצאת את המבנה, או רק חוזרת על מה שנמצא."""
    import app_view as W, dev_dig as V

    monkeypatch.setattr(A, "O", tmp_path)
    Q = []
    X = np.mgrid[:128, :128][1]
    for i in range(6):
        t = np.zeros((128, 128), bool)
        t[30:71, [30 + i, 31 + i, 90 + i, 91 + i]] = t[[30, 31, 70, 71], 30 + i : 92 + i] = True
        Q += [
            ("shivta", k, np.stack([t & (X < 60 + 4 * i)] * 2), np.stack([t] * 3), np.zeros((22, 8), np.float32))
            for k in ("window", "hole", "squares")
        ]
    find = lambda m, I, N: [W.move(q[3][0], d, N) if good(m) else c[0] for (c, d), q in zip(I, Q)]
    monkeypatch.setattr(V, "sets", dict)
    monkeypatch.setattr(V, "cases", lambda S: Q)
    monkeypatch.setattr(A.H, "load", lambda n, N: n)
    monkeypatch.setattr(
        A, "draw", lambda m, I, f, k, N: np.stack([np.stack([np.stack([w] * 3)] * k) for w in find(m, I, N)])
    )
    monkeypatch.setattr(
        A,
        "guess",
        lambda m, I, f, th: np.stack(
            [np.stack([np.stack([w if t == 0.3 else c[0]] * 3) for t in th]) for w, (c, _) in zip(find(m, I, 160), I)]
        ),
    )
    A.write(
        "choice_3.json", dict(net="plain_v5_s0", old="plain_v4_s0", new="plain_v5_s0", threshold={}, threshold_both={})
    )
    A.write(
        "choice_2.json",
        dict(app="plain_v5_s0+facts_v3_s0@800:walls:160", single="plain_v5_s0:walls:160", threshold=0.2),
    )


def looked(monkeypatch, tmp_path, better):
    fake(monkeypatch, tmp_path, lambda m: better and m.endswith("x8"))
    A.views()
    return (
        A.read("choice_2.json"),
        A.read("choice_3.json"),
        A.read("choice_views.json"),
    )  # better: רק הניחוש הממוצע על 8 כיוונים עוזר


def test_eight_directions_enter_everywhere_or_nowhere(monkeypatch, tmp_path):
    two, three, q = looked(monkeypatch, tmp_path, True)
    assert (
        q["views"] == 8
        and q["lo"] > 0.1
        and two["app"] == "plain_v5_s0+facts_v3_s0@800x8:walls:160"
        and two["single"] == "plain_v5_s0x8:walls:160"
        and two["threshold"] == 0.3
    )
    assert (
        (three["net"], three["old"], three["new"]) == ("plain_v5_s0x8", "plain_v4_s0x8", "plain_v5_s0x8")
        and three["threshold_both"] == {"plain_v5_s0x8": 0.3, "plain_v4_s0x8": 0.3}
        and A.H.nets(A.parts(two["app"])[0]) == (["plain_v5_s0", "facts_v3_s0"], 800)
    )


def test_without_a_gain_nothing_changes(monkeypatch, tmp_path):
    two, three, q = looked(monkeypatch, tmp_path, False)
    assert (
        q["views"] == two["views"] == 1
        and q["gain"] == 0
        and two["app"] == "plain_v5_s0+facts_v3_s0@800:walls:160"
        and three["net"] == "plain_v5_s0"
        and two["threshold"] == 0.2
    )


def test_the_new_drawing_network_enters_only_if_it_helps(monkeypatch, tmp_path):
    fake(monkeypatch, tmp_path, lambda m: "+facts_v5_s0@" in m and A.H.nets(m)[1] <= 800)
    A.painter()
    two, q = A.read("choice_2.json"), A.read("choice_draw.json")
    assert (
        q["ok"]
        and q["lo"] > 0.1
        and two["draw"] == "facts_v5_s0"
        and two["app"] == "plain_v5_s0+facts_v5_s0@800:walls:160"
        and q["steps"]["999"] < q["steps"]["800"] == q["steps"]["600"]
        and two["single"] == "plain_v5_s0:walls:160"
    )  # מבין הצעדים הטובים נבחר הגבוה ביותר
    A.views()
    assert A.read("choice_2.json")["views"] == 1  # הבחירה הבאה ממשיכה מהזוג שנבחר


def test_a_drawing_network_that_does_not_help_changes_nothing(monkeypatch, tmp_path):
    fake(monkeypatch, tmp_path, lambda m: False)
    A.painter()
    two, q = A.read("choice_2.json"), A.read("choice_draw.json")
    assert not q["ok"] and two["draw"] == "facts_v3_s0" and two["app"] == "plain_v5_s0+facts_v3_s0@800:walls:160"

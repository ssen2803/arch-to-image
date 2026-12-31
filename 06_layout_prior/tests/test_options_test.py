"""שמונה ההצעות: האם הקבוצה מתארת את מה שלא ידוע."""

import multiprocessing.dummy
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).parents[1]
sys.path.insert(0, str(R / "src"))
import options_test as X


def house(split=None):
    """בית של 10 על 8 מטר על לוח של 128. split: הטור של קיר פנימי."""
    w = np.zeros((128, 128), bool)
    w[40:72, [40, 41, 78, 79]] = w[[40, 41, 70, 71], 40:80] = True
    if split:
        w[40:72, split : split + 2] = True
    full = np.zeros_like(w)
    full[40:72, 40:80] = True
    return np.stack([w, full & ~w, np.zeros_like(w)])


def dig(truth, answers):
    """החפירה חשפה רק את הקיר המערבי. answers: ההצעות, על אותו לוח."""
    v = np.zeros((128, 128), bool)
    v[40:72, 40:42] = True
    c, d = X.T.given(v, "walls", X.N)
    P = [np.stack([X.T.put(a, *d, X.N) for a in p]) for p in answers]
    return (c, d), np.zeros((22, 8), np.float32), (v, v), truth, np.array(P), False


def test_a_set_that_holds_both_possible_buildings_describes_the_unknown_better_than_one_answer():
    a, b = house(54), house(66)
    ged = lambda truth, answers: X.one(dig(truth, answers))[0]
    assert ged(a, [a]) < 0.02 and ged(a, [b]) > 0.3  # תשובה אחת: או נכון לגמרי, או טעות שלמה
    one = (ged(a, [a]) + ged(b, [a])) / 2
    both = (ged(a, [a, b]) + ged(b, [a, b])) / 2
    assert both < 0.65 * one  # הקבוצה משלמת פחות, כי היא אומרת "אחד מהשניים"
    same = X.one(dig(b, [a, a]))
    assert abs(same[0] - 2 * same[1]) < 1e-9 and same[2] == 0  # שתי הצעות זהות הן תשובה אחת


def test_a_room_counts_when_any_of_the_answers_has_it():
    q = X.one(dig(house(54), [house(), house(54), house()]))
    assert q[7] == 1 and q[6] in (0.5, 1) and q[5] >= q[3]
    assert X.one(dig(house(54), [house(), house()]))[7] == 0.5  # בלי הקיר הפנימי נמצא רק החדר הגדול מהשניים


def test_the_noise_keeps_a_sure_place_sure_and_is_the_same_for_the_same_seed():
    u = np.full((3, X.N, X.N), 0.5, np.float32)
    u[:, :40], u[:, 40:80] = 0.999, 0.001
    a, b, c = X.stir(u, 1, 4, 1), X.stir(u, 1, 4, 1), X.stir(u, 1, 4, 2)
    bold = X.stir(u, 0, 0, 1, 1)
    assert (bold > u).all() and abs(bold[0, 100, 0] - 1 / (1 + np.exp(-1))) < 1e-6
    assert X.stir(u, 0, 0, 1) is u and (a == b).all() and np.abs(a - c)[:, 80:].mean() > 0.05
    assert a[:, :40].min() > 0.9 and a[:, 40:80].max() < 0.1 and a[:, 80:].std() > 0.1


def test_the_gap_on_test_buildings_gives_every_group_the_same_weight():
    a, g = np.r_[np.full(20, 0.1), np.full(4, 0.5)], np.r_[np.zeros(20), np.ones(4)]
    assert abs(X.gap(a, np.zeros(24), g)["diff"] - 0.3) < 1e-9
    a[0] = np.nan  # מבנה בלי חדרים נסתרים לא נספר
    assert np.isfinite(X.gap(a, np.zeros(24), g)["lo"])


def test_the_name_says_which_proposals_change_and_by_how_much():
    assert (
        X.parse("700:0:0") == (700, 0, 0, 0, 1)
        and X.parse("700:2:4:0.5") == (700, 2, 4, 0.5, 1)
        and X.parse("700:2:4:0:4")[-1] == 4
    )
    assert X.parse("700:2:4:a:4") == (700, 2, 4, "a", 4) and [
        X.many(*q) for q in (("dev", "900:0:0"), ("pool", "900:0:0"), ("test", "700:0:0"), ("test", "900:0:0"))
    ] == [8, 32, 32, 16]


def test_half_of_the_proposals_can_stay_as_they_were():
    """קבוצת החצי שמורכבת מציורים קיימים זהה לקבוצה שהייתה מצוירת לפי השם שלה."""

    class Two:
        plain = None

    seen = []
    X_sample, X.H.sample = (
        X.H.sample,
        lambda m, C, F, k, seed, steps, bs, mu=None, t0=None: seen.append((seed, t0)) or (mu > 0.5)[:, None],
    )
    try:
        u = np.random.default_rng(0).uniform(0.2, 0.8, (2, 3, 32, 32)).astype(np.float32)
        C, F = np.zeros((2, 2, 32, 32), bool), np.zeros((2, 22, 8), np.float32)
        S = {n: X.proposals(Two(), C, F, n, u=u) for n in ("700:0:0", "700:2:4", "900:2:4")}
        H = X.halves(S)
        assert list(H) == ["700:2:4:0:4"]  # ל-900 אין ציור בלי רעש, ולכן אין לו חצי
        assert (H["700:2:4:0:4"] == X.proposals(Two(), C, F, "700:2:4:0:4", u=u)).all()
        assert (H["700:2:4:0:4"][:, :4] == S["700:0:0"][:, :4]).all() and (
            H["700:2:4:0:4"][:, 4:] != S["700:0:0"][:, 4:]
        ).any()
        assert {t for _, t in seen} == {700, 900} and len({s for s, _ in seen}) == 8
    finally:
        X.H.sample = X_sample


def test_the_eight_that_are_shown_hold_one_of_every_kind():
    """32 ציורים: 28 של אותו בית, ושלושה ואחד של בתים אחרים. הדומות ביותר מראות בית אחד שמונה פעמים, והנציגות
    מראות את שלושתם."""
    kinds = [house(54)] * 28 + [house(66)] * 3 + [house()]
    v = np.zeros((128, 128), bool)
    v[40:72, 40:42] = True
    c, d = X.T.given(v, "walls", X.N)
    P = np.array([np.stack([X.T.put(a, *d, X.N) for a in p]) for p in kinds])
    q = X.shelf((c, np.zeros((22, 8), np.float32), P))
    assert set(q) == {"first", "central", "spread16", "spread32", "spreadfit", "whole32"} and all(
        len(set(j)) == 8 for j in q.values()
    )
    assert (
        max(q["central"]) < 28
        and {28, 31} <= {28 if 28 <= i < 31 else i for i in q["spread32"]}
        and q["spread32"][0] == q["central"][0]
    )
    assert q["first"][0] == X.T.pick(P[:8], c, np.zeros((22, 8), np.float32))


def test_the_pool_takes_one_excavation_of_every_building():
    A, B = X.cases("dev"), X.cases("pool")
    assert len(B) == len({a[4] for a in B}) == len({a[4] for a in A}) and all(
        any(b[0][0] is a[0][0] or (b[0][0] == a[0][0]).all() for a in A[3 * i : 3 * i + 3]) for i, b in enumerate(B)
    )


def test_with_facts_the_first_one_is_the_one_that_the_app_picks():
    """עובדה אחת, "שני חדרים": ההצעה הראשונה היא זו ש-T.pick בוחרת, וציור שלא מתאים לעובדה לא נכנס ל-spreadfit."""
    v = np.zeros((128, 128), bool)
    v[40:72, 40:42] = True
    c, d = X.T.given(v, "walls", X.N)
    P = np.array([np.stack([X.T.put(a, *d, X.N) for a in p]) for p in [house(54)] * 20 + [house()] * 12])
    f = np.zeros((22, 8), np.float32)
    f[1, :2] = 1, 2
    q = X.shelf((c, f, P))
    assert q["central"][0] == q["spread32"][0] == q["spreadfit"][0] == X.T.pick(P, c, f) and max(
        q["spreadfit"]
    ) < 20 <= max(q["spread32"])


def test_a_block_of_wall_and_a_loose_end_are_seen():
    a, b, c = house(54), house(54), house(54)
    b[0, 44:56, 60:72] = True  # גוש של שלושה מטרים
    c[0, 41:56, 66:68] = True  # קיר שנגמר באמצע החדר
    q = {n: X.one(dig(house(54), [p]))[-2:] for n, p in dict(good=a, block=b, end=c).items()}
    assert [q[n][0] for n in ("good", "block", "end")] == [0, 1, 0] and q["good"][1] < q["end"][1]
    v = np.zeros((128, 128), bool)
    v[40:72, 40:42] = True
    k, d = X.T.given(v, "walls", X.N)
    P = np.array([np.stack([X.T.put(z, *d, X.N) for z in p]) for p in [b] * 12 + [a] * 9 + [house(66)] * 11])
    s = X.shelf((k, np.zeros((22, 8), np.float32), P))
    # הצעה עם גוש לא מוצגת
    assert min(s["whole32"]) >= 12 and len(set(s["whole32"])) == 8 and min(s["spread32"]) < 12


def test_the_first_comes_from_the_usual_proposals_and_the_others_from_both():
    v = np.zeros((128, 128), bool)
    v[40:72, 40:42] = True
    c, d = X.T.given(v, "walls", X.N)
    lay = lambda q: np.array([np.stack([X.T.put(z, *d, X.N) for z in p]) for p in q])
    block = house(54)
    block[0, 44:56, 60:72] = True
    j = X.blend(
        (
            c,
            np.zeros((22, 8), np.float32),
            lay([house(54)] * 15 + [block]),
            lay([house(66)] * 6 + [block] * 6 + [house()] * 4),
        )
    )
    assert (
        j[0] < 15
        and len(set(j)) == 8
        and any(16 <= i < 22 for i in j)
        and any(i >= 28 for i in j)
        and not any(i == 15 or 22 <= i < 28 for i in j)
    )
    j = X.blend((c, np.zeros((22, 8), np.float32), lay([block] * 16), lay([house(66)] * 16)))
    assert j[0] < 16 and min(j[1:]) >= 16  # אם בכל הרגילות יש גוש, הראשונה עדיין מהן


def test_a_block_is_measured_against_the_walls_that_were_found():
    """מה שהיישום מראה מאז המבחן. גוש של 3 מ' ליד קיר דק נשאר בחוץ, ואותו גוש ליד מגדל עבה ממנו הוא קיר רגיל.
    תמיד שמונה הצעות."""
    v = np.zeros((128, 128), bool)
    v[40:72, 40:42] = True
    fort = np.zeros_like(v)
    fort[40:72, 40:56] = True  # קיר של 4 מ'
    assert X.solid(v) == 3 and X.solid(fort) == 6
    c, d = X.T.given(v, "walls", X.N)
    lay = lambda q: np.array([np.stack([X.T.put(z, *d, X.N) for z in p]) for p in q])
    block = house(54)
    block[0, 44:56, 60:72] = True
    f = np.zeros((22, 8), np.float32)
    j = X.filled((c, f, lay([house(54)] * 16), lay([house(66)] * 12 + [block] * 4)))
    assert len(j) == len(set(j)) == 8 and max(j) < 28
    j = X.filled((c, f, lay([house(54)] * 3 + [block] * 13), lay([block] * 16)))
    # אין שמונה בלי גוש, ולכן מוסיפים גם כאלה
    assert len(j) == len(set(j)) == 8 and j[0] < 3 and set(range(3)) <= set(j)


def test_the_final_test_runs_once_and_uses_what_was_chosen(tmp_path, monkeypatch):
    """מבחן קטן על ארבע חפירות מזויפות. בהיום כל ההצעות הן אותו בית, ובסגנון החדש חצי מהן בית אחר: אצל מבנים
    מהסוג השני רק הקבוצה החדשה מוצאת את החדרים."""
    monkeypatch.setattr(X, "O", tmp_path)
    monkeypatch.setattr(X, "W", tmp_path)
    # תהליכונים, כדי לא לטעון את torch שמונה פעמים
    monkeypatch.setattr(X.mp, "Pool", multiprocessing.dummy.Pool)
    v = np.zeros((128, 128), bool)
    v[40:72, 40:42] = True
    c, d = X.T.given(v, "walls", X.N)
    lay = lambda q: np.array([np.stack([X.T.put(z, *d, X.N) for z in p]) for p in q])
    F = np.zeros((22, 8), np.float32)
    monkeypatch.setattr(
        X, "cases", lambda which: [((c, d), F, (v, v), house([54, 66][i % 2]), i, i // 2) for i in range(4)]
    )
    u = np.repeat(np.where(lay([house(54)])[0], 230, 5)[None], 4, 0).astype(np.uint8)
    for name, q in (("700:0:0", [house(54)] * 32), ("900:0:0", [house(66)] * 16)):
        np.savez_compressed(
            tmp_path / f"test_{name.replace(':', '_')}.npz", P=np.packbits(np.repeat(lay(q)[None], 4, 0), axis=-1), u=u
        )
    (tmp_path / "choice.json").write_text(
        X.json.dumps(dict(style="900:0:0", control=dict(noise=[2, 4], way="spread32")))
    )
    X.test()
    o = X.json.loads((tmp_path / "test.json").read_text(encoding="utf-8"))
    a = o["new_now"]
    assert (
        set(o["pass"]) == {f"K-{i}" for i in range(1, 8)}
        and o["pass"]["K-2"]
        and o["pass"]["K-4"]
        and a["ged"]["diff"] < 0 < a["rooms_any"]["diff"]
        and a["shown"]["diff"] == 0
        and o["buildings"] == 4
    )
    try:
        X.test()
    except AssertionError as e:
        assert "tested already" in str(e)
    else:
        raise AssertionError("ran twice")

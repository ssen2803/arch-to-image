"""Tables of README.md. Loaded by build_decks.context(); only UPPER-CASE names reach the template.

Every number comes from the result file of its experiment. A test that has not run yet shows as "…", never as a number.
"""

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_parts as F  # noqa: E402

_ROOT = F._ROOT
_R06 = _ROOT / "06_layout_prior" / "results"
_get, _load, _v = F._get, F._load, F._v


# the same networks on the same excavations without any facts: measured after the tests, so there is no pass mark
_BARE = _load(_R06 / "dig_v3" / "no_facts.json")
_CLEAN, _CLEANAPP = (_load(F._R08 / "straight" / f"clean_{n}.json") for n in ("main", "test"))


def _md(rows):
    return "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in rows)


def _num(v, fmt="{:.2f}"):
    return "…" if v is None else fmt.format(v).replace("-", "\u2212")


def _band(q, d=2):
    return (
        "…"
        if not q
        else f"{q['diff']:+.{d}f} [{q['lo']:+.{d}f}, {q['hi']:+.{d}f}]".replace("-", "\u2212")
        if "hi" in q
        else f"{q['diff']:+.{d}f} [{q['lo']:+.{d}f}, …]".replace("-", "\u2212")
    )


def _word(ok):
    return "…" if ok is None else "passed" if ok else "**failed**"


def TABLE6():
    """The six methods, and the first round of the diffusion model, on 150 excavations and on the real plans."""
    o = []
    M = [*F.METHODS6[:4], F.ROUND1, *F.METHODS6[4:]]
    for a, name, line, tag in M:
        c = F._ci(a, "one" if a == "llm" else "pick")
        if not c:
            F.MISSING.append("dig_v3:" + a)
        r = _get(F._REAL, f"passed QA/f1/{a} pick") or _get(F._REAL, f"passed QA/f1/{a}")
        g = lambda u: _get(F._D, f"means/{a}/{u}")  # noqa: E731, B023
        o.append(
            (
                f"**{name}**" if a == "joint" else name,
                f"{line} ({tag})",
                f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]" if c else "…",
                _num(g("top") if a != "regress" else _get(_CLEAN, "means/regress/best of eight"))
                if a in ("before", "diffusion", "joint", "regress")
                else "–",
                "…" if g("found") is None else f"{100 * g('found'):.0f}%",
                _num(_get(F._WIDE, a + "/area_ratio"), "{:.1f}×"),
                "not run" if a == "llm" else _num(r),
            )
        )
    return _md(o)


_CRITERIA = [
    ("V-1", "diffusion, round 2 minus round 1: at least 0.03"),
    ("V-2", "diffusion minus the rule: at least 0.05"),
    ("V-3", "diffusion minus the look-up: at least 0.05"),
    ("V-4", "diffusion minus the language model: at least 0.05"),
    ("V-5", "diffusion not worse than the plain network by more than 0.02"),
    ("V-6", "closes rooms better than the plain network"),
    ("V-7", "walls that all eight answers share are there in at least 85% of the places"),
    ("J-1", "both networks minus diffusion alone: at least 0.05"),
    ("J-2", "both networks not worse than the plain network by more than 0.02"),
    ("J-3", "both networks find more hidden rooms than the plain network"),
    ("J-4", "best of the eight answers minus the plain network: at least 0.03"),
    ("J-5", "both networks: walls that all eight answers share are there in at least 85% of the places"),
]


# the test with what the app really knows: only the found walls
_APP = _load(_R06 / "app_v4" / "results_2.json")
# which plain network goes into the app, chosen on development buildings
_NET = _load(_R06 / "app_v4" / "choice_3.json")
_APPMARKS = [
    ("W-1", "as in the app, both networks minus diffusion alone: at least 0.03"),
    ("W-2", "as in the app, both networks minus the rule: at least 0.05"),
    ("W-3", "as in the app, walls that all eight answers share are there in at least 85% of the places"),
    ("W-4", "as in the app, both networks not worse than the plain network by more than 0.02"),
    ("W-5", "as in the app, both networks find more hidden rooms than the plain network"),
]


def _again():
    """What the second training said about the same question, when it did not agree."""
    q = _load(_SEED2)
    return f"; in a second training {_band(q['gaps']['Z-3'], 3)}, not met" if q and not q["pass"]["Z-3"] else ""


def _verdicts():
    """Every registered criterion of the completion test with its result, passed or not."""
    o = [
        (
            k,
            t,
            ("…" if not _v(k) else f"{100 * _v(k)['right']:.0f}%" if "right" in _v(k) else _band(_v(k), 3))
            + (_again() if k == "J-2" else ""),
            _word(_v(k) and _v(k)["ok"]),
        )
        for k, t in _CRITERIA
    ]
    p = _get(F._REAL, "passed QA") or {}
    for k, t, need in (
        ("D-1", "real plans, diffusion minus the look-up: at least 0.05", 0.05),
        ("D-2", "real plans, diffusion minus the rule: above 0", 0),
    ):
        q = p.get(k)
        o.append((k, t, _band(q, 3), _word(q and bool(q["lo"] > 0 and q["diff"] >= need))))
    q = _get(F._REAL, "agree 7 of 8")
    o.append(
        (
            "D-3",
            "real plans: walls that seven or more answers share are there in at least 70% of the places",
            f"{100 * q['right']:.0f}%" if q else "…",
            _word(q and q["right"] >= 0.7),
        )
    )
    w = _get(_APP, "verdict") or {}
    for k, t in _APPMARKS:
        q = w.get(k)
        o.append(
            (k, t, "…" if not q else f"{100 * q['right']:.0f}%" if "right" in q else _band(q, 3), _word(q and q["ok"]))
        )
    w = _get(_load(F._R08 / "straight" / "join_test.json"), "verdict") or {}
    for k, t in (
        ("C-1", "closing the gaps in proposed walls before they are shown finds more hidden rooms: above 0"),
        ("C-2", "the same step does not move the walls away from their place: F1 falls by at most 0.01"),
    ):
        q = w.get(k)
        o.append((k, t, _band(q, 3), _word(q and q["ok"])))
    w = _get(_load(F._R08 / "straight" / "clean_test.json"), "verdict") or {}
    for k, t in (
        ("C-3", "after the same cleaning, both networks find more hidden rooms than the plain network: above 0"),
        ("C-4", "after the same cleaning, the plain network alone scores higher than both networks: above 0"),
        ("C-5", "best of eight drawings minus best of eight thresholds of the plain network: above 0"),
    ):
        q = w.get(k)
        o.append((k, t, _band(q, 3), _word(q and q["ok"])))
    for k, t in (
        ("R-1", "12 real plans: the training on broken walls helped the plain network: above 0"),
        ("R-2", "12 real plans, as in the app: both networks not worse than the rule by more than 0.05"),
    ):
        q = _get(F._WORN, "all/" + k)
        o.append((k, t, _band(q, 3), _word(q and F._WORN["pass"][k])))
    for k, t in (
        (
            "F-1",
            "real plans of reports it had not seen: a short training on other real plans helped the plain network: above 0",
        ),
        ("F-2", "the same: the adapted network minus the rule: above 0"),
    ):
        q = _get(F._TUNE, "all/" + k)
        o.append((k, t, _band(q, 3), _word(q and F._TUNE["pass"][k])))
    q = _get(F._TUNE, "forgetting")
    o.append(
        (
            "F-3",
            "the adapted network on the development buildings, without and with facts: a drop of at most 0.01",
            f"{q['bare']:+.3f}, {q['facts']:+.3f}".replace("-", "\u2212") if q else "…",
            _word(q and F._TUNE["pass"]["F-3"]),
        )
    )
    q = _get(F._TUNE, "outline/all/F-4")
    o.append(
        (
            "F-4",
            "as F-2, when the user has drawn a line around the excavated ground and the rule knows it too: above 0",
            _band(q, 3),
            _word(q and F._TUNE["pass"]["F-4"]),
        )
    )
    for k, t in (
        (
            "A-1",
            "second round of that training, with the line: it helped the proposal that the app shows first: above 0",
        ),
        (
            "A-2",
            "the same: that proposal minus the simple rule, which gets only the walls and is stronger that way: above 0",
        ),
    ):
        q = _get(F._TWO, "all/" + k)
        o.append((k, t, _band(q, 3), _word(q and F._TWO["pass"][k])))
    for k, t, u in (
        ("O-1", "150 excavations, as in the app: that line helps both networks: above 0", "test/O-1"),
        ("O-2", "12 real plans: the same", "real/O-2"),
    ):
        q = _get(F._LINE, u)
        o.append((k, t, _band(q, 3), _word(q and q["ok"])))
    e, ok = F._EIGHT or {}, _get(F._EIGHT, "pass") or {}
    for k, t, u in (
        (
            "K-1",
            "the eight plans that the app shows, new minus old: distance of the set from the real building, lower is better: below 0",
            "new_now/ged",
        ),
        ("K-2", "the first of them, new minus old: F1 falls by at most 0.02", "new_now/shown"),
        ("K-3", "hidden rooms that at least one of the eight has, new minus old: above 0", "new_now/rooms_any"),
        (
            "K-4",
            "they look like buildings: a solid block of wall in at most 5% of them, and at most 1.25 times the loose wall ends",
            None,
        ),
        (
            "K-5",
            "distance of the set, new minus the plain network with the same kind of noise: below 0",
            "new_plain/ged",
        ),
        ("K-6", "loose wall ends per 100 m, new minus the plain network with noise: below 0", "new_plain/ends"),
        (
            "K-7",
            "hidden rooms that at least one of the eight has, new minus the plain network with noise: above 0",
            "new_plain/rooms_any",
        ),
    ):
        m = _get(e, "means")
        o.append(
            (
                k,
                t,
                _band(_get(e, u), 1 if k == "K-6" else 3)
                if u
                else f"{100 * m['new']['lumps']:.0f}% of the plans; {m['new']['ends']:.1f} loose ends, old {m['now']['ends']:.1f}"
                if m
                else "…",
                _word(ok.get(k)),
            )
        )
    e, ok = F._NEXT or {}, _get(F._NEXT, "pass") or {}
    for k, t, u in (
        (
            "G-1",
            "a square of 5 x 5 m where the plain network is least sure, minus a random square: F1 of the ground that neither opened: above 0",
            "rest/against random/unsure",
        ),
        ("G-2", "the same, on all the ground that was not excavated at first: above 0", "whole/against random/unsure"),
        ("G-3", "what that square improves, divided by what a random square improves: at least 1.2", None),
    ):
        o.append((k, t, _band(_get(e, u), 3) if u else f"{e['ratio']:.2f}" if e else "…", _word(ok.get(k))))
    s = F._SURE or {}
    ok = s.get("pass") or {}
    o.append(
        (
            "S-1",
            "the app's percentage is off by at most 10 points on average, in five equal groups of walls",
            f"{100 * s['gap']:.0f} points" if s else "…",
            _word(ok.get("S-1")),
        )
    )
    o.append(
        (
            "S-2",
            "that percentage tells right from wrong walls better than counting answers: AUC +0.02",
            _band(s.get("auc"), 3),
            _word(ok.get("S-2")),
        )
    )
    if F._OWN:
        a, z, ok = F._OWN["test"]["before"], F._OWN["test"]["after"], F._OWN["pass"]
        for k, t, u in (
            (
                "T-1",
                "no facts at all, and a calibration of its own for that case, from the development buildings: that percentage is off by at most 5 points",
                "gap",
            ),
            ("T-2", "the same: inside one building it is off by no more than with the first calibration", "each"),
        ):
            o.append((k, t, f"{100 * z[u]:.1f} points, before {100 * a[u]:.1f}", _word(ok[k])))
    u = F._AGAIN or {}
    ok = u.get("pass") or {}
    pts = lambda *k: ", ".join(f"{100 * u[i]['gap']:.1f}" for i in k) + " points" if u else "…"  # noqa: E731
    o.append(
        (
            "U-1",
            "12 real plans: that percentage, calibrated again with how broken the found walls are, is off by at most 10 points; each report is tested with a calibration that did not see it",
            pts("after") + (f", before {pts('before')}" if u else ""),
            _word(ok.get("U-1")),
        )
    )
    o.append(
        (
            "U-2",
            "the same calibration on published buildings, development and test: off by at most 10 points",
            pts("development", "test"),
            _word(ok.get("U-2")),
        )
    )
    o.append(
        (
            "U-3",
            "12 real plans: it tells right from wrong walls no worse than before: AUC falls by at most 0.02",
            f"{u['before']['auc']:.3f} → {u['after']['auc']:.3f}" if u else "…",
            _word(ok.get("U-3")),
        )
    )
    e = F._STEP or {}
    ok = e.get("pass") or {}
    low = lambda m: f"{100 * e[m]['after']['gap']:.0f} points, before {100 * e[m]['before']['gap']:.0f}" if e else "…"  # noqa: E731

    def near(m):
        """The gain inside one plan, in points. A lower end that rounds to zero is said in words, because its side decides."""
        q = {k: 100 * v for k, v in e[m]["nearer"].items() if k in ("diff", "lo", "hi")}
        zero = "just below 0" if math.copysign(1, q["lo"]) < 0 else "just above 0"
        lo = zero if abs(q["lo"]) < 0.05 else f"{q['lo']:.1f}"
        return f"{q['diff']:.1f} [{lo}, {q['hi']:.1f}]".replace("-", "\u2212")

    o.append(
        (
            "E-1",
            "12 real plans: that percentage, lowered by the same step for every wall, is off by at most 10 points; the step comes from the other reports only",
            low("walls"),
            _word(ok.get("E-1")),
        )
    )
    o.append(("E-2", "the same, when the user outlined the excavated ground", low("outlined"), _word(ok.get("E-2"))))
    o.append(
        (
            "E-3",
            "inside one plan the step brings the percentage closer to the truth, with the outline and without it: both above 0",
            f"{near('outlined')} points; without the outline {near('walls')}" if e else "…",
            _word(ok.get("E-3")),
        )
    )
    return o


def WHY_MD():
    """The controlled experiment behind the two networks: one diffusion model, different starts (development
    buildings)."""
    d = _load(_R06 / "dig_v3" / "joint" / "dev.json")
    s, c = d["start"]["facts"], d["control"]
    q = [
        ("noise only", s["from noise"]),
        ("an empty guess", c["flat"]),
        ("the plain network's guess for another building", c["other"]),
        ("the vote of its own answers", c["own"]),
        ("**the plain network's guess**", s["800"]),
        ("(the plain network alone)", s["plain"]),
    ]
    return (
        "| The diffusion model starts from | F1, 126 development excavations | Hidden rooms found (raw answers) |\n|---|---|---|\n"
        + _md([(n, _num(v["shown"]), f"{100 * v['found']:.0f}%") for n, v in q])
    )


def APPTEST():
    """The same 150 excavations when nobody says which ground was excavated, as in the app. One row per method,
    the last column on 12 real plans."""
    if not _APP or not F._WORN:
        F.MISSING.append("app_v4:results_2, real")
        return "The test has not run yet."
    m, r = _APP["means"], F._WORN["all"]["f1"]
    names = [
        ("extend", "Rule", "extend"),
        ("before", "Diffusion, round 2, from noise", "before"),
        ("single", "Plain network, trained on this view", _NET["net"]),
        ("app", "**Both networks**", "app"),
    ]
    rows = [
        (
            n,
            _num(m[a]["pick"]),
            _num(m[a]["top"] if a != "single" else _get(_CLEANAPP, "means/single/best of eight"))
            if a != "extend"
            else "–",
            f"{100 * m[a]['found']:.0f}%",
            _num(r.get(k)),
        )
        for a, n, k in names
    ]
    return (
        "| Method | Wall-line F1 | Best of 8 answers | Hidden rooms found (raw answers) | F1 on 12 real excavation plans |\n|---|---|---|---|---|\n"
        + _md(rows)
    )


def SHORT():
    """The research question, answered in a few lines at the top of the README."""
    b, u, r = _get(_BARE, "main") or {}, F._SURE or {}, _get(F._REAL, "passed QA/f1") or {}
    e, m = _get(F._EIGHT, "means") or {}, _get(_APP, "means") or {}
    if not b or not e or not m:
        F.MISSING.append("dig_v3:no_facts, options:test, app_v4:results_2")
    assert not e or (F._EIGHT["pass"]["K-6"] and not F._EIGHT["pass"]["K-5"]), (
        "the last line was written for these results"
    )
    pc = lambda q, k: "…" if not q else f"{100 * q[k]:.0f}"  # noqa: E731
    return "\n".join(
        (
            f"- **Is it right?** In 150 simulated excavations of 50 published buildings, both networks together score {_num(F._ci('joint', 'pick')[0])} on the hidden walls (F1, where 1 is perfect). A rule that only extends the found walls scores {_num(F._ci('extend', 'pick')[0])}. "
            f"This test is easier than real use: the networks know which ground was excavated, and they are told facts that I computed from the complete building. The app does not know that ground, and there they score {_num(_get(m, 'app/pick'))}, without any facts {_num(_get(_BARE, 'app/app/f1'))}, and the rule {_num(_get(m, 'extend/pick'))}. "
            f"**On plans of real excavations no network beat the rule:** on eight plans both networks together score {_num(r.get('joint pick'))}, the plain network alone {_num(r.get('regress'))}, and the rule {_num(r.get('extend'))}.",
            f"- **Does it say how sure it is?** The app writes a percentage beside every proposed wall. On published buildings it is off by {pc(u, 'gap')} points over all the walls together, and by {pc(u, 'each')} points inside one building.{UNTOLD()} On real excavations it is too high: it said {pc(F._FIELD, 'promised')}% on average, and {pc(F._FIELD, 'there')}% of the walls were there.",
            "- **Does it leave the evidence alone?** The networks cannot move a wall that was found: it is written back after every step. The 3D model gives each wall one straight edge, which shifts by up to half a metre.",
            f"- **Is diffusion needed?** Not for one accurate answer: a plain network of the same size scores {_num(F._ci('regress', 'pick')[0])}, and without facts it is a little better than both networks together ({_num(_get(b, 'regress/f1'))} against {_num(_get(b, 'joint/f1'))}). "
            f"Diffusion adds several plans whose walls close: {_num(_get(e, 'new/ends'), '{:.1f}')} loose wall ends per 100 m, against {_num(_get(e, 'plain/ends'), '{:.1f}')} when the plain network gives several answers. It does not describe the unknown better: as a set, the answers of the plain network are closer to the real building.",
        )
    )


def SHORT_HE():
    """The same answers in Hebrew, for the notes of the release."""
    u, r = F._SURE or {}, _get(F._REAL, "passed QA/f1") or {}
    n = F.own() or F._SUREBARE
    pc = lambda q, k: "…" if not q else f"{100 * q[k]:.0f}"  # noqa: E731
    return "\n".join(
        (
            f"- **ההשלמה נכונה?** ב-150 חפירות מדומות של 50 מבנים שפורסמו שתי הרשתות יחד קיבלו ציון {_num(F._ci('joint', 'pick')[0])}, וכלל פשוט שממשיך קירות {_num(F._ci('extend', 'pick')[0])}. "
            "המבחן הזה קל יותר משימוש אמיתי: הרשתות יודעות איזה שטח נחפר, וקיבלו עובדות שחושבו מהבניין השלם. "
            f"היישום לא יודע מה נחפר, ושם הציון הוא {_num(_get(_APP, 'means/app/pick'))}, בלי עובדות {_num(_get(_BARE, 'app/app/f1'))}, והכלל מקבל {_num(_get(_APP, 'means/extend/pick'))}.",
            f"- **ובחפירות אמיתיות?** שם אף רשת לא ניצחה את הכלל: בשמונה תוכניות שתי הרשתות יחד קיבלו {_num(r.get('joint pick'))}, והכלל {_num(r.get('extend'))}.",
            f"- **היא יודעת כמה היא בטוחה?** במבנים שפורסמו האחוז שליד קיר סוטה ב-{pc(u, 'gap')} נקודות על כל הקירות יחד{f', וב-{pc(n, 'gap')} בלי עובדות' if n else ''}. בחפירות אמיתיות הוא גבוה מדי.",
            "- **מה שנמצא נשמר?** כן. הרשתות לא יכולות להזיז קיר שנחפר.",
            "- **צריך דיפוזיה?** לא בשביל תשובה אחת מדויקת. היא מוסיפה כמה תוכניות שהקירות שלהן נסגרים.",
            "- **זה תיעוד?** לא. אלה הדמיות משוערות, וארכאולוג עוד לא בדק אותן.",
        )
    )


def TALLY_SHORT():
    """How many pass marks of the main tests were met, in one sentence for the notes of the release."""
    v = [x[3] for x in _verdicts()]
    good, bad = v.count("passed"), v.count("**failed**")
    return f"The main tests of the completion had {len(v)} pass marks, written before the runs: {good} were met and {bad} were not."


def ORDER():
    """What git can prove about 'written before the run': the tests whose criteria were saved earlier than their
    results, and what is only my word."""
    t = [
        "the [larger buildings](08_reconstruction/results/big/criteria.md): the criteria were saved in the evening and the results came the next day",
        "the comparisons of a report with its plan ([differences](08_reconstruction/results/loci/criteria_apart.md), [slips again](08_reconstruction/results/loci/criteria_apart_2.md), [slips in real numbers](08_reconstruction/results/loci/criteria_slips_real.md), [distances](08_reconstruction/results/loci/criteria_near.md)): the criteria were saved before the code, and the code before the run",
    ]
    if _load(_SEED2):
        t.append(
            "the [second training](06_layout_prior/results/dig_v3/criteria_seed.md): its criteria were published on GitHub hours before its test"
        )
    if F._OWN:
        t.append(
            "the [percentages without facts](08_reconstruction/results/place/criteria_bare.md): both the criteria and the code were saved before the run"
        )
    return (
        f"Git can prove this order only for the later tests: {'; '.join(t)}. "
        "The criteria of [how much the text must say](08_reconstruction/results/info_curve/criteria.md) were saved when a part of its runs was already done, and those of the other tests together with their results. There the reader has only my word and the dates inside the files."
    )


def ORDER_SHORT():
    """The same for the notes of the release, without the names of the tests."""
    return "For the later tests git can prove that the pass marks came before the results. For the others there is my word, and the dates inside the files."


def CODES():
    """What the letters of the pass marks mean, where the README first uses them."""
    return (
        "A code such as V-5 names one pass mark, and the letter is the test: V the main test, J both networks together, W the view of the app, C the cleaning, K the set of eight plans, G the next square, S the percentages"
        + (", T the percentages without facts" if F._OWN else "")
        + ", and D, R, F, A, O, U and E real excavations. All of them are listed under the main results."
    )


def NEXTSTEPS():
    """What should come next, and which result asks for it."""
    b = _load(F._R08 / "approved" / "summary.json")
    q = _load(_ROOT / "07_plan_measure" / "results" / "qa_round4.json")["yes_counts"]["round4_v5"]
    return "\n".join(
        (
            f"- **Ask archaeologists.** The app already built {b['built']} sites from {b['plans']} approved plans, and nobody has checked them. The saved report ends with numbered questions that can be answered by mail.",
            f"- **Read real plans more reliably.** The walls were right in {q['walls']} of {q['plans']} plans, and every later station depends on this one.",
            "- **Learn from what excavations leave.** The networks learned clean plans. More approved plans, with the excavated ground marked on them, are the next thing to try: with that line a network adapted to real plans was the best that I saw there.",
            "- **Larger sites,** building by building.",
        )
    )


def WORDSCORE():
    """The score in words, for a reader who does not know F1: precision and recall of the main test."""
    w, r = (_get(F._WIDE, k) for k in ("joint", "extend"))
    if not w or not r:
        F.MISSING.append("dig_v3:describe")
        return ""
    p = lambda q, k: f"{100 * q[k]:.0f}%"  # noqa: E731
    return f"In words: on average {p(w, 'precision')} of the wall lines that both networks draw are really there, and they find {p(w, 'recall')} of the hidden ones. For the rule these are {p(r, 'precision')} and {p(r, 'recall')}."


def ONEOF8():
    """Which of the eight answers is scored, and what the mean of all eight is."""
    m = _get(F._D, "means") or {}
    d = _load(F._DIG.with_name("dev.json")) or {}
    far, real = (
        0.25 * _get(q, k) for q, k in ((d, "extend/choice"), (_load(F._DIG.with_name("dev_hole.json")), "choice"))
    )
    return (
        "The F1 of a method that gives eight answers belongs to one of them: the one that fits the facts best and is most like the others. "
        f"The mean of all eight is {_num(_get(m, 'joint/mean'))} for both networks together and {_num(_get(m, 'diffusion/mean'))} for diffusion alone. "
        f"The rule extends a wall by up to {far:.1f} m, and in the last column by up to {real:.0f} m; both lengths were chosen on development buildings."
    )


def CASES3():
    """Three examples, chosen by their rank among the excavations that may be shown (final_assets.py case, three)."""
    q = F._CASE
    if not all(t in q for t in ("high", "median", "low")) or not (F._PIC / "fig_cases.jpg").exists():
        F.MISSING.append("fig_cases.jpg")
        return ""
    s = lambda t: f"{_num(q[t]['score']['joint'])} (the rule {_num(q[t]['score']['extend'])})"  # noqa: E731
    return (
        "![A strong, a median and a weak example](visuals/final/fig_cases.jpg)\n"
        f"*Three of the {q['low']['n']} simulated excavations whose plans may be shown, chosen by rank and not by eye. Left: a strong one, nine of ten score lower: {q['high']['name']}, F1 {s('high')}. "
        f"Middle: the median, {q['median']['name']}, {s('median')}. Right: a weak one, nine of ten score higher: {q['low']['name']}, {s('low')}. Blue: walls that were found. White: excavated, no wall. Orange: proposed. Outline: the real walls that are still hidden.*"
    )


def APPROVED_SHORT():
    """The run of the app on approved reports, in one line for the notes of the release. Counts only."""
    a, b = (_load(F._R08 / "approved" / f"{n}.json") for n in ("summary_1", "summary"))
    if not a or not b:
        return ""
    return f"- The whole app ran on {b['plans']} plans from 12 approved reports. The first run built {a['built']} of them, and after repairs it builds {b['built']}. This is only a count: nobody has checked these reconstructions yet."


def NOFACTS_MD():
    """What the facts are worth in both tests: the same networks on the same excavations, without any facts."""
    if not _BARE:
        F.MISSING.append("dig_v3:no_facts")
        return "This has not been measured yet."
    name = {
        "nearest": "Look-up",
        "regress": "Plain network",
        "diffusion": "Diffusion, round 2",
        "joint": "**Both networks**",
        "single": "Plain network, trained on the view of the app",
        "app": "**Both networks, as in the app**",
    }
    rows = [
        (
            n,
            t,
            _num(q["f1_with"]),
            _num(q["f1"]),
            _band(q["facts_give"]),
            _band(q["over_rule"]),
        )
        for k, n in (("main", "excavated ground known"), ("app", "only the walls known"))
        for a, t in name.items()
        if (q := _BARE[k].get(a))
    ]
    j, a = _BARE["main"]["joint"], _BARE["app"]["app"]
    beat = j["over_rule"]["lo"] > 0 and a["over_rule"]["lo"] > 0
    return (
        "| Test | Method | With the facts | Without facts | The facts give | Without facts, minus the rule |\n|---|---|---|---|---|---|\n"
        + _md(rows)
        + f"\n\nThe rule scores {_num(_BARE['main']['extend']['f1'])} in the first test and {_num(_BARE['app']['extend']['f1'])} in the second. "
        + (
            "So on published buildings the networks beat the rule even when nobody tells them anything about the building. "
            if beat
            else "**So without facts the lead over the rule is not certain in both tests.** "
        )
        + (
            f"**But without facts the plain network alone is better than both networks together:** both minus the plain network is {_band(j['over_plain'], 3)} in the first test and {_band(a['over_plain'], 3)} in the second. With the facts there is no clear difference in the first test (J-2), and a small one in the second (W-4)."
            if j["over_plain"]["hi"] < 0 and a["over_plain"]["hi"] < 0
            else ""
        )
        + _bare_cleaned()
    )


def _bare_cleaned():
    """The same comparison without facts, after the cleaning that the app gives to every answer."""
    c = _load(F._R08 / "straight" / "clean_bare.json")
    if not c:
        F.MISSING.append("straight:clean_bare")
        return ""
    d = lambda t, n: _band(c["difference"][f"{t}: {n}, cleaned, both - plain"], 3)  # noqa: E731
    m = lambda a, n: c["means"][a]["cleaned"][n]  # noqa: E731
    return (
        f" After the cleaning that the app gives to every answer, both minus the plain network is {d('main', 'f1')} and {d('app', 'f1')}. "
        f"Hidden rooms found, as in the app: both networks {100 * m('app', 'found'):.0f}%, the plain network {100 * m('single', 'found'):.0f}% ({d('app', 'found')}). "
        f"The plans of the app still come from both networks, because the walls of the plain network close less well: {m('single', 'ends'):.0f} loose wall ends per 100 m against {m('app', 'ends'):.0f}, and closed rooms {d('app', 'rooms')} in favour of both networks."
    )


def RULE_MD():
    """The score of the simple rule on the real plans, in every test that has one: it depends on what the rule
    is told, on how far it may extend a wall, and on which plans count."""
    if not (F._REAL and F._WORN and F._TUNE):
        return ""
    r, w, t, o = F._REAL, F._WORN, F._TUNE, F._TUNE["outline"]
    f = lambda q, k: (_num(q["passed QA"]["f1"][k]), _num(q["all"]["f1"][k]))  # noqa: E731
    return (
        "| Test | What the rule is told | A wall is extended by up to | 8 plans that passed the check | All 12 plans |\n|---|---|---|---|---|\n"
        + _md(
            [
                ("D", "the found walls and the excavated ground", "12 m", *f(r, "extend")),
                ("R", "the found walls, as in the app", "12 m", *f(w, "extend")),
                ("F, A", "the found walls", "a length chosen on the other reports", *f(t, "rule")),
                (
                    "F",
                    "the found walls and the line that the user draws",
                    "a length chosen on the other reports",
                    *f(o, "rule"),
                ),
                (
                    "[the ninth proposal in the app](06_layout_prior/results/app_v4/notes.md)",
                    "the found walls",
                    "4.5 m",
                    "0.33",
                    "0.33",
                ),
            ]
        )
    )


def TRIED():
    """Four attempts to help on real excavations: what was tried, what it gave on the same 12 plans, and what
    happened with it."""
    if not (_NET and F._WORN and F._TUNE and F._TWO and F._LINE):
        F.MISSING.append("app_v4:real, field, field_2, outline")
        return "These experiments have not run yet."
    a, b = _NET["table"]["plain_v4"][_NET["old"]], _NET["table"]["plain_v5"][_NET["new"]]
    r, f, o = F._WORN["all"], F._TUNE["all"], F._LINE
    ok = {
        **F._WORN["pass"],
        **F._TUNE["pass"],
        **F._TWO["pass"],
        "O-1": o["test"]["O-1"]["ok"],
        "O-2": o["real"]["O-2"]["ok"],
    }
    assert _NET["replaced"] and not any(ok[k] for k in ("R-1", "F-1", "F-3", "A-1", "O-2")) and ok["O-1"], (
        "the table below was written for other results"
    )
    q = "06_layout_prior/results/app_v4/criteria_"
    rows = [
        (
            f"**Train on broken walls** ([criteria]({q}3.md)). Two more hours on drawn plans whose walls were bent, broken, thickened and partly missing. No real plan was used",
            _band(r["R-1"], 3),
            "failed (R-1)",
            f"in the app: on broken walls of the development buildings it is better, {_num(a['worn'])} → {_num(b['worn'])}",
        ),
        (
            f"**Adapt to real plans** ([criteria]({q}4.md)). A thousand short steps; half of every batch is pieces of the approved plans. Each report was tested with a network that did not see it",
            _band(f["F-1"], 3),
            "failed (F-1)",
            "not used: it also forgot whole buildings (F-3)",
        ),
        (
            f"**Adapt more gently** ([criteria]({q}6.md)). Only {100 * F._TWO['alpha']:.0f}% of the change in the weights ([Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)), with the line of the next row",
            _band(F._TWO["all"]["A-1"], 3),
            "failed (A-1)",
            "not used",
        ),
        (
            f"**Say which ground was excavated** ([criteria]({q}5.md)). An empty place on a plan can also mean that nobody dug there, so the user draws a line around the excavation",
            _band(o["real"]["O-2"], 3),
            f"failed (O-2). On the 150 simulated excavations {_band(o['test']['O-1'], 3)}, passed (O-1)",
            "the app recommends it",
        ),
    ]
    return (
        "| What I tried | Change of F1 on the real plans | Verdict | What happened with it |\n|---|---|---|---|\n"
        + _md(rows)
    )


def TODAY():
    """Where all this leaves real excavations: the app as it is, and the best that was seen."""
    if not (F._WORN and F._TUNE):
        return ""
    f, u, g = F._WORN["all"]["f1"], F._TUNE["outline"]["all"], F._TUNE["all"]["f1"]
    eight = F._TUNE["outline"]["passed QA"]
    more = _load(_R06 / "app_v4" / "field_more.json")["passed QA"]["tuned_outline - rule_walls"]
    assert f["extend"] > f["app"] and F._TUNE["pass"]["F-4"] and not F._WORN["pass"]["R-2"], (
        "these sentences were written for other results"
    )
    return (
        f"As the app works, both networks together get {_num(f['app'])} on these plans, and the simple rule {_num(f['extend'])} (R-2 failed). The best that I saw is the adapted plain network when the excavated ground is outlined: {_num(u['f1']['tuned'])}. "
        f"The rule gets {_num(u['f1']['rule'])} with the outline (F-4 passed) and {_num(g['rule'])} without it. "
        f"On the eight plans that passed the check of the plan reader this gain is not certain: {_band(eight['F-4'], 3)} over the rule with the outline, and {_band(more, 3)} over the rule without it."
    )


def TWEAKS():
    """Two ideas that were tried on the development buildings for the app (06_layout_prior/src/app_test.py
    painter, views)."""
    q, v = _load(_R06 / "app_v4" / "choice_draw.json"), _load(_R06 / "app_v4" / "choice_views.json")
    if not q or not v:
        F.MISSING.append("app_v4:painter, views")
        return ""
    assert not q["ok"] and v["views"] == 1, "this sentence was written for two ideas that did not help"
    gain = lambda d: f"{d['gain']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]".replace("-", "\u2212")  # noqa: E731
    return (
        f"Two more ideas did not clearly help on the development buildings and are not used: a diffusion model that also sees the guess of the plain network, as in [Whang et al. 2022](https://arxiv.org/abs/2112.02475) ({gain(q)}), "
        f"and a guess that is averaged over eight directions of the same excavation ({gain(v)})."
    )


def _varied():
    """Whether the app shows eight plans that differ: its own setting says so (the part after ~ in the name of
    its networks)."""
    return "~" in re.search(
        r"^WEIGHTS = ['\"](.*?)['\"]",
        (_ROOT / "08_reconstruction" / "src" / "from_report.py").read_text(encoding="utf-8"),
        re.M,
    ).group(1)


def EIGHT():
    """Which plans the app shows, by its own setting."""
    first = "the best sum of two ranks: how well it fits the written facts, and how similar it is to the others"
    end = " A click builds another one in 3D. The certainty map comes from the plain network, after calibration."
    if not _varied():
        return f"The one with {first}. The other seven stay in the app." + end
    return (
        "The app draws 32 plans and shows eight. Sixteen start from the plain network's guess at step 700 of 1,000. The other sixteen start earlier, at step 800, from the same guess with smooth noise on it, so they divide the building in other ways. "
        f"The first plan comes from the usual sixteen and has {first}. The other seven are added one at a time, each time the one that stands for the most plans that are not represented yet. A plan with a block of wall thicker than the walls that were found goes to the end of the list."
    ) + end


def OPTIONS():
    """The eight plans as a set: old, new, and the plain network with noise (K-1 to K-7), and the decision."""
    e, q = F._EIGHT, _load(_R06 / "options" / "after.json")
    if not e or not q:
        F.MISSING.append("options:test, after")
        return "The test has not run yet."
    m, a, b, ok, real = e["means"], e["new_now"], e["new_plain"], e["pass"], q["real"]
    rows = [
        (
            n,
            _num(m[k]["ged"], "{:.3f}"),
            _num(m[k]["shown"], "{:.3f}"),
            f"{100 * m[k]['rooms_any']:.0f}%",
            f"{100 * m[k]['lumps']:.0f}%",
            f"{m[k]['ends']:.1f}",
        )
        for k, n in (
            ("now", "The eight most alike of 32 (the earlier app)"),
            ("new", "**Eight that differ, from 16 usual and 16 varied**"),
            ("plain", "The plain network alone, with the same kind of noise"),
        )
    ]
    rows.append(("The real buildings", "", "", "", f"{100 * real['lumps']:.0f}%", f"{real['ends']:.1f}"))
    t = (
        "| Which eight plans | Distance of the set from the real building | F1 of the first plan | Hidden rooms in at least one of them | Plans with a block of wall over 1.5 m thick | Loose wall ends per 100 m |\n|---|---|---|---|---|---|\n"
        + _md(rows)
    )
    t += f"\n\nAgainst the old way the distance changed by {_band(a['ged'], 3)}, the first plan by {_band(a['shown'], 3)}, and the share of hidden rooms that at least one plan has by {_band(a['rooms_any'], 3)}."
    if _varied() and not ok["K-4"]:
        t += (
            f"\n\n**It is in the app although one of my own conditions failed (K-4).** I had allowed blocks of wall in 5% of the plans, and there are {100 * m['new']['lumps']:.0f}%. That number came from the development buildings, whose walls are thin. In the test buildings the real hidden walls have such blocks in {100 * real['lumps']:.0f}% of the excavations, "
            f"so the right answer would have failed too. I saw this mistake only after the test. A block now means a wall thicker than all the walls that were found."
        )
    t += (
        f"\n\n**What diffusion adds here, and what it does not.** By this measure the plain network with noise describes the unknown better: {_band(b['ged'], 3)} (K-5 failed). "
        if not ok["K-5"]
        else f"\n\n**What diffusion adds here.** Against the plain network with noise the distance differs by {_band(b['ged'], 3)}. "
    )
    t += f"Hidden rooms in at least one of the eight: {_band(b['rooms_any'], 3)}" + (
        ". " if ok["K-7"] else ", not a clear difference. "
    )
    return (
        t
        + (
            f"What diffusion adds is plans that look like buildings: {m['new']['ends']:.1f} loose wall ends per 100 m instead of {m['plain']['ends']:.1f}. "
            if ok["K-6"]
            else ""
        )
        + f"Each plan is also closer to the real building: the mean F1 of the eight is {m['new']['mean']:.2f} against {m['plain']['mean']:.2f}. That last comparison was not registered."
    )


def NEXT():
    """Which square to dig next: four ways on the development buildings, and the test of the chosen one (G-1 to G-3)."""
    d, e = _load(_R06 / "next_dig" / "dev_160.json"), F._NEXT
    if not d or not e:
        F.MISSING.append("next_dig:test")
        return "The test has not run yet."
    a, r = d["whole"]["against none"], d["whole"]["against random"]
    name = (
        ("random", "A random square inside the building"),
        (
            "samples",
            "What the square says about the rest, according to the drawings of the diffusion model (my first idea)",
        ),
        ("walls", "Where most walls are expected"),
        ("votes", "Where the drawings disagree"),
        ("unsure", "**Where the plain network is least sure**"),
    )
    t = (
        "| How the square is chosen (126 development excavations) | F1 after the square, minus before | Minus a random square |\n|---|---|---|\n"
        + _md([(n, _num(a[k]["diff"], "{:+.3f}"), _band(r[k], 3) if k in r else "") for k, n in name])
    )
    w, q = e["whole"], e["rest"]["against random"]["unsure"]
    t += (
        f"\n\nMy first idea lost to the simplest map, so the simplest map was tested. On the 150 simulated excavations the advised square improved the score by {_num(w['against none']['unsure']['diff'], '{:.3f}')} and a random one by {_num(w['against none']['random']['diff'], '{:.3f}')}, "
        f"{e['ratio']:.2f} times as much ({_band(w['against random']['unsure'], 3)}; G-2). On ground that neither square opened the difference is {_band(q, 3)} (G-1)."
    )
    return t + (
        " The app marks this square on the certainty map, when the user has outlined the excavated ground. It speaks only about wall lines, not about what an archaeologist is looking for."
        if e["pass"]["G-1"] and e["pass"]["G-2"]
        else " The test did not pass, so the app gives no such advice."
    )


def NEXTFIG():
    """The picture of the advised square, with the words that say which excavation it is (final_assets.py next)."""
    q = _load(F._PIC / "next.json")
    if not q or not F._NEXT:
        F.MISSING.append("fig_next.jpg")
        return ""
    return (
        "![Where to dig next](visuals/final/fig_next.jpg)\n\n"
        f"*{q['name']} (H. C. Butler, public domain), the simulated excavation whose gain is the median among the {q['n']} that may be shown. Blue: walls that were found. White: excavated ground. Orange: the chance of a wall, by the plain network. "
        f"Thin line: real walls that are still hidden. Left: the square that the system advises. Right: after it was opened in the real building. The score goes from {q['before']:.2f} to {q['after']:.2f}.*"
    )


def WHY_REAL():
    """The checks behind the result on real excavations: one row per suspected cause
    (06_layout_prior/src/why_real.py)."""
    d = _load(_R06 / "dig_v3" / "why_real.json")
    s, r, z, p = d["shape"]["development"], d["shape"]["real"], d["size"], d["pr"]
    rule, plain = p["extend"]["passed_qa"], p["regress"]["passed_qa"]
    rows = [
        (
            "The networks propose too many walls",
            "no",
            f"precision {plain[1]:.2f}, the rule {rule[1]:.2f}; what is missing is recall: {plain[2]:.2f} against {rule[2]:.2f}",
        ),
        (
            "Real excavations are small",
            "no",
            f"on parts of 9 m of the development buildings the plain network still wins, {z['9']['plain']:.2f} against {z['9']['rule']:.2f}",
        ),
        ("Real buildings stand at an angle", "no", "the training plans have every angle"),
        (
            "The networks got no facts about these buildings",
            "not alone",
            f"without facts, on parts that were hidden in the same way in the development buildings, the plain network still wins, {z['whole']['plain']:.2f} against {z['whole']['rule']:.2f}",
        ),
        (
            "The measured walls are thick and broken",
            "partly",
            f"such walls lower the plain network from {d['worn']['clean']:.3f} to {d['worn']['worn']:.3f} on the development buildings",
        ),
        (
            "Real plans look different",
            "yes",
            f"{r['ends_per_m']:.1f} wall ends per metre against {s['ends_per_m']:.1f}; {100 * r['straight']:.0f}% of the wall line is straight against {100 * s['straight']:.0f}%",
        ),
    ]
    return "| Suspected cause | | What the check showed |\n|---|---|---|\n" + _md(rows)


def SURE_REAL():
    """The percentage of the app on plans of real excavations, under the table of criteria."""
    t = (
        F.INFIELD()
        .replace("<b>real excavations</b>", "real excavations")
        .replace("<b>", "**")
        .replace("</b>", "**")
        .replace(" plans of real excavations it was ", " plans the percentage was ")
        .strip()
    )
    if t and F.own():
        t += f" This is the calibration without facts, because nobody told the networks anything about these plans. It learned nothing from them. The first calibration said {100 * F._FIRST['promised']:.0f}% there."
    if t and F._tried():
        t += f" {'Before that ' if F.own() else ''}I tried two ways to correct {'the first one' if F.own() else 'it'}, and each of them missed one of its pass marks ([first](08_reconstruction/results/place/criteria_field.md), [second](08_reconstruction/results/place/criteria_field_2.md)), so neither is in the app."
        a, b = (_get(q, k) for q, k in ((F._AGAIN, "checked/after/gap"), (F._STEP, "walls/checked/after/gap")))
        if a and b:
            a, b = f"{100 * a:.0f}", f"{100 * b:.0f}"
            off = f"both are still off by {a} points" if a == b else f"they are still off by {a} and {b} points"
            t += f" On the eight plans that passed the check of the plan reader {off}, and my mark was 10."
    u = _get(F._OWNREAL, "line/after") if F.own() else _get(_load(F._R08 / "place" / "sure_line.json"), "real")
    line = (
        f" When the user outlines the excavated ground, it said {100 * u['promised']:.0f}% and the wall was there in {100 * u['there']:.0f}%."
        if u
        else ""
    )
    return (
        f"**On real excavations.** {t}{line} Only averages are published, because these plans are not in the repository."
        if t
        else ""
    )


def UNTOLD():
    """The same two numbers when the networks get no facts, for the summary."""
    b = F.own() or F._SUREBARE
    return (
        f" Without any facts it {'has a calibration of its own, and ' if F.own() else ''}is off by {100 * b['gap']:.0f} and {100 * b['each']:.0f} points."
        if b
        else ""
    )


def SURELINE():
    """How far that percentage was off: over all the walls, and inside one building."""
    s, b, z = F._SURE, F._SUREBARE, F._OWN and F._OWN["test"]["after"]
    crit = "[criteria](08_reconstruction/results/place/criteria_bare.md)"
    if F.own():
        then = f" So a building without any fact has a calibration of its own, from the same development buildings and without facts ({crit}). On the test buildings it is off by {100 * z['gap']:.0f} points over all the walls, and by {100 * z['each']:.0f} inside one building."
    elif z:
        then = f" A calibration of its own for this case missed a pass mark (off by {100 * z['gap']:.0f} points over all the walls, my mark was 5; {crit}), so the app only says that the percentage is too high there."
    else:
        then = ""
    return (
        f"It was off by {100 * s['gap']:.0f} points over all the walls together, and by {100 * s['each']:.0f} points inside one building: in some buildings the network is right more often than in others. "
        "In this test too the networks got facts that were computed from the complete building."
        + (
            f" Without any facts the percentage is too high: on average it said {100 * b['promised']:.0f}%, and the wall was there in {100 * b['there']:.0f}%. That is off by {100 * b['gap']:.0f} points over all the walls and by {100 * b['each']:.0f} inside one building (measured after the test, without a pass mark)."
            + then
            if b
            else " How far it is off without facts has not been measured yet."
        )
        if s and "each" in s
        else ""
    )


def CLOSING():
    """What happens to the proposed walls between the network and the 3D model, and what the registered test
    said about it (C-1, C-2)."""
    d = _load(F._R08 / "straight" / "join_test.json")
    if not d:
        F.MISSING.append("straight:join_test")
        return "Proposed walls are drawn again as straight lines."
    m, v = d["means"], d["verdict"]
    pc = lambda k: f"{100 * m[k]['found']:.0f}%"  # noqa: E731
    t = "Proposed walls are drawn again as straight lines. "
    if all(q["ok"] for q in v.values()):
        t += f"The networks draw dashed walls, so gaps of up to 2.25 m in proposed walls are closed as well. On the 150 excavations this raised the hidden rooms found after the straightening from {pc('straight')} to {pc('joined')} (C-1 and C-2 passed). Doors come from a rule, and an opening that the excavation found stays open."
    else:
        t += f"Closing the gaps in them was tested as well and dropped ({' and '.join(k for k, q in v.items() if not q['ok'])} failed)."
    return (
        t
        + " Unless a table says otherwise, the scores below are measured on the raw answers of the networks, before this step."
    )


def CLEANED():
    """The fair comparison: every method after the same cleaning. The table describes the main test, the text
    says what the registered test found (C-3 to C-5)."""
    d, v = _load(F._R08 / "straight" / "clean_main.json"), _load(F._R08 / "straight" / "clean_test.json")
    if not d or not v:
        F.MISSING.append("straight:clean_main, clean_test")
        return "This comparison has not run yet."
    m, a, q, e = d["means"], v["means"], v["verdict"], d["difference"]
    c = lambda k: m[k]["cleaned"]  # noqa: E731
    g = lambda n: _band(e[f"{n}, cleaned, joint - regress"], 3)  # noqa: E731
    t = (
        "| After the same cleaning | Wall-line F1 | Hidden rooms found | Loose wall ends per 100 m |\n|---|---|---|---|\n"
        + _md(
            [
                (
                    f"**{n}**" if k == "joint" else n,
                    _num(c(k)["f1"]),
                    f"{100 * c(k)['found']:.0f}%",
                    f"{c(k)['ends']:.0f}",
                )
                for k, n, *_ in F.METHODS6
            ]
        )
    )
    t += f"\n\nBoth networks minus the plain network: F1 {g('f1')}, hidden rooms {g('found')}. This table describes the main test, it has no pass mark."
    at = lambda k, n: a[k]["cleaned"][n]  # noqa: E731
    return t + (
        f"\n\nThe registered test of this question used the view of the app: the found walls and the facts, but not which ground was excavated. There the plain network scores {_num(at('single', 'f1'), '{:.3f}')} and both networks {_num(at('app', 'f1'), '{:.3f}')}; "
        f"they find {100 * at('single', 'found'):.0f}% and {100 * at('app', 'found'):.0f}% of the hidden rooms. Neither difference is clear (C-3: {_band(q['C-3'], 3)}, C-4: {_band(q['C-4'], 3)}). "
        f"The best of eight drawings is {'farther from' if q['C-5']['hi'] < 0 else 'not closer to'} the truth than the best of eight thresholds of the plain network ({_band(q['C-5'], 3)}, C-5). "
        "So for one answer a plain network with a simple cleaning rule is about as good."
    )


def VERDICTS():
    return _md(_verdicts())


def TALLY():
    """One sentence before the long table: how many pass marks were met."""
    v = [x[3] for x in _verdicts()]
    good, bad, wait = v.count("passed"), v.count("**failed**"), len(v) - v.count("passed") - v.count("**failed**")
    return (
        f"**The main tests of the completion had {len(v)} pass marks, written before the runs: {good} were met and {bad} were not"
        + (f", {wait} are still open" if wait else "")
        + ".** "
        "The ones that were not met are part of the result: they say what the networks do not add. "
        + (
            "Four later tests have their own pass marks in their own sections: larger buildings, what each input gives, how much the text must say, and a second training of both networks."
            if _load(_SEED2)
            else "Three later tests have their own pass marks in their own sections: larger buildings, what each input gives, and how much the text must say."
        )
        + " The tests of the other stations are in [the table of experiments](#experiments-that-led-here-including-those-that-failed)."
    )


def HOWTO():
    """How a pass mark is read, in both files that print the long table."""
    return (
        'How to read them: "at least 0.05" is met when the difference reaches that number and the lower end of its 90% interval is above 0. "Not worse by more than 0.02" is met when the lower end is above \u22120.02. '
        '"Above 0" is met when the lower end is above 0, and "below 0" when the upper end is below 0. So a small gain can still fail. '
        "AUC says how well a percentage separates right walls from wrong ones: 0.5 is chance and 1 is perfect."
    )


_MARKSETS = (
    ("V", "Round 2, against round 1 and four other methods", "150 excavations"),
    ("J", "Both networks together", "the same 150"),
    ("W", "The same test, excavated ground not known", "the same 150"),
    ("C", "Cleaning the answers, and both methods after it", "the same 150"),
    ("D", "Real excavation plans", "8 plans"),
    ("R", "Real plans, after a training on broken walls", "12 plans"),
    ("F", "Real plans, after a training on other real plans", "12 plans"),
    ("A", "The same training, second round", "12 plans"),
    ("O", "The user outlines the excavated ground", "150 and 12 plans"),
    ("K", "Showing eight plans that differ", "the same 150"),
    ("G S T", "Where to dig next; the percentage beside a wall", "150 and 121"),
    ("U E", "Two corrections of the percentage", "12 real plans"),
)
_FAILED = {
    "V-1": "round 2 is not clearly better than round 1",
    "V-2": "not clearly better than the simple rule",
    "V-3": "not clearly better than the look-up",
    "V-4": "not clearly better than the language model",
    "V-5": "the plain network scores higher",
    "V-6": "it closes rooms no better than the plain network",
    "V-7": "where all eight agree, {} of the walls were there, 85% needed",
    "J-1": "not clearly better than the diffusion model alone",
    "J-2": "worse than the plain network",
    "J-3": "no more hidden rooms than the plain network",
    "J-4": "the best of eight is not clearly better",
    "J-5": "where all eight agree, {} of the walls were there, 85% needed",
    "W-1": "not clearly better than the diffusion model alone",
    "W-2": "not clearly better than the simple rule",
    "W-3": "where all eight agree, {} of the walls were there, 85% needed",
    "W-4": "the plain network alone scores higher",
    "W-5": "no more hidden rooms",
    "C-1": "it did not clearly find more hidden rooms",
    "C-2": "the walls moved away from their place",
    "C-3": "diffusion adds no hidden rooms",
    "C-4": "the plain network alone does not score higher",
    "C-5": "best of eight: thresholds of the plain network win",
    "D-1": "not clearly better than the look-up",
    "D-2": "worse than the simple rule",
    "D-3": "where seven agree, {} of the walls were there, 70% needed",
    "R-1": "the training did not help there",
    "R-2": "worse than the simple rule",
    "F-1": "it did not clearly help",
    "F-2": "not clearly better than the simple rule",
    "F-3": "it forgot more about whole buildings than allowed",
    "F-4": "nor when the excavated ground is known",
    "A-1": "it did not clearly help what the app shows",
    "A-2": "no better than the rule",
    "O-1": "no clear gain on the simulated excavations",
    "O-2": "no clear gain on the real plans",
    "K-1": "the set is not clearly closer to the real building",
    "K-2": "the first plan got worse",
    "K-3": "no more hidden rooms among the eight",
    "K-4": "blocks of wall in {} (real buildings have them too), 5% allowed",
    "K-5": "the plain network with noise is better",
    "K-6": "it leaves as many loose wall ends as the plain network",
    "K-7": "no more hidden rooms",
    "G-1": "that square teaches no more about the rest than a random one",
    "G-2": "that square improves the plan no more than a random one",
    "G-3": "the gain is only {} times that of a random square, 1.2 needed",
    "S-1": "it is off by {} on average; 10 was allowed",
    "S-2": "it tells right from wrong walls no better than counting answers",
    "T-1": "without facts it is still off by {}; 5 was allowed",
    "T-2": "without facts it is off more inside one building",
    "U-1": "on real plans it is still off by {}; 10 was allowed",
    "U-2": "on published buildings it is now off by {}; 10 was allowed",
    "U-3": "it tells right from wrong walls less well",
    "E-1": "it is still off by {}; 10 was allowed",
    "E-2": "with the outline it is still off by {}; 10 was allowed",
    "E-3": "inside one plan the gain is not certain",
}


def NMARKS():
    """How many registered pass marks the tests of the completion have."""
    return len(_verdicts())


def AFTERWARDS():
    """The tests on the 50 buildings that were designed when earlier results on them were known: 'J, W and S'."""
    v = {x[0][0] for x in _verdicts() if x[3] in ("passed", "**failed**")}
    k = [c for c in "JWCOKGST" if c in v]
    return ", ".join(k[:-1]) + " and " + k[-1]


def PASSMARKS():
    """The registered tests for the backup slide: one row per test, how many pass marks it met, and what did
    not pass."""
    v = _verdicts()
    row = '<tr><td style="white-space:nowrap"><b>{}</b></td><td>{} <span class="mut" style="white-space:nowrap">({})</span></td><td class="num" style="white-space:nowrap">{}</td><td>{}</td></tr>'
    o = []
    for k, t, on in _MARKSETS:
        q = [x for x in v if x[0][0] in k.split()]
        done = [x for x in q if x[3] in ("passed", "**failed**")]
        bad = [
            _FAILED[x[0]].format(r) if "{}" in _FAILED[x[0]] else f"{_FAILED[x[0]]} ({r})"
            for x in done
            if x[3] != "passed"
            for r in [re.split(r" \[|; ", str(x[2]))[0]]
        ]
        o.append(
            row.format(
                ", ".join(c for c in k.split() if any(x[0][0] == c for x in q)) or k,
                t,
                on,
                f"{len(done) - len(bad)} of {len(q)}" if len(done) == len(q) else "\u2026",
                (lambda t: t[0].upper() + t[1:])("; ".join(bad))
                if bad
                else ("\u2013" if len(done) == len(q) else "\u2026"),
            )
        )
    return (
        '<table class="tight pad"><tr><th style="width:4%"></th><th style="width:40%">What was tested</th><th style="width:7%">Passed</th><th>What did not pass</th></tr>'
        + "".join(o)
        + "</table>"
    )


def INPUTS_MD():
    """What each input buys: text, plan, both (round 2, all 50 buildings)."""
    s = _get(_load(F._R08 / "plan_input" / "results_2.json"), "summary")
    if not s:
        F.MISSING.append("plan_input:round 2")
        s = {}
    h = s.get("hidden") or {}
    return _md(
        [
            ("nothing at all", _num(_get(_load(F._R08 / "plan_input" / "nothing.json"), "closeness")), "–"),
            ("facts only, no plan", _num(s.get("text")), "–"),
            ("plan only", _num(s.get("plan")), _num(h.get("plan"))),
            ("**plan and facts**", _num(s.get("both")), _num(h.get("both"))),
        ]
    )


def _missed(q):
    """The pass mark O2-1 was missed: which half of it, and what the counted spots were (a look after the result)."""
    t = f" Before the run I asked for at least 90% in all and 75% in every painting. {'The first was met and the second was not' if q['share']['held'] >= 0.9 else 'This was not met'}: {F._few()}."
    c = _load(F._R08 / "openings" / "counter.json")
    if not c:
        return t
    n, k = c["spots"] - c["openings"], c["kept"]
    worst = min(q["rows"], key=lambda v: q["rows"][v]["held"] / q["rows"][v]["openings"])
    gone = [v["behind"] < 0.05 for v in c["rows"][worst] if not v["held"]]
    assert c["spots"] == q["openings"] and len(gone) == q["rows"][worst]["openings"] - q["rows"][worst]["held"]
    return (
        t
        + f" Then I checked what had been counted. {n} of the {c['spots']} dark spots are shadows on a wall and not openings, and so {'is' if sum(gone) == 1 else 'are'} {sum(gone)} of the {len(gone)} that this painting lost. Of the {c['openings']} real openings {k['held']} stay, against {k['raw']} with the painter alone. This check came after the result, so the pass mark stays missed."
    )


def PAINTER_MD():
    """What was measured on the painting: the building's lines on one scene, and the doors and windows."""
    q, o, again = _load(F._R08 / "fidelity" / "results_2.json"), F._OPEN, F._OPENED
    r = [v["tiles"] / v["render"] for v in q["views"].values()]
    return (
        f"The lines of the building in the painting were compared with the lines of the 3D view, on one scene (the quarter by the east gate of Umm idj-Djimal) from {len(r)} directions. The painting scores **{100 * q['keep']:.0f}%** of what the 3D view itself scores ({100 * min(r):.0f}% to {100 * max(r):.0f}%). "
        "This number says nothing about small windows. So the doors and windows were counted separately, "
        + (
            f"in {o['paintings']} paintings: the painter alone keeps {100 * o['share']['raw']:.0f}% of {o['openings']}, and **{100 * o['share']['held']:.0f}%** stay when they are written back. That test ended on the morning of 30 December. The painter was changed later that day, and the test was not repeated."
            if not again
            else f"in {again['paintings']} paintings: the painter alone keeps {100 * again['share']['raw']:.0f}% of {again['openings']}, and **{100 * again['share']['held']:.0f}%** stay when they are written back ([criteria](08_reconstruction/results/openings/criteria_2.md); with an earlier version of the painter these were {100 * o['share']['raw']:.0f}% and {100 * o['share']['held']:.0f}%)."
            + ("" if again["pass"]["O2-1"] else _missed(again))
            + (
                ""
                if again["pass"]["O2-2"]
                else f" The painter also drew more openings that are not in the model than I allowed: {again['added']['held']:.1f} in a painting on average."
            )
        )
    )


# what the pass marks of the second training ask, for the ones that were not met
_SEED2 = F._ROOT / "06_layout_prior" / "results" / "dig_v3" / "second_seed.json"
_SEEDMARKS = {
    "Z-1": "diffusion alone clearly loses to the plain network",
    "Z-2": "both networks together are clearly better than diffusion alone",
    "Z-3": "both networks together are not worse than the plain network",
    "Z-4": "both networks together are clearly better than the simple rule",
    "Z-5": "no score moves by more than 0.03",
}


def SEEDS():
    """One of the limits of the tests: how much the scores depend on the luck of one training."""
    q = _load(_SEED2)
    if not q:
        return "- **One training of each network.** The seed is 0, so I do not know how much the scores would change with another one."
    pair = lambda a: "{:.3f} and {:.3f}".format(*q["f1"][a])  # noqa: E731
    bad = [k for k, v in q["pass"].items() if not v]
    z, first = q["gaps"]["Z-3"], q["f1"]["joint"][0] - q["f1"]["regress"][0]
    even = (
        f"This time the plain network alone was ahead by {-z['diff']:.3f}, and the lower end of the range was just past my limit. The first time both together were ahead by {first:.3f}. So the two are equal, and which one is ahead depends on the training. "
        if bad == ["Z-3"] and first > 0 > z["diff"]
        else ""
    )
    return (
        "- **Two trainings of the last stage only.** I trained the last 240 minutes of both networks again, with another seed, and ran the main test on them once "
        f"([criteria](06_layout_prior/results/dig_v3/criteria_seed.md)). F1 of the first and of the second training: plain network {pair('regress')}, diffusion {pair('diffusion')}, both networks {pair('joint')}. "
        + (
            "The conclusions stayed the same: all five pass marks were met. "
            if not bad
            else f"Of the five pass marks, {len(bad)} {'was' if len(bad) == 1 else 'were'} not met: "
            f"{'; '.join(f'{_SEEDMARKS[k]} ({k})' for k in bad)}. "
        )
        + even
        + "The first 16 hours of training were not repeated."
    )


def PLAIN12():
    """The plain network and the rule on all 12 real plans of the first test."""
    f = _get(F._REAL, "all/f1") or {}
    return f"{_num(f.get('regress'))} and the rule {_num(f.get('extend'))}"


def WORDS_MD():
    """Which room does a sentence describe: the registered test, as one item of the list. Empty until it has run."""
    w = _load(F._R08 / "match" / "test.json")
    if not w:
        return ""
    p = lambda k, v: f"{100 * w[k][v]:.0f}%"  # noqa: E731
    q, bad = w["pick"] + ": words", [k for k, v in w["pass"].items() if not v]
    return (
        f"- **Which room does a sentence describe?** On {w['buildings']} real buildings **{p(q, 'sure')}** of the rooms that the program named were the right ones, and it found **{p(q, 'found')}** of all the rooms. "
        f"With dimensions in the text {p('link: words and sizes', 'sure')} of the answers were right. Taking only the written side of the building gives {p('place: words', 'sure')}, and the local language model, which got the same table of rooms, {p('model: words', 'sure')}. "
        + (f"All {len(w['pass'])} pass marks were met. " if not bad else f"Not met: {', '.join(bad)}. ")
        + "**The sentences were written by a language model that saw the sizes and places of the rooms, not by archaeologists.** "
        + (
            f"In the approved reports this way hardly works: of {b['rooms_described']} rooms that they describe, {b['rooms_linked'] - b['rooms_by_number']} was found by its description and {b['rooms_by_number']} by its number. "
            + (
                f"The descriptions say little: only {b['rooms_with_size']} rooms come with a size. When repeated descriptions are merged {b['rooms_apart']} rooms remain, and {b['rooms_apart'] - b['rooms_with_clue']} of them have no word about size, shape, side or neighbour. "
                if b.get("rooms_apart")
                else ""
            )
            if (b := _load(F._R08 / "approved" / "summary.json"))
            else ""
        )
        + "([criteria and results](08_reconstruction/results/match/criteria.md))\n"
    )


# the question of the proposal: do the report and its plan agree. Stage 07 (14 December), and the test of 31 December
_S07 = _ROOT / "07_plan_measure" / "results"
_AGREE, _SLIPS, _SIZES, _NEAR = (_load(F._R08 / "loci" / f"{n}.json") for n in ("apart_real", "apart", "sizes", "near"))
_SLIPS2, _LINES, _ALLSLIPS = (_load(F._R08 / "loci" / f"{n}.json") for n in ("apart_2", "apart_real_2", "slips_real"))
# two more ways to read the numbers that stand on a plan (1 January), and the second round of one of them
_READ2, _READ2REAL, _ALONG, _ALONG2, _ALONG2REAL = (
    _load(F._R08 / "loci" / f"{n}.json") for n in ("read_2", "read_2_real", "along", "along_2", "along_2_real")
)


def _nearby():
    """The row about numbers that the report mentions in one sentence."""
    q = _NEAR
    return (
        "Is what is written together also found together?",
        f"{q['plans']} approved plans of {q['reports']} reports, {q['numbers']} numbers that are in the report and on the plan",
        f"Yes. On the plan two numbers of the same sentence are on average only **{q['ratio']:.2f}** times as far apart as two other numbers. This held in {sum(v < 1 for v in q['each'])} of the {q['plans']} plans, and only {100 * q['ratio_chance']:.1f}% of random shuffles of the places gave so low a number. "
        + (
            "All three pass marks were met"
            if all(q["criteria"].values())
            else f"Not met: {', '.join(k for k, v in q['criteria'].items() if not v)}"
        ),
    )


def _slips():
    """What the tests with slips of one digit showed: two rules, and the second one on the numbers of real
    excavations. Empty until they have run."""
    if not (_SLIPS and _SLIPS2 and _LINES and _ALLSLIPS):
        F.MISSING.append("loci/apart.json, apart_2.json, apart_real_2.json or slips_real.json")
        return ""
    a, b, r, n = _SLIPS, _SLIPS2, _LINES, _ALLSLIPS
    assert not a["criteria"]["X-1"] and all({**b["criteria"], **r["criteria"]}.values()), "the text tells another story"
    p = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    return (
        f"To test this I planted {a['found']['of']} slips in the reports of {a['plans']} synthetic plans. My first rule was silent when a number had more than one candidate, and it found only {p(a['found']['share'])} of them (pass mark 65%: **failed**). "
        f"The rule that is in the app now shows up to three candidates in one line. On {b['plans']} new plans the right number was in the line for **{p(b['found']['share'])}** of the slips, with {b['extra']['mean']:.2f} superfluous lines per plan (all pass marks met). On these plans the first rule would have found {p(sum(c['first'] for c in b['cases']) / b['found']['of'])}. "
        f"The numbers of a real excavation follow each other, so a slip can give a number that exists already, and then nobody can see it. I went over every possible slip in the {n['numbers']} numbers that {n['plans']} approved plans share with their reports: the app would show the right number for **{p(n['found'])}** of them."
    )


def AGREE_MD(recall, miou):
    """recall, miou: the layout from the text minus the text alone, in the pilot of the interim stage."""
    if not _AGREE:
        F.MISSING.append("loci/apart_real.json")
        return ""
    c, a, b = _load(_S07 / "compare_summary.json")["summary"], _AGREE["own"], _AGREE["other"]
    p = lambda v: f"{100 * v:.0f}%"  # noqa: E731
    rows = (
        (
            "Does a layout that is read from the text improve the image?",
            "5 example reports written for the project, 4 images each",
            f"In part. More of the reported walls and installations are drawn (recall {recall:+.2f}), but the image also fills up with walls that nobody reported (overlap, mIoU, {miou:+.2f})".replace(
                "-", "\u2212"
            ),
        ),
        (
            "Are the places of the report on its plan?",
            f"{c['loci_precision'][1]} approved reports",
            f"**{p(c['loci_precision'][0])}** of the places that the language model listed are written on the plan. On plans of other reports {p(c['loci_precision_other_reports'][0])}",
        ),
        (
            "Is the text enough to draw the walls in their places?",
            f"{c['precision'][1]} approved plans",
            f"No. A layout from the text was moved as one block to its best place on the plan. Then {p(c['precision'][0])} of its walls lie on something that is built, and {p(c['shuffle_mean'][0])} when its elements are shuffled first. This test is weak, because half of the layouts had {c['n_built_median']:.0f} such elements or fewer",
        ),
        (
            "How many numbers of places and walls are written in both?",
            f"{a['asked']} approved plans, with 5 numbers or more in the report and also on the plan",
            f"On average **{p(a['of_report_on_plan'])}** of the numbers in the report are on its plan, and **{p(a['of_plan_in_report'])}** of those on the plan are in the report. With a report of another excavation {p(b['of_report_on_plan'])}. This counts every number in the text, while the second row counts only the places that the language model chose for its layout. The true shares are probably higher: on synthetic plans the reader finds {p(_load(F._R08 / 'loci' / 'test.json')['found']['share'])} of the numbers",
        ),
        *([_nearby()] if _NEAR else []),
    )
    return (
        "| Question | Tested on | Result |\n|---|---|---|\n" + _md(rows) + "\n\n"
        "So the report says what was found and what lies near what, the plan says where, and neither can replace the other. This is why the final system takes both, and why its question became what neither of them shows: the part that was not excavated. ([stage 07](07_plan_measure/README.md), [interim stage](results/interim.md), [counts of 31 December](08_reconstruction/results/loci/notes.md))\n\n"
        "**What an editor can do with it.** The app lists the numbers that are written in only one of the two. Beside a number that only the report has, it shows which numbers of the same sentence are on the plan: that is where to look for it. It also shows numbers that differ in one digit and may be the same place. A difference is not always a mistake: a place may belong to another area or to another plan.\n\n"
        + (f"- **Slips of one digit.** {_slips()}\n" if _slips() else "")
        + f"- **A plan of another excavation.** I also tried a warning for this. It recognised {b['warned']} of {b['asked']} wrong pairs of report and plan, but it also warned about {a['warned']} of {a['asked']} right ones, and I had allowed one in ten. So the warning is not in the app.\n"
        f"- **Sizes are not compared.** In {_SIZES['reports']} approved reports only {_SIZES['rooms']} places have both a number and the size of a room, and {('none', 'one', 'two', 'three')[_SIZES['rooms_on_plan']]} of them was found on a plan.\n\n"
        "The criteria: [differences](08_reconstruction/results/loci/criteria_apart.md), [slips again](08_reconstruction/results/loci/criteria_apart_2.md), [slips in real numbers](08_reconstruction/results/loci/criteria_slips_real.md), [distances](08_reconstruction/results/loci/criteria_near.md). All the results are in the [notes](08_reconstruction/results/loci/notes.md).\n"
    )


def NUMBERS_MD():
    """The same number in the report and on the plan: the registered test, as one item of the list. Empty
    until it has run."""
    w = _load(F._R08 / "loci" / "test.json")
    if not w:
        return ""
    r, f, b = w["right"], w["found"], _load(F._R08 / "approved" / "summary.json") or {}
    return (
        f"- **Are the numbers on the plan joined to the right sentences?** On {w['plans']} synthetic plans **{100 * r['share']:.0f}%** of {r['of']} joins were right, and **{100 * f['share']:.0f}%** of the {f['of']} possible places were found. "
        + ("Both pass marks were met. " if all(w["criteria"].values()) else "**Not all pass marks were met.** ")
        + (
            f"Those numbers were random. In a real excavation they follow each other, so a number that was read wrongly can fall on another one that the report mentions. With such numbers **{100 * _ALONG2['straight']['once']['right']['share']:.0f}%** of {_ALONG2['straight']['once']['right']['of']} joins were right, on {_ALONG2['plans']} more synthetic plans ([second test](08_reconstruction/results/loci/criteria_along_2.md)). "
            if _ALONG2
            else ""
        )
        + (
            f"On the approved plans {b['places_joined']} places got their sentences"
            + (f", and {b['places_on_model']} of them stand on the 3D models" if b.get("places_on_model") else "")
            + ". Nobody has checked those joins. "
            if b.get("places_joined")
            else ""
        )
        + "([criteria](08_reconstruction/results/loci/criteria.md), [results](08_reconstruction/results/loci/notes.md))\n"
    )


def APPROVED_MD():
    """The whole app on the approved reports: how many plans became a building, before and after the repairs
    that the first run caused."""
    a, b = (_load(F._R08 / "approved" / f"{n}.json") for n in ("summary_1", "summary"))
    if not a or not b:
        return ""
    return (
        f"**The whole app on approved reports.** I ran the app on {b['plans']} plans from 12 reports, with nothing corrected by hand. The first run built {a['built']} of them. "
        f"It showed what was missing: a “plan” is sometimes the map of a whole site, and real reports name a place by its number and not by a description. After these repairs the app builds {b['built']}. "
        "In one plan it finds no walls, and one drawing is too small. **This is a count and not a test of quality: nobody has checked these reconstructions yet.** The app now has a short form for this: an archaeologist says how well each part fits the site, and the answers are printed in the report. ([counts](08_reconstruction/results/approved/notes.md))"
    )


def LARGE_MD(short=False):
    """The test on buildings of 30 to 60 m, with the median case and the weakest building. Empty until it has run.
    short: for results/final.md, without the picture."""
    s = next(iter((_load(F._R08 / "big" / "summary.json") or {}).values()), None)
    q = _load(F._PIC / "large.json")
    if not s or not q:
        return ""
    t, d, (mid, low) = s["table"], s["minus_extend"], q
    text = (
        ("## " if short else "### ") + "Buildings larger than the networks learned\n\n"
        f"The networks learned buildings of up to 30 m. A longer one is completed in overlapping windows whose answers are averaged at every step (the idea of [MultiDiffusion](https://arxiv.org/abs/2302.08113), Bar-Tal et al. 2023), with no new training. On {s['buildings']} real buildings of 30 to 60 m, three excavations each, given only the found walls:\n\n"
        "| | Score on the hidden wall lines |\n|---|---|\n"
        f"| The rule: extend the walls | {t['extend']['all']:.2f} |\n| **The two networks, in overlapping windows** | **{t['mosaic']['all']:.2f}** |\n| The two networks, on the whole plan at once | {t['whole']['all']:.2f} |\n\n"
        f"The difference from the rule is {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}], so the app now completes buildings of up to 60 m. **Two of the four pass marks failed.** The windows themselves add almost nothing: the same networks on the whole plan at once are nearly as good. "
        f"And agreement means little here: where at least 7 of 8 proposals drew a wall, it was really there in {100 * s['sure_right']:.0f}% of the places, and I had asked for 70%. So for such a building the app gives no percentages. ([criteria](08_reconstruction/results/big/criteria.md), [results](08_reconstruction/results/big/notes.md))\n\n"
    )
    return text + (
        ""
        if short
        else "![Two larger buildings](visuals/final/fig_large.jpg)\n"
        f"*Top: the case with the median score ({mid['score']:.2f}, the rule {mid['rule']:.2f}), the Church of Klaudianos and its courtyard at Umm idj-Djimal, {mid['long_m']:.0f} m long. The courtyard is closed, the church on the left is missed. "
        f"Bottom: the building with the lowest scores ({min(low['each']):.2f} to {max(low['each']):.2f}), the Roman fort Qasr Bshir. The networks never learned a fort with corner towers. Plans: H. C. Butler 1913, R. E. Brünnow and A. von Domaszewski 1905, public domain.*\n"
    )


def CURVE_MD():
    """Closeness to the described house by the number of facts, with its figure. Empty until the test has run."""
    r = _load(F._R08 / "info_curve" / "results.json")
    if not r or not (F._PIC / "fig_curve.jpg").exists():
        return ""
    g = lambda k: f"{r[k]['own']:.2f}"  # noqa: E731
    return (
        "**How much must the text say?** Without a plan the network has only the facts. It got seven amounts of facts about "
        f"{r['all']['n']} real houses of five sites. The outer size and the number of rooms bring the plan from {g('none')} to {g('size')}, and with three spaces (the court or rooms), each with its size and its side of the house, it reaches {g('3')}. "
        f"More spaces do not help. With three the plan is closer to the described house than, on average, to three other houses of the same site in {100 * r['3']['win']:.0f}% of the cases, and without facts in {100 * r['none']['win']:.0f}%. {'All three pass marks were met. ' if all(r['pass'].values()) else ''}"
        "**These facts were computed from the real houses, and real reports rarely give them:** of 44 approved reports only 2 give a room with both its size and its place. ([criteria](08_reconstruction/results/info_curve/criteria.md), [results](08_reconstruction/results/info_curve/notes.md))\n\n"
        "![Closeness by the number of facts](visuals/final/fig_curve.jpg)\n"
        "*Closeness of the walls to the real house (F1 within 0.5 m, after the best alignment), by what the network was told. Orange: the house that the facts describe, with a 90% interval. Grey: three other houses of the same site. The first space is the court, if there is one.*\n"
    )


def LAND_MD():
    """The church among the hills around it. Empty while there is no such painting."""
    q = _load(F._PIC / "land.json")
    if not q:
        return ""
    kept = f"all {q['openings']}" if q["there"] == q["openings"] else f"{q['there']} of the {q['openings']}"
    return (
        "![The church in its landscape](visuals/final/fig_land.jpg)\n"
        "*The same church in its landscape, painted from the 3D model. The hills are real: their shape comes from a height map of today's surface. The fields, the flock, the plants and the people are scenery, chosen from the sheet of the period. "
        f"The painting kept {kept} doors and windows that can be measured in this view.*\n"
    )


def FIGURES_MD():
    """People and animals: the first round, and the second one when it has run."""
    q, r = (_load(F._R08 / "figures" / f) for f in ("results.json", "results_2.json"))
    p = lambda d, k: f"{100 * d['summary'][k]['after']:.0f}%"  # noqa: E731
    first = f"An independent detector recognises people in **{p(q, 'person')}** of the close-ups, and sheep in only **{p(q, 'sheep')}** (failed, pass mark 70%)."
    if not r:
        return f"- **People and animals.** {first}"
    ok = r["summary"]["pass"]
    return (
        f"- **People and animals.** In the first round an independent detector recognised people in {p(q, 'person')} of the close-ups, and sheep in only {p(q, 'sheep')} (failed, pass mark 70%): the painter got animals that were built of 12.5 cm steps, and gave them spiky coats. "
        f"Now it gets smooth figures with their shadows ([`figures.py`](08_reconstruction/src/figures.py)), and repaints them in enlarged windows. In new paintings of the same two invented sites it recognises people in **{p(r, 'person')}** and sheep or goats in **{p(r, 'sheep')}** "
        f"({'both passed' if ok['D1'] and ok['D2'] else 'people passed, animals failed again' if ok['D1'] else 'animals passed, people failed' if ok['D2'] else 'both failed'})."
    )


def FIGROW():
    """The row about small things in the painting, in the table of errors."""
    r = _load(F._R08 / "figures" / "results_2.json")
    return (
        "| Unclear animals, odd small shapes | small objects in the painting | people and animals are drawn smooth and painted again in enlarged windows"
        + ("" if r else "; the second round of the test is registered")
        + ". The user can also ask for another version of the painting |"
    )


def _sum(*names):
    d = _load(_R06.joinpath(*names)) or {}
    return d.get("verdict") or d


def _which(q):
    """'passed', or how many of the pass marks failed. Their text is in the criteria file that the row links to."""
    bad = sum(not v for v in q.values())
    return _word(True) if not bad else _word(False) if len(q) == 1 else f"{bad} of {len(q)} **failed**"


def HISTORY(part):
    """The experiments that led to the final system, in order. Pass marks were written down before each run
    (criteria.md in every folder). part: 'model' for the seven that shaped the networks, 'stations' for the others."""
    p, m, g, f1, f2, sp = (
        _sum("period_v1", "verdict.json"),
        _sum("multi_v1", "results_s0.json"),
        _sum("groups_v1", "results.json"),
        _sum("facts_v1", "results_s0.json"),
        _sum("facts_v2", "results.json"),
        _sum("facts_sparse", "results.json"),
    )
    link = lambda d, t: f"[{t}](06_layout_prior/results/{d}/criteria.md)"  # noqa: E731
    t5, rt = _load(F._R08 / "text_to_plan" / "results_5.json"), _load(F._R08 / "real_text" / "test.json")
    fg, f2nd, fi = (
        _load(F._R08 / "figures" / "results.json"),
        _load(F._R08 / "figures" / "results_2.json"),
        _load(F._R08 / "fidelity" / "results_2.json"),
    )
    sc = _load(F._R08 / "read_scans" / "before.json")
    pl, co, he = (
        _load(F._R08 / "place" / "pick_facts_v2_s0.json"),
        _load(F._R08 / "compound" / "split.json"),
        _get(_load(F._R08 / "hebrew" / "test.json"), "summary"),
    )
    n = lambda k: sum(v[k] for v in t5["each"].values())  # noqa: E731
    lo = _load(F._R08 / "long" / "scores.json")
    k = lambda w: sum(v["once"]["facts"] if w == "n" else v[w]["found"] for v in lo["texts"].values())  # noqa: E731
    wo, op, pa = (
        _load(F._R08 / "match" / "test.json"),
        _load(F._R08 / "openings" / "results.json"),
        _load(F._R08 / "painters" / "results.json"),
    )
    r8 = lambda d, t: f"[{t}](08_reconstruction/results/{d})"  # noqa: E731
    bi, cu = (
        next(iter((_load(F._R08 / "big" / "summary.json") or {}).values()), None),
        _load(F._R08 / "info_curve" / "results.json"),
    )
    d1, d2, d3 = (_load(F._R08 / "drawings" / f"{t}.json") for t in ("test", "test2", "test2_repaired"))
    rows = [
        (
            link("period_v1", "Sizes of Byzantine houses in the generator"),
            "16 houses of Shivta, against a generator without sizes",
            _band(p["P1"], 3),
            _word(p["VERDICT"]),
            "sizes from publications stay in the generator",
        ),
        (
            link("multi_v1", "One model with a period label"),
            "same houses, against the Byzantine model",
            _band(m["M2"], 3),
            _word(m["VERDICT"]),
            "trained longer; the label itself changed almost nothing",
        ),
        (
            link("groups_v1", "Four building groups with a label"),
            "50 real buildings, right label against no label (and against wrong labels)",
            f"{_band(g['G3'], 3)} (and {_band(g['G1'], 3)})",
            _word(g["VERDICT"]),
            "no period name goes into the network; the period only sets the look",
        ),
        (
            link("facts_v1", "Facts of the report as a condition"),
            "16 houses, with facts against without",
            _band(f1["K1"], 3),
            _word(f1["VERDICT"]) + ", 0.03 was needed",
            "each fact has to point at its place",
        ),
        (
            link("facts_v2", "Every fact points at its place"),
            "50 buildings, with facts against without",
            _band(f2["P1"], 3),
            _word(f2["VERDICT"]),
            "**round 1** of the final model",
        ),
        (
            link("facts_sparse", "Facts as sparse as in real reports"),
            "same buildings, facts thinned like 44 approved reports",
            _band(sp["R1"], 4),
            _word(sp["R1"]["ok"]) + ", 0.01 was needed",
            "the app asks for the outer dimensions",
        ),
        (
            r8("real_text/criteria.md", "A house from words alone"),
            "11 houses that Butler described and drew; chance is 0.50",
            f"rank {rt['summary']['pct']:.2f}",
            _word(rt["summary"]["pass"]["R1"]) + ", 0.70 was needed",
            "text without dimensions is labelled “illustration only”",
        ),
        *(
            [
                (
                    r8("info_curve/notes.md", "How much must the text say?"),
                    f"{cu['all']['n']} real houses without a plan, seven amounts of facts computed from the house",
                    f"closeness {cu['size']['own']:.2f} with the outer size, {cu['3']['own']:.2f} with three spaces, {cu['all']['own']:.2f} with all",
                    _which(cu["pass"]),
                    "the first three spaces help and more do not; real reports rarely give such facts, so the app asks for a plan",
                )
            ]
            if cu
            else []
        ),
        (
            r8("text_to_plan/criteria_5.md", "Rooms with dimensions are placed first"),
            "facts in the generated reports of 16 real houses",
            f"{n(0)} of {n(1)} drawn, 44 before",
            _word(t5["TS1"]) + f"; wall area **failed** ({t5['wall_ratio']:.2f} of the real one, 1.20 allowed)",
            "used when the report gives dimensions",
        ),
        (
            r8("fidelity/criteria_2.md", "Does the painter keep the building?"),
            "one scene, the quarter by the east gate of Umm idj-Djimal, from four directions: how clear the lines of the building are, against the 3D view itself",
            f"{100 * fi['keep']:.0f}% of the score of the 3D view",
            "round 1 **failed** one of two, round 2 " + _word(fi["FA2"] and fi["FB2"]),
            "painted in tiles, guided by depth. Small windows need a test of their own, below",
        ),
        (
            r8("figures/criteria.md", "People and animals"),
            "recognised by an independent detector",
            f"people {100 * fg['summary']['person']['after']:.0f}%, sheep {100 * fg['summary']['sheep']['after']:.0f}%",
            "people passed, sheep **failed**",
            "the painter now gets smooth bodies with a shadow, and every person has a window of their own"
            if f2nd
            else "second round registered",
        ),
        *(
            [
                (
                    r8("figures/criteria_2.md", "People and animals, round 2"),
                    "new paintings of the same two invented sites",
                    f"people {100 * f2nd['summary']['person']['after']:.0f}%, sheep or goats {100 * f2nd['summary']['sheep']['after']:.0f}%, empty ground {100 * max(f2nd['summary'][w]['empty'] or 0 for w in ('person', 'sheep')):.0f}%",
                    "; ".join(
                        f"{t} {_word(f2nd['summary']['pass'][k])}"
                        for k, t in (("D1", "people"), ("D2", "sheep or goats"), ("D3", "empty ground"))
                    ),
                    "no third round",
                )
            ]
            if f2nd
            else []
        ),
        (
            r8("read_scans/criteria.md", "Walls from scanned plans"),
            f"{sc['n']} plans of 1913 with solid black walls, against the digitised plans, which an AI assistant compared with the scans by eye",
            f"median F1 {sc['median']:.2f}; {sc['above']} of {sc['n']} above 0.75",
            _word(all(sc["pass"].values())),
            "pieces of a section drawn beside the plan were read as walls in 8 plans; they are now filtered out",
        ),
        (
            r8("place/notes.md", "What the model is told about empty ground"),
            "42 development buildings, whole chain of the app: “everything between the walls was excavated” against “only what the plan shows”",
            f"{pl['hull']['first']['all']:.2f} → {pl['both']['first']['all']:.2f}",
            "a choice on development data, no pass mark",
            "an empty area on a plan counts as unknown",
        ),
        *(
            [
                (
                    r8("drawings/notes.md", "A plan with sections and elevations beside it"),
                    f"figures of old books: {d1['figures']}, then {d2['figures']} others with CLIP as a second opinion",
                    f"walls of the plan that stay: {100 * d1['got']:.2f}%, then {100 * d2['got']:.0f}%; 95% was needed",
                    "**failed** twice",
                    f"the user chooses whether only the plan is measured. Round 2 found that plans on grey paper were read wrongly; repaired. On the same figures {100 * d3['got']:.0f}% stay now, still under 95%, and this is not a test",
                )
            ]
            if d1 and d2 and d3
            else []
        ),
        (
            r8("compound/criteria.md", "Several buildings on one plan"),
            "20 invented sites: is each wall given to the right building?",
            f"{100 * co['test']:.0f}% of the walls",
            _word(co["test"] >= 0.9) + ", 90% was needed",
            "the user can correct the split",
        ),
        *(
            [
                (
                    r8("hebrew/criteria.md", "Reports in Hebrew"),
                    "12 paragraphs in both languages, translated on this computer",
                    f"{100 * he['kept']:.0f}% of the facts survive the translation",
                    _word(all(he["pass"].values())),
                    "one date turned from CE into BCE; dates and period names are now checked by rules, like numbers and directions",
                )
            ]
            if he
            else []
        ),
        *(
            [
                (
                    r8("long/criteria.md", "Long reports: in parts or at once"),
                    "4 short reports hidden in 20,000 characters of other text",
                    f"{k('once')} of {k('n')} facts at once, {k('parts')} in parts",
                    _word(lo["verdicts"]["L-3"]) + ": parts are not better",
                    "a report is split only when it does not fit the window of the language model",
                )
            ]
            if lo
            else []
        ),
        *(
            [
                (
                    r8("match/criteria.md", "Which room does a sentence describe?"),
                    f"{wo['buildings']} real buildings, sentences written by a language model, without dimensions",
                    f"{100 * wo[wo['pick'] + ': words']['sure']:.0f}% of the answers right, {100 * wo[wo['pick'] + ': words']['found']:.0f}% of the rooms found; by the written side alone {100 * wo['place: words']['sure']:.0f}% and {100 * wo['place: words']['found']:.0f}%",
                    _which(wo["pass"]),
                    "the app numbers the rooms that the report describes",
                )
            ]
            if wo
            else []
        ),
        *(
            [
                (
                    r8("loci/criteria_apart.md", "What does not agree between a report and its plan?"),
                    (
                        f"slips of one digit planted in the reports of {_SLIPS['plans']} synthetic plans; and "
                        if _SLIPS
                        else ""
                    )
                    + f"{_AGREE['plans']} approved plans, each with its own report and with those of other excavations, counts only",
                    (
                        f"{100 * _SLIPS['found']['share']:.0f}% of the slips found, {_SLIPS['extra']['mean']:.1f} wrong pairs per plan; "
                        if _SLIPS
                        else ""
                    )
                    + f"“this may be the plan of another excavation” was right for {_AGREE['other']['warned']} of {_AGREE['other']['asked']} wrong pairs and false for {_AGREE['own']['warned']} of {_AGREE['own']['asked']} right ones",
                    _which({**(_SLIPS or {}).get("criteria", {}), **_AGREE["criteria"]}),
                    "the app lists the differences, without that warning",
                )
            ]
            if _AGREE
            else []
        ),
        *(
            [
                (
                    r8(
                        "loci/criteria_apart_2.md",
                        "Slips of one digit, a second rule: up to three candidates in one line",
                    ),
                    f"{_SLIPS2['found']['of']} slips planted in the reports of {_SLIPS2['plans']} new synthetic plans; {_LINES['plans']} approved plans as they are; and [every possible slip](08_reconstruction/results/loci/criteria_slips_real.md) in {_ALLSLIPS['numbers']} numbers of real excavations",
                    f"the right number in the line for {100 * _SLIPS2['found']['share']:.0f}% of the planted slips, {_SLIPS2['extra']['mean']:.2f} superfluous lines per plan; {_LINES['per_plan']:.2f} lines on an approved plan; {100 * _ALLSLIPS['found']:.0f}% with the numbers of real excavations (no pass mark)",
                    _which({**_LINES["criteria"], **_SLIPS2["criteria"]}),
                    "the app shows these lines and says how far they can be trusted",
                )
            ]
            if _SLIPS2 and _LINES and _ALLSLIPS
            else []
        ),
        *(
            [
                (
                    r8("loci/criteria_near.md", "Is what the report writes together also found together?"),
                    f"{_NEAR['plans']} approved plans, {_NEAR['pairs']} pairs of numbers, {_NEAR['together']} of them in one sentence, averages only",
                    f"two numbers of one sentence are on average {_NEAR['ratio']:.2f} times as far apart on the plan as two others",
                    _which(_NEAR["criteria"]),
                    "beside a number that the plan does not have, the app shows who is mentioned with it",
                )
            ]
            if _NEAR
            else []
        ),
        *(
            [
                (
                    r8("loci/criteria_read_2.md", "A second search for the numbers of a plan, in an enlarged picture"),
                    f"{_READ2['plans']} synthetic plans; {_READ2REAL['plans']} approved plans, counts only",
                    f"finds {100 * _READ2['second']['found']['share']:.0f}% of the places instead of {100 * _READ2['first']['found']['share']:.0f}% on the synthetic plans, but only {_READ2REAL['added']['second']['numbers']} more number on all the approved ones, and its report does not mention it",
                    _which(
                        {
                            k: v
                            for q in (_READ2, _READ2REAL)
                            for k, v in q["criteria"].items()
                            if k in ("M-1", "M-2", "M-3")
                        }
                    ),
                    "not in the app",
                ),
                (
                    r8("loci/criteria_along.md", "Numbers that are written along a wall"),
                    f"{_ALONG['plans']} new synthetic plans; {_READ2REAL['plans']} approved plans, counts only",
                    f"{100 * _ALONG['along']['share']:.0f}% of {_ALONG['along']['of']} such numbers read right, but {_ALONG['false_per_plan']:.1f} false ones per plan (pass mark 0.25); {_READ2REAL['added']['turned']['numbers']} more numbers on the approved plans, and {100 * _READ2REAL['added']['turned']['in_own_report']:.0f}% of them are in the report of the same excavation",
                    _which({**_ALONG["criteria"], "M-4": _READ2REAL["criteria"]["M-4"]}),
                    "not in the app in this form",
                ),
                (
                    r8("loci/criteria_along_2.md", "The same, when the report has to confirm each number"),
                    f"{_ALONG2['plans']} new synthetic plans, where the numbers follow each other as in a real excavation; {_ALONG2REAL['plans']} approved plans, counts only",
                    f"{100 * _ALONG2['right']['share']:.0f}% of the {_ALONG2['right']['of']} added numbers right; {100 * _ALONG2['found']['share']:.0f}% of the {_ALONG2['found']['of']} that the report mentions found; on the approved plans the report confirms {_ALONG2REAL['confirmed']}, and a report of another excavation {_ALONG2REAL['by_another_report']} on average",
                    _which(
                        {
                            k: v
                            for q in (_ALONG2, _ALONG2REAL)
                            for k, v in q["criteria"].items()
                            if k in ("B-1", "B-2", "B-3")
                        }
                    ),
                    "the app reads them",
                ),
                (
                    r8("loci/criteria_along_2.md", "Numbers joined to their sentences, when they follow each other"),
                    f"the same {_ALONG2['plans']} plans, with all the numbers written straight",
                    f"{100 * _ALONG2['straight']['once']['right']['share']:.1f}% of {_ALONG2['straight']['once']['right']['of']} joins right. Before each number was kept only once: {100 * _ALONG2['straight']['first']['right']['share']:.1f}% of {_ALONG2['straight']['first']['right']['of']}",
                    _which({k: _ALONG2["criteria"][k] for k in ("B-4", "B-5")}),
                    "a number that was read in two boxes side by side is kept once",
                ),
            ]
            if _READ2 and _READ2REAL and _ALONG and _ALONG2 and _ALONG2REAL
            else []
        ),
        *(
            [
                (
                    r8("big/notes.md", "Buildings of 30 to 60 m, larger than the networks learned"),
                    f"{bi['buildings']} real buildings, {bi['cases']} excavations, against extending the walls by a rule",
                    f"{bi['table']['mosaic']['all']:.2f} against {bi['table']['extend']['all']:.2f}, difference {_band(dict(zip(('diff', 'lo', 'hi'), bi['minus_extend'])), 3)}",
                    _which({f"B-{i}": bi[f"B{i}"] for i in (1, 2, 3, 4)}),
                    f"completed in overlapping parts, without percentages: where 7 of 8 proposals agreed, only {100 * bi['sure_right']:.0f}% of the wall was there",
                )
            ]
            if bi
            else []
        ),
        *(
            [
                (
                    r8("openings/criteria.md", "Doors and windows in the painting"),
                    f"{op['openings']} openings in {op['paintings']} paintings of the app; the judges are a language model that sees images",
                    f"{100 * op['share']['raw']:.0f}% kept by the painter, {100 * op['share']['held']:.0f}% after they are written back",
                    _which(op["pass"]),
                    "they are written back after the painting" if op["stays"] else "the painter is left as it was",
                )
            ]
            if op
            else []
        ),
        *(
            [
                (
                    r8("openings/criteria_2.md", "Doors and windows, with the painter of today"),
                    f"the same views painted again on 31 December: {F._OPENED['openings']} openings in {F._OPENED['paintings']} paintings",
                    f"{100 * F._OPENED['share']['raw']:.0f}% kept by the painter, {100 * F._OPENED['share']['held']:.0f}% after they are written back",
                    _which(F._OPENED["pass"]),
                    "the numbers of the talk come from this test",
                )
            ]
            if F._OPENED
            else []
        ),
        *(
            [
                (
                    r8("painters/criteria.md", "A larger painting model, SDXL"),
                    "six views, three judges each; the judges are a language model that sees images",
                    f"Stable Diffusion 1.5 was nicer in {pa['nicer']['sd15']} of {sum(pa['nicer'].values())} answers",
                    _which(pa["pass"]),
                    "Stable Diffusion 1.5 stays",
                )
            ]
            if pa
            else []
        ),
    ]
    return _md(rows[:7] if part == "model" else rows[7:])


def QA14():
    """The human check of the plan reader on 14 real plans."""
    q = _load(_ROOT / "07_plan_measure" / "results" / "qa_round4.json")["yes_counts"]["round4_v5"]
    return (
        ", ".join(
            f"{t} {q[k]}"
            for k, t in (
                ("walls", "walls right"),
                ("clean", "nothing extra"),
                ("continuous", "walls continuous"),
                ("all_four", "all of them"),
            )
        )
        + f", of {q['plans']}"
    )


def FACTS_N(site="house_xix"):
    return len(
        json.loads((_ROOT / "08_reconstruction/examples" / site / "facts.json").read_text(encoding="utf-8"))["facts"]
    )


def FACTS_EX(site="house_xix", n=5):
    """What the local language model returned for the example (unedited): its first n facts, as valid JSON."""
    p = _ROOT / "08_reconstruction" / "examples" / site / "facts.json"
    d = json.loads(p.read_text(encoding="utf-8"))["facts"]
    keep = [
        {k: v for k, v in f.items() if k in ("kind", "quote", "loc", "n", "word", "v", "name") and v not in ("", [])}
        for f in d
    ]

    def line(f, wide=104):
        """One fact. A line that is too wide for the page of the repository is broken between two fields."""
        t = json.dumps(f, ensure_ascii=False)
        i = t.rfind(', "', 0, wide) + 1 if len(t) > wide else 0
        return t[:i] + "\n  " + t[i:] if i else t

    return "[" + ",\n ".join(map(line, keep[:n])) + "]"


_TESTS = _ROOT / "results" / "tests.json"


def TESTS():
    """Number of automated tests, written by `build_decks.py tests`."""
    d = _load(_TESTS) or {}
    if not d:
        F.MISSING.append("tests")
    return f"{sum(d.values())} (" + ", ".join(f"{k.split('_')[0]}: {v}" for k, v in d.items()) + ")" if d else "…"


def COUNT_TESTS():
    """Collects (does not run) the tests of every stage and stores the counts."""
    import subprocess

    d = {}
    for s in sorted(p for p in _ROOT.glob("0*_*") if (p / "tests").exists()):
        r = subprocess.run(
            [
                str(_ROOT / ".venv" / "Scripts" / "python.exe"),
                "-W",
                "ignore",
                "-X",
                "utf8",
                "-m",
                "pytest",
                "tests",
                "-q",
                "--collect-only",
            ],
            cwd=s,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        m = re.search(r"(\d+) tests? collected", r.stdout)
        if m:
            d[s.name] = int(m[1])
    _TESTS.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


def README_MISSING():
    return sorted(set(F.MISSING))

"""Tables of README.md. Loaded by build_decks.context(); only UPPER-CASE names reach the template.

Every number comes from the result file of its experiment. A test that has not run yet shows as "…", never as a number.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_parts as F                                            # noqa: E402

_ROOT = F._ROOT
_R06 = _ROOT / "06_layout_prior" / "results"
_get, _load, _v = F._get, F._load, F._v


def _md(rows):
    return "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in rows)


def _num(v, fmt="{:.2f}"):
    return "…" if v is None else fmt.format(v).replace("-", "\u2212")


def _band(q, d=2):
    return "…" if not q else f"{q['diff']:+.{d}f} [{q['lo']:+.{d}f}, {q['hi']:+.{d}f}]".replace("-", "\u2212") if "hi" in q else f"{q['diff']:+.{d}f} [{q['lo']:+.{d}f}, …]".replace("-", "\u2212")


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
        g = lambda u: _get(F._D, f"means/{a}/{u}")                             # noqa: E731, B023
        o.append((f"**{name}**" if a == "joint" else name, f"{line} ({tag})", f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]" if c else "…",
                  _num(g("top")) if a in ("before", "diffusion", "joint") else "–", "…" if g("found") is None else f"{100 * g('found'):.0f}%", _num(_get(F._WIDE, a + "/area_ratio"), "{:.1f}×"), "not run" if a == "llm" else _num(r)))
    return _md(o)


_CRITERIA = [("V-1", "diffusion, round 2 minus round 1: at least 0.03"), ("V-2", "diffusion minus the rule: at least 0.05"), ("V-3", "diffusion minus the look-up: at least 0.05"),
             ("V-4", "diffusion minus the language model: at least 0.05"), ("V-5", "diffusion not worse than the plain network by more than 0.02"),
             ("V-6", "closes rooms better than the plain network"), ("V-7", "walls that all eight answers share are there in at least 85% of the places"),
             ("J-1", "both networks minus diffusion alone: at least 0.05"), ("J-2", "both networks not worse than the plain network by more than 0.02"),
             ("J-3", "both networks find more hidden rooms than the plain network"), ("J-4", "best of the eight answers minus the plain network: at least 0.03"),
             ("J-5", "both networks: walls that all eight answers share are there in at least 85% of the places")]


_APP = _load(_R06 / "app_v4" / "results_2.json")          # the test with what the app really knows: only the found walls
_NET = _load(_R06 / "app_v4" / "choice_3.json")           # which plain network goes into the app, chosen on development buildings
_APPMARKS = [("W-1", "as in the app, both networks minus diffusion alone: at least 0.03"), ("W-2", "as in the app, both networks minus the rule: at least 0.05"),
             ("W-3", "as in the app, walls that all eight answers share are there in at least 85% of the places"),
             ("W-4", "as in the app, both networks not worse than the plain network by more than 0.02"), ("W-5", "as in the app, both networks find more hidden rooms than the plain network")]


def _verdicts():
    """Every registered criterion of the completion test with its result, passed or not."""
    o = [(k, t, "…" if not _v(k) else f"{100 * _v(k)['right']:.0f}%" if "right" in _v(k) else _band(_v(k), 3), _word(_v(k) and _v(k)["ok"])) for k, t in _CRITERIA]
    p = _get(F._REAL, "passed QA") or {}
    for k, t, need in (("D-1", "real plans, diffusion minus the look-up: at least 0.05", .05), ("D-2", "real plans, diffusion minus the rule: above 0", 0)):
        q = p.get(k)
        o.append((k, t, _band(q, 3), _word(q and bool(q["lo"] > 0 and q["diff"] >= need))))
    q = _get(F._REAL, "agree 7 of 8")
    o.append(("D-3", "real plans: walls that seven or more answers share are there in at least 70% of the places", f"{100 * q['right']:.0f}%" if q else "…", _word(q and q["right"] >= .7)))
    w = _get(_APP, "verdict") or {}
    for k, t in _APPMARKS:
        q = w.get(k)
        o.append((k, t, "…" if not q else f"{100 * q['right']:.0f}%" if "right" in q else _band(q, 3), _word(q and q["ok"])))
    w = _get(_load(F._R08 / "straight" / "join_test.json"), "verdict") or {}
    for k, t in (("C-1", "closing the gaps in proposed walls before they are shown finds more hidden rooms: above 0"), ("C-2", "the same step does not move the walls away from their place: F1 falls by at most 0.01")):
        q = w.get(k)
        o.append((k, t, _band(q, 3), _word(q and q["ok"])))
    w = _get(_load(F._R08 / "straight" / "clean_test.json"), "verdict") or {}
    for k, t in (("C-3", "after the same cleaning, both networks find more hidden rooms than the plain network: above 0"), ("C-4", "after the same cleaning, the plain network alone scores higher than both networks: above 0"),
                 ("C-5", "best of eight drawings minus best of eight thresholds of the plain network: above 0")):
        q = w.get(k)
        o.append((k, t, _band(q, 3), _word(q and q["ok"])))
    for k, t in (("R-1", "12 real plans: the training on broken walls helped the plain network: above 0"), ("R-2", "12 real plans, as in the app: both networks not worse than the rule by more than 0.05")):
        q = _get(F._WORN, "all/" + k)
        o.append((k, t, _band(q, 3), _word(q and F._WORN["pass"][k])))
    for k, t in (("F-1", "real plans of reports it had not seen: a short training on other real plans helped the plain network: above 0"), ("F-2", "the same: the adapted network minus the rule: above 0")):
        q = _get(F._TUNE, "all/" + k)
        o.append((k, t, _band(q, 3), _word(q and F._TUNE["pass"][k])))
    q = _get(F._TUNE, "forgetting")
    o.append(("F-3", "the adapted network on the development buildings, without and with facts: a drop of at most 0.01", f"{q['bare']:+.3f}, {q['facts']:+.3f}".replace("-", "\u2212") if q else "…", _word(q and F._TUNE["pass"]["F-3"])))
    q = _get(F._TUNE, "outline/all/F-4")
    o.append(("F-4", "as F-2, when the user has drawn a line around the excavated ground and the rule knows it too: above 0", _band(q, 3), _word(q and F._TUNE["pass"]["F-4"])))
    for k, t in (("A-1", "second round of that training, with the line: it helped the proposal that the app shows first: above 0"), ("A-2", "the same: that proposal minus the simple rule, which gets only the walls and is stronger that way: above 0")):
        q = _get(F._TWO, "all/" + k)
        o.append((k, t, _band(q, 3), _word(q and F._TWO["pass"][k])))
    for k, t, u in (("O-1", "150 excavations, as in the app: that line helps both networks: above 0", "test/O-1"), ("O-2", "12 real plans: the same", "real/O-2")):
        q = _get(F._LINE, u)
        o.append((k, t, _band(q, 3), _word(q and q["ok"])))
    e, ok = F._EIGHT or {}, _get(F._EIGHT, "pass") or {}
    for k, t, u in (("K-1", "the eight plans that the app shows, new minus old: distance of the set from the real building, lower is better: below 0", "new_now/ged"), ("K-2", "the first of them, new minus old: F1 falls by at most 0.02", "new_now/shown"),
                    ("K-3", "hidden rooms that at least one of the eight has, new minus old: above 0", "new_now/rooms_any"), ("K-4", "they look like buildings: a solid block of wall in at most 5% of them, and at most 1.25 times the loose wall ends", None),
                    ("K-5", "distance of the set, new minus the plain network with the same kind of noise: below 0", "new_plain/ged"), ("K-6", "loose wall ends per 100 m, new minus the plain network with noise: below 0", "new_plain/ends"),
                    ("K-7", "hidden rooms that at least one of the eight has, new minus the plain network with noise: above 0", "new_plain/rooms_any")):
        m = _get(e, "means")
        o.append((k, t, _band(_get(e, u), 1 if k == "K-6" else 3) if u else f"{100 * m['new']['lumps']:.0f}% of the plans; {m['new']['ends']:.1f} loose ends, old {m['now']['ends']:.1f}" if m else "…", _word(ok.get(k))))
    e, ok = F._NEXT or {}, _get(F._NEXT, "pass") or {}
    for k, t, u in (("G-1", "a square of 5 x 5 m where the plain network is least sure, minus a random square: F1 of the ground that neither opened: above 0", "rest/against random/unsure"),
                    ("G-2", "the same, on all the ground that was not excavated at first: above 0", "whole/against random/unsure"), ("G-3", "what that square improves, divided by what a random square improves: at least 1.2", None)):
        o.append((k, t, _band(_get(e, u), 3) if u else f"{e['ratio']:.2f}" if e else "…", _word(ok.get(k))))
    s = F._SURE or {}
    ok = s.get("pass") or {}
    o.append(("S-1", "the app's percentage is off by at most 10 points on average, in five equal groups of walls", f"{100 * s['gap']:.0f} points" if s else "…", _word(ok.get("S-1"))))
    o.append(("S-2", "that percentage tells right from wrong walls better than counting answers: AUC +0.02", _band(s.get("auc"), 3), _word(ok.get("S-2"))))
    u = F._AGAIN or {}
    ok = u.get("pass") or {}
    pts = lambda *k: ", ".join(f"{100 * u[i]['gap']:.0f}" for i in k) + " points" if u else "…"          # noqa: E731
    o.append(("U-1", "12 real plans: that percentage, calibrated again with how broken the found walls are, is off by at most 10 points; each report is tested with a calibration that did not see it", pts("after") + (f", before {pts('before')}" if u else ""), _word(ok.get("U-1"))))
    o.append(("U-2", "the same calibration on published buildings, development and test: off by at most 10 points", pts("development", "test"), _word(ok.get("U-2"))))
    o.append(("U-3", "12 real plans: it tells right from wrong walls no worse than before: AUC falls by at most 0.02", f"{u['before']['auc']:.3f} → {u['after']['auc']:.3f}" if u else "…", _word(ok.get("U-3"))))
    e = F._STEP or {}
    ok = e.get("pass") or {}
    low = lambda m: f"{100 * e[m]['after']['gap']:.0f} points, before {100 * e[m]['before']['gap']:.0f}" if e else "…"          # noqa: E731
    near = lambda m: "{:.1f} [{:.1f}, {:.1f}]".format(*(round(100 * e[m]["nearer"][k], 1) + 0. for k in ("diff", "lo", "hi")))          # noqa: E731
    o.append(("E-1", "12 real plans: that percentage, lowered by the same step for every wall, is off by at most 10 points; the step comes from the other reports only", low("walls"), _word(ok.get("E-1"))))
    o.append(("E-2", "the same, when the user outlined the excavated ground", low("outlined"), _word(ok.get("E-2"))))
    o.append(("E-3", "inside one plan the step brings the percentage closer to the truth, with the outline and without it: both above 0", f"{near('outlined')} points; without the outline {near('walls')}" if e else "…", _word(ok.get("E-3"))))
    return o


def WHY_MD():
    """The controlled experiment behind the two networks: one diffusion model, different starts (development buildings)."""
    d = _load(_R06 / "dig_v3" / "joint" / "dev.json")
    s, c = d["start"]["facts"], d["control"]
    q = [("noise only", s["from noise"]), ("an empty guess", c["flat"]), ("the plain network's guess for another building", c["other"]), ("the vote of its own answers", c["own"]), ("**the plain network's guess**", s["800"]), ("(the plain network alone)", s["plain"])]
    return "| The diffusion model starts from | F1, 126 development excavations | Hidden rooms found (raw answers) |\n|---|---|---|\n" + _md([(n, _num(v["shown"]), f"{100 * v['found']:.0f}%") for n, v in q])


def APPTEST():
    """The same 150 excavations with what the app really knows: only the walls. One row per method, the last column on 12 real plans."""
    if not _APP or not F._WORN:
        F.MISSING.append("app_v4:results_2, real")
        return "The test has not run yet."
    m, r = _APP["means"], F._WORN["all"]["f1"]
    names = [("extend", "Rule", "extend"), ("before", "Diffusion, round 2, from noise", "before"), ("single", "Plain network, trained on this view", _NET["net"]), ("app", "**Both networks**", "app")]
    rows = [(n, _num(m[a]["pick"]), _num(m[a]["top"]) if a in ("before", "app") else "–", f"{100 * m[a]['found']:.0f}%", _num(r.get(k))) for a, n, k in names]
    return "| Method | Wall-line F1 | Best of 8 answers | Hidden rooms found (raw answers) | F1 on 12 real excavation plans |\n|---|---|---|---|---|\n" + _md(rows)


def TRIED():
    """Four attempts to help on real excavations: what was tried, what it gave on the same 12 plans, and what happened with it."""
    if not (_NET and F._WORN and F._TUNE and F._TWO and F._LINE):
        F.MISSING.append("app_v4:real, field, field_2, outline")
        return "These experiments have not run yet."
    a, b = _NET["table"]["plain_v4"][_NET["old"]], _NET["table"]["plain_v5"][_NET["new"]]
    r, f, o = F._WORN["all"], F._TUNE["all"], F._LINE
    ok = {**F._WORN["pass"], **F._TUNE["pass"], **F._TWO["pass"], "O-1": o["test"]["O-1"]["ok"], "O-2": o["real"]["O-2"]["ok"]}
    assert _NET["replaced"] and not any(ok[k] for k in ("R-1", "F-1", "F-3", "A-1", "O-2")) and ok["O-1"], "the table below was written for other results"
    q = "06_layout_prior/results/app_v4/criteria_"
    rows = [
        (f"**Train on broken walls** ([criteria]({q}3.md)). Two more hours on drawn plans whose walls were bent, broken, thickened and partly missing. No real plan was used", _band(r["R-1"], 3), "failed (R-1)",
         f"in the app: on broken walls of the development buildings it is better, {_num(a['worn'])} → {_num(b['worn'])}"),
        (f"**Adapt to real plans** ([criteria]({q}4.md)). A thousand short steps; half of every batch is pieces of the approved plans. Each report was tested with a network that did not see it", _band(f["F-1"], 3), "failed (F-1)", "not used: it also forgot whole buildings (F-3)"),
        (f"**Adapt more gently** ([criteria]({q}6.md)). Only {100 * F._TWO['alpha']:.0f}% of the change in the weights ([Wortsman et al. 2022](https://arxiv.org/abs/2109.01903)), with the line of the next row", _band(F._TWO["all"]["A-1"], 3), "failed (A-1)", "not used"),
        (f"**Say which ground was excavated** ([criteria]({q}5.md)). An empty place on a plan can also mean that nobody dug there, so the user draws a line around the excavation", _band(o["real"]["O-2"], 3),
         f"failed (O-2). On the 150 test excavations {_band(o['test']['O-1'], 3)}, passed (O-1)", "the app recommends it"),
    ]
    return "| What I tried | Change of F1 on the real plans | Verdict | What happened with it |\n|---|---|---|---|\n" + _md(rows)


def TODAY():
    """Where all this leaves real excavations: the app as it is, and the best that was seen."""
    if not (F._WORN and F._TUNE):
        return ""
    f, u, g = F._WORN["all"]["f1"], F._TUNE["outline"]["all"], F._TUNE["all"]["f1"]
    assert f["extend"] > f["app"] and F._TUNE["pass"]["F-4"] and not F._WORN["pass"]["R-2"], "these sentences were written for other results"
    return (f"As the app works, both networks together get {_num(f['app'])} on these plans, and the simple rule {_num(f['extend'])} (R-2 failed). The best that I saw is the adapted plain network when the excavated ground is outlined: {_num(u['f1']['tuned'])}. "
            f"The rule gets {_num(u['f1']['rule'])} with the outline (F-4 passed) and {_num(g['rule'])} without it.")


def TWEAKS():
    """Two ideas that were tried on the development buildings for the app (06_layout_prior/src/app_test.py painter, views)."""
    q, v = _load(_R06 / "app_v4" / "choice_draw.json"), _load(_R06 / "app_v4" / "choice_views.json")
    if not q or not v:
        F.MISSING.append("app_v4:painter, views")
        return ""
    assert not q["ok"] and v["views"] == 1, "this sentence was written for two ideas that did not help"
    gain = lambda d: f"{d['gain']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]".replace("-", "\u2212")          # noqa: E731
    return (f"Two more ideas did not clearly help on the development buildings and are not used: a diffusion model that also sees the guess of the plain network, as in [Whang et al. 2022](https://arxiv.org/abs/2112.02475) ({gain(q)}), "
            f"and a guess that is averaged over eight directions of the same excavation ({gain(v)}).")


def _varied():
    """Whether the app shows eight plans that differ: its own setting says so (the part after ~ in the name of its networks)."""
    return "~" in re.search(r"^WEIGHTS = '(.*?)'", (_ROOT / "08_reconstruction" / "src" / "from_report.py").read_text(encoding="utf-8"), re.M).group(1)


def EIGHT():
    """Which plans the app shows, by its own setting."""
    first = "the best sum of two ranks: how well it fits the written facts, and how similar it is to the others"
    end = " A click builds another one in 3D. The certainty map comes from the plain network, after calibration."
    if not _varied():
        return f"The one with {first}. The other seven stay in the app." + end
    return ("The app draws 32 plans and shows eight. Sixteen start from the plain network's guess at step 700 of 1,000. The other sixteen start earlier, at step 800, from the same guess with smooth noise on it, so they divide the building in other ways. "
            f"The first plan comes from the usual sixteen and has {first}. The other seven are added one at a time, each time the one that stands for the most plans that are not represented yet. A plan with a block of wall thicker than the walls that were found goes to the end of the list.") + end


def OPTIONS():
    """The eight plans as a set: old, new, and the plain network with noise (K-1 to K-7), and the decision."""
    e, q = F._EIGHT, _load(_R06 / "options" / "after.json")
    if not e or not q:
        F.MISSING.append("options:test, after")
        return "The test has not run yet."
    m, a, b, ok, real = e["means"], e["new_now"], e["new_plain"], e["pass"], q["real"]
    rows = [(n, _num(m[k]["ged"], "{:.3f}"), _num(m[k]["shown"], "{:.3f}"), f"{100 * m[k]['rooms_any']:.0f}%", f"{100 * m[k]['lumps']:.0f}%", f"{m[k]['ends']:.1f}") for k, n in (("now", "The eight most alike of 32 (the earlier app)"), ("new", "**Eight that differ, from 16 usual and 16 varied**"), ("plain", "The plain network alone, with the same kind of noise"))]
    rows.append(("The real buildings", "", "", "", f"{100 * real['lumps']:.0f}%", f"{real['ends']:.1f}"))
    t = "| Which eight plans | Distance of the set from the real building | F1 of the first plan | Hidden rooms in at least one of them | Plans with a block of wall over 1.5 m thick | Loose wall ends per 100 m |\n|---|---|---|---|---|---|\n" + _md(rows)
    t += f"\n\nAgainst the old way the distance changed by {_band(a['ged'], 3)}, the first plan by {_band(a['shown'], 3)}, and the share of hidden rooms that at least one plan has by {_band(a['rooms_any'], 3)}."
    if _varied() and not ok["K-4"]:
        t += (f"\n\n**It is in the app although one of my own conditions failed (K-4).** I had allowed blocks of wall in 5% of the plans, and there are {100 * m['new']['lumps']:.0f}%. That number came from the development buildings, whose walls are thin. In the test buildings the real hidden walls have such blocks in {100 * real['lumps']:.0f}% of the excavations, "
              f"so the right answer would have failed too. I saw this mistake only after the test. A block now means a wall thicker than all the walls that were found.")
    t += f"\n\n**What diffusion adds here, and what it does not.** By this measure the plain network with noise describes the unknown better: {_band(b['ged'], 3)} (K-5 failed). " if not ok["K-5"] else f"\n\n**What diffusion adds here.** Against the plain network with noise the distance differs by {_band(b['ged'], 3)}. "
    t += f"Hidden rooms in at least one of the eight: {_band(b['rooms_any'], 3)}" + (". " if ok["K-7"] else ", not a clear difference. ")
    return t + (f"What diffusion adds is plans that look like buildings: {m['new']['ends']:.1f} loose wall ends per 100 m instead of {m['plain']['ends']:.1f}. " if ok["K-6"] else "") + f"Each plan is also closer to the real building: the mean F1 of the eight is {m['new']['mean']:.2f} against {m['plain']['mean']:.2f}. That last comparison was not registered."


def NEXT():
    """Which square to dig next: four ways on the development buildings, and the test of the chosen one (G-1 to G-3)."""
    d, e = _load(_R06 / "next_dig" / "dev_160.json"), F._NEXT
    if not d or not e:
        F.MISSING.append("next_dig:test")
        return "The test has not run yet."
    a, r = d["whole"]["against none"], d["whole"]["against random"]
    name = (("random", "A random square inside the building"), ("samples", "What the square says about the rest, according to the drawings of the diffusion model (my first idea)"), ("walls", "Where most walls are expected"),
            ("votes", "Where the drawings disagree"), ("unsure", "**Where the plain network is least sure**"))
    t = "| How the square is chosen (126 development excavations) | F1 after the square, minus before | Minus a random square |\n|---|---|---|\n" + _md([(n, _num(a[k]["diff"], "{:+.3f}"), _band(r[k], 3) if k in r else "") for k, n in name])
    w, q = e["whole"], e["rest"]["against random"]["unsure"]
    t += (f"\n\nMy first idea lost to the simplest map, so the simplest map was tested. On the 150 test excavations the advised square improved the score by {_num(w['against none']['unsure']['diff'], '{:.3f}')} and a random one by {_num(w['against none']['random']['diff'], '{:.3f}')}, "
          f"{e['ratio']:.2f} times as much ({_band(w['against random']['unsure'], 3)}; G-2). On ground that neither square opened the difference is {_band(q, 3)} (G-1).")
    return t + (" The app marks this square on the certainty map, when the user has outlined the excavated ground. It speaks only about wall lines, not about what an archaeologist is looking for." if e["pass"]["G-1"] and e["pass"]["G-2"] else " The test did not pass, so the app gives no such advice.")


def NEXTFIG():
    """The picture of the advised square, with the words that say which excavation it is (final_assets.py next)."""
    q = _load(F._PIC / "next.json")
    if not q or not F._NEXT:
        F.MISSING.append("fig_next.jpg")
        return ""
    return ("![Where to dig next](visuals/final/fig_next.jpg)\n\n"
            f"*{q['name']} (H. C. Butler, public domain), the test excavation whose gain is the median among the {q['n']} that may be shown. Blue: walls that were found. White: excavated ground. Orange: the chance of a wall, by the plain network. "
            f"Thin line: real walls that are still hidden. Left: the square that the system advises. Right: after it was opened in the real building. The score goes from {q['before']:.2f} to {q['after']:.2f}.*")


def WHY_REAL():
    """The checks behind the result on real excavations: one row per suspected cause (06_layout_prior/src/why_real.py)."""
    d = _load(_R06 / "dig_v3" / "why_real.json")
    s, r, z, p = d["shape"]["development"], d["shape"]["real"], d["size"], d["pr"]
    rule, plain = p["extend"]["passed_qa"], p["regress"]["passed_qa"]
    rows = [("The networks propose too many walls", "no", f"precision {plain[1]:.2f}, the rule {rule[1]:.2f}; what is missing is recall: {plain[2]:.2f} against {rule[2]:.2f}"),
            ("Real excavations are small", "no", f"on parts of 9 m of the development buildings the plain network still wins, {z['9']['plain']:.2f} against {z['9']['rule']:.2f}"),
            ("Real buildings stand at an angle", "no", "the training plans have every angle"),
            ("The measured walls are thick and broken", "partly", f"such walls lower the plain network from {d['worn']['clean']:.2f} to {d['worn']['worn']:.2f} on the development buildings"),
            ("Real plans look different", "yes", f"{r['ends_per_m']:.1f} wall ends per metre against {s['ends_per_m']:.1f}; {100 * r['straight']:.0f}% of the wall line is straight against {100 * s['straight']:.0f}%")]
    return "| Suspected cause | | What the check showed |\n|---|---|---|\n" + _md(rows)


def SURE_REAL():
    """The percentage of the app on plans of real excavations, under the table of criteria."""
    t = F.INFIELD().replace("<b>real excavations</b>", "real excavations").replace("<b>", "**").replace("</b>", "**").strip()
    t = t.replace("Two ways to correct it failed my tests", "Two ways to correct it failed my tests ([first](08_reconstruction/results/place/criteria_field.md), [second](08_reconstruction/results/place/criteria_field_2.md))")
    u = _get(_load(F._R08 / "place" / "sure_line.json"), "real")
    line = f" When the user outlines the excavated ground, it said {100 * u['promised']:.0f}% and the wall was there in {100 * u['there']:.0f}%." if u else ""
    return f"**On real excavations.** {t}{line} Only averages are published, because these plans are not in the repository." if t else ""


def SURELINE():
    """How far that percentage was off: over all the walls, and inside one building."""
    s = F._SURE
    return f"It was off by {100 * s['gap']:.0f} points over all the walls together, and by {100 * s['each']:.0f} points inside one building: in some buildings the network is right more often than in others." if s and "each" in s else ""


def CLOSING():
    """What happens to the proposed walls between the network and the 3D model, and what the registered test said about it (C-1, C-2)."""
    d = _load(F._R08 / "straight" / "join_test.json")
    if not d:
        F.MISSING.append("straight:join_test")
        return "Proposed walls are drawn again as straight lines."
    m, v = d["means"], d["verdict"]
    pc = lambda k: f"{100 * m[k]['found']:.0f}%"      # noqa: E731
    t = "Proposed walls are drawn again as straight lines. "
    if all(q["ok"] for q in v.values()):
        t += f"The networks draw dashed walls, so gaps of up to 2.25 m in proposed walls are closed as well. On the 150 excavations this raised the hidden rooms found after the straightening from {pc('straight')} to {pc('joined')} (C-1 and C-2 passed). Doors come from a rule, and an opening that the excavation found stays open."
    else:
        t += f"Closing the gaps in them was tested as well and dropped ({' and '.join(k for k, q in v.items() if not q['ok'])} failed)."
    return t + " Unless a table says otherwise, the scores below are measured on the raw answers of the networks, before this step."


def CLEANED():
    """The fair comparison: every method after the same cleaning. The table describes the main test, the text says what the registered test found (C-3 to C-5)."""
    d, v = _load(F._R08 / "straight" / "clean_main.json"), _load(F._R08 / "straight" / "clean_test.json")
    if not d or not v:
        F.MISSING.append("straight:clean_main, clean_test")
        return "This comparison has not run yet."
    m, a, q, e = d["means"], v["means"], v["verdict"], d["difference"]
    c = lambda k: m[k]["cleaned"]                     # noqa: E731
    g = lambda n: _band(e[f"{n}, cleaned, joint - regress"], 3)           # noqa: E731
    t = "| After the same cleaning | Wall-line F1 | Hidden rooms found | Loose wall ends per 100 m |\n|---|---|---|---|\n" + _md([(f"**{n}**" if k == "joint" else n, _num(c(k)["f1"]), f"{100 * c(k)['found']:.0f}%", f"{c(k)['ends']:.0f}") for k, n, *_ in F.METHODS6])
    t += f"\n\nBoth networks minus the plain network: F1 {g('f1')}, hidden rooms {g('found')}. This table describes the main test, it has no pass mark."
    at = lambda k, n: a[k]["cleaned"][n]              # noqa: E731
    return t + (f"\n\nThe registered test of this question used what the app sees, the walls only. There the plain network scores {_num(at('single', 'f1'), '{:.3f}')} and both networks {_num(at('app', 'f1'), '{:.3f}')}; "
                f"they find {100 * at('single', 'found'):.0f}% and {100 * at('app', 'found'):.0f}% of the hidden rooms. Neither difference is clear (C-3: {_band(q['C-3'], 3)}, C-4: {_band(q['C-4'], 3)}). "
                f"The best of eight drawings is not closer to the truth than the best of eight thresholds of the plain network ({_band(q['C-5'], 3)}, C-5). "
                "So for one answer a plain network with a simple cleaning rule is about as good.")


def VERDICTS():
    return _md(_verdicts())


def TALLY():
    """One sentence before the long table: how many pass marks were met."""
    v = [x[3] for x in _verdicts()]
    good, bad, wait = v.count("passed"), v.count("**failed**"), len(v) - v.count("passed") - v.count("**failed**")
    return (f"**{len(v)} pass marks were written before the runs: {good} were met and {bad} were not" + (f", {wait} are still open" if wait else "") + ".** "
            "The ones that were not met are part of the result: they say what the networks do not add.")


_MARKSETS = (("V", "Round 2, against round 1 and four other methods", "150 excavations"), ("J", "Both networks together", "the same 150"), ("W", "The same test, only the walls are known", "the same 150"),
          ("C", "Cleaning the answers, and both methods after it", "the same 150"), ("D", "Real excavation plans", "8 plans"), ("R", "Real plans, after a training on broken walls", "12 plans"), ("F", "Real plans, after a training on other real plans", "12 plans"), ("A", "The same training, second round", "12 plans"),
          ("O", "The user outlines the excavated ground", "150 and 12 plans"), ("K", "Showing eight plans that differ", "the same 150"), ("G S", "Where to dig next; the percentage beside a wall", "150 and 121"), ("U E", "Two corrections of the percentage", "12 real plans"))
_FAILED = {"V-1": "round 2 is not clearly better than round 1", "V-2": "not clearly better than the simple rule", "V-3": "not clearly better than the look-up", "V-4": "not clearly better than the language model", "V-5": "the plain network scores higher", "V-6": "it closes rooms no better than the plain network",
           "V-7": "where all eight agree, {} of the walls were there, 85% needed", "J-1": "not clearly better than the diffusion model alone", "J-2": "worse than the plain network", "J-3": "no more hidden rooms than the plain network", "J-4": "the best of eight is not clearly better", "J-5": "where all eight agree, {} of the walls were there, 85% needed",
           "W-1": "not clearly better than the diffusion model alone", "W-2": "not clearly better than the simple rule", "W-3": "where all eight agree, {} of the walls were there, 85% needed", "W-4": "the plain network alone scores higher", "W-5": "no more hidden rooms",
           "C-1": "it did not clearly find more hidden rooms", "C-2": "the walls moved away from their place", "C-3": "diffusion adds no hidden rooms", "C-4": "the plain network alone does not score higher", "C-5": "best of eight: thresholds of the plain network win",
           "D-1": "not clearly better than the look-up", "D-2": "worse than the simple rule", "D-3": "where seven agree, {} of the walls were there, 70% needed", "R-1": "the training did not help there", "R-2": "worse than the simple rule",
           "F-1": "it did not clearly help", "F-2": "not clearly better than the simple rule", "F-3": "it forgot more about whole buildings than allowed", "F-4": "nor when the excavated ground is known", "A-1": "it did not clearly help what the app shows", "A-2": "no better than the rule", "O-1": "no clear gain on the test excavations", "O-2": "no clear gain on the real plans",
           "K-1": "the set is not clearly closer to the real building", "K-2": "the first plan got worse", "K-3": "no more hidden rooms among the eight", "K-4": "blocks of wall in {} (real buildings have them too), 5% allowed", "K-5": "the plain network with noise is better", "K-6": "it leaves as many loose wall ends as the plain network", "K-7": "no more hidden rooms", "G-1": "that square teaches no more about the rest than a random one", "G-2": "that square improves the plan no more than a random one", "G-3": "the gain is only {} times that of a random square, 1.2 needed", "S-1": "it is off by {} on average; 10 was allowed", "S-2": "it tells right from wrong walls no better than counting answers", "U-1": "on real plans it is still off by {}; 10 was allowed", "U-2": "on published buildings it is now off by {}; 10 was allowed", "U-3": "it tells right from wrong walls less well", "E-1": "it is still off by {}; 10 was allowed", "E-2": "with the outline it is still off by {}; 10 was allowed", "E-3": "inside one plan the gain is not certain"}


def PASSMARKS():
    """The registered tests for the backup slide: one row per test, how many pass marks it met, and what did not pass."""
    v = _verdicts()
    row = '<tr><td style="white-space:nowrap"><b>{}</b></td><td>{} <span class="mut" style="white-space:nowrap">({})</span></td><td class="num" style="white-space:nowrap">{}</td><td>{}</td></tr>'
    o = []
    for k, t, on in _MARKSETS:
        q = [x for x in v if x[0][0] in k.split()]
        done = [x for x in q if x[3] in ("passed", "**failed**")]
        bad = [_FAILED[x[0]].format(r) if "{}" in _FAILED[x[0]] else f"{_FAILED[x[0]]} ({r})" for x in done if x[3] != "passed" for r in [re.split(r" \[|; ", str(x[2]))[0]]]
        o.append(row.format(k.replace(" ", ", "), t, on, f"{len(done) - len(bad)} of {len(q)}" if len(done) == len(q) else "\u2026", (lambda t: t[0].upper() + t[1:])("; ".join(bad)) if bad else ("\u2013" if len(done) == len(q) else "\u2026")))
    return '<table class="tight pad"><tr><th style="width:4%"></th><th style="width:40%">What was tested</th><th style="width:7%">Passed</th><th>What did not pass</th></tr>' + "".join(o) + "</table>"


def INPUTS_MD():
    """What each input buys: text, plan, both (round 2, all 50 buildings)."""
    s = _get(_load(F._R08 / "plan_input" / "results_2.json"), "summary")
    if not s:
        F.MISSING.append("plan_input:round 2")
        s = {}
    h = s.get("hidden") or {}
    return _md([("report text only", _num(s.get("text")), "–"), ("plan only", _num(s.get("plan")), _num(h.get("plan"))), ("**plan and text**", _num(s.get("both")), _num(h.get("both")))])


def WORDS_MD():
    """Which room does a sentence describe: the registered test, as one item of the list. Empty until it has run."""
    w = _load(F._R08 / "match" / "test.json")
    if not w:
        return ""
    p = lambda k, v: f"{100 * w[k][v]:.0f}%"                                     # noqa: E731
    q, bad = w["pick"] + ": words", [k for k, v in w["pass"].items() if not v]
    return (f"- **Which room does a sentence describe?** On {w['buildings']} real buildings **{p(q, 'sure')}** of the rooms that the program named were the right ones, and it found **{p(q, 'found')}** of all the rooms. "
            f"With dimensions in the text {p('link: words and sizes', 'sure')} of the answers were right. Taking only the written side of the building gives {p('place: words', 'sure')}, and the local language model, which got the same table of rooms, {p('model: words', 'sure')}. "
            + (f"All {len(w['pass'])} pass marks were met. " if not bad else f"Not met: {', '.join(bad)}. ")
            + "**The sentences were written by a language model that saw the sizes and places of the rooms, not by archaeologists.** ([criteria and results](08_reconstruction/results/match/criteria.md))\n")


def LAND_MD():
    """The church among the hills around it. Empty while there is no such painting."""
    q = _load(F._PIC / "land.json")
    if not q:
        return ""
    kept = f"all {q['openings']}" if q["there"] == q["openings"] else f"{q['there']} of the {q['openings']}"
    return ("![The church in its landscape](visuals/final/fig_land.jpg)\n"
            "*The same church in its landscape, painted from the 3D model. The hills are real: their shape comes from a height map of today's surface. The fields, the flock, the plants and the people are scenery, chosen from the sheet of the period. "
            f"The painting kept {kept} doors and windows that can be measured in this view.*\n")


def FIGURES_MD():
    """People and animals: the first round, and the second one when it has run."""
    q, r = (_load(F._R08 / "figures" / f) for f in ("results.json", "results_2.json"))
    p = lambda d, k: f"{100 * d['summary'][k]['after']:.0f}%"                   # noqa: E731
    first = f"An independent detector recognises people in **{p(q, 'person')}** of the close-ups, and sheep in only **{p(q, 'sheep')}** (failed, pass mark 70%)."
    if not r:
        return f"- **People and animals.** {first}"
    ok = r["summary"]["pass"]
    return (f"- **People and animals.** In the first round an independent detector recognised people in {p(q, 'person')} of the close-ups, and sheep in only {p(q, 'sheep')} (failed, pass mark 70%): the painter got animals that were built of 12.5 cm steps, and gave them spiky coats. "
            f"Now it gets smooth figures with their shadows ([`figures.py`](08_reconstruction/src/figures.py)), and repaints them in enlarged windows. In new paintings of the same two invented sites it recognises people in **{p(r, 'person')}** and sheep or goats in **{p(r, 'sheep')}** "
            f"({'both passed' if ok['D1'] and ok['D2'] else 'people passed, animals failed again' if ok['D1'] else 'animals passed, people failed' if ok['D2'] else 'both failed'}).")


def FIGROW():
    """The row about small things in the painting, in the table of errors."""
    r = _load(F._R08 / "figures" / "results_2.json")
    return "| Unclear animals, odd small shapes | small objects in the painting | people and animals are drawn smooth and painted again in enlarged windows" + ("" if r else "; the second round of the test is registered") + ". The user can also ask for another version of the painting |"


def _sum(*names):
    d = _load(_R06.joinpath(*names)) or {}
    return d.get("verdict") or d


def _which(q):
    """'passed', or which pass marks failed."""
    bad = [k for k, v in q.items() if not v]
    return _word(True) if not bad else f"**failed** {', '.join(bad)}" + (f"; passed {', '.join(k for k in q if k not in bad)}" if len(bad) < len(q) else "")


def HISTORY():
    """The experiments that led to the final model, in order. Pass marks were written down before each run (criteria.md in every folder)."""
    p, m, g, f1, f2, sp = _sum("period_v1", "verdict.json"), _sum("multi_v1", "results_s0.json"), _sum("groups_v1", "results.json"), _sum("facts_v1", "results_s0.json"), _sum("facts_v2", "results.json"), _sum("facts_sparse", "results.json")
    link = lambda d, t: f"[{t}](06_layout_prior/results/{d}/criteria.md)"      # noqa: E731
    t5, rt = _load(F._R08 / "text_to_plan" / "results_5.json"), _load(F._R08 / "real_text" / "test.json")
    fg, f2nd, fi = _load(F._R08 / "figures" / "results.json"), _load(F._R08 / "figures" / "results_2.json"), _load(F._R08 / "fidelity" / "results_2.json")
    sc = _load(F._R08 / "read_scans" / "before.json")
    pl, co, he = _load(F._R08 / "place" / "pick_facts_v2_s0.json"), _load(F._R08 / "compound" / "split.json"), _get(_load(F._R08 / "hebrew" / "test.json"), "summary")
    n = lambda k: sum(v[k] for v in t5["each"].values())                       # noqa: E731
    lo = _load(F._R08 / "long" / "scores.json")
    k = lambda w: sum(v["once"]["facts"] if w == "n" else v[w]["found"] for v in lo["texts"].values())     # noqa: E731
    wo, op, pa = _load(F._R08 / "match" / "test.json"), _load(F._R08 / "openings" / "results.json"), _load(F._R08 / "painters" / "results.json")
    r8 = lambda d, t: f"[{t}](08_reconstruction/results/{d})"                  # noqa: E731
    return _md([
        (link("period_v1", "Sizes of Byzantine houses in the generator"), "16 houses of Shivta, against a generator without sizes", _band(p["P1"], 3), _word(p["VERDICT"]), "sizes from publications stay in the generator"),
        (link("multi_v1", "One model with a period label"), "same houses, against the Byzantine model", _band(m["M2"], 3), _word(m["VERDICT"]), "trained longer; the label itself changed almost nothing"),
        (link("groups_v1", "Four building groups with a label"), "50 real buildings, right label against no label", _band(g["G1"], 3), _word(g["VERDICT"]), "no period name goes into the network; the period only sets the look"),
        (link("facts_v1", "Facts of the report as a condition"), "16 houses, with facts against without", _band(f1["K1"], 3), _word(f1["VERDICT"]) + ", 0.03 was needed", "each fact has to point at its place"),
        (link("facts_v2", "Every fact points at its place"), "50 buildings, with facts against without", _band(f2["P1"], 3), _word(f2["VERDICT"]), "**round 1** of the final model"),
        (link("facts_sparse", "Facts as sparse as in real reports"), "same buildings, facts thinned like 44 approved reports", _band(sp["R1"], 3), _word(sp["R1"]["ok"]) + ", 0.010 was needed", "the app asks for the outer dimensions"),
        (r8("real_text/criteria.md", "A house from words alone"), "11 houses that Butler described and drew; chance is 0.50", f"rank {rt['summary']['pct']:.2f}", _word(rt["summary"]["pass"]["R1"]) + ", 0.70 was needed", "text without dimensions is labelled “illustration only”"),
        (r8("text_to_plan/criteria_5.md", "Rooms with dimensions are placed first"), "facts in the generated reports of 16 real houses", f"{n(0)} of {n(1)} drawn, 44 before", _word(t5["TS1"]) + f"; wall area **failed** ({t5['wall_ratio']:.2f} of the real one, 1.20 allowed)", "used when the report gives dimensions"),
        (r8("fidelity/criteria_2.md", "Does the painter keep the building?"), "edges of the 3D view found in the painting", f"{100 * fi['keep']:.0f}% kept", _word(fi["FB2"]), "painted in tiles, guided by depth"),
        (r8("figures/criteria.md", "People and animals"), "recognised by an independent detector", f"people {100 * fg['summary']['person']['after']:.0f}%, sheep {100 * fg['summary']['sheep']['after']:.0f}%", "people passed, sheep **failed**", "the painter now gets smooth bodies with a shadow, and every person has a window of their own" if f2nd else "second round registered"),
        *([(r8("figures/criteria_2.md", "People and animals, round 2"), "new paintings of the same two invented sites", f"people {100 * f2nd['summary']['person']['after']:.0f}%, sheep or goats {100 * f2nd['summary']['sheep']['after']:.0f}%, empty ground {100 * max(f2nd['summary'][w]['empty'] or 0 for w in ('person', 'sheep')):.0f}%", _which(f2nd["summary"]["pass"]), "no third round")] if f2nd else []),
        (r8("read_scans/criteria.md", "Walls from scanned plans"), f"{sc['n']} plans of 1913 with solid black walls, against geometry that I checked by eye", f"median F1 {sc['median']:.2f}; {sc['above']} of {sc['n']} above 0.75", _word(all(sc["pass"].values())), "pieces of a section drawn beside the plan were read as walls in 8 plans; they are now filtered out"),
        (r8("place/notes.md", "What the model is told about empty ground"), "42 development buildings, whole chain of the app: “everything between the walls was excavated” against “only what the plan shows”", f"{pl['hull']['first']['all']:.2f} → {pl['both']['first']['all']:.2f}", "a choice on development data, no pass mark", "an empty area on a plan counts as unknown"),
        (r8("compound/criteria.md", "Several buildings on one plan"), "20 invented sites: is each wall given to the right building?", f"{100 * co['test']:.0f}% of the walls", _word(co["test"] >= .9) + ", 90% was needed", "the user can correct the split"),
        *([(r8("hebrew/criteria.md", "Reports in Hebrew"), "12 paragraphs in both languages, translated on this computer", f"{100 * he['kept']:.0f}% of the facts survive the translation", _word(all(he["pass"].values())), "one date turned from CE into BCE; dates and period names are now checked by rules, like numbers and directions")] if he else []),
        *([(r8("long/criteria.md", "Long reports: in parts or at once"), "4 short reports hidden in 20,000 characters of other text", f"{k('once')} of {k('n')} facts at once, {k('parts')} in parts", _word(lo["verdicts"]["L-3"]) + ": parts are not better", "a report is split only when it does not fit the window of the language model")] if lo else []),
        *([(r8("match/criteria.md", "Which room does a sentence describe?"), f"{wo['buildings']} real buildings, sentences written by a language model, without dimensions", f"{100 * wo[wo['pick'] + ': words']['sure']:.0f}% of the answers right, {100 * wo[wo['pick'] + ': words']['found']:.0f}% of the rooms found; by the written side alone {100 * wo['place: words']['sure']:.0f}% and {100 * wo['place: words']['found']:.0f}%", _which(wo["pass"]), "the app numbers the rooms that the report describes")] if wo else []),
        *([(r8("openings/criteria.md", "Doors and windows in the painting"), f"{op['openings']} openings in {op['paintings']} paintings of the app; the judges are a language model that sees images", f"{100 * op['share']['raw']:.0f}% kept by the painter, {100 * op['share']['held']:.0f}% after they are written back", _which(op["pass"]), "they are written back after the painting" if op["stays"] else "the painter is left as it was")] if op else []),
        *([(r8("painters/criteria.md", "A larger painting model, SDXL"), "six views, three judges each; the judges are a language model that sees images", f"Stable Diffusion 1.5 was nicer in {pa['nicer']['sd15']} of {sum(pa['nicer'].values())} answers", _which(pa["pass"]), "Stable Diffusion 1.5 stays")] if pa else []),
    ])


def QA14():
    """The human check of the plan reader on 14 real plans."""
    q = _load(_ROOT / "07_plan_measure" / "results" / "qa_round4.json")["yes_counts"]["round4_v5"]
    return ", ".join(f"{t} {q[k]}" for k, t in (("walls", "walls right"), ("clean", "nothing extra"), ("continuous", "walls continuous"), ("all_four", "all of them"))) + f", of {q['plans']}"


def FACTS_EX(site="house_xix", n=5):
    """What the local language model returned for the example (unedited), shortened to the first n facts."""
    p = _ROOT / "08_reconstruction" / "examples" / site / "facts.json"
    d = json.loads(p.read_text(encoding="utf-8"))["facts"]
    keep = [{k: v for k, v in f.items() if k in ("kind", "quote", "loc", "n", "word", "v", "name") and v not in ("", [])} for f in d]
    return "[" + ",\n ".join(json.dumps(f, ensure_ascii=False) for f in keep[:n]) + (",\n …" if len(keep) > n else "") + "]"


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
        r = subprocess.run([str(_ROOT / ".venv" / "Scripts" / "python.exe"), "-W", "ignore", "-X", "utf8", "-m", "pytest", "tests", "-q", "--collect-only"], cwd=s, capture_output=True, text=True, encoding="utf-8")
        m = re.search(r"(\d+) tests? collected", r.stdout)
        if m:
            d[s.name] = int(m[1])
    _TESTS.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


def README_MISSING():
    return sorted(set(F.MISSING))

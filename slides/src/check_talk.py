"""Is every measured number that the Hebrew script says out loud still the number in the result files?

  python -X utf8 check_talk.py

The deck and the README are built from the result files, but the script (05_presentation/final_talk_he.md) is written by hand.
The landing page (slides/index.html) is too: the number of slides and the size of each file are checked here.
Each line below is a piece of a sentence with places for numbers. Filled with today's results it must appear in the script, word for word.
"""
import re
import sys

import final_parts as P

SCRIPT = P._ROOT / "05_presentation" / "final_talk_he.md"
APP = P._load(P._ROOT / "06_layout_prior" / "results" / "app_v4" / "results_2.json")          # W: only the found walls are known
BOTH = P._load(P._R08 / "straight" / "clean_test.json")                                       # C: the same cleaning for both methods
WHY = P._load(P._ROOT / "06_layout_prior" / "results" / "dig_v3" / "joint" / "dev.json")
PICK = P._load(P._R08 / "place" / "pick_facts_v2_s0.json")
INPUT = P._load(P._R08 / "plan_input" / "results_2.json")                                      # what each input gives
get = P._get


def f1(arm):
    return P._ci(arm, "one" if arm == "llm" else "pick")[0]


def said():
    """(a piece of the script, its numbers)"""
    S, K, G = P._SURE, P._EIGHT["means"], P._SURE["groups"]
    real, worn, two = get(P._REAL, "passed QA/f1"), get(P._WORN, "all/f1"), get(P._TWO, "all/f1")
    yield "הקרבה למבנה האמיתי היא {:.2f} מהטקסט לבד, {:.2f} מהתוכנית לבד ו-{:.2f} משניהם", *(get(INPUT, "summary/" + k) for k in ("text", "plan", "both"))
    yield "גם בחלק שלא נחפר הטקסט עוזר: מ-{:.2f} ל-{:.2f}", *(get(INPUT, "summary/hidden/" + k) for k in ("plan", "both"))
    yield "היא הפסידה: {:.2f} מול {:.2f}", f1("diffusion"), f1("regress")
    yield "כלל של שרטט ({:.2f}), העתקה של תוכנית דומה ({:.2f}), מודל שפה עם שתי דוגמאות ({:.2f})", f1("extend"), f1("nearest"), f1("llm")
    yield "רשת רגילה שאימנתי: {:.2f}", f1("regress")
    yield "דיפוזיה לבדה: {:.2f}", f1("diffusion")
    yield "שתיהן יחד: {:.2f}", f1("joint")
    yield "ב-{:.0f}% מהחדרים הנסתרים לפחות אחת", 100 * K["new"]["rooms_any"]
    yield "הדומות ביותר זה היה {:.0f}%", 100 * K["now"]["rooms_any"]
    yield "({:.2f} לכלל, {:.2f} לרשת הטובה ביותר)", real["extend"], max(v for k, v in real.items() if k not in ("extend", "nearest"))
    yield ("כשהיישום אומר {:.0f}%, הקיר היה שם ב-{:.0f}% מהמקומות. כשהוא אומר {:.0f}%, הקיר היה שם ב-{:.0f}%. בממוצע הוא סוטה ב-{:.0f} נקודות",
           *(100 * v for v in (*G[-1], *G[0], S["gap"])))
    yield "נספרו {} מתוך {} החפירות", S["digs"], S["cases"]
    yield "בתוך בניין אחד הסטייה היא {:.0f} נקודות", 100 * S["each"]
    yield "על {} תוכניות היישום אמר {:.0f}% בממוצע, והקיר היה שם ב-{:.0f}% מהמקומות", P._FIELD["plans"], 100 * P._FIELD["promised"], 100 * P._FIELD["there"]
    yield "הקיר נמצא שם רק ב-{:.0f}% מהמקרים", 100 * P._v("J-5")["right"]
    yield "ההשלמה השתפרה פי {:.1f} מריבוע אקראי", P._NEXT["ratio"]
    yield "הציון ירד מ-{:.2f} ל-{:.2f}", worn["plain_v4_s0_h3"], worn["plain_v5_s0_h4"]
    yield "הרשת מגיעה ל-{:.2f}, והכלל הפשוט ל-{:.2f} לכל היותר", get(P._TUNE, "outline/all/f1/tuned"), max(get(P._TUNE, "all/f1/rule"), get(P._TUNE, "outline/all/f1/rule"))
    yield "הציון על מבני הפיתוח עלה מ-{:.2f} ל-{:.2f}", get(PICK, "hull/first/all"), get(PICK, "both/first/all")
    yield "היישום קיבל {:.2f} והכלל {:.2f}", worn["app"], worn["extend"]
    yield "הוא מגיע ל-{:.2f}, כמו הכלל", two["tuned pair outline"]
    yield "מרעש: {:.2f}.", get(WHY, "start/facts/from noise/shown")
    yield "מהניחוש של הרשת הרגילה: {:.2f}", get(WHY, "start/facts/800/shown")
    yield "מוצאות יותר חדרים, {:.0f}% מול {:.0f}%", *(100 * get(P._D, f"means/{a}/found") for a in ("joint", "regress"))
    yield "{:.2f} לשתיהן בציון, ו-{:.0f}% מול {:.0f}% מהחדרים", get(BOTH, "means/app/cleaned/f1"), *(100 * get(BOTH, f"means/{a}/cleaned/found") for a in ("single", "app"))
    yield "{:.2f} מול {:.2f}, ונמוך עדיף", K["plain"]["ged"], K["new"]["ged"]
    yield "{:.0f} קצוות פתוחים לכל 100 מטר", K["plain"]["ends"]
    yield "שתי הרשתות יחד קיבלו {:.2f} והכלל הפשוט {:.2f}", get(APP, "means/app/pick"), get(APP, "means/extend/pick")
    yield "שהיישום אמר עליהם {:.0f}%, {:.0f}% היו שם", *(100 * v for v in G[-1])
    yield "על זה מדברים בשקף {:.0f}", P.NO("fail")
    yield "אני טוען {} דברים", {3: "שלושה", 4: "ארבעה", 5: "חמישה"}[len(P.claims())]
    yield "המקרה החלש בשקף {:.0f}", P.NO("fail")
    yield "שקף {:.0f} הוא תמונה בלבד", P.NO("front")
    yield "מאלה שבשקף {:.0f}", P.NO("methods")
    yield "{:.0f} שקפים, בערך דקה לכל שקף", P.NO("end")
    yield "אחרי שקף {:.0f} יש", P.NO("end")
    if P._WORDS:
        q = P._WORDS[P._WORDS["pick"] + ": words"]
        yield "על {} מבנים אחרים:** {:.0f}% מהחדרים שהמערכת בחרה היו הנכונים, והיא מצאה {:.0f}% מכל החדרים שתוארו".replace("**", ""), P._WORDS["buildings"], 100 * q["sure"], 100 * q["found"]
    yield "הציור שומר על {:.0f}% מהקווים של המבנה", 100 * get(P._load(P._R08 / "fidelity" / "results_2.json"), "keep")
    if P._FIG2:
        yield "הוא מצא את האנשים ב-{:.0f}% מהתקריבים, ואת הכבשים והעיזים רק ב-{:.0f}%", *P._seen(P._FIG2)
    if w := P._load(P._R08 / "openings" / "results.json"):
        yield "לא נשאר אף אחד מ-{:.0f} הפתחים", P._windows()[0]
        yield "מ-{:.0f} פתחים נשארו {:.0f}%, לעומת {:.0f}% קודם", w["openings"], 100 * w["share"]["held"], 100 * w["share"]["raw"]
    j = P._load(P._R08 / "painters" / "results.json")
    yield "על אותם {} מבטים", len(j["minutes"]["xl"])
    yield "רק במבט אחד, לעומת {} מבטים אצל המודל הקטן" if j["changed_views"]["xl"] == 1 else "במבטים: {}", j["changed_views"]["sd15"]
    yield "ב-{} מ-{} ההשוואות הציור של המודל הקטן נבחר כיפה יותר", j["nicer"]["sd15"], j["votes"]
    yield "הסטייה ירדה מ-{:.0f} נקודות ל-{:.0f} ול-{:.0f}", *(100 * v for v in (P._AGAIN["before"]["gap"], P._AGAIN["after"]["gap"], P._STEP["walls"]["after"]["gap"]))


def page():
    """What the landing page says about each deck, and what is really in the file."""
    html, bad = (P._ROOT / "slides/index.html").read_text(encoding="utf-8"), []
    for name, words in re.findall(r'<a class="deck" href="([^"]+)">.*?<span>(.*?)</span>', html):
        f = P._ROOT / "slides" / name
        if not f.exists():
            print("NOT BUILT YET:", name)
            continue
        size = f"{max(1, round(f.stat().st_size / 1e6))} MB"
        tpl = P._ROOT / "slides/src" / name.replace(".html", ".tpl.html")
        kinds = re.findall(r'<section class="(slide[^"]*)"', tpl.read_text(encoding="utf-8")) if tpl.exists() else []
        extra = sum("extra" in k for k in kinds)
        slides = f"{len(kinds) - extra} slides" + (f" and {extra} backup slides" if extra else "")
        bad += [f"{name}: {t}" for t in ([size] if not kinds else [size, slides]) if t not in words]
    return bad


def main():
    flat = lambda t: re.sub(r"\s+", " ", t.replace("**", ""))          # noqa: E731
    text, n, bad = flat(SCRIPT.read_text(encoding="utf-8")), 0, []
    for piece, *v in said():
        n += 1
        if flat(piece.format(*v)) not in text:
            bad.append(piece.format(*v))
    for q in bad:
        print("NOT IN THE SCRIPT:", q)
    old = page()
    for q in old:
        print("THE LANDING PAGE IS OUT OF DATE:", q)
    parts = [int(n) for n in re.findall(r"^## (\d+)\.", SCRIPT.read_text(encoding="utf-8"), re.M)]
    if parts != list(range(1, P.NO("end") + 1)):
        bad.append("parts")
        print("THE PARTS OF THE SCRIPT ARE NOT THE SLIDES:", parts)
    left = re.findall(r"\[\[.*?\]\]", text)
    print(f"{n - len(bad)} of {n} sentences agree with the results. Places still open: {len(left)} {left}")
    return 1 if bad or old else 0


if __name__ == "__main__":
    sys.exit(main())

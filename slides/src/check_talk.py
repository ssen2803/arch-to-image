"""Is every measured number that the Hebrew script says out loud still the number in the result files?

  python -X utf8 check_talk.py

The deck and the README are built from the result files, but the script (05_presentation/final_talk_he.md) is
written by hand.
The landing page (slides/index.html) is too: the number of slides and the size of each file are checked here.
The script is a private file: without it only the landing page is checked.
Each line below is a piece of a sentence with places for numbers. Filled with today's results it must appear
in the script, word for word.
"""

import re
import sys

import final_parts as P
import readme_parts as R

SCRIPT = P._ROOT / "05_presentation" / "final_talk_he.md"
# W: only the found walls are known
APP = P._load(P._ROOT / "06_layout_prior" / "results" / "app_v4" / "results_2.json")
# C: the same cleaning for both methods
BOTH = P._load(P._R08 / "straight" / "clean_test.json")
WHY = P._load(P._ROOT / "06_layout_prior" / "results" / "dig_v3" / "joint" / "dev.json")
PICK = P._load(P._R08 / "place" / "pick_facts_v2_s0.json")
INPUT = P._load(P._R08 / "plan_input" / "results_2.json")  # what each input gives
BARE = P._load(P._ROOT / "06_layout_prior" / "results" / "dig_v3" / "no_facts.json")  # both tests without facts
get = P._get


def f1(arm):
    return P._ci(arm, "one" if arm == "llm" else "pick")[0]


def said():
    """(a piece of the script, its numbers)"""
    S, K, G = P._SURE, P._EIGHT["means"], P._SURE["groups"]
    real, worn, two = get(P._REAL, "passed QA/f1"), get(P._WORN, "all/f1"), get(P._TWO, "all/f1")
    yield (
        "הקרבה למבנה האמיתי היא {:.2f} בלי שום מידע, {:.2f} מהעובדות לבד, {:.2f} מהתוכנית לבד ו-{:.2f} משתיהן",
        P._load(P._R08 / "plan_input" / "nothing.json")["closeness"],
        *(get(INPUT, "summary/" + k) for k in ("text", "plan", "both")),
    )
    yield (
        "גם בחלק שלא נחפר הן עוזרות: מ-{:.2f} ל-{:.2f}",
        *(get(INPUT, "summary/hidden/" + k) for k in ("plan", "both")),
    )
    yield "היא הפסידה: {:.2f} מול {:.2f}", f1("diffusion"), f1("regress")
    yield (
        "כלל של שרטט ({:.2f}), העתקה של תוכנית דומה ({:.2f}), מודל שפה עם שתי דוגמאות ({:.2f})",
        f1("extend"),
        f1("nearest"),
        f1("llm"),
    )
    yield "רשת רגילה שאימנתי: {:.2f}", f1("regress")
    yield "דיפוזיה לבדה: {:.2f}", f1("diffusion")
    yield "שתיהן יחד: {:.2f}", f1("joint")
    yield (
        "בלי שום עובדה שתי הרשתות יחד מקבלות {:.2f}, הרשת הרגילה לבדה קצת יותר, {:.2f}, והכלל {:.2f}",
        BARE["main"]["joint"]["f1"],
        BARE["main"]["regress"]["f1"],
        BARE["main"]["extend"]["f1"],
    )
    yield (
        "שתי הרשתות יחד קיבלו {:.2f} במקום {:.2f}, והכלל נשאר {:.2f}",
        BARE["main"]["joint"]["f1"],
        BARE["main"]["joint"]["f1_with"],
        BARE["main"]["extend"]["f1"],
    )
    yield "ובלעדיהן הן קיבלו {:.2f}", BARE["app"]["app"]["f1"]
    after = {a: q["cleaned"] for a, q in P._load(P._R08 / "straight" / "clean_bare.json")["means"].items()}
    yield (
        "אפילו קצת טובה יותר, גם אחרי הניקוי: {:.2f} מול {:.2f}. אבל הקירות שלה נסגרים פחות: {:.0f} קצוות פתוחים לכל 100 מטר, מול {:.0f}",
        *(after[a]["f1"] for a in ("single", "app")),
        *(after[a]["ends"] for a in ("single", "app")),
    )
    yield "ב-{:.0f}% מהחדרים הנסתרים לפחות אחת", 100 * K["new"]["rooms_any"]
    yield "ב-{:.0f}% מההצעות יש גוש של קיר, והסף שלי היה 5%", 100 * K["new"]["lumps"]
    yield "של המקרה החציוני מבין {} החפירות שמותר להראות", P._CASE["median"]["n"]
    yield "מבין {} החפירות שמותר להראות, תשע מכל עשר מקבלות ציון גבוה יותר", P._CASE["low"]["n"]
    yield (
        "למעלה חזקה, {:.2f} מול {:.2f} לכלל",
        *(P._CASE["high"]["score"][k] for k in ("joint", "extend")),
    )
    yield "למטה חלשה, {:.2f} מול {:.2f}", *(P._CASE["low"]["score"][k] for k in ("joint", "extend"))
    yield (
        "ושם שתי הרשתות יחד מקבלות {:.2f}, בלי שום עובדה {:.2f}, והכלל {:.2f}",
        get(APP, "means/app/pick"),
        BARE["app"]["app"]["f1"],
        get(APP, "means/extend/pick"),
    )
    yield "הדומות ביותר זה היה {:.0f}%", 100 * K["now"]["rooms_any"]
    yield (
        "({:.2f} לכלל, {:.2f} לרשת הטובה ביותר)",
        real["extend"],
        max(v for k, v in real.items() if k not in ("extend", "nearest")),
    )
    yield (
        "כשהיישום אומר {:.0f}%, הקיר היה שם ב-{:.0f}% מהמקומות. כשהוא אומר {:.0f}%, הקיר היה שם ב-{:.0f}%. על כל הקירות יחד הוא סוטה ב-{:.0f} נקודות, ובחפירות אמיתיות ב-{:.0f}",
        *(100 * v for v in (*G[-1], *G[0], S["gap"], P._FIELD["gap"])),
    )
    yield "נספרו {} מתוך {} החפירות", S["digs"], S["cases"]
    yield "בתוך בניין אחד הסטייה היא {:.0f} נקודות", 100 * S["each"]
    if P._SUREBARE:
        yield (
            "בלי עובדות הסטייה היא {:.0f} נקודות על כל הקירות יחד, ו-{:.0f} בתוך בניין אחד",
            *(100 * P._SUREBARE[k] for k in ("gap", "each")),
        )
    yield (
        "על {} תוכניות היישום אמר {:.0f}% בממוצע, והקיר היה שם ב-{:.0f}% מהמקומות",
        P._FIELD["plans"],
        100 * P._FIELD["promised"],
        100 * P._FIELD["there"],
    )
    yield "הקיר נמצא שם רק ב-{:.0f}% מהמקרים", 100 * P._v("J-5")["right"]
    yield "ההשלמה השתפרה פי {:.1f} מריבוע אקראי", P._NEXT["ratio"]
    yield "הציון ירד מ-{:.2f} ל-{:.2f}", worn["plain_v4_s0_h3"], worn["plain_v5_s0_h4"]
    yield (
        "הרשת מגיעה ל-{:.2f}, והכלל הפשוט ל-{:.2f} לכל היותר",
        get(P._TUNE, "outline/all/f1/tuned"),
        max(get(P._TUNE, "all/f1/rule"), get(P._TUNE, "outline/all/f1/rule")),
    )
    assert get(P._TUNE, "outline/all/F-4/lo") > 0 > get(P._TUNE, "outline/passed QA/F-4/lo"), (
        "the words on 12 and 8 plans"
    )
    yield "על כל {} התוכניות ההפרש ברור", P._TUNE["plans"]
    yield "הציון על מבני הפיתוח עלה מ-{:.2f} ל-{:.2f}", get(PICK, "hull/first/all"), get(PICK, "both/first/all")
    yield (
        "על מבנים שפורסמו הציון הוא {}, כשהרשת הרגילה מנחשת קודם, וכלל פשוט מקבל {}",
        P.V3("means/joint/pick"),
        P.V3("means/extend/pick"),
    )
    yield (
        "על {} תוכניות של חפירות אמיתיות היישום לא ניצח את הכלל: {:.2f} מול {:.2f}",
        P._WORN["all"]["plans"],
        worn["app"],
        worn["extend"],
    )
    yield "על מבנים שפורסמו האחוז סטה ב-{:.0f} נקודות", 100 * S["gap"]
    yield "בחפירות אמיתיות הוא היה גבוה מדי ב-{:.0f} נקודות", 100 * P._FIELD["gap"]
    yield "הוא מגיע ל-{:.2f}, כמו הכלל", two["tuned pair outline"]
    yield "מרעש: {:.2f}.", get(WHY, "start/facts/from noise/shown")
    yield "מהניחוש של הרשת הרגילה: {:.2f}", get(WHY, "start/facts/800/shown")
    yield "מוצאות יותר חדרים, {:.0f}% מול {:.0f}%", *(100 * get(P._D, f"means/{a}/found") for a in ("joint", "regress"))
    yield (
        "{:.2f} לשתיהן בציון, ו-{:.0f}% מול {:.0f}% מהחדרים",
        get(BOTH, "means/app/cleaned/f1"),
        *(100 * get(BOTH, f"means/{a}/cleaned/found") for a in ("single", "app")),
    )
    yield "{:.2f} מול {:.2f}, ונמוך עדיף", K["plain"]["ged"], K["new"]["ged"]
    yield "{:.0f} קצוות פתוחים לכל 100 מטר", K["plain"]["ends"]
    yield "שתי הרשתות יחד קיבלו {:.2f} והכלל הפשוט {:.2f}", get(APP, "means/app/pick"), get(APP, "means/extend/pick")
    yield "שהיישום אמר עליהם {:.0f}%, {:.0f}% היו שם", *(100 * v for v in G[-1])
    yield "על זה מדברים בשקף {:.0f}", P.NO("fail")
    yield "המקרה החלש בשקף {:.0f}", P.NO("fail")
    yield "שקף {:.0f} הוא תמונה בלבד", P.NO("front")
    yield "מאלה שבשקף {:.0f}", P.NO("methods")
    yield "{:.0f} שקפים, בערך דקה לכל שקף", P.NO("end")
    must, whole = minutes(SCRIPT.read_text(encoding="utf-8"))
    yield 'מה שכתוב לפני השורה "אם יש זמן" לוקח כ-{:.0f} דקות, וההדגמה עוד 2', must
    yield "מי שקורא הכול מגיע עם ההדגמה לכ-{:.0f} דקות", whole + 2
    yield "אחרי שקף {:.0f} יש", P.NO("end")
    if P._WORDS:
        q = P._WORDS[P._WORDS["pick"] + ": words"]
        yield (
            "על {} מבנים אחרים:** {:.0f}% מהחדרים שהמערכת בחרה היו הנכונים, והיא מצאה {:.0f}% מכל החדרים שתוארו".replace(
                "**", ""
            ),
            P._WORDS["buildings"],
            100 * q["sure"],
            100 * q["found"],
        )
    q = P._load(P._R08 / "fidelity" / "results_2.json")
    yield "הציון הוא {:.0f}% מהציון של התלת-ממד עצמו", 100 * q["keep"]
    yield (
        "על סצנה אחת, {}, כמה הקווים של המבנה ברורים בציור",
        {4: "מארבעה כיוונים", 6: "משישה כיוונים"}[len(q["views"])],
    )
    yield "על חלונות קטנים מדברים בשקף {:.0f}", P.NO("fail")
    if P._FIG2:
        yield "הוא מצא את האנשים ב-{:.0f}% מהתקריבים, ואת הכבשים והעיזים רק ב-{:.0f}%", *P._seen(P._FIG2)
    if w := P.opened():
        n, kept = P._windows()
        yield "בבית אחד הוא מחק {} מ-{} הפתחים", n - kept, n
        yield (
            "במבחן על {} ציורים נשארו כך {:.0f}% מ-{} הפתחים, לעומת {:.0f}% בלי זה",
            w["paintings"],
            100 * w["share"]["held"],
            w["openings"],
            100 * w["share"]["raw"],
        )
        for kept in P.few():
            yield "בציור אחד נשארו רק {} מתוך {}", *kept
    yield "בטבלה {} ספים של מבחני ההשלמה העיקריים", R.NMARKS()
    j = P._load(P._R08 / "painters" / "results.json")
    yield "על אותם {} מבטים", len(j["minutes"]["xl"])
    yield (
        "רק במבט אחד, לעומת {} מבטים אצל המודל הקטן" if j["changed_views"]["xl"] == 1 else "במבטים: {}",
        j["changed_views"]["sd15"],
    )
    yield "ב-{} מ-{} ההשוואות הציור של המודל הקטן נבחר כיפה יותר", j["nicer"]["sd15"], j["votes"]
    a, b = (P._load(P._R08 / "approved" / f"{n}.json") for n in ("summary_1", "summary"))
    if a and b:
        by = b["rooms_linked"] - b["rooms_by_number"]
        yield (
            'הרצתי את היישום על {} תוכניות מ-12 דו"חות שאושרו לפרויקט, בלי לתקן כלום ביד. בריצה הראשונה נבנו {} מהן',
            b["plans"],
            a["built"],
        )
        yield "ואחרי התיקון נבנות {}", b["built"]
        yield 'על {} תוכניות מ-12 דו"חות, בלי לתקן כלום ביד, ו-{} מהן נבנות', b["plans"], b["built"]
        yield "{} מקומות חוברו לפי מספר, ורק חדר {} זוהה לפי תיאור", b["places_joined"], {1: "אחד"}[by]
        yield (
            "רק חדר {} מ-{} זוהה כך. שם עובדים המספרים: {} מקומות",
            {1: "אחד"}[by],
            b["rooms_described"],
            b["places_joined"],
        )
    if n := P._load(P._R08 / "loci" / "test.json"):
        yield (
            "על {} תוכניות מלאכותיות {:.0f}% מ-{} החיבורים היו נכונים",
            n["plans"],
            100 * n["right"]["share"],
            n["right"]["of"],
        )
    if n := P._load(P._R08 / "loci" / "along_2.json"):
        q = n["straight"]["once"]["right"]
        yield "ו-{:.0f}% מ-{} כשהמספרים עוקבים, כמו בחפירה אמיתית", 100 * q["share"], q["of"]
    if q := P._load(P._R08 / "loci" / "apart_real.json"):
        own, far = q["own"], q["other"]
        here, there = 100 * own["of_report_on_plan"], 100 * own["of_plan_in_report"]
        yield (
            'ב-{} תוכניות אמיתיות רק {:.0f}% בממוצע מהמספרים שבדו"ח כתובים גם על התוכנית שלו',
            own["asked"],
            here,
        )
        yield "רק {:.0f}% בממוצע כתובים גם על התוכנית שלו. מה שכן מצאתי", here
        yield (
            '{:.0f}% מהמספרים שבדו"ח כתובים גם על התוכנית שלו, ו-{:.0f}% ממה שעל התוכנית מוזכר בדו"ח. מול דו"ח של חפירה אחרת זה {:.0f}%',
            here,
            there,
            100 * far["of_report_on_plan"],
        )
    if q := P._load(P._R08 / "loci" / "near.json"):
        assert q["criteria"]["Y-1"] and q["criteria"]["Y-2"], "the distances did not pass"
        yield (
            "ב-{} תוכניות, המרחק בין שני מספרים של אותו משפט הוא בממוצע {:.2f} מהמרחק בין מספרים אחרים",
            q["plans"],
            q["ratio"],
        )
        yield (
            "המרחק ביניהם הוא {:.2f} מהמרחק בין מספרים אחרים, ובערבוב מקרי זה קורה ב-{:.1f}% מהמקרים",
            q["ratio"],
            100 * q["ratio_chance"],
        )
    if q := P._load(P._R08 / "loci" / "slips_real.json"):
        t = P._load(P._R08 / "loci" / "apart_2.json")
        assert all(t["criteria"].values()), "the second rule did not pass"
        yield (
            "במספור של {} תוכניות אמיתיות הוא היה מראה את המספר הנכון ב-{:.0f}% מהטעויות האפשריות",
            q["plans"],
            100 * q["found"],
        )
    q = P._load(P._ROOT / "07_plan_measure" / "results" / "compare_summary.json")["summary"]
    yield "{:.0f}% מהמקומות שהמודל מצא בטקסט כתובים על התוכנית", 100 * q["loci_precision"][0]
    c = P._load(P._R08 / "info_curve" / "results.json")
    yield "בדקתי על {} בתים אמיתיים, בלי תוכנית", c["all"]["n"]
    yield (
        "הקרבה לבית האמיתי היא {:.2f}. עם עוד שלושה חללים (חצר או חדרים), שלכל אחד ידועים המידות והצד שלו בבית, היא {:.2f}. יותר משלושה לא עזרו",
        c["size"]["own"],
        c["3"]["own"],
    )
    assert max(c["5"]["own"], c["all"]["own"]) <= c["3"]["own"], "more than three rooms do help now"
    yield (
        "הסטייה ירדה מ-{:.0f} נקודות ל-{:.0f} ול-{:.0f}",
        *(100 * v for v in (P._AGAIN["before"]["gap"], P._AGAIN["after"]["gap"], P._STEP["walls"]["after"]["gap"])),
    )
    if q := P._load(P._ROOT / "06_layout_prior/results/dig_v3/second_seed.json"):
        yield (
            "הרשת הרגילה קיבלה {:.2f} ו-{:.2f}, הדיפוזיה {:.2f} ו-{:.2f}, ושתיהן יחד {:.2f} ו-{:.2f}",
            *(v for a in ("regress", "diffusion", "joint") for v in q["f1"][a]),
        )
        yield "ואף ציון של שקף {} לא זז ביותר מ-{:.2f}", P.NO("methods"), max(abs(v) for v in q["move"].values())
    if P._OWN and P.own():
        yield "אחרי כיול נפרד, בלי אף עובדה, הסטייה היא {:.0f} נקודות", 100 * P.own()["gap"]
        yield (
            "הכיול הנפרד הוריד שם את הסטייה מ-{:.0f} נקודות ל-{:.0f}",
            100 * P._FIRST["gap"],
            100 * P._FIELD["gap"],
        )
    elif P._OWN:
        yield "ניסיתי כיול נפרד בלי עובדות, והסטייה ירדה רק ל-{:.0f} נקודות", 100 * P._OWN["test"]["after"]["gap"]
    a, b = (100 * get(q, k) for q, k in ((P._AGAIN, "checked/after/gap"), (P._STEP, "walls/checked/after/gap")))
    assert round(a) == round(b), "the two corrections differ on the checked plans"
    yield "היא נשארה {:.0f} נקודות בשני התיקונים, והסף שלי היה 10", a


def minutes(t):
    """(what has to be said, everything) in minutes, at 120 words a minute, without the live demonstration."""
    parts = re.findall(r"^## \d+\. .+?\n(.*?)(?=^## )", t, re.M | re.S)
    must = [p.split("*אם יש זמן:*")[0] for p in parts]
    return [len(re.findall(r"[\w'\"%.]+", " ".join(q))) / 120 for q in (must, parts)]


def page():
    """What the landing page says about each deck, and what is really in the file."""
    html, bad = (P._ROOT / "slides/index.html").read_text(encoding="utf-8"), []
    for name, words in re.findall(r'<a class="deck" href="([^"]+)">.*?<span>(.*?)</span>', html):
        f = P._ROOT / "slides" / name
        if not f.exists():
            print("NOT BUILT YET:", name)
            continue
        size = f"{max(1, round(f.stat().st_size / 1e6))} MB"
        text = f.read_text(encoding="utf-8") if f.suffix == ".html" else ""
        kinds = re.findall(r'<section class="(slide[^"]*)"', text)
        extra = sum("extra" in k for k in kinds)
        slides = f"{len(kinds) - extra} slides" + (f" and {extra} backup slides" if extra else "")
        bad += [f"{name}: {t}" for t in ([size] if not kinds else [size, slides]) if t not in words]
    return bad


def main():
    if not SCRIPT.exists():
        old = page()
        print("\n".join(["The script is not here, so only the landing page was checked.", *old]))
        return 1 if old else 0
    flat = lambda t: re.sub(r"\s+", " ", t.replace("**", ""))  # noqa: E731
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

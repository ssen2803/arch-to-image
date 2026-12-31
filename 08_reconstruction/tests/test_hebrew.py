import json, sys
from pathlib import Path
import pytest

R = Path(__file__).parents[1]
sys.path[:0] = [str(R / "src")]
import hebrew as h

HE = "בחפירה בהר הנגב נחשפו שרידי בית מהתקופה הביזנטית (נ\"צ 171150/633350). רק הצד הצפוני של המבנה נחפר; הצד הדרומי לא נחשף. זוהו חמישה חדרים. החדר הצפון-מזרחי (L244; 5.0 × 4.0 מ') נכנסו אליו ממערב. לא נמצא בור מים."
EN = [
    "Remains of a dwelling from the Byzantine period were exposed in the Negev Highlands (map ref. 171150/633350).",
    "Only the northern side of the building was excavated; the southern side was not exposed.",
    "Five rooms were identified.",
    "The northeastern room (L244; 5.0 × 4.0 m) was entered from the west.",
    "No cistern was found.",
]


def model(answers, seen=None):
    """במקום מודל השפה: מחזיר תרגום לכל משפט לפי הסדר. answers: {משפט: [תשובות לפי הניסיון]}."""
    n = {}

    def chat(m, M, schema, *a):
        S = [l.split(". ", 1)[1] for l in M[1]["content"].split("\n\nA previous")[0].split("\n")]
        o = []
        seen is not None and seen.append(M[1]["content"])
        for s in S:
            i = n[s] = n.get(s, -1) + 1
            q = answers[s]
            o.append(q[min(i, len(q) - 1)])
        return dict(message=dict(content=json.dumps(dict(translations=o))))

    return chat


def test_sentences_are_split_without_breaking_numbers_or_coordinates():
    U = h.units(HE + "\nפסקה שנייה. (ראו איור 3.)")
    assert (
        len(U) == 7
        and U[0].endswith("633350).")
        and "5.0 × 4.0" in U[3]
        and U[5:] == ["פסקה שנייה.", "(ראו איור 3.)"]
        and h.hebrew(HE)
        and not h.hebrew(" ".join(EN))
        and not h.hebrew("")
    )


@pytest.mark.parametrize(
    "he,en,ok",
    [(a, b, True) for a, b in zip(h.units(HE), EN)]
    + [
        ("זוהו חמישה חדרים.", "Six rooms were identified.", False),
        ("זוהו 5 חדרים.", "Five rooms were identified.", True),
        ("זוהו שלושה עשר חדרים.", "Thirteen rooms were identified.", True),
        ("זוהו שלושה עשר חדרים.", "Three rooms were identified.", False),
        ("חדר בגודל 5 על 4 מ'.", "A room of 5 × 4.5 m.", False),
        ("חדר בגודל 5 על 4 מ'.", "A room of 5 × 4 m.", True),
        ("עובי הקיר 60 ס״מ.", "The wall is 60 m thick.", False),
        ("עובי הקיר 60 ס״מ.", "The wall is 60 cm thick.", True),
        ("חדר ממזרח לחצר.", "A room west of the courtyard.", False),
        ("חדר ליד החצר.", "A room north of the courtyard.", False),
        ("לפחות שני חדרים במזרח.", "At least two rooms in the east.", True),
        ("פתח משני צדי הקיר.", "An opening on both sides of the wall.", True),
        ("לא נמצא בור מים.", "A cistern was found.", False),
        ("חלקו לא נחפר.", "Part of it remained unexcavated.", True),
        ('המבנה מתוארך למאה ה-6 לסה"נ.', "The building is dated to the sixth century CE.", True),
        ("החפירה ליד באר שבע.", "The excavation near Be'er Sheva.", True),
        ('גודל האתר 1,200 מ"ר.', "The site covers 1200 sq m.", True),
        ("המבנה נחפר.", "המבנה נחפר.", False),
        ("המבנה נחפר.", "", False),
        (
            'שלב זה מתוארך למאה השביעית לסה"נ, לתקופה האומיית.',
            "This stage is dated to the seventh century BCE, to the Umayyad period.",
            False,
        ),
        (
            "שלב זה מתוארך למאה השביעית לסה״נ, לתקופה האומיית.",
            "This stage is dated to the seventh century CE, to the Umayyad period.",
            True,
        ),
        ('המבנה הוקם במאה ה-2 לפנה"ס.', "The building was built in the 2nd century CE.", False),
        ('המבנה הוקם במאה ה-2 לפנה"ס.', "The building was built in the 2nd century B.C.E.", True),
        ("המבנה הוקם במאה ה-2 לפני הספירה.", "The building was built in the 2nd century BC.", True),
        ("המבנה הוקם במאה ה-3 לספירה.", "The building was built in the 3rd century A.D.", True),
        ("המבנה הוקם במאה ה-3 לספירה.", "The building was built in the 3rd century.", False),
        ("המבנה הוקם במאה ה-6.", "The building was built in the 6th century CE.", True),
        ("המבנה הוקם במאה ה-6.", "The building was built in the 6th century BCE.", False),
        ('מן המאה ה-1 לפנה"ס עד המאה ה-1 לסה"נ.', "From the 1st century BCE to the 1st century CE.", True),
        ('מן המאה ה-1 לפנה"ס עד המאה ה-1 לסה"נ.', "From the 1st century BCE to the 1st century BCE.", False),
        ("בית מן התקופה הרומית המאוחרת.", "A house of the Late Roman period.", True),
        ("בית מן התקופה הרומית המאוחרת.", "A house of the Byzantine period.", False),
        ("בית מן התקופה הביזנטית.", "A house of an early period.", False),
        ("נמצא מסמר ברזל.", "An iron nail was found.", True),
        ("בית מן התקופה העות'מאנית.", "A house of the Ottoman period.", True),
        ("מבנה ממלוכי מעל בית מוסלמי קדום.", "A Mamluk building above an Early Islamic house.", True),
        ("החפירה בנבטים.", "The excavation at Nevatim.", True),
        ("כלי של הנבטים.", "A vessel of the Nabataeans.", True),
        ("הארמון בהרודיון.", "The palace at Herodium.", True),
        ("חרוז טורקיז.", "A turquoise bead.", True),
        ("שכבה מן הברונזה הקדומה.", "A layer of the Early Bronze Age.", True),
        ("שכבה מן הברונזה הקדומה.", "A layer of the Iron Age.", False),
        ("מטבע פאטימי.", "A Fatimid coin.", True),
        ("הגנים הלאומיים בנגב.", "The national parks in the Negev.", True),
        ("מבנה אומיי.", "An Umayyad building.", True),
        ("מבנה אומיי.", "A Mamluk building.", False),
        ("שושלת בית אומיה.", "The Umayyad dynasty.", True),
        ("בימי האומיים.", "In the days of the Umayyads.", True),
    ],
)
def test_a_changed_number_direction_unit_or_negation_is_caught(he, en, ok):
    assert (h.wrong(he, en) == "") == ok, h.wrong(he, en)


def test_a_wrong_translation_gets_one_more_try_and_then_stays_out():
    U = h.units(HE)
    A = {u: [e] for u, e in zip(U, EN)}
    A[U[2]] = ["Six rooms were identified.", EN[2]]
    A[U[3]] = ["The southeastern room (L244; 5.0 × 4.0 m) was entered from the west."]
    seen = []
    q = h.translate(HE, model(A, seen))
    assert (
        [k[0] for k in q] == U
        and [k[2] for k in q] == [True, True, True, False, True]
        and q[2][1] == EN[2]
        and len(seen) == 3
        and "number words are missing: 5" in seen[1]
        and "directions" in seen[2]
    )


def test_an_answer_of_the_wrong_length_is_asked_again_in_halves():
    U = h.units(HE)
    A = {u: [e] for u, e in zip(U, EN)}
    good = model(A)

    def chat(m, M, schema, *a):
        k = schema["properties"]["translations"]["minItems"]
        return dict(message=dict(content='{"translations": ["one"')) if k > 3 else good(m, M, schema)

    assert [k[1] for k in h.translate(HE, chat)] == EN


def test_the_translation_is_kept_and_a_changed_report_is_translated_again(tmp_path):
    p = tmp_path / "report_1.txt"
    p.write_text(HE, encoding="utf-8")
    A = {u: [e] for u, e in zip(h.units(HE), EN)}
    assert h.text_of(p, tmp_path, 1) == HE and h.parts(p, tmp_path, 1) is None
    assert h.ready(p, tmp_path, 1, model(A)) == " ".join(EN) == h.text_of(p, tmp_path, 1) and h.ready(
        p, tmp_path, 1, lambda *a: pytest.fail("תורגם שוב")
    ) == " ".join(EN)
    assert h.origin("The northeastern room (L244; 5.0 × 4.0 m)", h.parts(p, tmp_path, 1)) == h.units(HE)[
        3
    ] and h.origin("nothing like this", h.parts(p, tmp_path, 1)) == "" == h.origin("x", None)
    p.write_text("זוהו חמישה חדרים.", encoding="utf-8")
    assert h.parts(p, tmp_path, 1) is None and h.ready(p, tmp_path, 1, model(A)) == EN[2]
    p.write_text("Five rooms.", encoding="utf-8")
    assert h.ready(p, tmp_path, 1, lambda *a: pytest.fail("אנגלית לא מתורגמת")) == "Five rooms."


def test_the_translation_reads_like_an_english_report():
    """כל החוקים שקוראים דו"ח באנגלית עובדים על התרגום: מתקנים, מיקום וכיוון."""
    import report as rp, terrain

    t = " ".join(EN)
    assert (
        terrain.locate(t)[2].endswith("171150/633350")
        and rp.direction(rp.norm(EN[3])) == "NE"
        and not any(f["name"] == "cistern" for f in rp.missed(t, [], 1))
    )


def test_centimetres_become_metres():
    """עובי קיר בס"מ הוא חלק ממטר, בין שהמודל המיר ובין שלא. מספר שאינו בציטוט עדיין נזרק, וספירה לא מומרת."""
    import report as rp

    t = "The walls were 90 cm thick. A niche of 90 × 60 cm. A room of 4 × 3 m. The 60 rooms were small."
    blank = dict(
        building=dict(length_m=None, width_m=None, extent="", quote=""),
        room_count=dict(value=None, quote=""),
        courts=[],
        rooms=[],
        columns=dict(count=None, quote=""),
        apse=dict(diameter_m=None, quote=""),
        features=[],
        periods=[],
        wall_width=dict(value_m=None, quote=""),
    )
    f = lambda v: rp.verified(dict(blank, wall_width=dict(value_m=v, quote="The walls were 90 cm thick")), t, 1)
    assert (
        f(0.9)[0][0]["v"] == [0.9] == f(90)[0][0]["v"]
        and f(9)[0] == []
        and f(9)[1] == 1
        and rp.centimetres("a niche of 90 × 60 cm, 4 m") == [90, 60]
    )
    assert rp.verified(dict(blank, room_count=dict(value=60, quote="The 60 rooms")), t, 1)[0][0]["v"] == [
        60
    ] and rp.verified(dict(blank, rooms=[dict(quote="A room of 4 × 3 m", length_m=4, width_m=3, location="")]), t, 1)[
        0
    ][0]["v"] == [4, 3]


def test_the_cases_of_the_translation_test_are_consistent():
    """הפסקה בעברית ובאנגלית בכל מקרה אומרות אותו דבר לפי אותה בדיקה שהתרגום עובר, והשופט מזהה עובדה נכונה,
    חסרה ושגויה."""
    import hebrew_test as t

    C = json.loads((R / "results/hebrew/cases.json").read_text(encoding="utf-8"))
    A = C["dev"] + C["test"] + C["after"]
    assert len({c["id"] for c in A}) == 22
    for c in A:
        a, b = h.units(c["he"]), h.units(c["en"]) if h.hebrew(c["en"]) else __import__("report").sentences(c["en"])
        assert len(a) == len(b), c["id"]
        assert [h.wrong(x, y) for x, y in zip(a, b)] == [""] * len(a), (c["id"], [h.wrong(x, y) for x, y in zip(a, b)])
    f = lambda **k: dict(dict(kind="room", v=[], loc="", name=""), **k)
    c = A[2]
    assert (
        t.judge(c, [f(v=[4.5, 3.2], loc="NW"), f(kind="feature", name="mosaic")]) == ([True, True], [])
        and t.judge(c, [f(v=[4.5, 3.0], loc="NW")]) == ([False, False], ["room  [4.5, 3.0]"])
        and t.judge(A[3], [f(kind="feature", name="upper_story")])[1]
    )

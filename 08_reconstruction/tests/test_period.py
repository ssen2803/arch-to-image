import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import period as p

U = lambda *n: [dict(kind="period", name=x) for x in n]


def test_never_assumes_byzantine():
    k, s, w = p.choose([])
    assert k is None and s["period"] == "ancient" and not s["buildings"]
    assert (
        p.choose(U("Persian"))[0] is None
        and p.choose(U("Chalcolithic"))[0] is None
        and "אין גיליון" in p.choose(U("Persian"))[2]
    )


def test_declared_period_and_conflict():
    assert (
        p.choose(U("Early Roman period"))[0] == "early_roman_galilee"
        and p.choose(U("Late Roman"), near=p.place("Meiron, in the Galilee."))[0] == "late_roman_galilee"
        and p.choose(U("Roman period"), near=p.place("A gate in Jerusalem."))[0] == "late_roman_jerusalem"
        and p.choose(U("Iron Age II"))[0] == "iron_age_judah"
        and p.choose(U("Crusader"))[0] == "crusader_jerusalem"
    )
    assert (
        p.choose(U("Late Hellenistic period"))[0] == p.choose(U("Hasmonean"))[0] == "hellenistic_judea"
        and p.choose(U("Late Ottoman"))[0] == "ottoman_hills"
        and p.choose(U("Hellenistic", "Early Roman"))[0] is None
    )
    # בית רומי בלי מקום: לא ידוע אם הגליל או ירושלים
    assert p.choose(U("Roman period"))[0] is None and "אזורים" in p.choose(U("Roman period"))[2]
    assert set(p.declared(U("Early Roman and Late Roman"))[0]) == {
        "early_roman_galilee",
        "late_roman_galilee",
        "late_roman_jerusalem",
    }  # שם קצר שיושב בתוך שם ארוך לא נספר פעמיים
    assert (
        p.choose(U("Byzantine", "Mamluk"))[0] is None
        and p.choose(U("Byzantine", "Mamluk"), "mamluk_village")[0] == "mamluk_village"
    )


def test_one_period_in_two_regions_asks_or_reads_the_place():
    q = U("Byzantine period (sixth century CE)")
    k, _, w = p.choose(q)
    assert k is None and "אזורים" in w
    assert (
        p.choose(q, near=p.place("A house at Umm el-Jimal, in the southern Hauran."))[0] == "byzantine_hauran"
        and p.choose(q, near=p.place("A farm in the Negev Highlands."))[0] == "byzantine_negev"
        and p.choose(q, near=p.place("A village in the Upper Galilee."))[0] == "byzantine_galilee"
        and p.choose(q, near=p.place("A farm near Beth Shemesh, in the Judean Shephelah."))[0] == "byzantine_judea"
    )
    assert (
        p.place("A farm.") == []
        and p.choose(U("Byzantine", "Mamluk"), near=["byzantine_negev"])[0] is None
        and p.choose([], near=["byzantine_negev"])[0] is None
    )  # שם של מקום לא קובע תקופה


def test_a_century_counts_only_when_it_fits_one_period():
    Y = {
        "twelfth century CE": (1101, 1200),
        "the early 12th century AD": (1101, 1200),
        "first half of the twelfth century CE": (1101, 1200),
        "sixth–seventh centuries CE": (501, 700),
        "sixth to the eighth centuries CE": (501, 800),
        "eighth century BCE": (-800, -701),
        "twelfth century": None,
        "first century BCE to first century CE": None,
        "1149 CE": None,
    }
    assert {t: p.years(t) for t in Y} == Y
    k = lambda *n, near=(): p.choose(U(*n), near=near)
    assert (
        k("twelfth century CE")[0] == "crusader_jerusalem"
        and "רק מאה" in k("twelfth century CE")[2]
        and k("eighth century BCE")[0] == "iron_age_judah"
        and k("fifth century CE", near=["byzantine_judea"])[0] == "byzantine_judea"
    )
    for t in (
        "twelfth century",
        "second century CE",
        "fourth century CE",
        "seventh century CE",
        "eleventh century CE",
        "thirteenth century CE",
    ):
        assert k(t)[0] is None, t  # בלי לספירה או לפניה, או על הגבול בין שתי תקופות
    assert (
        k("fifth century CE")[0] is None
        and k("Persian", "twelfth century CE")[0] is None
        and k("second century BCE")[0] == "hellenistic_judea"
        and k("nineteenth century CE")[0] == k("18th century CE")[0] == "ottoman_hills"
        and k("first century BCE")[0] is None
        and k("sixteenth century CE")[0] is None
        and k("Byzantine", "twelfth century CE", near=["byzantine_judea"])[0] == "byzantine_judea"
    )  # שם של תקופה גובר על מאה


def test_every_claim_has_a_source_or_is_assumed():
    assert p.sheets()["byzantine_hauran"]["arched"]["source"]
    for k, s in p.sheets().items():
        for q in s["buildings"] + s["people"] + s["plants"] + s["animals"]:
            assert q["source"] or q["grade"] == "assumed", (k, q["what"])


def test_the_wall_material_in_the_report_beats_the_sheet():
    M = lambda n: [dict(kind="material", name=n)]
    S = p.sheets()
    g = S["byzantine_galilee"]
    t = p.told(g, M("basalt"))
    assert (
        p.told(g, []) is g
        and p.told(g, M("limestone")) is g
        and t["stone_word"] == "basalt"
        and t["colors"]["RUBBLE"] == t["stone"]
        and t["buildings"][0]["grade"] == "documented"
        and not any("limestone" in q["prompt"] for q in t["buildings"])
        and g["stone_word"] == "limestone"
    )
    h = S["byzantine_hauran"]
    assert p.told(h, M("basalt")) is h and p.told(h, M("limestone"))["stone"] == h["stone"]  # בקיר מטויח האבן לא נראית
    m = p.told(S["byzantine_negev"], M("mudbrick"))
    assert (
        m["colors"]["RUBBLE"] == S["byzantine_negev"]["stone"]
        and m["rough"] < 1
        and p.told(p.NEUTRAL, M("mudbrick"))["stone_word"] == "mudbrick"
    )

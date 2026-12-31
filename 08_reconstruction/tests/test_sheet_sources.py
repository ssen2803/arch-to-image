"""גיליונות התקופה: לכל טענה יש מקור או שכתוב שהיא השערה, והקובץ שאנשים קוראים מעודכן."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import sheet_sources as S


def test_a_statement_that_says_documented_has_a_source():
    for name, d in S.sheets().items():
        assert S.lines(d), name
        for part, q in S.lines(d):
            assert q["grade"] in S.GRADES and (q.get("source") or q["grade"] == "assumed"), (name, part, q["what"])


def test_no_graded_statement_is_left_out():
    def graded(x):
        return (
            sum(map(graded, x.values()), "grade" in x)
            if isinstance(x, dict)
            else sum(map(graded, x))
            if isinstance(x, list)
            else 0
        )

    assert {n: graded(d) for n, d in S.sheets().items()} == {n: len(S.lines(d)) for n, d in S.sheets().items()}


def test_the_file_for_people_is_up_to_date():
    assert (S.SHEETS / "README.md").read_text(encoding="utf-8") == S.text(), "python src/sheet_sources.py"


def test_addresses_become_links_without_the_punctuation_that_follows_them():
    assert (
        S.linked("Posen, https://www.posenlibrary.com/node/10806; עוד")
        == "Posen, [posenlibrary.com](https://www.posenlibrary.com/node/10806); עוד"
    )
    assert (
        S.linked("doi:10.15184/aqy.2023.62 (טוניקה)")
        == "[doi:10.15184/aqy.2023.62](https://doi.org/10.15184/aqy.2023.62) (טוניקה)"
    )
    assert S.linked("ספר בלי כתובת, עמ' 49") == "ספר בלי כתובת, עמ' 49"

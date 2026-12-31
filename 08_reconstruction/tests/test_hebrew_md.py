"""טבלאות בעברית במסמכים: הטבלה מימין לשמאל, והמספרים נשארים בסדר שלהם."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))
import hebrew_md as R

TABLE = "לפני\n\n| שיטה | פער |\n|---|---|\n| הכלל | −.029 [−.039, −.020] |\n\nאחרי\n"


def test_a_hebrew_table_is_wrapped_once():
    text, n = R.fix(TABLE)
    assert n == 1 and text.count(R.OPEN) == text.count(R.CLOSE) == 1
    assert R.fix(text) == (text, 0)


def test_only_the_direction_changes():
    text, _ = R.fix(TABLE.replace("\n", "\r\n"))
    lines = [q for q in text.replace(R.LTR, "").split("\r\n") if q and q not in (R.OPEN, R.CLOSE)]
    assert lines == [q for q in TABLE.split("\n") if q]


def test_english_tables_and_code_stay_as_they_are():
    for t in ("| Method | F1 |\n|---|---|\n| rule | −.029 |\n", "```\n| א | ב |\n|---|---|\n| ג | −3 |\n```\n"):
        assert R.fix(t) == (t, 0)


def test_numbers_that_would_be_reversed_get_marks_on_both_sides():
    m = R.LTR
    for q in ("−0.029", "[−.039, −.020]", ".596/.640/48%", "1536×1024", "≤ 0.03", ".528"):
        assert R.cell(f" {q} ") == f" {m}{q}{m} ", q
    for q in (" 0.83 ", " מ-0.95 ל-0.5 ", " 29.12.2026 ", " A-1 ", " `x −1` ", " [בדיקה](../a-1.md) ", ""):
        assert R.cell(q) == q


def test_a_pipe_inside_a_formula_does_not_split_the_cell():
    text, _ = R.fix("| מדד | נוסחה |\n|---|---|\n| שיעור ההזיות | \\|H\\| / 3 |\n")
    assert f"| {R.LTR}\\|H\\| / 3{R.LTR} |" in text


def test_a_paragraph_or_a_list_that_starts_in_english_is_marked():
    fixed = lambda t: R.fix(t)[0].replace(R.RTL, "*")  # noqa: E731
    assert fixed("IoU מחושב לפי הסרגל\nושורה שנייה\n") == "*IoU מחושב לפי הסרגל\nושורה שנייה\n"
    assert fixed("### `a.py`: קורא תוכנית\n") == "### *`a.py`: קורא תוכנית\n"
    assert fixed("- `a`: ראשון ברשימה\n- `b`: שני ברשימה\n") == "- *`a`: ראשון ברשימה\n- `b`: שני ברשימה\n"
    assert fixed("- אחד\n\n- `b`: אחרי שורה ריקה\n") == "- אחד\n\n- *`b`: אחרי שורה ריקה\n"
    for t in ("שלום `a.py`\n", "An English line with מילה\n", "```\na = 3  # הערה ארוכה בעברית\n```\n", "\n"):
        assert R.fix(t) == (t, 0)

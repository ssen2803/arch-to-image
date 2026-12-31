import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from period_gate import label


@pytest.mark.parametrize(
    "period,text,want",
    [
        ("unknown", "קיר אבן ובור אשפה", 0),
        ("", "", 0),
        (None, "wall", 0),
        ("Byzantine", "מבנה מהתקופה הביזנטית", 2),
        ("Byzantine", "a Byzantine house", 2),
        ("Byzantine", "מבנה מגורים עם חצר", 0),  # המחלץ המציא
        ("Late Roman-Byzantine", "Late Roman-Byzantine building", 0),
        ("Iron Age II; Persian", "Iron Age II", 0),
        ("Mamluk", "בית ממלוכי", 0),
        ("Roman", "בית מהתקופה הרומית", 1),
        ("Umayyad", "בית מהתקופה האומיית", 3),
        ("Early Islamic", "התקופה האסלאמית הקדומה", 3),
        ("Early Islamic", "התקופה המוסלמית הקדומה", 3),
        ("Abbasid", "an Abbasid house", 3),
        ("Romanesque", "Romanesque church", 0),
    ],
)
def test_label(period, text, want):
    assert label(period, text)[0] == want

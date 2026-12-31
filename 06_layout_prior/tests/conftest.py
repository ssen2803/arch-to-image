"""במאגר הציבורי אין סריקות של ספרים (data/external) ואין משקלים (runs). בעותק כזה, בדיקה שצריכה אותם מדלגת
ולא נכשלת."""

from pathlib import Path
import pytest

CLEAN = not (Path(__file__).resolve().parents[2] / "data/external").exists()


def outcome(e):
    if CLEAN and {"external", "runs"} & set(Path(str(e.filename or "")).parts):
        pytest.skip("קובץ מקומי שלא מתפרסם: " + Path(e.filename).name)
    raise e


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except FileNotFoundError as e:
        outcome(e)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except FileNotFoundError as e:
        outcome(e)

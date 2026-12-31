"""מה כל קובץ קוד עושה: src/README.md לכל שלב, מהשורה הראשונה של כל קובץ.

python -X utf8 tools/index_code.py          כותב את הקבצים
python -X utf8 tools/index_code.py --check   רק בודק שהם מעודכנים (קוד יציאה 1 אם לא)
"""

import ast
import re
import sys
from pathlib import Path

from hebrew_md import fix

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("06_layout_prior", "07_plan_measure", "08_reconstruction")
# מה שהמשתמש מפעיל. כל מה שהם מייבאים הוא המערכת
START = ("server", "run_folder", "paint_period", "export", "quarter")


def names(tree):
    """שמות המודולים שהקובץ מייבא, גם בתוך פונקציה, ושמות הקבצים שהוא מריץ בתהליך נפרד."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            out |= {(node.module or "").split(".")[0]} | {a.name for a in node.names}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            out |= set(re.findall(r"\b(\w+)\.py$", node.value))
    return out


def modules():
    """{שם: (שלב, נתיב, עץ)}. שם שמופיע בשני שלבים נשמר עם השלב שלו."""
    out = {}
    for stage in STAGES:
        for folder in ("src", "app"):
            for f in sorted((ROOT / stage / folder).glob("*.py")):
                out[stage, f.stem] = (f, ast.parse(f.read_text(encoding="utf-8")))
    return out


def system(files):
    """הקבצים שהיישום מריץ, ישירות או דרך קובץ אחר."""
    seen, todo = set(), [k for k in files if k[1] in START and k[0] == STAGES[-1]]
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        for n in names(files[key][1]):
            same = (key[0], n)
            todo += [same] if same in files else [k for k in files if k[1] == n]
    return seen


WIDTH = 107  # שורת תיעוד נשברת ב-110 תווים, כולל שלושת הגרשיים שלפניה


def first(text):
    """השורה הראשונה של התיעוד. שורה שנשברה רק כי נגמר בה המקום ממשיכה בשורה הבאה."""
    lines = text.strip().split("\n")
    out = last = lines[0]
    for line in lines[1:]:
        if not line.strip() or len(last) + 1 + len(line.split()[0]) <= WIDTH:
            break
        out, last = f"{out.rstrip()} {line.strip()}", line
    return out


def about(path, tree):
    """השורה הראשונה של התיעוד, עם קישור לכל קובץ שהיא מזכירה."""
    line = first(ast.get_docstring(tree) or "")
    line = re.split(r"\s+python (?:src|app|tools)/", line)[0].strip().replace("|", "\\|")
    stage = path.parents[1]

    def link(m):
        for base in (stage, ROOT):
            if (base / m[0]).exists():
                up = "../" if base == stage else "../../"
                return f"[{m[0].removeprefix('results/')}]({up}{m[0]})"
        return m[0]

    return re.sub(r"\b[\w./]*results/[\w./]+\.md", link, line)


def page(stage, files, used):
    rows = {k[1]: v for k, v in files.items() if k[0] == stage}
    groups = (
        ("מה שהיישום טוען", [n for n in rows if (stage, n) in used]),
        ("אימון, ניסויים ומבחנים", [n for n in rows if (stage, n) not in used]),
    )
    out = [
        f"# {stage}: מה כל קובץ עושה",
        "",
        "נבנה מהשורה הראשונה של כל קובץ (`python tools/index_code.py`). איך הכול מתחבר: [README של השלב](../README.md).",
        "",
    ]
    for title, group in groups:
        if group:
            out += [f"## {title}", "", "| קובץ | |", "|---|---|"]
            for n in group:
                f, tree = rows[n]
                name = f"[`{f.name}`]({f.name})" if f.parent.name == "src" else f"[`app/{f.name}`](../app/{f.name})"
                out.append(f"| {name} | {about(f, tree)} |")
            out.append("")
    return fix("\n".join(out))[0]


def main(check):
    files = modules()
    used, old, empty = (
        system(files),
        [],
        [str(f.relative_to(ROOT)) for f, t in files.values() if not ast.get_docstring(t)],
    )
    for stage in STAGES:
        f, text = ROOT / stage / "src/README.md", page(stage, files, used)
        if not f.exists() or f.read_text(encoding="utf-8") != text:
            old.append(stage)
            if not check:
                f.write_text(text, encoding="utf-8", newline="\n")
    print("changed:" if not check else "out of date:", old, "| files without a description:", empty)
    return bool(check and old)


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv))

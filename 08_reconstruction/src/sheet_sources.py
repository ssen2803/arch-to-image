"""כל הטענות של גיליונות התקופה והמקור של כל אחת, בקובץ אחד שקוראים אנשים. נבנה מהגיליונות עצמם -> periods/README.md

python src/sheet_sources.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from hebrew_md import fix

SHEETS = Path(__file__).resolve().parents[1] / "periods"
PARTS = dict(
    buildings="בנייה", stairs="מדרגות", arched="קשתות", church="כנסייה", people="לבוש", plants="צומח", animals="חי"
)
GRADES = dict(documented="תועד באזור ובתקופה", regional="תועד באתר אחר מהתקופה", assumed="השערה")
HEAD = """# Period sheets and their sources

One sheet for each period and region. The painter and the 3D stage take the building material, roof, dress, crops and animals from here. What the report itself says about the walls or the roof comes first.
{total} statements: {documented} were documented at a site of the same region and period, {regional} at another site of the same period, and {assumed} are assumptions. The statements are in Hebrew.
This file is written by `src/sheet_sources.py` from the JSON files. Edit those, not this file.
"""


def sheets():
    return {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(SHEETS.glob("*.json"))}


def lines(d):
    """כל הטענות של גיליון אחד: (החלק, הטענה)."""
    return [
        (k, q)
        for k in PARTS
        for q in (d.get(k) if isinstance(d.get(k), list) else [d[k]] if k in d else [])
        if "grade" in q
    ]


def counts():
    return Counter(q["grade"] for d in sheets().values() for _, q in lines(d))


def linked(s):
    """הכתובות שבתוך מקור הופכות לקישורים. סימן פיסוק שבא אחרי כתובת לא שייך לה."""
    s = re.sub(r"(?<![/\w])doi:(10\.[^\s,;)]+)", r"[doi:\1](https://doi.org/\1)", s)
    return re.sub(r"(?<!\()https?://[^\s,;)]+", lambda m: f"[{re.sub('^www[.]', '', m[0].split('/')[2])}]({m[0]})", s)


def cell(s):
    return str(s).replace("|", "/").replace("\n", " ")


def text():
    c = counts()
    o = [HEAD.format(total=sum(c.values()), **{g: c[g] for g in GRADES})]
    for name, d in sheets().items():
        a, b = (f"{-y} BCE" if y < 0 else f"{y}" for y in d["years"])
        o += [
            f"\n## {name.replace('_', ' ')} ({a} to {b}), {d['place']}\n",
            "| | הטענה | דרגה | מקור |",
            "|---|---|---|---|",
        ]
        for k, q in lines(d):
            s = [linked(q["source"])] if q.get("source") else []
            s = ". ".join(s + (["לא ידוע: " + q["unknown"]] if q.get("unknown") else [])) or "–"
            o.append(f"| {PARTS[k]} | {cell(q['what'])} | {GRADES[q['grade']]} | {cell(s)} |")
    return fix("\n".join(o) + "\n", every=True)[0]


if __name__ == "__main__":
    (SHEETS / "README.md").write_text(text(), encoding="utf-8")
    print(dict(counts()))

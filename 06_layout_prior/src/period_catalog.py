"""איחוד קטלוגי התקופות + בדיקת עקביות + טבלת כיסוי. פלט: data/period_catalog/catalog.csv, coverage.md

quote_ok: האם שתי המידות מופיעות מילולית בציטוט המקור (yes / no / none = אין מידות או ציטוט).
usable: מידות מבנה שלם (exterior/interior/complex), ביטחון לא נמוך, והדף נפתח בפועל.
"""

import csv, re, collections
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data/period_catalog"
num = lambda v: float(v) if re.fullmatch(r"\d+(\.\d+)?", (v or "").strip()) else None
R = []
for f in ("bronze_persian", "hellenistic_byzantine", "islamic_ottoman"):
    for x in csv.DictReader(open(D / f"{f}.csv", encoding="utf-8-sig")):
        x = {k.split("(")[0]: (v or "").strip() for k, v in x.items() if k}
        x["src"] = f
        R.append(x)
for x in R:
    v = [a for a in (num(x["length_m"]), num(x["width_m"])) if a]
    n = [float(t) for t in re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", ".", x["evidence_quote"]))]
    x["quote_ok"] = (
        "none"
        if not v or not x["evidence_quote"]
        else "yes"
        if all(any(abs(a - b) < 0.06 for b in n) for a in v)
        else "no"
    )
    x["usable"] = int(
        len(v) == 2
        and x["dims_refer_to"] in ("exterior", "interior", "complex")
        and x["confidence"] != "low"
        and "not opened" not in x["key_features"].lower()
        and not x["building_type"].startswith(("ABSENT", "TYPE"))
    )
if __name__ == "__main__":
    with open(D / "catalog.csv", "w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, list(R[0]))
        w.writeheader()
        w.writerows(R)
    P = list(dict.fromkeys(x["period"] for x in R))
    F = ["domestic", "religious", "civic", "bath_latrine", "commercial", "industrial", "military", "palatial"]
    L = [
        "# כיסוי הקטלוג: תקופה × ייעוד",
        "",
        "בכל תא: מבנים עם מידות שמישות / סך הכול רשומות. תא ריק = פער.",
        "",
        "| period | " + " | ".join(F) + " |",
        "|---" * (len(F) + 1) + "|",
    ]
    for p in P:
        c = [
            [x for x in R if x["period"] == p and x["function"] == f and not x["building_type"].startswith("ABSENT")]
            for f in F
        ]
        L.append(f"| {p} | " + " | ".join(f"{sum(x['usable'] for x in q)}/{len(q)}" if q else "" for q in c) + " |")
    (D / "coverage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:]))
    C = collections.Counter
    print(
        len(R),
        "usable",
        sum(x["usable"] for x in R),
        "quote",
        C(x["quote_ok"] for x in R),
        C(x["dims_refer_to"] for x in R),
        C(x["confidence"] for x in R),
        C(x["function"] for x in R if x["function"] not in F),
    )
    for x in R:
        if x["quote_ok"] == "no":
            print(x["src"][:4], "|", x["site"][:25], "|", x["length_m"], x["width_m"], "|", x["evidence_quote"][:95])

"""טבלת המבנים של שבטה הביזנטית, מתוך הטקסט של Röhl 2010 (עבודת דוקטור, אוניברסיטת קלן, גישה פתוחה).

קלט: data/external/shivta_roehl2010/Band_1_Text.txt (pdftotext -layout). נשמר מקומית בלבד.
פלט: data/period_catalog/shivta_units.csv - עובדות בלבד: בלוק, יחידה, סיווג, מספר חדרים וחצרות.
"""

import csv, re, sys, collections
from pathlib import Path

R = Path(__file__).resolve().parents[2]
T = (R / "data/external/shivta_roehl2010/Band_1_Text.txt").read_text(encoding="utf-8")
HEAD = re.compile(r"(?:(\d+)\.\s*)?Gebäudeeinheit\s+(\d+[a-z]?)\s*\(([^)]*)\)", re.S)
FIELDS = ["Position", "Positionierung", "Erhaltung", "Mauerwerk", "Grundriss", "Ansprache", "Anmerkung", "Besonderheit"]


def count_ids(s, letter):
    """C 2.1 - C 2.4 -> 4. טווחים ורשימות של חדרים (R) או חצרות (C)."""
    s = re.sub(r"\s+", " ", s).replace("–", "-").replace("—", "-")
    ids = set()
    for m in re.finditer(letter + r" ?(\d+)\.(\d+)(?: ?- ?(?:" + letter + r" ?)?(?:\d+\.)?(\d+))?", s):
        a, b = int(m[2]), int(m[3] or m[2])
        ids |= {(m[1], i) for i in range(a, b + 1)} if a <= b < a + 80 else {(m[1], a)}
    return len(ids)


def units():
    body = T[
        T.index(
            "III.19 Darstellung des Baubestandes",
            T.index("III.18 Strukturelle Genese der Variante 5\nVar")
            if "III.18 Strukturelle Genese der Variante 5\nVar" in T
            else len(T) // 2,
        ) :
    ]
    blocks = [(m.start(), int(m[1])) for m in re.finditer(r"^\s*III\. ?\d+ (?:Baubestand )?Block (\d+)", body, re.M)]
    end = re.search(r"^\s*III\. ?48 ", body, re.M).start()
    for k, (s, b) in enumerate(blocks):
        sec = body[s : blocks[k + 1][0] if k + 1 < len(blocks) else end]
        hs = [h for h in HEAD.finditer(sec) if re.match(r"\s*(?:\n|$)", sec[h.end() : h.end() + 3]) or h[1]]
        for j, h in enumerate(hs):
            t = sec[h.end() : hs[j + 1].start() if j + 1 < len(hs) else len(sec)]
            f = {
                m[1]: re.sub(r"\s+", " ", m[2]).strip()
                for m in re.finditer(
                    r"^\s*(" + "|".join(FIELDS) + r"):(.*?)(?=^\s*(?:" + "|".join(FIELDS) + r"):|\Z)", t, re.M | re.S
                )
            }
            yield dict(
                block=b,
                unit=h[2],
                courts=count_ids(h[3], "C"),
                rooms=count_ids(h[3], "R"),
                plan=f.get("Grundriss", ""),
                cls=f.get("Ansprache", ""),
            )


if __name__ == "__main__":
    U = list(units())
    print(
        "units",
        len(U),
        "blocks",
        len({u["block"] for u in U}),
        "rooms",
        sum(u["rooms"] for u in U),
        "courts",
        sum(u["courts"] for u in U),
    )
    if "-v" in sys.argv:
        for u in U[:14] + U[40:46]:
            print(u["block"], u["unit"], u["courts"], u["rooms"], "|", u["plan"][:170], "|", u["cls"][:150])
    for u in U:
        m = re.search(r"Variante?\s*([1-5](?:\.\d)?)", u["cls"] + " " + u["plan"]) or re.search(
            r"Variation\s*([1-5]\.\d)", u["cls"] + " " + u["plan"]
        )
        u["variant"] = m[1] if m else ""
        c = u["cls"].lower()
        u["function"] = (
            "domestic"
            if "domesti" in c
            else "economic"
            if "wirtschaft" in c
            else "market"
            if "taberna" in c or "markt" in c
            else "official"
            if "offiziell" in c
            else "other"
        )
    print(collections.Counter(u["variant"] for u in U))
    print(collections.Counter(u["function"] for u in U))
    import statistics as st

    for v in sorted({u["variant"] for u in U}):
        r = [u["rooms"] for u in U if u["variant"] == v and u["function"] == "domestic" and u["rooms"]]
        if r:
            print("variant", v or "-", "n", len(r), "rooms median", st.median(r), "min-max", min(r), max(r))
    with open(R / "data/period_catalog/shivta_units.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["block", "unit", "function", "variant", "rooms", "courts"], extrasaction="ignore")
        w.writeheader()
        w.writerows(U)

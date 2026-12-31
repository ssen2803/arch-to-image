"""כמה מהדו"חות כותבים את העובדות שעוזרות למודל (facts_kinds): מידות חוץ, חדרים, חצר. ספירה בלבד.

שתי שיטות בלתי תלויות: מודל מקומי (Ollama, localhost בלבד) שמחזיר ציטוט לכל עובדה, וביטויים קבועים (regex).
עובדה של המודל נספרת רק אם הציטוט מופיע בטקסט כלשונו, המספרים מופיעים בציטוט, ושם החפץ מופיע בו.
למסך ולקובץ הסיכום יוצאות ספירות בלבד. הציטוטים נשמרים רק בתיקיית הפלט המוגבלת.
  python 02_layout_pipeline/src/count_facts.py --test            # על הטקסטים שהומצאו לבדיקה
  python 02_layout_pipeline/src/count_facts.py                   # על הדו"חות המאושרים
"""

import argparse, csv, json, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_layout_local import chat  # localhost בלבד

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "data/restricted/approved"
NOUN = dict(
    building=r"building|structure|house|church|chapel|villa|dwelling|farmstead|farmhouse|fort|tower|monastery|synagogue|mosque|bathhouse|hall|complex|compound|edifice|warehouse|caravanserai|khan|palace",
    room=r"room|chamber|hall|space|nave|aisle|cell|unit|vestibule|corridor|narthex|kitchen|storeroom|apodyterium|caldarium|tepidarium|frigidarium",
    court=r"court|courtyard|atrium|peristyle|forecourt",
)
num = dict(type=["number", "null"])
loc = dict(type="string", enum=["", "N", "S", "E", "W", "NE", "NW", "SE", "SW", "center"])
obj = lambda **k: dict(type="object", properties=k, required=list(k))
arr = lambda o: dict(type="array", items=o)
s = dict(type="string")
SCHEMA = obj(
    buildings=arr(
        obj(
            name=s,
            length_m=num,
            width_m=num,
            extent=dict(type="string", enum=["full", "exposed_part", "unclear"]),
            quote=s,
        )
    ),
    rooms=arr(obj(name=s, length_m=num, width_m=num, location=loc, quote=s)),
    courts=arr(obj(name=s, length_m=num, width_m=num, location=loc, quote=s)),
    room_count=obj(value=num, quote=s),
    columns=obj(mentioned=dict(type="boolean"), quote=s),
    apse=obj(mentioned=dict(type="boolean"), quote=s),
)
PROMPT = """You read an archaeological excavation report and list which architectural facts it STATES. Copy facts, never infer or compute them.
- buildings: every building, house, church, tower or other roofed structure whose remains are described. length_m and width_m are the outer dimensions of the building itself, only if written. extent: "full" if the dimensions are of the whole building, "exposed_part" if only of the part that was exposed or preserved, "unclear" otherwise.
- rooms: every individual room, chamber, hall, nave or corridor. length_m and width_m only if written for that room. If only one dimension is written, fill that one and use null for the other. location: the room's position inside the building, only if written.
- courts: every courtyard, court or atrium, same fields.
- room_count: how many rooms the building has or how many rooms were exposed, only if a number is written (digit or word). Otherwise null and an empty quote.
- columns: true only if columns, pillars, or column bases standing in the building are described, not reused fragments. apse: true only if an apse is described.
Do NOT report as rooms or buildings: excavation areas, squares, trenches or probes; walls; floors; installations, winepresses, vats, pools, cisterns, pits, tombs, burial caves, kilns.
quote: an exact copy, character by character, of the shortest passage in the report that states the fact including its dimensions, at most 40 words, one passage without skipping words. Empty lists are correct when nothing is stated."""

norm = lambda t: (
    re.sub(
        r"\s+",
        " ",
        t.replace("–", "-").replace("−", "-").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"'),
    )
    .strip()
    .lower()
)


def nums(t):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", t)]


def verify(d, text):
    """מסנן את תשובת המודל. מחזיר רק עובדות שאפשר להוכיח מהטקסט, וכמה נפסלו."""
    T = norm(text)
    bad = 0
    o = dict(building=[], room=[], court=[])
    for key, kind in (("buildings", "building"), ("rooms", "room"), ("courts", "court")):
        for q in d.get(key, []):
            c = norm(q["quote"]).strip(" .")
            ok = len(c) > 3 and c in T
            if not ok or not re.search(rf"\b(?:{NOUN[kind]})", c):
                bad += 1
                continue
            have = nums(c)
            v = [
                x
                for x in (q["length_m"], q["width_m"])
                if x is not None and x > 0 and any(abs(x - h) < 1e-6 for h in have)
            ]
            bad += len(v) < sum(x is not None and x > 0 for x in (q["length_m"], q["width_m"]))
            o[kind].append(
                dict(
                    n=len(v),
                    full=q.get("extent") == "full",
                    loc=bool(
                        re.search(rf"(?:north|south|east|west|cent(?:er|re|ral))\w*(?: \w+)? (?:{NOUN[kind]})", c)
                    ),
                )
            )
    e = lambda k: (
        bool(d[k].get("mentioned") if "mentioned" in d[k] else d[k].get("value"))
        and len(norm(d[k]["quote"])) > 3
        and norm(d[k]["quote"]).strip(" .") in T
    )
    return dict(
        o,
        room_count=e("room_count"),
        columns=e("columns") and bool(re.search("column|pillar|pier|colonnade", norm(d["columns"]["quote"]))),
        apse=e("apse") and "aps" in norm(d["apse"]["quote"]),
        rejected=bad,
    )


DIM = r"\d+(?:\.\d+)?\s*(?:m\s*)?[×x]\s*\d+(?:\.\d+)?(?:\s*|-)m\b"


def regex(text):
    """ביקורת גסה: מידה כפולה (5 × 7 m) עד 60 תווים אחרי שם החפץ, באותו משפט ובלי מספר או שם חפירה ביניהם."""
    T = norm(text).replace("c. ", "c ").replace("ca. ", "c ")
    T = re.sub(r"\bfigs?\.? ?\d+(?:[:.-]\d+)*|\bl\d+\b", "", T)
    T = re.sub(r"\(\s*[;,]\s*", "(", T)
    T = re.sub(r"[;,]\s*\)", ")", T)
    o = {}
    for k, w in NOUN.items():
        o[k] = len(
            re.findall(
                rf"\b(?:{w})s?\b(?:(?!square|area|trench|probe|vat|floor|wall|pool|stone|[.;](?!\d)).){{0,60}}?{DIM}", T
            )
        ) + len(re.findall(rf"{DIM}\)?\s+(?:\w+\s+){{0,2}}(?:{w})\b", T))
    return o


def row(v, r):
    B, R, C = v["building"], v["room"], v["court"]
    two = sum(x["n"] == 2 for x in R)
    return dict(
        architecture=bool(B or R or C),
        outer_two=any(x["n"] == 2 for x in B),
        outer_full=any(x["n"] == 2 and x["full"] for x in B),
        outer_any=any(x["n"] for x in B),
        room_named=bool(R),
        rooms_two=two,
        room_two=two > 0,
        rooms3_two=two >= 3,
        room_any=any(x["n"] for x in R),
        room_two_loc=any(x["n"] == 2 and x["loc"] for x in R),
        room_count=v["room_count"],
        court=bool(C),
        court_two=any(x["n"] == 2 for x in C),
        columns=v["columns"],
        apse=v["apse"],
        key_two=any(x["n"] == 2 for x in B + R + C),
        key_any=any(x["n"] for x in B + R + C),
        nothing=not any(x["n"] for x in B + R + C) and not v["room_count"],
        rejected=v["rejected"],
        rx_outer=r["building"] > 0,
        rx_room=r["room"] > 0,
        rx_court=r["court"] > 0,
    )


def ask1(text, model):
    r = chat(model, [dict(role="system", content=PROMPT), dict(role="user", content=text)], SCHEMA, 16384, 1800, 6000)
    return json.loads(r["message"]["content"])


def ask(text, model):
    """תשובה שנקטעה (JSON שבור): מחלקים את הדו"ח לשני חצאים בגבול שורה או משפט, ומאחדים."""
    try:
        return ask1(text, model)
    except json.JSONDecodeError:
        if len(text) < 3000:
            raise
        cut = [m.end() for m in re.finditer(r"\n|\. ", text)]
        i = min(cut, key=lambda c: abs(c - len(text) // 2))
        x, y = ask(text[:i], model), ask(text[i:], model)
        return {k: x[k] + y[k] if isinstance(x[k], list) else (x[k] if x[k]["quote"] else y[k]) for k in x}


def main():
    P = argparse.ArgumentParser()
    P.add_argument("--model", default="gemma4:26b")
    P.add_argument("--test", action="store_true")
    P.add_argument("--limit", type=int, default=0)
    a = P.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.test:
        files = sorted((ROOT / "02_layout_pipeline/tests/count_facts").glob("*.txt"))
        out = ROOT / "02_layout_pipeline/tests/count_facts/out"
    else:
        ok = {
            r["id"]
            for r in csv.DictReader(open(ROOT / "data/restricted/registry.csv", encoding="utf-8-sig"))
            if r["status"].startswith("approved")
        }
        files = [f for f in sorted((A / "texts").glob("*.txt")) if f.stem in ok]
        out = A / "fact_counts"  # רק מה שמאושר ברישום
    if a.limit:
        files = files[: a.limit]
    out.mkdir(exist_ok=True)
    rows = {}
    for f in files:
        p = out / f"{f.stem}.json"
        t = time.time()
        text = f.read_text(encoding="utf-8")
        try:
            if not p.exists():
                p.write_text(json.dumps(ask(text, a.model), ensure_ascii=False), encoding="utf-8")
            rows[f.stem] = row(verify(json.loads(p.read_text(encoding="utf-8")), text), regex(text))
            print(f.stem, f"{time.time() - t:.0f}s", "ok", flush=True)
        # בלי תוכן השגיאה: הוא עלול לצטט
        except Exception as e:
            print(f.stem, "failed", type(e).__name__, flush=True)
    (out / "rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    n = len(rows)
    S = {k: sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
    agree = {
        k: sum(r[x] == r[y] for r in rows.values())
        for k, x, y in (
            ("outer", "outer_two", "rx_outer"),
            ("room", "room_two", "rx_room"),
            ("court", "court_two", "rx_court"),
        )
    }
    print(json.dumps(dict(reports=n, of=len(files), sums=S, agree=agree), indent=1))
    if a.test:
        truth = json.loads((ROOT / "02_layout_pipeline/tests/count_facts/truth.json").read_text(encoding="utf-8"))
        print(
            "wrong:",
            {i: {k: [rows[i][k], v] for k, v in t.items() if rows[i][k] != v} for i, t in truth.items() if i in rows},
        )
    elif n == len(files):
        (ROOT / "02_layout_pipeline/results").mkdir(exist_ok=True)
        (ROOT / "02_layout_pipeline/results/fact_counts.json").write_text(
            json.dumps(dict(reports=n, sums=S, agree=agree), indent=1), encoding="utf-8"
        )


if __name__ == "__main__":
    main()

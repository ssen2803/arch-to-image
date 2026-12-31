"""מריץ תיקייה שלמה של דו"חות ותוכניות דרך המערכת. כל זוג נהיה אתר ביישום, ולמסך יוצאות רק ספירות.

כך אפשר להריץ דו"חות שמותר להשתמש בהם אבל אסור לפרסם אותם: הטקסט, התוכנית והתוצאה נשארים ב-data/restricted,
והסיכום הוא מספרים בלבד.

  python src/run_folder.py TEXTS PLANS [--prefix iaa] [--paint] [--out summary.json]

תוכנית שייכת לדו"ח כששם התמונה מתחיל בשם הטקסט. שלוש פאזות: קריאה (מודל שפה), בנייה, ציור. לכל פאזה מודל אחר,
והזיכרון של הכרטיס מספיק לאחד.
מה שכבר נעשה לא נעשה שוב, ולכן אפשר לעצור ולהמשיך. אתר שהמשתמש תיקן ביישום נשאר כמו שהוא.
"""

import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app")]
from hebrew import text_of

SITES = Path(os.environ.get("RECON_SITES") or R.parent / "data/restricted/app_sites")
PY = [sys.executable, "-W", "ignore", "-X", "utf8"]
WHY = "NO_SIZE", "NO_SCALE", "NO_WALLS", "COARSE", "TOO_BIG"
load = lambda p, d=None: json.loads(p.read_text(encoding="utf-8")) if p.exists() else d


def pairs(texts, plans):
    """[(שם, טקסט, תוכנית)]. שם הטקסט הארוך ביותר שמתאים לתחילת שם התמונה."""
    T = sorted(Path(texts).glob("*.txt"), key=lambda p: -len(p.stem))
    o = []
    for p in sorted(q for q in Path(plans).iterdir() if q.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff")):
        t = next(
            (t for t in T if p.stem == t.stem or p.stem.startswith((t.stem + "_", t.stem + "-", t.stem + "."))), None
        )
        if t:
            o.append((p.stem, t, p))
    return o


def make(P, prefix):
    """אתר לכל זוג. קובץ שכבר קיים לא נדרס."""
    o = []
    for i, (name, t, p) in enumerate(P, 1):
        D = SITES / f"{prefix}_{i:02d}"
        D.mkdir(parents=True, exist_ok=True)
        o.append(D)
        if not (D / "about.json").exists():
            (D / "about.json").write_text(json.dumps(dict(title=name), ensure_ascii=False), encoding="utf-8")
        if not (D / "report_1.txt").exists():
            (D / "report_1.txt").write_bytes(t.read_bytes())
        if not (D / "plan_image.png").exists():
            im = Image.open(p).convert("RGB")
            im.thumbnail((5000, 5000))
            im.save(D / "plan_image.png")
    return o


def reason(log):
    """למה שלב נכשל: שם מוכר, או סוג השגיאה והשורה בקוד שלנו. לא נוסח השגיאה, כי הוא יכול לצטט את הדו"ח."""
    known = next((e for e in WHY if e in log), None)
    at = re.findall(r'File "[^"]*[\\/](?:src|app)[\\/](\w+\.py)", line (\d+)', log)
    kind = re.findall(r"^(?:\w+\.)*(\w*(?:Error|Exception|Interrupt))\b", log, re.M)
    return known or " ".join(["FAILED", *kind[-1:], *(":".join(a) for a in at[-1:])])


def go(D, step, *c, limit=3600):
    """שלב אחד של אתר אחד. מה שהוא מדפיס נשמר ליד האתר, ולא מוצג. מחזיר '' או שם של תקלה."""
    with open(D / f"{step}.log", "w", encoding="utf-8") as log:
        try:
            p = subprocess.run(
                [*PY, *map(str, c)],
                cwd=R,
                env=dict(os.environ, RECON_SITES=str(SITES)),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=limit,
            )
        except (OSError, subprocess.TimeoutExpired) as e:
            return type(e).__name__
    return "" if not p.returncode else reason((D / f"{step}.log").read_text(encoding="utf-8", errors="ignore"))


def phase(S, name, done, *c):
    """פאזה אחת על כל האתרים. (D) -> תקלה."""
    o = {}
    for i, D in enumerate(S, 1):
        t = time.time()
        had = done(D)
        o[D] = "" if had else go(D, name, *(q(D) if callable(q) else q for q in c))
        print(f"{name} {i}/{len(S)} {'kept' if had else o[D] or 'ok'} {time.time() - t:.0f}s", flush=True)
    return o


def summary(S, bad):
    """מספרים בלבד: בלי שמות, בלי ציטוטים ובלי מיקומים."""
    med = lambda v: round(float(np.median(v)), 2) if v else None
    n = {
        k: 0
        for k in (
            "scale",
            "north",
            "one_building",
            "several_buildings",
            "area_of_site",
            "section_beside",
            "drawings_placed",
            "built",
            "completed",
            "painted",
            "period_declared",
            "sheet_chosen",
            "type_known",
            "halls",
            "open_above_doors",
            "located",
            "on_height_map",
            "rooms_described",
            "rooms_linked",
            "rooms_by_number",
            "rooms_with_size",
            "rooms_apart",
            "rooms_with_clue",
            "places_joined",
            "places_on_model",
            "features_told",
            "features_built",
            "features_where_unsaid",
            "counted_all_storeys",
            "count_fits",
        )
    }
    kinds = {}
    facts, thrown, thick, found, added, ok, asked = [], 0, [], [], [], 0, 0
    import from_report, loci, match, period, terrain

    sheets = period.sheets()
    for D in S:
        p, c, F = load(D / "plan.json", {}), load(D / "check.json"), load(D / "facts_1.json", {})
        n["scale"] += bool(p.get("ok"))
        n["north"] += p.get("north", "none") != "none"
        n["area_of_site"] += bool(p.get("ok") and p.get("area"))
        n["section_beside"] += bool(load(D / "plan_read.json", {}).get("section"))
        n["drawings_placed"] += bool(p.get("ok") and p.get("others"))
        n["several_buildings" if p.get("count") else "one_building"] += bool(p.get("ok"))
        facts.append(len(F.get("facts", [])))
        thrown += len(F["rejected"]) if isinstance(F.get("rejected"), list) else int(F.get("rejected") or 0)
        n["painted"] += any(D.glob("paint_*.png"))
        q = terrain.site(D)
        n["located"] += q is not None
        n["on_height_map"] += bool(q and q["map"])
        if p.get("ok") and p.get("thickness"):
            thick.append(p["thickness"])
        n["places_joined"] += len(loci.joined(p.get("loci") or [], [(D / "report_1.txt").read_text(encoding="utf-8")]))
        hit = period.declared(F.get("facts", []), period.place(text_of(D / "report_1.txt", D, 1)))[0]
        n["period_declared"] += len({sheets[k]["period"] for k in hit}) == 1
        n["sheet_chosen"] += len(hit) == 1
        u = next((f["name"] for f in load(D / "facts.json", {}).get("facts", []) if f["kind"] == "use"), None)
        n["type_known"] += u is not None
        n["halls"] += bool(load(D / "built.json", {}).get("hall"))
        kinds.update({u: kinds.get(u, 0) + 1} if u else {})
        if c and (D / "rgb.png").exists():
            n["built"] += 1
            n["completed"] += bool(c.get("completed"))
            q = load(D / "built.json", {})
            n["open_above_doors"] += (q.get("exposed") or 0) > 1 and not q.get("columns")
            n["rooms_linked"] += sum(l["rooms"] for l in q.get("links", []))
            n["rooms_by_number"] += sum(l["rooms"] for l in q.get("links", []) if l.get("by"))
            n["counted_all_storeys"] += len(q.get("rows", []))
            n["count_fits"] += sum(r["ok"] for r in q.get("rows", []))
            U = load(D / "facts.json", {}).get("facts", [])
            rooms = [f for f in U if f["kind"] == "room"]
            n["rooms_described"] += sum(max(1, int(f.get("n") or 1)) for f in rooms)
            n["rooms_with_size"] += sum(max(1, int(f.get("n") or 1)) for f in rooms if f.get("v"))
            # אחרי איחוד של חזרות: לכמה חדרים הטקסט נותן רמז כלשהו (מידה, צד, יחס לחדר אחר או תואר כמו "גדול")
            rooms = [e for e in match.told(U) if not e["hidden"]]
            n["rooms_apart"] += sum(e["n"] for e in rooms)
            n["rooms_with_clue"] += sum(e["n"] for e in rooms if any(e[k] for k in ("v", "places", "rel", "adj")))
            # מתקנים שהדו"ח מזכיר (גת, בור מים, מדרגות): כמה נבנו, ולכמה מאלה לא כתוב באיזה צד של המבנה הם
            q = load(D / "features.json", [])
            n["features_told"] += len(q)
            n["features_built"] += sum(bool(f["placed"]) for f in q)
            n["features_where_unsaid"] += sum(bool(f["placed"]) and "כיוון" in f["assumed"] for f in q)
            if (D / "plan.npz").exists():
                t, m = from_report.load_plan(D)
                n["places_on_model"] += len(loci.pins(m["told"], (m.get("raw") or t)[0], m["turn"]))
            found.append(c.get("dug_m2") or 0)
            added.append(c.get("added_m2") or 0)
            asked += len(c["facts"])
            ok += sum(q["ok"] for q in c["facts"])
    why = {}
    [why.__setitem__(e, why.get(e, 0) + 1) for e in bad if e]
    return dict(
        plans=len(S),
        **n,
        facts=dict(total=sum(facts), median=med(facts), rejected=thrown, checked_in_building=asked, hold=ok),
        wall_thickness_m=med(thick),
        walls_found_m2=med(found),
        walls_added_m2=med(added),
        types=kinds,
        problems=why,
    )


def main(a):
    P = pairs(a.texts, a.plans)
    print(len(P), "plans with a report", flush=True)
    S = make(P, a.prefix)
    fr, pp = R / "src/from_report.py", R / "src/paint_period.py"
    name = lambda D: D.name
    text = lambda D: D / "report_1.txt"
    phase(
        S,
        "facts",
        lambda D: (D / "facts_1.json").exists() and (D / "plan.json").exists(),
        fr,
        name,
        text,
        "--facts-only",
    )
    subprocess.run(["ollama", "stop", "gemma4:26b"], capture_output=True)
    late = lambda D, f, *q: (
        (D / f).exists()
        and (D / f).stat().st_mtime >= max([(D / g).stat().st_mtime for g in q if (D / g).exists()], default=0)
    )
    bad = phase(
        S,
        "build",
        lambda D: late(D, "rgb.png", "plan_user.json", "drop.json", "place.json", "use.json"),
        fr,
        name,
        text,
        "--reuse",
    )
    built = [D for D in S if (D / "rgb.png").exists()]
    if a.paint:
        [
            phase(
                built,
                f"paint_{v}",
                lambda D: any(
                    late(D, f.name, "rgb.png")
                    for f in D.glob("paint_*.png")
                    if f.stem.endswith("_house") == (v == "house")
                ),
                pp,
                name,
                "--view",
                v,
            )
            for v in ("site", "house")
        ]
    r = summary(S, bad.values())
    print(json.dumps(r, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    A = argparse.ArgumentParser()
    A.add_argument("texts")
    A.add_argument("plans")
    A.add_argument("--prefix", default="batch")
    A.add_argument("--paint", action="store_true")
    A.add_argument("--out")
    main(A.parse_args())

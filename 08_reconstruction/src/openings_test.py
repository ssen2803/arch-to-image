"""האם הפתחים נשארים בציור, והאם התיקון לא מכער אותו. קריטריונים: results/openings/criteria.md. כל שלב נקטע וממשיך.

python src/openings_test.py measure     # סופר פתחים לפני התיקון ואחריו, בכל הציורים של האתרים
python src/openings_test.py raw         # ששת הציורים בלי התיקון, עם דמויות
python src/openings_test.py pairs       # זוגות בסדר אקראי לשופטים: out/openings/judge_K/
python src/openings_test.py decide      # קורא את התשובות (out/openings/votes_K.json) ומחליט

סבב שני, אותם מבטים בקוד של היום (results/openings/criteria_2.md):
python src/openings_test.py views       # פקודת הציור של כל מבט, אחת בשורה
python src/openings_test.py again       # סופר, אחרי שכולם צוירו -> results/openings/results_2.json
python src/openings_test.py counter     # אחרי המבחן: אילו מהכתמים שנספרו הם באמת דלת או חלון -> counter.json
"""

import json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from painters import JUDGES, read, write

R = Path(__file__).resolve().parents[1]
O = R / "out/openings"
RES = R / "results/openings"
SINCE = time.mktime((2026, 12, 29, 23, 55, 0, 0, 0, -1))
LEAST = 3
SEEN = 0.05
SITE = ("demo_dig", "butler_xix_plan", "demo_church", "demo_farm", "site_20261228_153902", "trial_many")
WHO = ("held", "raw")
SIX = (
    ("butler_xix_plan", "byzantine_hauran", "house"),
    ("butler_xix_plan", "byzantine_hauran", "front"),
    ("demo_church", "byzantine_hauran", "house"),
    ("demo_dig", "byzantine_negev", "front"),
    ("demo_farm", "early_roman_galilee", "house"),
    ("site_20261228_153902", "mamluk_village", "site"),
)
key_of = lambda p, v: p + ("" if v == "site" else "_" + v)


def paintings():
    """כל ציור שנוצר אחרי הרישום: (אתר, תקופה, מבט)."""
    from from_report import SITES
    from paint_period import VIEWS

    o = []
    for n in SITE:
        for f in sorted((SITES / n).glob("paint_*.json")):
            k = f.stem[6:]
            v = next((v for v in VIEWS if k.endswith("_" + v)), "site")
            q = read(f)
            if v != "land" and "openings" in q and f.stat().st_mtime > SINCE:
                o.append((n, k if v == "site" else k[: -len(v) - 1], v))
    return o


def look(n, p, v):
    from from_report import SITES
    from paint_period import shot

    s = shot(n, v, p)
    D = SITES / n
    k = key_of(p, v)
    a = lambda f: Image.open(D / f"{f}_{k}.png").convert("RGB")
    assert np.abs(np.asarray(s.im, float) - np.asarray(a("rgb"), float)).mean() < 2, f"{n} {k}: האתר השתנה מאז הציור"
    return s, a("base"), a("paint")


def measure():
    from fidelity import openings

    rows = read(O / "rows.json", {})
    for n, p, v in paintings():
        k = f"{n}/{key_of(p, v)}"
        if k in rows:
            continue
        s, base, paint = look(n, p, v)
        a, b = openings(s.im, base, s.o), openings(s.im, paint, s.o)
        rows[k] = dict(
            openings=a["openings"], raw=a["there"], held=b["there"], raw_added=a["added"], held_added=b["added"]
        )
        write(O / "rows.json", rows)
        print(k, rows[k], flush=True)


def raw():
    from detail import refine
    from paint import pipe

    q = None
    for n, p, v in SIX:
        f = O / f"{n}_{key_of(p, v)}.png"
        if f.exists():
            continue
        t = time.time()
        s, base, _ = look(n, p, v)
        q = q or pipe()
        f.parent.mkdir(parents=True, exist_ok=True)
        refine(q, base, s.T, s.cam, s.sun, s.W, marks=s.S.marks, dress=s.dress).save(f)
        s.im.save(f.with_name(f.stem + "_model.png"))
        print(f.stem, round(time.time() - t), "s", flush=True)


def pairs(seed=11):
    """לכל שופט תיקייה משלו: התלת-ממד ושני ציורים, A ו-B, בסדר אקראי. המפתח נשמר בנפרד."""
    from from_report import SITES

    r = np.random.default_rng(seed)
    key = {}
    for j in range(1, JUDGES + 1):
        D = O / f"judge_{j}"
        D.mkdir(exist_ok=True)
        for i, m in enumerate(r.permutation(len(SIX)), 1):
            n, p, v = SIX[m]
            k = key_of(p, v)
            a = r.permutation(WHO).tolist()
            key[f"{j}/{i}"] = dict(view=f"{n}_{k}", A=a[0], B=a[1])
            file = dict(held=SITES / n / f"paint_{k}.png", raw=O / f"{n}_{k}.png")
            for c, f in (("model", O / f"{n}_{k}_model.png"), ("A", file[a[0]]), ("B", file[a[1]])):
                Image.open(f).convert("RGB").resize((1152, 768), Image.LANCZOS).save(D / f"{i}_{c}.jpg", quality=93)
    write(O / "key.json", key)
    print("pairs", len(key))


def verdict(rows, key, votes):
    """rows: ציור -> כמה פתחים נשמרו ונוספו, לפני ואחרי. key: שופט/זוג -> מה כל אות. votes: אותם מפתחות ->
    dict(nicer, changed)."""
    q = [r for r in rows.values() if r["openings"] >= LEAST]
    n = sum(r["openings"] for r in q)
    share = {w: sum(r[w] for r in q) / n for w in WHO}
    worst = min(r["held"] / r["openings"] for r in q)
    added = {w: sum(r[w + "_added"] for r in q) / len(q) for w in WHO}
    nicer = [key[k].get(v["nicer"]) for k, v in votes.items()]
    changed = {w: 0 for w in WHO}
    for u in {v["view"] for v in key.values()}:
        c = [key[k].get(v["changed"]) for k, v in votes.items() if key[k]["view"] == u]
        for w in WHO:
            changed[w] += c.count(w) > len(c) / 2
    ok = {
        "O-1": share["held"] >= 0.9 and worst >= 0.75,
        "O-2": added["held"] <= 1 and added["held"] <= added["raw"],
        "O-3": nicer.count("raw") <= len(key) / 3,
        "O-4": changed["raw"] > changed["held"],
    }
    return dict(
        paintings=len(q),
        openings=n,
        share={w: round(s, 3) for w, s in share.items()},
        worst=round(worst, 3),
        added={w: round(s, 2) for w, s in added.items()},
        nicer={w: nicer.count(w) for w in WHO} | {"same": nicer.count(None)},
        changed_views=changed,
        **{"pass": ok},
        stays=ok["O-1"] and ok["O-3"] and ok["O-4"],
    )


def decide():
    key, rows = read(O / "key.json"), read(O / "rows.json")
    V = {f"{j}/{i}": q for j in range(1, JUDGES + 1) for i, q in read(O / f"votes_{j}.json").items()}
    assert set(V) == set(key), "חסרות תשובות"
    q = dict(verdict(rows, key, V), rows=rows, answers=[dict(key[k], judge=k[0], **v) for k, v in V.items()])
    write(RES / "results.json", q)
    print("RESULT", json.dumps({k: v for k, v in q.items() if k not in ("answers", "rows")}))


def same_views():
    """המבטים שנספרו בסבב הראשון: (אתר, תקופה, מבט)."""
    from paint_period import VIEWS

    o = []
    for r, q in read(RES / "results.json")["rows"].items():
        n, k = r.split("/")
        v = next((v for v in VIEWS if k.endswith("_" + v)), "site")
        if q["openings"] >= LEAST:
            o.append((n, k if v == "site" else k[: -len(v) - 1], v))
    return o


def views():
    for n, p, v in same_views():
        print(f"src/paint_period.py {n} --view {v} --period {p} --to out/openings_2/{n}")


def again():
    from fidelity import openings
    from paint_period import shot

    rows = {}
    for n, p, v in same_views():
        k = key_of(p, v)
        s = shot(n, v, p)
        D = O.with_name("openings_2") / n
        a = lambda f, D=D, k=k: Image.open(D / f"{f}_{k}.png").convert("RGB")
        assert np.abs(np.asarray(s.im, float) - np.asarray(a("rgb"), float)).mean() < 2, f"{n} {k}: האתר השתנה"
        x, y = (openings(s.im, a(f), s.o) for f in ("base", "paint"))
        rows[f"{n}/{k}"] = dict(
            openings=x["openings"], raw=x["there"], held=y["there"], raw_added=x["added"], held_added=y["added"]
        )
        print(n, k, rows[f"{n}/{k}"], flush=True)
    q = verdict(rows, {}, {})
    q = {k: q[k] for k in ("paintings", "openings", "share", "worst", "added")} | {
        "pass": {"O2-1": q["pass"]["O-1"], "O2-2": q["pass"]["O-2"]}
    }
    write(RES / "results_2.json", dict(q, rows=rows))
    print("RESULT", json.dumps(q))


def behind(o, cam, spot):
    """איזה חלק מהכתם רואים מאחורי מישור הקיר שסביבו. בצל על הקיר כלום. בחלון חלק מהכתם הוא הפינה המוצלת של
    הקיר עצמו, ולכן גם שם זה לא תמיד הכול."""
    import figures

    (e, f, a, b, t), (c, m, ring) = figures.axes(*cam), spot
    h, w = o["depth"].shape
    x = ((np.arange(w) + 0.5) / w * 2 - 1) * t
    y = (1 - (np.arange(h) + 0.5) / h * 2) * t * h / w
    ray = f + x[c[1]][None, :, None] * a + y[c[0]][:, None, None] * b  # באורך שבו נמדד depth
    at = e + np.where(np.isfinite(o["depth"][c]), o["depth"][c], 1e4)[..., None] * ray
    n = np.median(o["normal"][c][ring], 0)
    n = n / np.linalg.norm(n)
    face = ring & (o["normal"][c] @ n > 0.95)
    return float((np.median(at[face] @ n) - at[m] @ n > 0.06).mean())


def told(rows):
    """מה נספר: כל הכתמים, ומתוכם הפתחים, כלומר אלה שלפחות SEEN מהם נמצא מאחורי מישור הקיר."""
    L = [q for w in rows.values() for q in w]
    real = [q for q in L if q["behind"] >= SEEN]
    of = lambda A: {who: sum(q[who] for q in A) for who in WHO}  # noqa: E731
    return dict(spots=len(L), openings=len(real), kept=of(real), kept_of_all=of(L), rows=rows)


def counter():
    """אחרי הסבב השני, ובלי לשנות את התוצאה שלו: המונה מחפש כתמים כהים בקיר. כמה מהם דלתות וחלונות של המודל,
    ומה נשמר מהם. נקטע וממשיך."""
    from fidelity import spots, tone, walls
    from paint_period import shot

    out = RES / "counter.json"
    rows = read(out)["rows"] if out.exists() else {}
    for n, p, v in same_views():
        k = key_of(p, v)
        if f"{n}/{k}" in rows:
            continue
        s = shot(n, v, p)
        r, d = tone(s.im), np.where(np.isfinite(s.o["depth"]), s.o["depth"], 1e4)
        D = O.with_name("openings_2") / n
        im = {
            who: tone(Image.open(D / f"{f}_{k}.png").convert("RGB")) for who, f in (("raw", "base"), ("held", "paint"))
        }
        c = lambda t, q: float(t[q[0]][q[1]].mean() / t[q[0]][q[2]].mean())  # noqa: E731
        # אותם שני תנאים כמו ב-fidelity.openings
        S = [q for q in spots(r, s.o, walls(s.o), 0.62) if np.median(d[q[0]][q[1]]) - np.median(d[q[0]][q[2]]) > 0.12]
        rows[f"{n}/{k}"] = [
            dict(
                x=(q[0][1].start + q[0][1].stop) // 2,
                y=(q[0][0].start + q[0][0].stop) // 2,
                pixels=int(q[1].sum()),
                behind=round(behind(s.o, s.cam, q), 2),
                **{who: bool(1 - c(t, q) >= 0.5 * (1 - c(r, q))) for who, t in im.items()},
            )
            for q in S
        ]
        write(out, told(rows))
        print(f"{n}/{k}", len(S), "not an opening:", [q for q in rows[f"{n}/{k}"] if q["behind"] < SEEN], flush=True)
    write(out, told(rows))
    print("ALL", {k: v for k, v in told(rows).items() if k != "rows"})


if __name__ == "__main__":
    os.environ.setdefault("RECON_SITES", str(R.parent / "data/restricted/app_sites"))
    sys.path.append(str(R.parent / "06_layout_prior/src"))
    import speed

    speed.fast()
    dict(measure=measure, raw=raw, pairs=pairs, decide=decide, views=views, again=again, counter=counter)[sys.argv[1]]()

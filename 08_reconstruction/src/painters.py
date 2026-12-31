"""איזה מודל מצייר טוב יותר, וכמה חופש לתת לו. קריטריונים: results/painters/criteria.md. כל שלב נקטע וממשיך.

python src/painters.py shots             # מצלם כל מבט פעם אחת, כדי ששני המודלים יקבלו אותה תמונה
python src/painters.py base sd15 xl      # ציור בכל עוצמה, בלי דמויות
python src/painters.py choose            # כמה קווים נשמרו, והעוצמה של כל מודל
python src/painters.py whole             # ציור שלם, עם דמויות, בעוצמה שנבחרה
python src/painters.py pairs             # זוגות בסדר אקראי לשופטים: out/painters/judge_K/
python src/painters.py decide            # קורא את התשובות (out/painters/votes_K.json) ומחליט
"""

import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[1]
O = R / "out/painters"
RES = R / "results/painters"
VIEWS = (
    ("demo_dig", "house", "byzantine_negev"),
    ("demo_dig", "site", "byzantine_negev"),
    ("butler_xix_plan", "house", "byzantine_hauran"),
    ("demo_church", "house", "byzantine_hauran"),
)
MORE = (("demo_church", "front", "byzantine_hauran"), ("butler_xix_plan", "front", "byzantine_hauran"))
STEPS = (0.5, 0.6, 0.7)
WHO = ("sd15", "xl")
JUDGES = 3
LATEST = 15.0  # דקות למבט אחד, כולל הדמויות
tag = lambda v: f"{v[0]}_{v[1]}"
read = lambda p, d=None: json.loads(p.read_text(encoding="utf-8")) if p.exists() else d


def write(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def choose(K, mean=0.9, least=0.8, low=None):
    """K: עוצמה -> כמה קווים נשמרו בכל ציור. העוצמה הגבוהה ביותר שעומדת בכלל. אם אין כזאת: low."""
    ok = [s for s, v in K.items() if sum(v) / len(v) >= mean and min(v) >= least]
    return max(ok) if ok else low


def painter(who):
    import paint, paint_xl

    return (paint if who == "sd15" else paint_xl).pipe()


def shots():
    from paint_period import shot

    for v in VIEWS + MORE:
        t = time.time()
        D = O / tag(v)
        if (D / "shot.npz").exists():
            continue
        s = shot(v[0], v[1], v[2])
        D.mkdir(parents=True, exist_ok=True)
        s.im.save(D / "rgb.png")
        np.savez_compressed(D / "shot.npz", depth=s.o["depth"], mat=s.o["mat"], normal=s.o["normal"])
        write(D / "say.json", s.say)
        print(tag(v), len(s.W), "windows", round(time.time() - t), "s", flush=True)


def base(who, views=VIEWS, steps=STEPS, seed=0):
    """ציור של התמונה כולה, בלי דמויות. הזמן והזיכרון נשמרים ליד הציור."""
    import torch
    from paint_view import content, tiled
    from fidelity import kept

    p, gpu = None, torch.cuda.is_available()
    for v in views:
        D = O / tag(v)
        im = Image.open(D / "rgb.png").convert("RGB")
        o = dict(np.load(D / "shot.npz"))
        f = content(*read(D / "say.json"))
        for s in steps:
            q = D / f"{who}_{s}.png"
            if q.with_suffix(".json").exists():
                continue
            p = p or painter(who)
            gpu and torch.cuda.reset_peak_memory_stats()
            t = time.time()
            a = tiled(p, im, o["depth"], f, s, seed, 1.0, mat=o["mat"])
            a.save(q)
            d = dict(
                kept=kept(o, im, a),
                seconds=round(time.time() - t),
                memory_mb=torch.cuda.max_memory_allocated() >> 20 if gpu else None,
            )
            write(q.with_suffix(".json"), d)
            print(tag(v), who, s, d, flush=True)


def strengths():
    K = {w: {s: [read(O / tag(v) / f"{w}_{s}.json")["kept"] for v in VIEWS] for s in STEPS} for w in WHO}
    c = dict(sd15=choose(K["sd15"], low=min(STEPS)), xl=choose(K["xl"]))
    return K, c


def whole():
    """ציור שלם של כל מודל בעוצמה שלו. הדמויות: SD 1.5 בשני המקרים."""
    from detail import refine
    from paint_period import shot

    _, c = strengths()
    p = None
    for w in WHO:
        if c[w] is not None:
            base(w, VIEWS + MORE, (c[w],))
    for v in VIEWS + MORE:
        D = O / tag(v)
        todo = [w for w in WHO if c[w] is not None and not (D / f"{w}_whole.json").exists()]
        if not todo:
            continue
        s = shot(v[0], v[1], v[2])
        assert (
            np.abs(np.asarray(s.im, float) - np.asarray(Image.open(D / "rgb.png").convert("RGB"), float)).mean() < 2
        ), "האתר השתנה מאז הצילום"
        p = p or painter("sd15")
        for w in todo:
            t = time.time()
            refine(p, Image.open(D / f"{w}_{c[w]}.png"), s.T, s.cam, s.sun, s.W, marks=s.S.marks, dress=s.dress).save(
                D / f"{w}_whole.png"
            )
            d = dict(
                strength=c[w],
                windows=len(s.W),
                seconds=read(D / f"{w}_{c[w]}.json")["seconds"] + round(time.time() - t),
            )
            write(D / f"{w}_whole.json", d)
            print(tag(v), w, d, flush=True)


def pairs(seed=7):
    """לכל שופט תיקייה משלו: התלת-ממד ושני ציורים, A ו-B, בסדר אקראי. המפתח נשמר בנפרד."""
    r = np.random.default_rng(seed)
    key = {}
    for j in range(1, JUDGES + 1):
        D = O / f"judge_{j}"
        D.mkdir(exist_ok=True)
        for i, k in enumerate(r.permutation(len(VIEWS + MORE)), 1):
            v = (VIEWS + MORE)[k]
            a = r.permutation(WHO).tolist()
            key[f"{j}/{i}"] = dict(view=tag(v), A=a[0], B=a[1])
            for n, f in (("model", "rgb.png"), ("A", f"{a[0]}_whole.png"), ("B", f"{a[1]}_whole.png")):
                Image.open(O / tag(v) / f).convert("RGB").resize((1152, 768), Image.LANCZOS).save(
                    D / f"{i}_{n}.jpg", quality=93
                )
    write(O / "key.json", key)
    print("pairs", len(key))


def verdict(key, votes, took, strength):
    """key: שופט/זוג -> מה כל אות. votes: אותם מפתחות -> dict(nicer, changed). took: מודל -> דקות לכל מבט.
    strength: העוצמה של כל מודל."""
    nicer = [key[k].get(q["nicer"]) for k, q in votes.items()]
    worse = {w: 0 for w in WHO}
    for v in {q["view"] for q in key.values()}:
        c = [key[k].get(q["changed"]) for k, q in votes.items() if key[k]["view"] == v]
        for w in WHO:
            worse[w] += c.count(w) > len(c) / 2
    n = nicer.count("xl")
    ok = {
        "P-1": len(took["xl"]) == len(VIEWS + MORE) and max(took["xl"]) <= LATEST,
        "P-2": strength["xl"] is not None,
        "P-3": n >= 2 / 3 * len(key),
        "P-4": worse["xl"] <= worse["sd15"],
    }
    return dict(
        votes=len(key),
        nicer={w: nicer.count(w) for w in WHO} | {"same": nicer.count(None)},
        changed_views=worse,
        minutes=took,
        strength=strength,
        **{"pass": ok},
        painter="xl" if all(ok.values()) else "sd15",
    )


def decide():
    K, c = strengths()
    key = read(O / "key.json")
    V = {f"{j}/{i}": q for j in range(1, JUDGES + 1) for i, q in read(O / f"votes_{j}.json").items()}
    assert set(V) == set(key), "חסרות תשובות"
    took = {w: [round(read(O / tag(v) / f"{w}_whole.json")["seconds"] / 60, 1) for v in VIEWS + MORE] for w in WHO}
    q = dict(
        kept={w: {str(s): v for s, v in K[w].items()} for w in WHO},
        **verdict(key, V, took, c),
        views=[tag(v) for v in VIEWS + MORE],
        answers=[dict(key[k], judge=k[0], **q) for k, q in V.items()],
    )
    write(RES / "results.json", q)
    print("RESULT", json.dumps({k: v for k, v in q.items() if k != "answers"}))


if __name__ == "__main__":
    sys.path.append(str(R.parent / "06_layout_prior/src"))
    import speed

    speed.fast()
    a = sys.argv[1]
    if a == "base":
        [base(w) for w in sys.argv[2:] or WHO]
    elif a == "choose":
        K, c = strengths()
        print("RESULT", {w: {s: [round(x, 3) for x in v] for s, v in K[w].items()} for w in WHO}, "chosen", c)
    else:
        dict(shots=shots, whole=whole, pairs=pairs, decide=decide)[a]()

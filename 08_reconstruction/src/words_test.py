"""האם המערכת יודעת איזה חדר בתוכנית הוא החדר שהטקסט מתאר? קריטריונים: results/match/criteria.md

  python src/words_test.py write dev|test
      # מודל שפה מקומי מתאר במילים חדרים של מבנים אמיתיים, והיישום קורא את מה שכתב
  python src/words_test.py score dev|test

המתאר מקבל טבלה של כל חדרי המבנה, כותב משפט על כל אחד מהחדרים שהוגרלו, ולא מקבל שום מידע על הדרך שבה מחפשים
אותם. התשובה הנכונה ידועה, כי היא זו שהוגרלה.
"""

import json, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src"), str(R.parent / "02_layout_pipeline/src")]
import describe as ds, match as mt, report as rp

O = R / "out/match"
RES = R / "results/match"
MODEL, SEED, MANY = "gemma4:26b", 83, 4
WRITE = """You are an archaeologist writing the architectural description in an excavation report. The reader has the plan of the building in hand.
You get a table of all the rooms of one building, measured on the plan, and a list of rooms to describe.
Write exactly one sentence for each room on the list, in the order of the list. From the sentence alone the reader must be able to tell which room you mean.
Write the way excavation reports do. Useful things to say: whether the room is large or small compared with the others, its shape when it is special (square, long and narrow), where in the building it is (on the north, in the southwest corner), or on which side of a room that you have already described it is.
Do not write any number or measurement. Do not mention the letters, the table or the plan. Do not describe finds or functions."""
FIND = """You get a table of all the rooms of one building, measured on its plan, and numbered sentences from an excavation report. Each sentence describes one room.
For each sentence give the letter of the room it describes. A sentence can refer to a room that was described before it. If you cannot tell which room it is, give an empty string."""
S = dict(type="string")


def obj(**k):
    return dict(type="object", properties=k, required=list(k))


def ask(system, user, schema, n=900):
    from extract_layout_local import chat

    return json.loads(
        chat(MODEL, [dict(role="system", content=system), dict(role="user", content=user)], schema, 8192, 1800, n)[
            "message"
        ]["content"]
    )


def houses(part):
    """[(שם, קבוצה, תוכנית)] של מבנים עם 3 עד 16 חדרים. dev: 42 בתי הפיתוח. test: 50 מבני המבחן."""
    if part == "dev":
        import dev_dig as V

        H = [(f"{k}_{i}", k, x) for k, X in V.sets().items() if k != "synthetic" for i, x in enumerate(X)]
    else:
        from groups_data import real
        import train_groups as G

        H = [
            (re.sub(r"\W", "_", f"{s}_{i}"), g, x)
            for s, (g, X, ids) in real().items()
            if s in G.SITES
            for i, x in zip(ids, X)
        ]
    return [
        (n, g, tuple(np.asarray(a) > 0 for a in x))
        for n, g, x in H
        if 3 <= len(mt.rooms(tuple(np.asarray(a) > 0 for a in x))) <= 16
    ]


def table(t, Q, names):
    """הטבלה שמודל השפה מקבל: גודל, מקום ומי ליד מי. names: אות לכל חדר."""
    y, x = np.where(t[0] | t[1] | t[2])
    m = lambda v: f"{v * 0.25:.1f} m"
    o = [
        f"The building is {m(np.ptp(x) + 1)} from west to east and {m(np.ptp(y) + 1)} from north to south. North is up."
    ]
    side = lambda a, b: (
        lambda v: (
            "".join(("north" if v[1] < 0 else "south",) if abs(v[1]) > 0.4 * np.hypot(*v) else ())
            + "".join(("west" if v[0] < 0 else "east",) if abs(v[0]) > 0.4 * np.hypot(*v) else ())
        )
    )(b["mid"] - a["mid"])
    for i in np.argsort(names):
        r = Q[i]
        near = [
            f"{names[j]} ({side(r, q)})" for j, q in enumerate(Q) if j != i and q["far"][r["mask"]].min() * 0.25 <= 1.5
        ]
        o.append(
            f"Room {names[i]}: {r['long']:.1f} x {r['short']:.1f} m, area {r['area']:.0f} m2. Its middle is {m(r['mid'][0] - x.min())} from the west end and {m(r['mid'][1] - y.min())} from the north end."
            + (f" Next to: {', '.join(near)}." if near else "")
        )
    if t[2].sum() > 60:
        cy, cx = np.argwhere(t[2]).mean(0)
        o.append(
            f"There is also an open court. Its middle is {m(cx - x.min())} from the west end and {m(cy - y.min())} from the north end."
        )
    return "\n".join(o)


def names(n, r):
    return [chr(65 + i) for i in r.permutation(n)]


def write(part):
    O.mkdir(parents=True, exist_ok=True)
    H = houses(part)
    print(part, len(H), "buildings", flush=True)
    for k, (n, g, t) in enumerate(H):
        f = O / f"{part}_{n}.json"
        if f.exists():
            continue
        t0 = time.time()
        r = np.random.default_rng([SEED, k, part == "test"])
        Q = mt.rooms(t)
        L = names(len(Q), r)
        pick = [int(i) for i in r.permutation(len(Q))[:MANY]]
        a = ask(
            WRITE,
            table(t, Q, L) + f"\n\nRooms to describe, in this order: {', '.join(L[i] for i in pick)}.",
            obj(rooms=dict(type="array", items=obj(letter=S, sentence=S), minItems=len(pick), maxItems=len(pick))),
        )
        T = [re.sub(r"\s+", " ", q["sentence"]).strip() for q in a["rooms"]]
        T = [s if s.endswith(".") else s + "." for s in T]
        text = " ".join(T)
        F, bad, raw = rp.read(text, 1)
        B = names(len(Q), r)
        z = ask(
            FIND,
            table(t, Q, B) + "\n\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(T, 1)),
            obj(
                answers=dict(
                    type="array", items=obj(sentence=dict(type="integer"), letter=S), minItems=len(T), maxItems=len(T)
                )
            ),
        )
        z = {q["sentence"]: q["letter"].strip().upper()[-1:] for q in z["answers"]}
        f.write_text(
            json.dumps(
                dict(
                    name=n,
                    group=str(g),
                    rooms=len(Q),
                    pick=pick,
                    order=[q["letter"] for q in a["rooms"]] == [L[i] for i in pick],
                    text=T,
                    facts=F,
                    raw=raw,
                    find=[B.index(z[i]) if z.get(i) in B else None for i in range(1, len(T) + 1)],
                ),
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"{k + 1}/{len(H)}", n, len(Q), "rooms", len(F), "facts", f"{time.time() - t0:.0f}s", flush=True)


def place(e, Q):
    """השוואה פשוטה: רק הצד בבניין שכתוב, בלי גודל, בלי צורה ובלי היחס לחדרים אחרים. החדרים הקיצוניים ביותר
    בצד הזה, ובלי צד אין תשובה."""
    d = next((d for d, _ in e["places"] if d != "center"), "")
    return (
        tuple(sorted(range(len(Q)), key=lambda i: -min(float(Q[i]["at"] @ mt.WAY[k]) for k in d))[: e["n"]])
        if d and e["n"]
        else None
    )


def facts(z):
    """העובדות כמו שהיישום מפיק אותן מהתשובה של מודל השפה, לפי הכללים כפי שהם היום."""
    text = " ".join(z["text"])
    F, _ = rp.verified(z["raw"], text, 1)
    return rp.merge(ds.whole(text, F + rp.skipped(text, F, 1)))[0]


def judge(z, t, sizes=None):
    """{שיטה: {מספר המשפט: נכון}} לכל תשובה שניתנה. sizes: גרעין, ואז לכל חדר מצורפות גם המידות שלו, בסטייה של
    5%. שתי תשובות שונות לאותו משפט: טעות."""
    Q = mt.rooms(t)
    at = {q["id"]: i for i, q in enumerate(Q)}
    T = [rp.norm(s) for s in z["text"]]
    U = facts(z)
    where = lambda q: next((i for i, s in enumerate(T) if rp.norm(q).strip(" .") in s), None)
    r = np.random.default_rng(sizes or 0)
    o = {a: {} for a in WAYS}
    if sizes is not None:
        U = [
            dict(
                f,
                v=[
                    float(v)
                    for v in np.array([Q[z["pick"][k]]["long"], Q[z["pick"][k]]["short"]])
                    * (1 + 0.05 * r.standard_normal(2))
                ],
            )
            if f["kind"] == "room" and (k := where(f["quote"])) is not None
            else f
            for f in U
        ]
    for a, k, v in (
        [("link", where(e["quote"]), {at[q["id"]] for q in S_}) for e, S_ in mt.link(t, U)]
        + [("place", where(e["quote"]), set(p)) for e in mt.told(U) if not e["hidden"] and (p := place(e, Q))]
        + [("model", i, {v}) for i, v in enumerate(z["find"]) if v is not None]
    ):
        if k is not None:
            o[a].setdefault(k, set()).update(v)
    o["both"] = {k: v for k, v in o["link"].items() if o["model"].get(k) == v}
    return {a: {k: v == {z["pick"][k]} for k, v in q.items()} for a, q in o.items()}


WAYS = "link", "place", "model", "both"


def score(part):
    """הטבלה, עם רווחים של 90% לפי דגימה חוזרת של מבנים. pick: השיטה שהכלל שנרשם מראש בוחר על מבני הפיתוח."""
    H = houses(part)
    Z = [(json.loads((O / f"{part}_{n}.json").read_text(encoding="utf-8")), t) for n, _, t in H]
    r = np.random.default_rng(0)
    res = {}
    I = r.integers(len(Z), size=(4000, len(Z)))
    q90 = lambda v: [round(float(x), 3) for x in np.nanquantile(v, [0.05, 0.95])]
    keep = {}
    for tag, sz in (("words", None), ("words and sizes", 5)):
        J = [judge(z, t, sz) for z, t in Z]
        for a in WAYS if sz is None else ("link",):
            c = np.array(
                [[sum(j[a].values()), len(j[a]) - sum(j[a].values()), len(z["pick"])] for j, (z, _) in zip(J, Z)]
            )
            q, s = c[I].sum(1), c.sum(0)
            sure = q[:, 0] / np.maximum(1, q[:, 0] + q[:, 1])
            keep[a, tag] = sure, s[0] / max(1, s[0] + s[1])
            res[f"{a}: {tag}"] = dict(
                right=int(s[0]),
                wrong=int(s[1]),
                of=int(s[2]),
                sure=round(float(keep[a, tag][1]), 3),
                sure_90=q90(sure),
                found=round(float(s[0] / s[2]), 3),
                found_90=q90(q[:, 0] / q[:, 2]),
            )
            print(f"{a}: {tag}", res[f"{a}: {tag}"], flush=True)
    if part == "dev":
        w = {a: res[f"{a}: words"] for a in ("link", "model", "both")}
        ok = {a: v for a, v in w.items() if v["sure"] >= 0.9}
        res["pick"] = max(ok, key=lambda a: ok[a]["found"]) if ok else max(w, key=lambda a: w[a]["sure"])
    else:
        a = json.loads((RES / "dev.json").read_text(encoding="utf-8"))["pick"]
        v, m = res[f"{a}: words"], res["link: words and sizes"]
        d = keep[a, "words"][0] - keep["place", "words"][0]
        res.update(
            pick=a,
            over_place=dict(diff=round(float(keep[a, "words"][1] - keep["place", "words"][1]), 3), diff_90=q90(d)),
        )
        res["pass"] = {
            "M-1": v["sure"] >= 0.85,
            "M-2": v["found"] >= 0.4,
            "M-3": res["over_place"]["diff_90"][0] > 0,
            "M-4": m["sure"] >= 0.9 and m["found"] >= 0.6,
        }
    res["buildings"] = len(H)
    print({k: v for k, v in res.items() if ":" not in k})
    (RES / f"{part}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    dict(write=write, score=score)[sys.argv[1]](sys.argv[2])

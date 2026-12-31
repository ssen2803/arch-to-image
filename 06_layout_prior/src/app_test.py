"""השלמה במצב של היישום: ידועים רק הקירות שנמצאו. לא ידוע מה נחפר ואיפה המבנה יושב. קריטריונים:
results/app_v4/criteria_2.md, criteria_3.md

python src/app_test.py dev facts_v3_s0:hull:128 plain_v4_s0 plain_v4_s0+facts_v3_s0@800      ציון על מבני הפיתוח.
                    שם = דיפוזיה מרעש. plain_... = הרשת הרגילה לבדה, בכל הספים. שם+שם@צעד = שתיהן יחד. אחרי
                    נקודתיים: הכלל ל"מה נחפר", צלע הרשת, ו-worn: הקירות שנמצאו שבורים ועבים
python src/app_test.py network
    איזו רשת רגילה נכנסת ליישום, plain_v4 או plain_v5 -> choice_3.json
python src/app_test.py hide
    עד כמה הכלל הפשוט ממשיך קיר כשמסתירים חלק מחפירה, על בתי הפיתוח -> dev_hide.json
python src/app_test.py choose                                    הבחירות של כל הזרועות, לפי מבני הפיתוח -> choice_2.json
python src/app_test.py painter
    האם הדיפוזיה החדשה (facts_v5) מחליפה את facts_v3 -> choice_draw.json
python src/app_test.py views
    האם הניחוש הוא ממוצע על שמונה כיוונים -> choice_views.json
python src/app_test.py extend before single app                  זרועות המבחן, כל אחת לקובץ משלה
python src/app_test.py score
python src/app_test.py real
    אותן שיטות על התוכניות של חפירות אמיתיות. יוצאים ממוצעים בלבד -> real.json
"""

import json, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage as ni

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import eval_dig as E, lines, mean_start as H, real_dig as RD, train_groups as G, train_period as tp
from eval_place import B, back, middle, pick
from from_plan import put
from place_test import RULES
from why_real import rough

O, W, K, S4 = E.ROOT / "results/app_v4", E.ROOT / "runs/app_v4", 8, 160
TH = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)


def read(n):
    f = O / n
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def write(n, q):
    O.mkdir(parents=True, exist_ok=True)
    (O / n).write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")


def parts(a):
    n, *r = a.split(":")
    return n, r[0] if r else "walls", int(r[1]) if len(r) > 1 else S4


def given(w, rule, N):
    """מה שהמודל רואה: הקירות, ומה שהכלל מכריז שנחפר. החלק שנמצא באמצע רשת בצלע N."""
    return middle(np.stack([w, RULES[rule](w, w) | w]), N)


def kind(n):
    return "pair" if "@" in n else "plain" if n.startswith(("plain", "regress")) else "noise"


def draw(m, V, F, k, N, seed=78):
    """V: [(קלט, הזזה)]. מחזיר (מקרים, דגימות, 3, N, N)."""
    from facts_model import Bound

    b = 64 if N <= 128 else 40 if N <= 160 else 24
    tp.N = N
    C = np.stack([c for c, _ in V])
    return (
        H.sample(m, C, F, k, seed, 50, b)
        if isinstance(m, H.Pair)
        else tp.sample(Bound(m, F, k, 50, b), C, k, seed, 50, b)
    )


def guess(m, V, F, th):
    """הרשת הרגילה לבדה: (מקרים, 1, 3, N, N). th: סף אחד, או רשימה, ואז (מקרים, ספים, 3, N, N)."""
    C = np.stack([c for c, _ in V])
    p = H.prob(m, C, F)
    return np.stack([np.stack([E.binary(a, t, c) for t in np.atleast_1d(th)]) for a, c in zip(p, C)])


def big(a):
    return back(a, (0, 0))  # מבנה ברשת של 32 מ' -> לוח הניקוד


def line(w, d, v, t):
    """F1 בכל מקום חוץ מהקירות שנמצאו."""
    f = lines.f1(back(w, d) | big(v), big(t), ~big(v))
    return f[0] if f else np.nan


def simple(w, one):
    return RD.extend(np.stack([w, w]), 24, one)


def dev(names):
    import dev_dig as V

    Q = V.cases({k: v for k, v in V.sets().items() if k != "synthetic"})
    J = read("dev.json")
    F = np.stack([q[4] for q in Q])
    by = [np.array([q[n] for q in Q]) for n in (0, 1)]
    tab = lambda e: dict(
        real=round(float(np.nanmean(e)), 4),
        **{str(a): round(float(np.nanmean(e[u == a])), 3) for u in by for a in dict.fromkeys(u)},
    )
    if "extend" not in J:
        T = {
            one: tab(
                np.array(
                    [
                        line(
                            *(lambda c, d: (simple(c[0], one), d))(*middle(np.stack([q[2][0]] * 2), S4)),
                            q[2][0],
                            q[3][0],
                        )
                        for q in Q
                    ]
                )
            )
            for one in (4, 8, 12, 18, 24, 36, 48)
        }
        b = max(T, key=lambda o: T[o]["real"])
        J["extend"] = dict(T[b], choice=b, all={o: v["real"] for o, v in T.items()})
        print("extend", J["extend"], flush=True)
        write("dev.json", J)
    for a in names:
        n, rule, N = parts(a)
        worn = a.endswith(":worn")
        key = f"{n}:{rule}:{N}" + ":worn" * worn
        if key in J:
            print(key, "done before")
            continue
        t = time.time()
        m = H.load(n, N)
        V_ = [rough(q[2][0], np.random.default_rng([9, i])) if worn else q[2][0] for i, q in enumerate(Q)]
        I = [given(v, rule, N) for v in V_]
        J[key] = {}
        L = kind(n) == "plain"
        for u, f in (("bare", np.zeros_like(F)), ("facts", F)):
            P = guess(m, I, f, TH) if L else draw(m, I, f, 4, N)
            e = np.array([[line(p[0], d, v, q[3][0]) for p in x] for x, (_, d), v, q in zip(P, I, V_, Q)])
            b = int(np.nanmean(e, 0).argmax()) if L else None
            k = [b] * len(Q) if L else [pick(x, c, g) for x, (c, _), g in zip(P, I, f)]
            J[key][u] = dict(
                tab(e[np.arange(len(Q)), k]),
                mean=round(float(np.nanmean(e)), 4),
                top=round(float(np.nanmean(np.nanmax(np.where(np.isnan(e), -1, e), 1))), 4),
                **({"by threshold": dict(zip(map(str, TH), np.nanmean(e, 0).round(4).tolist()))} if L else {}),
            )
            print(key, u, J[key][u], f"{time.time() - t:.0f}s", flush=True)
        write("dev.json", J)


def network():
    """איזו רשת רגילה נכנסת ליישום: plain_v5 או plain_v4 (criteria_3.md). -> choice_3.json
    threshold: הסף לחפירות של המבחן, שבהן הקירות נקיים. threshold_both: הסף לחפירות אמיתיות, לפי "נקי" ו"שבור"
    יחד. אותו כלל לשתי הרשתות."""
    J = read("dev.json")
    f = lambda k: (J[k]["bare"]["real"] + J[k]["facts"]["real"]) / 2
    q = {
        n: {
            k.split(":")[0]: dict(clean=round(f(k), 4), worn=round(f(k + ":worn"), 4))
            for k in J
            if k.startswith(n) and "+" not in k and k.endswith(f":walls:{S4}") and k + ":worn" in J
        }
        for n in ("plain_v4", "plain_v5")
    }
    cut = lambda k, S: float(
        max(
            TH,
            key=lambda t: sum(J[f"{k}:walls:{S4}{w}"][u]["by threshold"][str(t)] for w in S for u in ("bare", "facts")),
        )
    )
    a = max(q["plain_v4"], key=lambda k: q["plain_v4"][k]["clean"])
    b = max(q["plain_v5"], key=lambda k: sum(q["plain_v5"][k].values())) if q["plain_v5"] else None
    x, y = q["plain_v4"][a], q["plain_v5"].get(b)
    new = bool(b and y["worn"] - x["worn"] >= 0.02 and y["clean"] - x["clean"] >= -0.01)
    write(
        "choice_3.json",
        dict(
            net=b if new else a,
            old=a,
            new=b,
            replaced=new,
            **{
                n: {k: cut(k, S) for k in (a, b) if k}
                for n, S in (("threshold", ("",)), ("threshold_both", ("", ":worn")))
            },
            table=q,
        ),
    )
    print("NETWORK", b if new else a, q)


def choose():
    """לכל זרוע: הציון הגבוה ביותר של ההצעה המוצגת, ממוצע של בלי עובדות ועם עובדות. בשתי הרשתות: הצעד הגבוה
    ביותר שרחוק עד 0.01 מהטוב ביותר.
    ל-before נבחר גם הכלל "מה נחפר", כמו שנרשם. single ו-app נבחנות עם קירות בלבד: בחירה של כלל אחר בשבילן לא
    נרשמה מראש."""
    J = read("dev.json")
    net = read("choice_3.json")["net"]
    s = {
        k: round((v["bare"]["real"] + v["facts"]["real"]) / 2, 4)
        for k, v in J.items()
        if "bare" in v and not k.endswith(":worn")
    }
    of = lambda t: {k: v for k, v in s.items() if kind(k) == t}
    top = lambda q: max(q, key=q.get)
    o = dict(
        before=top({k: v for k, v in of("noise").items() if k.startswith("facts_v3")}),
        single=top({k: v for k, v in of("plain").items() if k.startswith(net + ":walls:")}),
    )
    o["threshold"] = read("choice_3.json")["threshold"][net]
    q = {k: v for k, v in of("pair").items() if k.startswith(net + "+") and ":walls:" in k}
    b = max(q.values())
    o["app"] = max((k for k, v in q.items() if v >= b - 0.01), key=lambda k: (H.nets(parts(k)[0])[1], q[k]))
    write("choice_2.json", dict(o, scores=s))
    print("CHOICE", o, s)


def four(Q, F, names):
    """הציון של ההצעה שמוצגת, לכל מקרה, בארבעה מצבים: {(clean או worn, bare או facts, שם): וקטור}."""
    e, t0 = {}, time.time()
    for w in ("clean", "worn"):
        W_ = found(Q, w)
        for u, f in (("bare", np.zeros_like(F)), ("facts", F)):
            for a in names:
                n, rule, N = parts(a)
                I = [given(v, rule, N) for v in W_]
                e[w, u, a] = np.array(
                    [
                        line(x[pick(x, c, g)][0], d, v, q[3][0])
                        for x, (c, d), g, v, q in zip(draw(H.load(n, N), I, f, 4, N), I, f, W_, Q)
                    ]
                )
            print(
                w,
                u,
                {a: round(float(np.nanmean(e[w, u, a])), 4) for a in names},
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    return e


def found(Q, w):
    return [
        rough(q[2][0], np.random.default_rng([9, i])) if w == "worn" else q[2][0] for i, q in enumerate(Q)
    ]  # הקירות שנמצאו, נקיים או שבורים


def better(e, a, b, Q):
    """b פחות a, ממוצע של ארבעת המצבים, ורווח 90% לפי מבנים. ok: הגבול התחתון מעל 0."""
    of = np.unique([f"{q[0]}:{i // 3}" for i, q in enumerate(Q)], return_inverse=True)[1]
    d = np.mean([e[(*s, b)] - e[(*s, a)] for s in {k[:2] for k in e}], 0)
    g = np.array([np.nanmean(d[of == i]) for i in range(of.max() + 1)])
    r = np.random.default_rng(0)
    lo, hi = np.quantile([g[r.integers(len(g), size=len(g))].mean() for _ in range(4000)], [0.05, 0.95])
    return dict(
        gain=round(float(g.mean()), 4),
        lo=round(float(lo), 4),
        hi=round(float(hi), 4),
        ok=bool(lo > 0),
        shown={
            " ".join(k[:2]): {n: round(float(np.nanmean(e[(*k[:2], n)])), 4) for n in (a, b)} for k in e if k[2] == a
        },
    )


def buildings():
    import dev_dig as V

    Q = V.cases({n: v for n, v in V.sets().items() if n != "synthetic"})
    return Q, np.stack([q[4] for q in Q])


def painter(new="facts_v5_s0", steps=(999, 900, 800, 700, 600)):
    """האם הדיפוזיה שאומנה על קירות שבורים ורואה את הניחוש מחליפה את facts_v3 (criteria_2.md, תוספת מ-12:02).
    -> choice_draw.json, ואם כן app ב-choice_2.json מתעדכן."""
    c2, net = read("choice_2.json"), read("choice_3.json")["net"]
    assert "views" not in c2 and "draw" not in c2, "chosen already. To choose again, start from: app_test.py choose"
    name = lambda t: f"{net}+{new}@{t}"
    dev([name(t) for t in steps])
    J = read("dev.json")
    s = {
        t: (J[f"{name(t)}:walls:{S4}"]["bare"]["real"] + J[f"{name(t)}:walls:{S4}"]["facts"]["real"]) / 2 for t in steps
    }
    t = max(k for k, v in s.items() if v >= max(s.values()) - 0.01)
    b = f"{name(t)}:walls:{S4}"
    Q, F = buildings()
    o = better(four(Q, F, (c2["app"], b)), c2["app"], b, Q)
    write("choice_draw.json", dict(o, old=c2["app"], new=b, steps={str(k): round(v, 4) for k, v in s.items()}))
    c2.update(app=b if o["ok"] else c2["app"], draw=new if o["ok"] else "facts_v3_s0")
    write("choice_2.json", c2)
    print("PAINTER", c2["draw"], o, c2["app"])


def views(k=8):
    """האם הניחוש של הרשת הרגילה הוא ממוצע על k כיוונים (criteria_2.md, תוספת מ-11:32). -> choice_views.json,
    ואם כן, השמות והספים ב-choice_2.json וב-choice_3.json מתעדכנים."""
    c2, c3 = read("choice_2.json"), read("choice_3.json")
    assert "views" not in c2, "chosen already. To choose again, start from: app_test.py choose"
    (n, rule, N), (Q, F) = parts(c2["app"]), buildings()
    x = lambda a: a and f"{a}x{k}"
    b = f"{x(n)}:{rule}:{N}"
    o = better(four(Q, F, (c2["app"], b)), c2["app"], b, Q)
    nets_, cut = [a for a in dict.fromkeys((c3["net"], c3["old"], c3["new"])) if a], {}
    for w in ("clean", "worn") if o["ok"] else ():
        W_ = found(Q, w)
        I = [given(v, "walls", S4) for v in W_]
        for a in nets_:
            cut[w, a] = (
                np.sum(
                    [
                        np.nanmean(
                            [
                                [line(p[0], d, v, q[3][0]) for p in y]
                                for y, (_, d), v, q in zip(guess(H.load(x(a), S4), I, f, TH), I, W_, Q)
                            ],
                            0,
                        )
                        for f in (np.zeros_like(F), F)
                    ],
                    0,
                )
                / 2
            )
    write(
        "choice_views.json",
        dict(
            o,
            views=k if o["ok"] else 1,
            single={f"{w} {a}": dict(zip(map(str, TH), v.round(4).tolist())) for (w, a), v in cut.items()},
        ),
    )
    c2["views"] = c3["views"] = k if o["ok"] else 1
    if o["ok"]:
        th = lambda a, S: float(TH[int(sum(cut[w, a] for w in S).argmax())])
        c3.update(
            net=x(c3["net"]),
            old=x(c3["old"]),
            new=x(c3["new"]),
            threshold={x(a): th(a, ("clean",)) for a in nets_},
            threshold_both={x(a): th(a, ("clean", "worn")) for a in nets_},
        )
        c2.update(app=b, single=f"{c3['net']}:walls:{S4}", threshold=c3["threshold"][c3["net"]])
    write("choice_2.json", c2)
    write("choice_3.json", c3)
    print("VIEWS", c2["views"], o, c2["app"], c2["single"], c2["threshold"])


def hide():
    """האורך של הכלל הפשוט לבדיקה על חפירות אמיתיות. שם מסתירים חלק ממה שנחפר, ולכן הוא נבחר באותה הסתרה, על
    בתי הפיתוח של שבטה, כשרואים מה שהיישום רואה. האורך שנבחר ב-dev הוא לחפירה שרואים בה רק חלק מהמבנה. ->
    dev_hide.json"""
    from period_data import shivta

    Q = [(*RD.hide(x[0], [40, i, s]), x[0]) for i, x in enumerate(shivta(False)[0]) for s in range(2)]
    I = [given(c[0], "closed", S4) for c, _, _ in Q]
    S = {
        one: round(
            float(
                np.nanmean(
                    [
                        (lines.f1(back(simple(v[0], one), d) | big(c[0]), big(t), big(m)) or [np.nan])[0]
                        for (v, d), (c, m, t) in zip(I, Q)
                    ]
                )
            ),
            4,
        )
        for one in (4, 8, 12, 18, 24, 36, 48)
    }
    b = max(S, key=S.get)
    write("dev_hide.json", dict(choice=b, all=S))
    print("HIDE", b, S)


def arm(name):
    t0 = time.time()
    W.mkdir(parents=True, exist_ok=True)
    m = None
    one = read("dev.json")["extend"]["choice"] if name == "extend" else None
    o = read("choice_2.json")
    n, rule, N = parts(o[name]) if name != "extend" else ("", "walls", S4)
    for s, g, X, ids, M, F in E.sites():
        f = W / f"{name}_{s}.npz"
        if f.exists():
            print(name, s, "exists")
            continue
        I = [given(c[0], rule, N) for _, c in M]
        D = np.array([d for _, d in I])
        z = {}
        if name == "extend":
            P = np.stack([np.stack([simple(c[0], one)] * 3)[None] for c, _ in I])
        elif name == "single":
            m = m or H.load(n, N)
            P = guess(m, I, F, o["threshold"])
        else:
            m = m or H.load(n, N)
            P = draw(m, I, F, K, N)
            z = dict(pick=np.array([pick(p, c, q) for p, (c, _), q in zip(P, I, F)]))
        np.savez_compressed(f, P=np.packbits(P, axis=-1), shift=D, side=N, **z)
        print(name, s, P.shape, f"{time.time() - t0:.0f}s", flush=True)


def whole(p, d, v):
    """ההצעה והקירות שנמצאו, על לוח הניקוד: (קירות, מה שהם סוגרים, חצר)."""
    w = back(p[0], d) | big(v)
    return np.stack([w, E.full(w)[1] | back(p[1], d), back(p[2], d)])


def trust(P, d, k, v, t):
    """הקירות של ההצעה שמוצגת (k), רחוק מהקירות שנמצאו: בכמה מההצעות יש שם קיר עד חצי מטר, וכמה פעמים יש שם
    קיר באמת. זה המספר שהיישום מראה על כל קיר. מחזיר (מספר ההצעות, 2)."""
    V = [back(p[0], d) for p in P]
    n = np.sum([q.any() & (ni.distance_transform_edt(~q) <= 2) for q in V], 0)
    m = V[k] & (ni.distance_transform_edt(~big(v)) > 3)
    near = ni.distance_transform_edt(~big(t)) <= 2
    return np.array([[h.sum(), (h & near).sum()] for h in (m & (n == u + 1) for u in range(len(V)))])


def score():
    R, cal, share = {}, np.zeros((K, 2)), {}
    A = [a for a in ("extend", "before", "single", "app") if all((W / f"{a}_{s}.npz").exists() for s in G.SITES)]
    for s, g, X, ids, M, F in E.sites():
        r = R[s] = dict(group=g)
        for a in A:
            z = np.load(W / f"{a}_{s}.npz")
            N = int(z["side"])
            P = np.unpackbits(z["P"], axis=-1)[..., :N].astype(bool)
            q = {}
            T = [E.compartments(x[0], x[1] | x[0]) for x in X]
            for j, (i, c) in enumerate(M):
                e = [line(p[0], z["shift"][j], c[0], X[i][0]) for p in P[j]]
                k = int(z["pick"][j]) if "pick" in z else 0
                q.setdefault("pick", {}).setdefault(i, []).append(e[k])
                q.setdefault("mean", {}).setdefault(i, []).append(np.mean(e))
                q.setdefault("top", {}).setdefault(i, []).append(np.max(e))
                t, L, ids_ = whole(P[j, k], z["shift"][j], c[0]), *T[i][:2]
                h = E.found(t, put(L, (B - 128) // 2, (B - 128) // 2, B, np.int32), ids_, ~big(c[1]))
                q.setdefault("found", {}).setdefault(i, []).append(np.nan if h is None else h)
                q.setdefault("rooms", {}).setdefault(i, []).append(E.closed(t, len(ids_)))
                if a in ("before", "app"):
                    share[a] = share.get(a, 0) + trust(P[j], z["shift"][j], k, c[0], X[i][0])
                if (
                    a == "app"
                ):  # כמו V-7: תא שכל הדגימות מציירות בו קיר, רחוק מהקירות שנמצאו, ויש קיר אמיתי עד חצי מטר ממנו
                    n = np.sum([back(p[0], z["shift"][j]) for p in P[j]], 0)
                    far = ni.distance_transform_edt(~big(c[0])) > 3
                    near = ni.distance_transform_edt(~big(X[i][0])) <= 2
                    for u in range(K):
                        h = far & (n == u + 1)
                        cal[u] += h.sum(), (h & near).sum()
            r[a] = {
                u: [float(np.nanmean(v[i])) if np.isfinite(v[i]).any() else None for i in range(len(X))]
                for u, v in q.items()
            }
        print(s, {a: round(float(np.mean([v for v in r[a]["pick"] if v is not None])), 3) for a in A}, flush=True)
    by = lambda f: [[x for s in G.SITES if R[s]["group"] == g for x in f(R[s])] for g in range(1, 5)]
    d = lambda a, b, u="pick": G.strat(
        by(lambda r: [x - y for x, y in zip(r[a][u], r[b][u]) if x is not None and y is not None])
    )
    m = lambda a, u: round(float(np.mean([np.mean([x for x in v if x is not None]) for v in by(lambda r: r[a][u])])), 3)
    V = {}
    if {"app", "before"} <= set(A):
        q = d("app", "before")
        V["W-1"] = dict(q, ok=bool(q["diff"] >= 0.03 and q["lo"] > 0))
    if {"app", "extend"} <= set(A):
        q = d("app", "extend")
        V["W-2"] = dict(q, ok=bool(q["diff"] >= 0.05 and q["lo"] > 0))
        r = float(cal[-1, 1] / max(1, cal[-1, 0]))
        V["W-3"] = dict(right=r, n=int(cal[-1, 0]), ok=bool(r >= 0.85))
    if {"app", "single"} <= set(A):
        q = d("app", "single")
        V["W-4"] = dict(q, ok=bool(q["lo"] > -0.02))
        q = d("app", "single", "found")
        V["W-5"] = dict(q, ok=bool(q["lo"] > 0))
    T = {a: {u: m(a, u) for u in ("pick", "mean", "top", "found", "rooms")} for a in A}
    print(json.dumps(T), "VERDICT", json.dumps(V))
    write(
        "results_2.json",
        dict(
            means=T,
            verdict=V,
            agreement=[dict(n=int(n), right=round(float(k / max(1, n)), 3)) for n, k in cal],
            share={a: [dict(n=int(n), right=round(float(k / max(1, n)), 3)) for n, k in q] for a, q in share.items()},
            choice=read("choice_2.json"),
            rows=R,
        ),
    )


def real():
    """R-1, R-2: באזור שהוסתר בתוכניות של חפירות אמיתיות, במצב של היישום. כל תוכנית נחשבת אותו דבר, והרווח לפי
    דו"חות."""
    R = RD.cases()
    pid, ok = np.array([q[0] for q in R]), np.array([q[1] for q in R])
    F = np.zeros((len(R), 22, 8), np.float32)
    c3, c2 = read("choice_3.json"), read("choice_2.json")
    one = int(read("dev_hide.json")["choice"])
    rep = RD.reports()
    E_ = {}

    def add(name, P, I):
        e = [
            [(lines.f1(back(p[0], d) | big(q[2][0]), big(q[4]), big(q[3])) or [np.nan])[0] for p in x]
            for x, (_, d), q in zip(P, I, R)
        ]
        k = [pick(x, c, f) if len(x) > 1 else 0 for x, (c, _), f in zip(P, I, F)]
        E_[name] = np.array([a[j] for a, j in zip(e, k)], float)
        print(name, "done", flush=True)

    I = [given(q[2][0], "closed", S4) for q in R]
    add("extend", [simple(c[0], one)[None, None] for c, _ in I], I)
    for n in dict.fromkeys(k for k in (c3["old"], c3["new"]) if k):
        add(n, guess(H.load(n, S4), I, F, c3["threshold_both"][n]), I)
    n, _, N = parts(c2["app"])
    add("app", draw(H.load(n, N), I, F, K, N), I)
    n, rule, N = parts(c2["before"])
    J_ = [given(q[2][0], rule, N) for q in R]
    add("before", draw(H.load(n, N), J_, F, K, N), J_)
    O_ = dict(choice=c3["net"], app=c2["app"], reach=one)
    for name, S in (("all", np.ones(len(R), bool)), ("passed QA", ok)):
        u = np.unique(pid[S])
        V = {a: np.array([np.nanmean(e[pid == i]) for i in u]) for a, e in E_.items()}
        d = lambda a, b: RD.gap(V[a], V[b], rep[u])
        O_[name] = dict(
            plans=len(u),
            cases=int(S.sum()),
            f1={a: round(float(v.mean()), 3) for a, v in V.items()},
            **({"R-1": d(c3["new"], c3["old"])} if c3["new"] else {}),
            **{"R-2": d("app", "extend")},
        )
    O_["pass"] = {**({"R-1": O_["all"]["R-1"]["lo"] > 0} if c3["new"] else {}), "R-2": O_["all"]["R-2"]["lo"] > -0.05}
    write("real.json", O_)
    print(json.dumps(O_))


if __name__ == "__main__":
    import speed

    speed.fast()
    a = sys.argv[1:]
    dev(a[1:]) if a[0] == "dev" else network() if a[0] == "network" else hide() if a[0] == "hide" else choose() if a[
        0
    ] == "choose" else views() if a[0] == "views" else painter() if a[0] == "painter" else real() if a[
        0
    ] == "real" else score() if a[0] == "score" else [arm(x) for x in a]

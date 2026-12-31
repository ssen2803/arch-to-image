"""סבב שני של ההתאמה לחפירות אמיתיות. בסבב הראשון (field_tune.py) היא עזרה רק כשהשטח שנחפר ידוע, והרשת שכחה מבנים שלמים.
קריטריונים: results/app_v4/criteria_6.md

  python src/field_two.py dev
      # שש קבוצות של דו"חות, בכל פעם מאמנים בלי קבוצה אחת. כמה מהשינוי לקחת נבחר לפי השכחה על מבני הפיתוח בלבד
  python src/field_two.py real     # פעם אחת: כל רשת על התוכניות שהיא לא ראתה -> field_two.json
  python src/field_two.py full     # אותו אימון על כל התוכניות, ואותו חלק מהשינוי -> runs/plain_v6_s0.pt

שני הבדלים מהסבב הראשון:
  1. בחצי מהדוגמאות המצוירות העובדות נמחקות. קודם רק לתוכניות האמיתיות לא היו עובדות, והרשת יכלה ללמוד "אין
    עובדות, אז זו חפירה אמיתית".
  2. המשקולות הן ממוצע בין הרשת שלפני האימון לרשת שאחריו (Wortsman et al. 2022, arXiv 2109.01903). alpha הוא
    החלק שבא מהרשת שאחריו.

המשקולות והמספרים לכל תוכנית נשארים על המחשב הזה. לתיקיית התוצאות יוצאים ממוצעים בלבד.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_view as A
import field_tune as FT

T, H, L, RD, F4, D, tp = FT.T, FT.H, FT.L, FT.RD, FT.F4, FT.D, FT.tp
W = tp.ROOT / "runs/field_two"
ALPHAS, LOSS, BARE = (0.2, 0.4, 0.6, 0.8, 1.0), 0.01, 0.5


def log(s):
    print(time.strftime("%H:%M:%S"), s, flush=True)


def way():
    """איך השטח שהוקף עובר לרשת: מה שנבחר על מבני הפיתוח (outline_test.py dev)."""
    return T.read("outline_dev.json")["choice"]


def blend(a, b, alpha):
    """ממוצע של שתי רשתות עם אותו מבנה. alpha: כמה מ-b."""
    return {k: torch.lerp(v, b[k].to(v), alpha) if v.is_floating_point() else v for k, v in a.items()}


def network(state, like):
    """רשת טעונה מתוך משקולות, במצב מדידה."""
    from facts2_model import net
    from wide import widen

    m = widen(net(False), A.N).eval()
    m.load_state_dict(state)
    m.views = like
    return m


def workers():
    D.pool(8000, 20)
    return ProcessPoolExecutor(3, initializer=F4.load_pool, initargs=(str(tp.ROOT / "runs/facts2_pool_8000_20.npz"),))


def groups():
    """החלונות של התוכניות, המספר של כל תוכנית, והקבוצות של הדו"חות: כמו בסבב הראשון."""
    R = RD.cases()
    pid = np.array([q[0] for q in R])
    return R, pid, FT.split(np.unique(pid), RD.reports())


def houses():
    """ארבעה מצבים של 126 חפירות הפיתוח: רק הקירות, או גם השטח שנחפר בקו שצויר ביד. בלי עובדות ועם עובדות."""
    import dev_dig as V

    S = {k: v for k, v in V.sets().items() if k != "synthetic"}
    Q = V.cases(S)
    Z = [
        L.by_hand(L.trench(t, k, [61, i, j]), [61, i, j])
        for X in S.values()
        for i, t in enumerate(X)
        for j, k in enumerate(L.M.KINDS)
    ]
    I = dict(
        walls=[T.given(q[2][0], "closed", A.N) for q in Q],
        outline=[L.given(q[2][0], z, way(), A.N) for q, z in zip(Q, Z)],
    )
    F = np.stack([q[4] for q in Q])
    truth = [(q[2][0], q[3][0], None) for q in Q]
    return lambda m: {
        f"{s} {u}": np.nanmean(FT.curve(m, J, truth, f), 0)
        for s, J in I.items()
        for u, f in (("bare", np.zeros_like(F)), ("facts", F))
    }


def choose(drop):
    """drop: {alpha: {מצב: ההפרש מהרשת שלפני האימון}}. החלק הגדול ביותר שבו אף מצב לא ירד ביותר מ-LOSS. 0: אין כזה."""
    return max((a for a, q in drop.items() if min(q.values()) >= -LOSS), default=0.0)


def dev(steps=FT.STEPS, per=FT.PER):
    old = T.read("field_two.json")
    assert "alpha" not in old, (
        "chosen already. To choose again, first move results/app_v4/field_two.json to another folder"
    )
    base, look = H.split(T.read("choice_3.json")["net"])
    R, pid, S = groups()
    P = [(i, w) for i, (_, w) in enumerate(RD.plans()) if i in set(pid)]
    X, G = FT.pool(P, per)
    a0 = torch.load(tp.ROOT / f"runs/{base}.pt", map_location=tp.dev, weights_only=True)
    clean = houses()
    n0 = clean(network(a0, look))
    at = {s: int(v.argmax()) for s, v in n0.items()}
    log(f"{len(X)} training windows, before: " + str({s: round(float(v[at[s]]), 4) for s, v in n0.items()}))
    W.mkdir(parents=True, exist_ok=True)
    rows = []
    with workers() as ex:
        for k, out in enumerate(S):
            s = np.isin(G, out)
            m = FT.tune(base, X[~s], G[~s], ex, steps, log, bare=BARE).state_dict()
            torch.save(m, W / f"{k}.pt")
            rows.append(
                {
                    a: {c: float(v[at[c]] - n0[c][at[c]]) for c, v in clean(network(blend(a0, m, a), look)).items()}
                    for a in ALPHAS
                }
            )
            log(f"fold {k + 1} of {len(S)} done")
    drop = {a: {c: round(float(np.mean([r[a][c] for r in rows])), 4) for c in n0} for a in ALPHAS}
    T.write(
        "field_two.json", dict(base=base, steps=steps, groups=[len(q) for q in S], forgetting=drop, alpha=choose(drop))
    )
    log(f"ALPHA {choose(drop)} " + json.dumps(drop))


def as_shown(plain, J, F, k):
    """ההצעות שמהן היישום בוחר את הראשונה, כשהרשת הרגילה היא plain: תמיד הציורים הרגילים, בלי רעש
    (../options/notes.md). J: [(קלט, הזזה)]."""
    import options_test as X

    (_, d), t = H.nets(T.parts(T.read("choice_2.json")["app"])[0])
    return X.proposals(H.Pair(plain, H.load(d, A.N), t), np.stack([a for a, _ in J]), F, X.NOW, k)


def real(app=as_shown, k=T.K):
    """app: (הרשת הרגילה, החפירות, העובדות, מספר ההצעות) -> ההצעות של היישום. נמדדת ההצעה שמוצגת ראשונה."""
    q = T.read("field_two.json")
    assert q["alpha"] and "all" not in q, (
        "no network to test, or tested already. To start again, first move results/app_v4/field_two.json to another folder"
    )
    base, look = H.split(q["base"])
    R, pid, S = groups()
    ids, rep, ok = np.unique(pid), RD.reports(), np.array([r[1] for r in R])
    truth = [(r[2][0], r[4], r[3]) for r in R]
    Z = np.zeros((len(R), 22, 8), np.float32)
    I = dict(
        walls=[T.given(r[2][0], "closed", A.N) for r in R],
        outline=[L.given(r[2][0], L.by_hand(r[2][1], [80, i]), way(), A.N) for i, r in enumerate(R)],
    )
    score = lambda x, d, t: (FT.lines.f1(T.back(x[0], d) | T.big(t[0]), T.big(t[1]), T.big(t[2])) or [np.nan])[0]
    shown = lambda m, J, tr: np.array(
        [score(x[T.pick(x, c, f)], d, t) for x, (c, d), f, t in zip(app(m, J, Z[: len(J)], k), J, Z, tr)], float
    )
    a0 = torch.load(tp.ROOT / f"runs/{base}.pt", map_location=tp.dev, weights_only=True)
    E = {}
    for s, J in I.items():
        rule = np.array(
            [
                [
                    score(np.stack([RD.extend(np.stack([c[0]] * 2) if s == "walls" else c, 24, one)] * 3), d, t)
                    for one in FT.REACH
                ]
                for (c, d), t in zip(J, truth)
            ],
            float,
        )
        E["rule", s] = FT.held_out(rule, pid, S)[0]
        m = network(a0, look)
        E["base", s], E["base pair", s] = FT.held_out(FT.curve(m, J, truth, Z), pid, S)[0], shown(m, J, truth)
        one, two = np.full((len(R), len(T.TH)), np.nan), np.full(len(R), np.nan)
        for j, out in enumerate(S):
            mine = np.where(np.isin(pid, out))[0]
            m = network(blend(a0, torch.load(W / f"{j}.pt", map_location=tp.dev, weights_only=True), q["alpha"]), look)
            J_, t_ = [J[i] for i in mine], [truth[i] for i in mine]
            one[mine], two[mine] = FT.curve(m, J_, t_, Z[: len(J_)]), shown(m, J_, t_)
        E["tuned", s], E["tuned pair", s] = FT.held_out(one, pid, S)[0], two
        log(f"{s} done")
    for name, u in (("all", ids), ("passed QA", np.unique(pid[ok]))):
        V = {
            f"{a} {s}": np.array([np.nanmean(e[pid == i]) if np.isfinite(e[pid == i]).any() else np.nan for i in u])
            for (a, s), e in E.items()
        }
        d = lambda a, b: RD.gap(V[a], V[b], rep[u])
        q[name] = dict(
            plans=len(u),
            f1={a: round(float(np.nanmean(v)), 3) for a, v in V.items()},
            **{
                "A-1": d("tuned pair outline", "base pair outline"),
                "A-2": d("tuned pair outline", "rule walls"),
                "plain gain": d("tuned outline", "base outline"),
                "plain-rule": d("tuned outline", "rule walls"),
                "pair walls": d("tuned pair walls", "base pair walls"),
                "pair walls-rule": d("tuned pair walls", "rule walls"),
            },
        )
    q["pass"] = {c: q["all"][c]["lo"] > 0 for c in ("A-1", "A-2")}
    T.write("field_two.json", q)
    np.savez(RD.P / "field_two.npz", pid=pid, ok=ok, **{"_".join(c).replace(" ", "_"): v for c, v in E.items()})
    print(json.dumps({c: q[c] for c in ("all", "passed QA", "pass")}))


def full(steps=FT.STEPS, per=FT.PER):
    """הרשת שנכנסת ליישום: אותו אימון על כל התוכניות, ואותו חלק מהשינוי."""
    q = T.read("field_two.json")
    assert q["pass"]["A-1"], "A-1 must pass first"
    X, G = FT.pool([(i, w) for i, (_, w) in enumerate(RD.plans()) if w.sum() >= 120], per)
    a0 = torch.load(tp.ROOT / f"runs/{q['base']}.pt", map_location="cpu", weights_only=True)
    with workers() as ex:
        m = FT.tune(q["base"], X, G, ex, steps, log, bare=BARE).state_dict()
    torch.save(blend(a0, {k: v.cpu() for k, v in m.items()}, q["alpha"]), tp.ROOT / "runs/plain_v6_s0.pt")


if __name__ == "__main__":
    import speed

    speed.fast()
    dict(dev=dev, real=real, full=full)[sys.argv[1]]()

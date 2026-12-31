"""התאמה לחפירות אמיתיות: ממשיכים לאמן את הרשת הרגילה כמה דקות, חצי מכל אצווה על תוכניות מצוירות וחצי על
תוכניות של חפירות אמיתיות, ובודקים רק על תוכניות שלא השתתפו. קריטריונים: results/app_v4/criteria_4.md

התוכניות האמיתיות הן המסכות שמדד שלב 07 מ-14 התוכניות שאושרו לאימון בפרויקט הזה. למסך ולתיקיית התוצאות יוצאים
ממוצעים בלבד. המשקולות והמספרים לכל תוכנית נשארים מקומיים.

  python src/field_tune.py run
      # שש קבוצות של דו"חות. בכל פעם מאמנים בלי קבוצה אחת ונבחנים עליה -> results/app_v4/field.json
  python src/field_tune.py full       # אותו אימון על כל התוכניות -> runs/plain_v6_s0.pt, רק אם F-1 ו-F-3 עברו
  python src/field_tune.py enter
      # התנאי האחרון: שתי הרשתות יחד עם plain_v6 על מבני הפיתוח, אחרי app_test.py dev plain_v6_s0+... ->
      field.json
  python src/field_tune.py more       # השוואות נוספות לתיאור, מתוך אותה הרצה -> field_more.json
  python src/field_tune.py smoke      # שני צעדים, בלי לשמור
"""

import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ni
from torch.nn import functional as Fn

sys.path.insert(0, str(Path(__file__).parent))
import app_test as T, app_view as A, facts2_data as D, lines, mean_start as H, outline_test as L, real_dig as RD, speed, train_facts4 as F4, train_period as tp
from train_facts2 import LAM
from train_facts3 import guess
from facts2_model import ground_loss
from train_facts import d4np

FOLDS, STEPS, BS, LR, PER, APP = 6, 1000, 32, 5e-5, 500, "x+facts_v3_s0@800"
REACH = (4, 8, 12, 18, 24, 36, 48)
dev = tp.dev


def crop(w, r):
    """ריבוע אקראי של 18 עד 28 מ' מתוך התוכנית, מסובב בזווית אקראית, באמצע רשת של 32 מ'. None: אין שם די קיר."""
    w = np.pad(w, 112)
    y, x = np.where(w)
    for _ in range(20):
        s = int(r.integers(72, 113))
        i = r.integers(len(y))
        a, b = max(0, y[i] - int(r.integers(s))), max(0, x[i] - int(r.integers(s)))
        q = ni.rotate(w[a : a + s, b : b + s].astype(float), r.uniform(0, 360), order=1) > 0.5
        if q.sum() < 120:
            continue
        v, u = np.where(q)
        q = q[v.min() : v.max() + 1, u.min() : u.max() + 1]
        h, k = (max(0, (n - 124) // 2) for n in q.shape)
        q = q[h : h + 124, k : k + 124]
        t = np.zeros((128, 128), bool)
        c, d = ((128 - n) // 2 for n in q.shape)
        t[c : c + q.shape[0], d : d + q.shape[1]] = q
        return t


def made(w, seed):
    """דוגמה אחת במצב של היישום, ברשת של 40 מ': (קירות שנמצאו, מה שבטוח, מה שבטוח כשהמשתמש הקיף את השטח שנחפר,
    הקירות באמת, האזור שמותר לשאול עליו)."""
    r = np.random.default_rng(seed)
    t = crop(w, r)
    if t is None:
        return None
    c, m = RD.hide(t, [*seed, 1])
    I, d = T.given(c[0], "closed", A.N)
    return np.concatenate(
        [I, A.move(np.stack([c[0] | T.RULES["closed"](c[0], c[0]) | L.by_hand(c[1], seed), t, m & ~c[0]]), d, A.N)]
    )


def pool(P, per):
    """(דוגמאות ארוזות, מספר התוכנית של כל אחת). תוכנית עם מעט מדי קיר לא משתתפת."""
    J = [(w, [51, i, j]) for i, w in P for j in range(per)]
    with ProcessPoolExecutor(4) as ex:
        o = list(ex.map(made, *zip(*J), chunksize=20))
    k = [n for n, q in enumerate(o) if q is not None and q[4].any()]
    return np.packbits(np.stack([o[n] for n in k]), axis=-1), np.array([J[n][1][1] for n in k])


def real_batch(X, G, step, n, seed):
    """n דוגמאות, כל תוכנית באותו סיכוי, כל דוגמה באחד משמונה היפוכים: (קירות, מה שידוע, האמת, האזור). בחצי
    מהן השטח שנחפר ידוע, כמו אחרי שהמשתמש הקיף אותו."""
    r = np.random.default_rng([seed, step, 5])
    I = [r.choice(np.where(G == g)[0]) for g in r.choice(np.unique(G), n)]
    q = np.unpackbits(X[I], axis=-1).astype(bool)
    return np.stack([d4np(a[[0, 2 if r.random() < 0.5 else 1, 3, 4]], int(r.integers(8))) for a in q])


def tune(base, X, G, ex, steps, log, seed=0, bare=0.0):
    """ממשיך מ-base. מחזיר את הממוצע הנע של המשקולות. bare: בחלק הזה של הדוגמאות המצוירות העובדות נמחקות
    (field_two.py)."""
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    m, ema = F4.start(base), F4.start(base)
    ema.eval().requires_grad_(False)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0, fused=dev == "cuda")
    h = BS // 2 if steps > 9 else 4
    q = [ex.submit(F4.batch, 10**6 + i, h, seed, "worn") for i in range(min(steps, 10))]
    L = []
    t0 = time.time()
    for s in range(steps):
        y, c, f, z = (torch.from_numpy(v).to(dev).float() for v in q.pop(0).result())
        s + 10 < steps and q.append(ex.submit(F4.batch, 10**6 + s + 10, h, seed, "worn"))
        R = torch.from_numpy(real_batch(X, G, s, h, seed)).to(dev).float()
        if bare:
            f = f * torch.from_numpy(np.random.default_rng([seed, s, 9]).random(len(f)) >= bare).to(dev)[:, None, None]
        p, K = guess(m, torch.cat([c, R[:, :2]]), torch.cat([f, torch.zeros_like(f)]), True)
        free = (~tp.pins(c)[0]).float()
        on = ((f[..., 0] > 0) & z.flatten(2).any(-1)).float()
        a = (Fn.binary_cross_entropy_with_logits(p[:h].float(), y, reduction="none") * free).sum() / free.sum()
        b = (Fn.binary_cross_entropy_with_logits(p[h:, 0].float(), R[:, 2], reduction="none") * R[:, 3]).sum() / R[
            :, 3
        ].sum()
        loss = a + b + LAM * ground_loss([q[:h] for q in K], z, on)
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, (s + 1) / 50) * min(1.0, max(0.1, (steps - s) / (0.5 * steps)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        k = min(0.995, (1 + s) / (10 + s))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(m.parameters()), 1 - k)
        L.append([a.item(), b.item()])
        if (s + 1) % 250 == 0:
            log(
                f"   step {s + 1}  drawn {np.mean(L[-250:], 0)[0]:.4f}  real {np.mean(L[-250:], 0)[1]:.4f}  ({(time.time() - t0) / 60:.1f} min)"
            )
    return ema


def curve(m, I, Q, F):
    """F1 בכל הספים: (מקרים, ספים). Q: [(קירות שנמצאו, האמת, האזור הנמדד או None)]."""
    return np.array(
        [
            [
                (lines.f1(T.back(p[0], d) | T.big(v), T.big(t), T.big(z) if z is not None else ~T.big(v)) or [np.nan])[
                    0
                ]
                for p in x
            ]
            for x, (_, d), (v, t, z) in zip(T.guess(m, I, F, T.TH), I, Q)
        ],
        float,
    )


def drawn(plain, I, Q):
    """שתי הרשתות יחד, כמו ביישום: ההצעה שמוצגת מתוך 8."""
    (_, d), t = H.nets(T.parts(T.read("choice_2.json").get("app", APP))[0])
    m = H.Pair(plain, H.load(d, A.N), t, getattr(plain, "views", 1))
    F = np.zeros((len(I), 22, 8), np.float32)
    P = T.draw(m, I, F, T.K, A.N)
    o = []
    for x, (c, d), (v, t, z), f in zip(P, I, Q, F):
        e = [(lines.f1(T.back(p[0], d) | T.big(v), T.big(t), T.big(z)) or [np.nan])[0] for p in x]
        o.append(e[T.pick(x, c, f)])
    return np.array(o, float)


def mean_by(e, pid, S):
    return np.nanmean([np.nanmean(e[pid == i], 0) for i in S], 0)  # כל תוכנית נחשבת אותו דבר


def split(ids, rep, folds=FOLDS):
    """קבוצות של תוכניות. כל התוכניות של דו"ח אחד תמיד יחד, כי הן יכולות להראות אותו מבנה. הדו"חות הגדולים
    קודם, כל אחד לקבוצה הקטנה ביותר."""
    R, o = {}, [[] for _ in range(folds)]
    for i in ids:
        R.setdefault(int(rep[i]), []).append(int(i))
    for q in sorted(R.values(), key=lambda q: (-len(q), q)):
        min(o, key=len).extend(q)
    return [np.array(sorted(q)) for q in o if q]


def held_out(e, pid, S):
    """מכל שורה לוקחים אפשרות אחת (סף, או אורך): הטובה ביותר על התוכניות שבקבוצות האחרות. e: (חלונות,
    אפשרויות), וכל שורה חושבה בלי שהתוכנית שלה השתתפה באימון."""
    o, k = np.full(len(e), np.nan), []
    for q in S:
        s = np.isin(pid, q)
        k.append(int(np.nanargmax(mean_by(e, pid, np.concatenate([x for x in S if x is not q])))))
        o[s] = e[s, k[-1]]
    return o, k


def run(steps=STEPS, per=PER, folds=FOLDS, save=True):
    speed.fast()
    O = T.O
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    c3 = T.read("choice_3.json")
    base, look = H.split(c3["net"] if c3 else "plain_v4_s0")
    W = [(i, w) for i, (_, w) in enumerate(RD.plans())]
    R = RD.cases()
    R = R if save else R[::14]
    pid, ok = np.array([q[0] for q in R]), np.array([q[1] for q in R])
    I = dict(
        walls=[T.given(q[2][0], "closed", A.N) for q in R],
        outline=[L.given(q[2][0], L.by_hand(q[2][1], [80, i]), "full", A.N) for i, q in enumerate(R)],
    )
    Q = [(q[2][0], q[4], q[3]) for q in R]
    Z = np.zeros((len(R), 22, 8), np.float32)
    ids = np.unique(pid)
    rep = RD.reports()
    S = split(ids, rep)[:folds]
    X, G = pool([(i, w) for i, w in W if i in ids], per)
    log(
        f"{len(ids)} plans of {len(set(rep[ids]))} reports in groups of {[len(q) for q in S]}, {len(R)} windows, {len(X)} training windows, base {base}"
    )
    import dev_dig as V

    N_ = [q for q in V.cases({k: v for k, v in V.sets().items() if k != "synthetic"})][:: 1 if save else 40]
    NI = [T.given(q[2][0], "walls", A.N) for q in N_]
    NQ = [(q[2][0], q[3][0], None) for q in N_]
    NF = np.stack([q[4] for q in N_])
    clean = lambda m: [np.nanmean(curve(m, NI, NQ, f), 0) for f in (np.zeros_like(NF), NF)]
    rule = {
        s: np.array(
            [
                [
                    (
                        lines.f1(
                            T.back(RD.extend(c if s == "outline" else np.stack([c[0]] * 2), 24, one), d) | T.big(v),
                            T.big(t),
                            T.big(z),
                        )
                        or [np.nan]
                    )[0]
                    for one in REACH
                ]
                for (c, d), (v, t, z) in zip(J, Q)
            ],
            float,
        )
        for s, J in I.items()
    }
    m0 = H.load(base, A.N)
    m0.views = look
    e0 = {s: curve(m0, J, Q, Z) for s, J in I.items()}
    n0 = clean(m0)
    E_ = {
        **{("base pair", s): drawn(m0, J, Q) for s, J in I.items()},
        **{("tuned pair", s): np.full(len(R), np.nan) for s in I},
    }
    H_ = {s: np.full(e0[s].shape, np.nan) for s in I}
    C = []
    TH = T.TH
    b0 = [int(a.argmax()) for a in n0]
    D.pool(8000, 20)
    with ProcessPoolExecutor(
        3, initializer=F4.load_pool, initargs=(str(tp.ROOT / "runs/facts2_pool_8000_20.npz"),)
    ) as ex:
        for k, out in enumerate(S):
            s = np.isin(pid, out)
            m = tune(base, X[~np.isin(G, out)], G[~np.isin(G, out)], ex, steps, log)
            m.views = look
            mine = lambda q: [a for a, b in zip(q, s) if b]
            for u, J in I.items():
                H_[u][s] = curve(m, mine(J), mine(Q), Z[s])
                E_["tuned pair", u][s] = drawn(m, mine(J), mine(Q))
            n = clean(m)
            C.append([a[j] - b[j] for a, b, j in zip(n, n0, b0)] + [a.max() - b.max() for a, b in zip(n, n0)])
            log(f"fold {k + 1} of {len(S)} done")
    took = {}
    for a, e, names in (
        ("rule", rule, [r / 4 for r in REACH]),
        ("base", e0, TH),
        ("tuned", H_, TH),
    ):  # הסף והאורך של כל שיטה נבחרים על הקבוצות האחרות, תמיד מציונים על תוכניות שלא השתתפו באימון
        for s in I:
            E_[a, s], q = held_out(e[s], pid, S)
            took[f"{a} {s}"] = [names[i] for i in q]
    C = np.mean(C, 0).round(4).tolist()
    o = dict(
        base=base,
        views=look,
        steps=steps,
        plans=len(ids),
        reports=len(set(rep[ids])),
        windows=len(R),
        groups=[len(q) for q in S],
        took=took,
        forgetting=dict(bare=C[0], facts=C[1]),
        own_threshold=dict(bare=C[2], facts=C[3]),
        outline={},
    )
    for name, u in (("all", ids), ("passed QA", np.unique(pid[ok]))):
        for s, to, (one, two) in (
            ("walls", o, ("F-1", "F-2")),
            ("outline", o["outline"], ("gain", "F-4")),
        ):  # outline: אותן שיטות, כשהמשתמש הקיף את השטח שנחפר
            V_ = {
                a: np.array([np.nanmean(e[pid == i]) if np.isfinite(e[pid == i]).any() else np.nan for i in u])
                for (a, k), e in E_.items()
                if k == s
            }
            d = lambda a, b: RD.gap(V_[a], V_[b], rep[u])
            to[name] = dict(
                plans=len(u),
                f1={a: round(float(np.nanmean(v)), 3) for a, v in V_.items()},
                **{
                    one: d("tuned", "base"),
                    two: d("tuned", "rule"),
                    "pair": d("tuned pair", "base pair"),
                    "pair-rule": d("tuned pair", "rule"),
                },
            )
    o["pass"] = {
        "F-1": o["all"]["F-1"]["lo"] > 0,
        "F-2": o["all"]["F-2"]["lo"] > 0,
        "F-3": min(o["forgetting"].values()) >= -0.01,
        "F-4": o["outline"]["all"]["F-4"]["lo"] > 0,
    }
    print(json.dumps(o))
    if save:
        (O / "field.json").write_text(json.dumps(o, indent=1), encoding="utf-8")
        np.savez(RD.P / "field.npz", pid=pid, ok=ok, **{"_".join(k).replace(" ", "_"): v for k, v in E_.items()})


def full():
    """הרשת שנכנסת ליישום: אותו אימון, על כל התוכניות."""
    speed.fast()
    q = T.read("field.json")
    assert q["pass"]["F-1"] and q["pass"]["F-3"], "F-1 and F-3 must pass first"
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    X, G = pool([(i, w) for i, (_, w) in enumerate(RD.plans()) if w.sum() >= 120], PER)
    D.pool(8000, 20)
    with ProcessPoolExecutor(
        3, initializer=F4.load_pool, initargs=(str(tp.ROOT / "runs/facts2_pool_8000_20.npz"),)
    ) as ex:
        torch.save(tune(q["base"], X, G, ex, STEPS, log).state_dict(), tp.ROOT / "runs/plain_v6_s0.pt")


def enter():
    """האם הרשת המותאמת נכנסת ליישום: F-1, ‏F-3, ושתי הרשתות יחד לא יורדות ביותר מ-0.01 על מבני הפיתוח (ממוצע
    של בלי עובדות ועם עובדות)."""
    q, J = T.read("field.json"), T.read("dev.json")
    a = T.read("choice_2.json")["app"]
    b = "plain_v6_s0+" + a.split("+")[1]
    f = lambda k: [J[k][u]["real"] for u in ("bare", "facts")]
    x, y = f(a), f(b)
    q["together"] = dict(before=x, after=y)
    q["enters"] = bool(q["pass"]["F-1"] and q["pass"]["F-3"] and round(float(np.mean(y) - np.mean(x)), 4) >= -0.01)
    T.write("field.json", q)
    print("ENTERS", q["enters"], q["together"])


def more():
    """השוואות שלא נרשמו מראש, לתיאור בלבד, מתוך אותה הרצה. הכלל הפשוט מצליח יותר בלי הקו, ולכן ההשוואה ההוגנת
    היא מול הכלל בלי הקו."""
    z = np.load(RD.P / "field.npz")
    pid, ok, rep, o = z["pid"], z["ok"], RD.reports(), {}
    for name, u in (("all", np.unique(pid)), ("passed QA", np.unique(pid[ok]))):
        v = lambda k: np.array([np.nanmean(z[k][pid == i]) if np.isfinite(z[k][pid == i]).any() else np.nan for i in u])
        o[name] = {
            f"{a} - {b}": RD.gap(v(a), v(b), rep[u])
            for a, b in (
                ("tuned_outline", "rule_walls"),
                ("base_outline", "rule_walls"),
                ("base_pair_outline", "rule_walls"),
                ("base_outline", "base_walls"),
                ("tuned_outline", "tuned_walls"),
                ("base_pair_outline", "base_pair_walls"),
                ("rule_outline", "rule_walls"),
            )
        }
    T.write("field_more.json", o)
    print(json.dumps(o))


if __name__ == "__main__":
    dict(run=run, full=full, enter=enter, more=more, smoke=lambda: (setattr(T, "K", 2), run(2, 6, 2, False)))[
        sys.argv[1]
    ]()

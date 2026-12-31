"""שש שיטות על אותה משימה: להשלים מבנה אמיתי שנחפר בחלקו. קריטריונים: results/dig_v3/criteria.md

  python src/eval_dig.py extend | nearest | llm | regress | diffusion | before
      כל זרוע נשמרת לקובץ משלה, ונקטעת וממשיכה
  python src/eval_dig.py joint
      שתי הרשתות יחד (mean_start.py). קריטריונים: results/dig_v3/criteria_joint.md
  python src/eval_dig.py score                                                     ניקוד ופסיקה
50 מבנים אמיתיים שאף אחד מהם לא היה באימון (שבטה 16, אום אל-ג'ימאל 6 בתים ו-13 כנסיות, ירדן 4, פומפיי 11),
ולכל אחד שלוש חפירות.
"""

import json, sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from scipy import ndimage as ni

HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(HERE),
    str(HERE.parents[1] / "08_reconstruction/src"),
    str(HERE.parents[1] / "02_layout_pipeline/src"),
]
import dig_masks as DM, facts2_data as D, lines, real_dig as RD, train_groups as G, train_period as tp
from facts_data import turn
from from_report import misfit
from groups_data import make, real
from house_stats import compartments

ROOT = HERE.parent
O = ROOT / "results/dig_v3"
W = ROOT / "runs/dig_v3"
K = 8
dev = tp.dev
TOP = 50


def d4(a, k):
    a = np.rot90(a, k % 4, axes=(-2, -1))
    return (a[..., ::-1] if k >= 4 else a).copy()


def sites(only=None):
    """לכל מבנה שלוש חפירות (תעלה, חור, ריבועים) שחושפות 30% עד 65% מהקירות. חצי מהן עם רעש של קריאת תוכנית.
    עובדות ברמת report."""
    for s, (g, X, ids) in real().items():
        if s not in G.SITES or only and s not in only:
            continue
        if s != "uej_churches":
            ids = [f"{s}:{i}" for i in ids]
        X = np.stack(X)
        M = []
        for i, t in enumerate(X):
            for j, k in enumerate(DM.KINDS):
                r = np.random.default_rng([71, G.SITES.index(s), i, j])
                M.append((i, np.stack(DM.dig(t, k, r, f=float(r.uniform(0.3, 0.65)), noise=bool((i + j) % 2)))))
        F = np.stack([D.level(D.facts(X[i], D.arcs_of(ids[i]), c[0])[0], "report") for i, c in M])
        yield s, g, X, ids, M, F


def full(w):
    """לזרוע שמחזירה חדרים בלבד: השטח הוא הקירות ומה שהם סוגרים."""
    return w, ni.binary_fill_holes(ni.binary_closing(np.pad(w, 8), iterations=3)[8:-8, 8:-8]) | w, np.zeros_like(w)


def join(t, c):
    """מדביק הצעה סביב מה שנחפר, אותו דבר לכל השיטות: בשטח הידוע נשאר רק מה שנמצא, וכל מה שנחפר נחשב חלק מהמבנה."""
    w = (t[0] & ~c[1]) | c[0]
    return np.stack([w, full(w)[1] | t[1] & ~c[1] | c[1], t[2]])


def pick(P, F):
    """הדגימה שהמערכת מציגה: דירוג ההתאמה לעובדות ועוד דירוג הדמיון לשאר הדגימות (הכלל נבחר ב-plan_pick.py).
    P: (k, 3, 128, 128)."""
    e, a = np.array([misfit(tuple(p), F, D) for p in P]), RD.alike(P[:, 0])
    return int(np.argmin(e.argsort(kind="stable").argsort() + (-a).argsort().argsort()))


def save(arm, s, P, **o):
    W.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(W / f"{arm}_{s}.npz", P=np.packbits(P, axis=-1), **o)


def load(arm, s):
    z = np.load(W / f"{arm}_{s}.npz")
    return np.unpackbits(z["P"], axis=-1).astype(bool), z


class Nearest:
    """הגדרת הדמיון של prior_eval.NearestPlan: Dice בתוך החלון, או Tversky כשלא ידוע איפה אין קיר. מתוך 50
    הראשונות: ההתאמה לעובדות."""

    def __init__(self, n=8000):
        X, F, _ = D.pool(n, 20)
        self.X, self.F = X, F
        self.w = [torch.from_numpy(np.packbits(d4(X[:, 0], k).reshape(len(X), -1), axis=1)) for k in range(8)]
        self.s = torch.from_numpy(X[:, 0].reshape(len(X), -1).sum(1)).float()

    def __call__(self, C, F):
        """C: (n, 3, 128, 128), F: (n, 22, 8). מעבר אחד על המאגר לכל המקרים יחד."""
        v = torch.from_numpy(C[:, 0].reshape(len(C), -1)).float().T
        kn = torch.from_numpy((C[:, 0] | C[:, 1]).reshape(len(C), -1)).float().T
        win = torch.from_numpy(C[:, 1].reshape(len(C), -1).any(1))
        vs = v.sum(0)
        S = []
        for w in self.w:
            for a in range(0, len(w), 2000):
                b = torch.from_numpy(np.unpackbits(w[a : a + 2000].numpy(), axis=1)).float()
                i = b @ v
                t = self.s[a : a + 2000, None]
                S.append(
                    torch.where(win, 2 * i / (b @ kn + vs + 1e-6), i / (i + 0.3 * (t - i) + 0.7 * (vs - i) + 1e-6))
                )
        o = torch.cat(S).topk(TOP, 0).indices.T.tolist()
        n = len(self.X)
        R = []
        for js, f in zip(o, F):
            q = [(j % n, j // n) for j in js]
            i, k = q[int(np.argmin([self.near(turn(self.F[i], k), f) for i, k in q]))]
            R.append(d4(self.X[i], k))
        return np.stack(R)

    @staticmethod
    def near(q, F):
        """כמו misfit, מהעובדות שכבר חושבו למאגר."""
        q = D.quant(q)
        r = lambda a, b: min(1.0, float(np.mean(np.abs(a - b) / np.maximum(b, 1e-6))))
        e = []
        if F[0, 0]:
            e += [r(q[0, 1:3], F[0, 1:3]) if q[0, 0] else 1.0] * 2
        if F[1, 0]:
            e.append(r(q[1, 1:2], F[1, 1:2]) if q[1, 0] else 1.0)
        if F[2, 0]:
            e.append(1.0 if not q[2, 0] else r(q[2, 1:3], F[2, 1:3]))
        for f in F[D.RO :]:
            if f[0]:
                c = [r(p[1:3], f[1:3]) + 0.5 * (tuple(p[3:5]) != tuple(f[3:5])) for p in q[D.RO :] if p[0]]
                e.append(min(1.0, min(c)) if c else 1.0)
        return float(np.mean(e)) if e else 0.0


SIDE = {
    (0, 0): "in the centre",
    (0, -1): "in the north",
    (0, 1): "in the south",
    (1, 0): "in the east",
    (-1, 0): "in the west",
    (1, -1): "in the north-east",
    (-1, -1): "in the north-west",
    (1, 1): "in the south-east",
    (-1, 1): "in the south-west",
}


def words(F):
    o = []
    for k, a, b, x, y, v, d, _ in F:
        if not k:
            continue
        at = " " + SIDE[int(x), int(y)] if d else ""
        k = int(k)
        o.append(
            {
                D.SIZE: f"The building measures {a:g} x {b:g} m.",
                D.ROOMS: f"It has {a:g} rooms.",
                D.COURT: f"A courtyard of {a:g} x {b:g} m{at}.",
                D.ROOM: f"A room of {a:g} x {b:g} m{at}.",
                D.APSE: f"An apse {a:g} m wide{at}.",
                D.COLS: f"{a:g} columns" + (f" spaced {b:g} m apart" if b else "") + f"{at}.",
            }[k]
        )
    return " ".join(o) or "Nothing is written about the size."


def chart(c):
    """מפה של מטר לתא: # קיר שנמצא, . נחפר ואין קיר, ? לא נחפר."""
    q = lambda a: a.reshape(32, 4, 32, 4).mean((1, 3))
    w, n = q(c[0]) >= 0.25, q(c[1]) >= 0.5
    return "\n".join(
        f"{y:2d} " + "".join("#" if w[y, x] else "." if n[y, x] else "?" for x in range(32)) for y in range(32)
    )


def rooms_of(t):
    """כל חדר כארבע פינות של המלבן הקטן ביותר שמכיל אותו, גם כשהבניין מסובב."""
    L, ids, _ = compartments(t[0], t[1] | t[0])
    o = []
    for i in ids:
        y, x = np.where(L == i)
        P = (np.c_[x, y] + 0.5) * 0.25
        best = None
        for a in np.radians(range(0, 90, 3)):
            r = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            q = P @ r.T
            lo, hi = np.percentile(q, [1, 99], axis=0)
            lo, hi = lo - 0.12, hi + 0.12
            k = np.prod(hi - lo)
            if best is None or k < best[0]:
                best = k, np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]) @ r
        o.append(best[1].round(1).tolist())
    return o


SYS = """You complete the ground plan of a partly excavated ancient building. North is up, x runs east and y runs south, in metres, inside a 32 x 32 m square.
The map has one character per metre: # = a wall that was found, . = excavated and no wall, ? = not excavated. Each line starts with its y; the first character after the space is x = 0.
Return every room and courtyard of the complete building as the four corners [x, y] of its inner floor, in order around the room. The building may stand at an angle to the map, and then its rooms do too. Neighbouring rooms are separated by a wall 0.75 m thick. Walls that were found must stay walls, and the written facts must hold."""
SCH = dict(
    type="object",
    properties=dict(
        rooms=dict(
            type="array",
            items=dict(
                type="array",
                items=dict(type="array", items=dict(type="number"), minItems=2, maxItems=2),
                minItems=4,
                maxItems=4,
            ),
        )
    ),
    required=["rooms"],
)


def shots():
    """שתי דוגמאות פתורות מהמחולל, מאותה משימה."""
    m = []
    for g, k in ((2, "window"), (1, "hole")):
        x = make(g, 1, 777 + g)[0]
        c = np.stack(DM.dig(x, k, np.random.default_rng(g), f=0.5))
        F = D.level(D.facts(x, None, c[0])[0], "report")
        m += [
            dict(role="user", content=chart(c) + "\n" + words(F)),
            dict(role="assistant", content=json.dumps(dict(rooms=rooms_of(x)))),
        ]
    return m


def raster(R):
    """קיר של 0.75 מ' סביב כל חדר. חדרים צמודים חולקים קיר."""
    w = np.zeros((128, 128), bool)
    for r in R:
        im = Image.new("L", (512, 512))
        ImageDraw.Draw(im).polygon(
            [(float(np.clip(x, -5, 40)) * 16, float(np.clip(y, -5, 40)) * 16) for x, y in r], fill=1
        )
        f = np.asarray(im).reshape(128, 4, 128, 4).mean((1, 3)) >= 0.5
        w |= (ni.distance_transform_edt(~f) <= 3) & ~f
    return w


def llm(c, F, S, model="gemma4:26b"):
    from extract_layout_local import chat

    try:
        q = json.loads(
            chat(
                model,
                [dict(role="system", content=SYS), *S, dict(role="user", content=chart(c) + "\n" + words(F))],
                SCH,
                8192,
                900,
                1500,
            )["message"]["content"]
        )["rooms"]
    except (json.JSONDecodeError, KeyError):
        q = []
    return raster(q) | c[0], len(q)


def arm(name, only=None, limit=None):
    t0 = time.time()
    m = None
    for s, g, X, ids, M, F in sites(only):
        if (W / f"{name}_{s}.npz").exists() and not limit:
            print(name, s, "exists")
            continue
        if limit:
            M, F = M[:limit], F[:limit]
        C = np.array([c for _, c in M])
        extra = {}
        if name == "extend":
            one = json.loads((O / "dev.json").read_text())["extend"]["choice"]
            P = np.stack([np.stack(full(RD.extend(c, 24, one)))[None] for c in C])
        elif name == "nearest":
            m = m or Nearest()
            P = m(C, F)[:, None]
        elif name == "llm":
            m = m or shots()
            j = [i for i in range(len(M)) if i % 3 == (i // 3) % 3]
            P = np.zeros((len(M), 1, 3, 128, 128), bool)
            n = np.zeros(len(M), int)  # חפירה אחת לכל מבנה, הסוג מתחלף
            for i in j:
                w, n[i] = llm(C[i], F[i], m)
                P[i, 0] = np.stack(full(w))
                print(s, i, "rooms", n[i], f"{time.time() - t0:.0f}s", flush=True)
            extra = dict(n=n, used=np.array(j))
        else:
            from facts2_model import net
            from facts_model import Bound

            if name == "joint":
                import mean_start as H

                m = m or H.load(joint())
                P = H.sample(m, C, F, K, 77)
                save(name, s, P, pick=np.array([pick(a, f) for a, f in zip(P, F)]))
                print(name, s, f"{time.time() - t0:.0f}s", flush=True)
                continue
            if m is None:
                m = net(False)
                m.load_state_dict(
                    torch.load(
                        ROOT / "runs" / dict(regress="regress_s0.pt", diffusion=best(), before="facts_v2_s0.pt")[name],
                        map_location=dev,
                        weights_only=True,
                    )
                )
                m.eval()
                th = cut(m) if name == "regress" else None
            if name == "regress":
                p = prob(m, C, F)
                P = np.stack([binary(q, th, c)[None] for q, c in zip(p, C)])
                extra = dict(prob=(p[:, 0] * 255).round().astype(np.uint8), th=th)
            else:
                P = tp.sample(Bound(m, F, K, 50), C, K, 77, 50)
                extra = dict(pick=np.array([pick(p, f) for p, f in zip(P, F)]))
        if limit:
            print(name, P.shape, P[:, :, 0].mean((1, 2, 3)).round(3))
            return P, M, F, X
        save(name, s, P, **extra)
        print(name, s, f"{time.time() - t0:.0f}s", flush=True)


def best():
    """העותק של facts_v3 שנבחר על בתי הפיתוח (dev_dig.py), לפני המבחן."""
    return json.loads((O / "choice.json").read_text())["name"] + ".pt"


def joint():
    """שתי הרשתות וצעד ההתחלה, למשל 'regress_s0+facts_v3_s0@800'. נבחרו על מבני הפיתוח
    (results/dig_v3/criteria_joint.md)."""
    return json.loads((O / "joint_choice.json").read_text(encoding="utf-8"))["name"]


@torch.no_grad()
def prob(m, C, F, bs=64):
    from train_facts3 import guess

    return np.concatenate(
        [
            guess(m, torch.from_numpy(C[b : b + bs]).to(dev).float(), torch.from_numpy(F[b : b + bs]).to(dev).float())
            .float()
            .sigmoid()
            .cpu()
            .numpy()
            for b in range(0, len(C), bs)
        ]
    )


def binary(p, th, c):
    q = p > np.array([th, 0.5, 0.5])[:, None, None]
    q[0] = (q[0] & ~c[1]) | c[0]
    return q


def cut(m):
    """הסף של הרשת הרגילה נבחר על בתי הפיתוח: F1 של קווי הקיר, אותם מקרים שעליהם נבחר גם העותק של הדיפוזיה."""
    import dev_dig as V

    Q = [q for q in V.cases(V.sets()) if q[0] != "synthetic"]
    C = np.stack([q[2] for q in Q])
    p = prob(m, C, np.stack([q[4] for q in Q]))
    S = {}
    for th in np.arange(0.1, 0.65, 0.05):
        S[round(float(th), 2)] = round(
            float(
                np.nanmean([(lines.f1(binary(a, th, c)[0], q[3][0], ~c[1]) or [np.nan])[0] for a, c, q in zip(p, C, Q)])
            ),
            4,
        )
    b = max(S, key=S.get)
    print("threshold", b, S)
    return b


def count(t):
    return len(compartments(t[0], t[1] | t[0])[1])


def closed(t, n):
    k = count(t)
    return 1 - abs(k - n) / max(k, n, 1)


def found(t, L, ids, free):
    """שיעור החדרים שרובם באזור הנסתר ושנמצא להם חלל חופף ב-50%."""
    A, ia, _ = compartments(t[0], t[1] | t[0])
    q = [i for i in ids if (free & (L == i)).sum() > 0.5 * (L == i).sum()]
    if not q:
        return None
    return float(
        np.mean(
            [
                max(
                    [(lambda a, b: (a & b).sum() / (a | b).sum())(L == i, A == j) for j in ia if (A == j)[L == i].any()]
                    or [0]
                )
                >= 0.5
                for i in q
            ]
        )
    )


ARMS = ("extend", "nearest", "llm", "regress", "before", "diffusion", "joint")


def ran():
    """הזרועות שרצו על כל האתרים. למשל בלי llm, כשאין Ollama."""
    return [a for a in ARMS if all((W / f"{a}_{s}.npz").exists() for s in G.SITES)]


def score():
    arms = ran()
    R = {}
    cal = {}
    for s, g, X, ids, M, F in sites():
        r = R[s] = dict(group=g, ids=ids)
        T = [compartments(x[0], x[1] | x[0]) for x in X]
        n0 = [len(t[1]) for t in T]
        for a in arms:
            P, z = load(a, s)
            used = set(z["used"].tolist()) if a == "llm" else set(range(len(M)))
            q = {}
            for j, (i, c) in enumerate(M):
                if j not in used:
                    continue
                free = ~c[1]
                L, idl, _ = T[i]
                J = [join(p, c) for p in P[j]]
                f = [(lines.f1(p[0], X[i][0], free) or [np.nan])[0] for p in J]
                k = int(z["pick"][j]) if "pick" in z else 0
                e = dict(
                    mean=float(np.mean(f)),
                    pick=f[k],
                    top=float(np.max(f)),
                    cells=(tp.f1(J[k][0], X[i][0], free) or [np.nan])[0],
                    rooms=closed(J[k], n0[i]),
                    found=found(J[k], L, idl, free),
                )
                for u, x in e.items():
                    q.setdefault(u, {}).setdefault(i, []).append(x)
                if j % 3 == (j // 3) % 3:
                    q.setdefault("one", {}).setdefault(i, []).append(e["pick"])
                if a in ("regress", "before", "diffusion", "joint"):
                    far = free & (ni.distance_transform_edt(~c[0]) > 3)
                    pr = z["prob"][j] / 255.0 if a == "regress" else P[j, :, 0].mean(0)
                    near = ni.distance_transform_edt(~X[i][0]) <= 2
                    h = cal.setdefault(a, np.zeros((8, 3)))
                    b = (
                        np.clip((pr * 8).astype(int), 0, 7)
                        if a == "regress"
                        else np.clip(np.round(pr * 8).astype(int) - 1, 0, 7)
                    )
                    on = far & (pr > (0.0625 if a == "regress" else 0))
                    for u in range(8):
                        e_ = on & (b == u)
                        h[u] += e_.sum(), (e_ & near).sum(), pr[e_].sum()
            av = lambda v: (lambda y: float(np.mean(y)) if y else None)(
                [x for x in v if x is not None and not np.isnan(x)]
            )
            r[a] = {u: [av(v.get(i, [])) for i in range(len(X))] for u, v in q.items()}
        print(s, " | ".join(f"{a} {np.mean([v for v in r[a]['pick'] if v is not None]):.3f}" for a in arms), flush=True)
    by = lambda f: [[x for s in G.SITES if R[s]["group"] == g for x in f(R[s])] for g in range(1, 5)]
    d = lambda a, u, b, v=None: G.strat(
        by(lambda r: [x - y for x, y in zip(r[a][u], r[b][v or u]) if x is not None and y is not None])
    )
    mean = lambda a, u: float(np.mean([np.mean([x for x in q if x is not None]) for q in by(lambda r: r[a][u])]))
    V = {}

    def put(k, q, ok):
        V[k] = dict(q, ok=bool(ok(q)))

    if {"before", "diffusion"} <= set(arms):
        put("V-1", d("diffusion", "pick", "before"), lambda q: q["diff"] >= 0.03 and q["lo"] > 0)
    if {"extend", "diffusion"} <= set(arms):
        put("V-2", d("diffusion", "pick", "extend"), lambda q: q["diff"] >= 0.05 and q["lo"] > 0)
    if {"nearest", "diffusion"} <= set(arms):
        put("V-3", d("diffusion", "pick", "nearest"), lambda q: q["diff"] >= 0.05 and q["lo"] > 0)
    if {"llm", "diffusion"} <= set(arms):
        put("V-4", d("diffusion", "one", "llm"), lambda q: q["diff"] >= 0.05 and q["lo"] > 0)
    if {"regress", "diffusion"} <= set(arms):
        put("V-5", d("diffusion", "pick", "regress"), lambda q: q["lo"] > -0.02)
        put("V-6", d("diffusion", "rooms", "regress"), lambda q: q["lo"] > 0)
    S = {a: {u: round(mean(a, u), 3) for u in ("pick", "mean", "top", "one", "cells", "rooms", "found")} for a in arms}
    C = {
        a: [dict(n=int(n), said=round(float(p / max(1, n)), 3), right=round(float(k / max(1, n)), 3)) for n, k, p in h]
        for a, h in cal.items()
    }
    if "diffusion" in arms:
        h = cal["diffusion"][-1]
        put("V-7", dict(right=float(h[1] / max(1, h[0])), n=int(h[0])), lambda q: q["right"] >= 0.85)
    if "joint" in arms:  # criteria_joint.md
        put("J-1", d("joint", "pick", "diffusion"), lambda q: q["diff"] >= 0.05 and q["lo"] > 0)
        put("J-2", d("joint", "pick", "regress"), lambda q: q["lo"] > -0.02)
        put("J-3", d("joint", "found", "regress"), lambda q: q["lo"] > 0)
        put("J-4", d("joint", "top", "regress", "pick"), lambda q: q["diff"] >= 0.03 and q["lo"] > 0)
        h = cal["joint"][-1]
        put("J-5", dict(right=float(h[1] / max(1, h[0])), n=int(h[0])), lambda q: q["right"] >= 0.85)
    for a in arms:
        print(f"{a:10s}", S[a])
    print("VERDICT", json.dumps(V))
    (O / "results.json").write_text(
        json.dumps(dict(means=S, verdict=V, calibration=C, rows=R), indent=1, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    import speed

    speed.fast()
    score() if sys.argv[1] == "score" else [arm(a) for a in sys.argv[1:]]

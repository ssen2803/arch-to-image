"""Pictures of the final talk (final.tpl.html), drawn from the stored answers of the registered test.

From this folder: ..\\..\\.venv\\Scripts\\python -W ignore -X utf8 final_assets.py NAME, where NAME is one of

    train     synthetic plans and real test plans (CPU)
    case      six answers on one dig, agreement map (CPU)
    steps     the model at work on the same dig (GPU)
    sure      the same dig in the app, every proposed wall with its chance (GPU; after place_test.py trust)
    next      where to dig next, before and after the advised square (after next_dig.py score test)
    large     two buildings of 30 to 60 m from the test in 08_reconstruction/results/big: the median case and
              the weakest building (GPU)
    curve     the score by how much the report tells (08_reconstruction/results/info_curve)
    collect   pictures that the app made for the invented and public-domain sites
    nine      one painting of each of the nine places in Jerusalem (data/external/jerusalem_nine, not in git)
    models    ../model_dig.html, ../model_house.html and ../model_quarter.html, 3D models in one file each
    report    ../report_demo.html, the file that the app saves for the invented excavation (in Hebrew)
    turn      a short animation of one 3D model, layer after layer (CPU, needs Chrome and Node)
    demo      ../demo.mp4, the running app recorded with captions (CPU, needs Chrome, Node and ffmpeg, and the
              app must be running)
    app       six moments of that recording in one picture for the README (needs ffmpeg; look at it after a new
              recording)
    readme    figures of README.md, cut from the pictures of the slides (one more argument: their folder)

No example is picked by hand: the dig on the slides is the one whose score is the median among the test buildings whose
plans may be shown (Butler 1913, public domain; Pompeii from OpenStreetMap, ODbL). Plans under copyright count in the
numbers and are never drawn.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P06 = ROOT / "06_layout_prior"
sys.path[:0] = [str(P06 / "src"), str(ROOT / "08_reconstruction" / "src")]
OUT = ROOT / "visuals" / "final"
OPEN = {
    "umm_el_jimal": "House {}, Umm idj-Djimal",
    "uej_churches": "{}, Umm idj-Djimal",
    "pompeii": "a building in Pompeii",
}
CHURCH = dict(
    cathedral="the Cathedral",
    chapel_e="a chapel",
    double="the Double Church",
    julianos="the Church of Julianos",
    klaudianos="the Church of Klaudianos",
    masechos="the Church of Masechos",
    numerianos="the Church of Numerianos",
)


def named(site, i):
    """How a building is called on a slide. The other churches carry the name of their side of the town."""
    i = str(i).split(":")[-1]
    return OPEN[site].format(CHURCH.get(i, f"the {i.capitalize()} Church") if site == "uej_churches" else i)


ARMS = ["extend", "nearest", "llm", "regress", "before", "diffusion", "joint"]
FOUND, TEXT, MODEL, INK = (40, 90, 170), (60, 150, 110), (235, 130, 30), (21, 34, 42)  # the colours of render3d.SRC
RAMP = [
    (253, 236, 219),
    (251, 217, 183),
    (248, 196, 146),
    (244, 173, 107),
    (238, 149, 69),
    (224, 123, 32),
    (193, 98, 16),
    (156, 74, 7),
]


def tile(found=None, known=None, add=None, truth=None, votes=None, box=None, s=6, plain=None):
    """One plan as a picture. Cells of 25 cm; found walls blue, proposed walls orange, hidden real walls as an
    ink outline."""
    n = 128 if found is None else len(found)
    a = np.full((n, n, 3), 255, np.uint8)
    if known is not None:
        a[~known] = (230, 236, 233)
    if votes is not None:
        for k in range(1, 9):
            a[votes == k] = RAMP[k - 1]
    if add is not None:
        a[add] = MODEL
    if found is not None:
        a[found] = FOUND
    if plain is not None:
        a[plain[1]], a[plain[2]], a[plain[0]] = (237, 241, 239), (246, 226, 190), INK
    y0, x0, y1, x1 = box or (0, 0, n, n)
    im = Image.fromarray(a[y0:y1, x0:x1]).resize(((x1 - x0) * s, (y1 - y0) * s), 0)
    if truth is not None:  # outline: every edge between a real hidden wall cell and its neighbour
        d = ImageDraw.Draw(im)
        t = np.pad(truth, 1)
        for y in range(y0, y1):
            for x in range(x0, x1):
                if not t[y + 1, x + 1]:
                    continue
                X, Y = (x - x0) * s, (y - y0) * s
                for ok, line in (
                    (t[y, x + 1], (X, Y, X + s, Y)),
                    (t[y + 2, x + 1], (X, Y + s, X + s, Y + s)),
                    (t[y + 1, x], (X, Y, X, Y + s)),
                    (t[y + 1, x + 2], (X + s, Y, X + s, Y + s)),
                ):
                    if not ok:
                        d.line(line, fill=INK, width=2)
    return im


def frame(*masks, pad=6):
    """Common crop for all pictures of one dig: square, around everything that is drawn, with 1.5 m of margin."""
    ys, xs = np.where(np.any(masks, axis=0))
    n = len(masks[0])
    y0, y1, x0, x1 = ys.min() - pad, ys.max() + pad + 1, xs.min() - pad, xs.max() + pad + 1
    side = min(n, max(y1 - y0, x1 - x0))
    fit = lambda a, b: int(np.clip((a + b - side) // 2, 0, n - side))
    y, x = fit(y0, y1), fit(x0, x1)
    return y, x, y + side, x + side


def save(im, name):
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / name, optimize=True)
    print(name, im.size)


def cases(arm="joint"):
    """[(score, site, j)] of the shown sample of every public-domain dig, and the test data by site."""
    import eval_dig as E
    import lines

    S, rows = {}, []
    for s, g, X, ids, M, F in E.sites(list(OPEN)):
        P, z = E.load(arm, s)
        S[s] = (X, ids, M, F)
        for j, (i, c) in enumerate(M):
            k = int(z["pick"][j]) if "pick" in z else 0
            f = lines.f1(E.join(P[j, k], c)[0], X[i][0], ~c[1])
            if f:
                rows.append((f[0], s, j))
    return sorted(rows), S


def case(arm="joint"):
    import eval_dig as E
    import lines

    R, S = cases(arm)
    info = {}
    ran = {s: set(E.load("llm", s)[1]["used"].tolist()) for s in OPEN}
    # the language model ran on one dig per building, so the median case is the closest one that every method
    # ran
    mid = min((q for q in R if q[2] in ran[q[1]]), key=lambda q: abs(q[0] - R[len(R) // 2][0]))
    # a weak and a strong one, chosen by their place in the list: nine of ten are better, nine of ten are worse
    for tag, (score, s, j) in (("median", mid), ("low", R[len(R) // 10]), ("high", R[-1 - len(R) // 10])):
        X, ids, M, F = S[s]
        i, c = M[j]
        t, free = X[i][0], ~c[1]
        got = {}
        for a in ARMS:
            if (E.W / f"{a}_{s}.npz").exists():
                P, z = E.load(a, s)
                if a == "llm" and j not in z["used"].tolist():
                    continue
                k = int(z["pick"][j]) if "pick" in z else 0
                w = E.join(P[j, k], c)[0]
                got[a] = (w, (lines.f1(w, t, free) or [0])[0], np.stack([E.join(p, c)[0] for p in P[j]]).sum(0))
        b = frame(t, c[0], *[w for w, _, _ in got.values()])
        hid = t & free
        save(tile(c[0], c[1], box=b), f"{tag}_dig.png")
        save(tile(c[0], c[1], truth=hid, box=b), f"{tag}_truth.png")
        for a, (w, f, v) in got.items():
            save(tile(c[0], c[1], add=w & ~c[0], truth=hid, box=b), f"{tag}_{a}.png")
        if arm in got:
            save(tile(c[0], c[1], votes=np.where(c[0], 0, got[arm][2]), truth=hid, box=b), f"{tag}_votes.png")
        info[tag] = dict(
            site=s,
            name=named(s, ids[i]),
            dig=["trench", "gap", "squares"][j % 3],
            j=j,
            box=[int(q) for q in b],
            side_m=(b[2] - b[0]) / 4,
            score={a: round(float(f), 3) for a, (_, f, _) in got.items()},
            words=E.words(F[j]),
            n=len(R),
        )
    (OUT / "case.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=1)[:1500])


def three(side=500, gap=24, line=36):
    """The strong, the median and the weak case for README.md, each with what was found, the answer of both networks
    and the answer of the rule. The pictures come from case(). -> fig_cases.jpg"""
    info = json.loads((OUT / "case.json").read_text(encoding="utf-8"))
    title, small = (ImageFont.truetype(f, n) for f, n in (("arialbd.ttf", 27), ("arial.ttf", 23)))
    top = 84
    o = Image.new("RGB", (3 * side + 2 * gap, top + 3 * (side + line) + 2 * gap), "white")
    pen = ImageDraw.Draw(o)
    head = (
        ("high", "Strong: nine of ten score lower"),
        ("median", "The median"),
        ("low", "Weak: nine of ten score higher"),
    )
    for x, (tag, t) in enumerate(head):
        q, X = info[tag], x * (side + gap)
        name = q["name"].split(",")[0]
        pen.text((X, 2), t, fill=INK, font=title)
        pen.text((X, 42), name[0].upper() + name[1:], fill=INK, font=small)
        # a scale bar of 10 m, beside the name
        s = side * 10 / q["side_m"] / 2
        A, B = X + side - 2 * s - 2, 66
        pen.rectangle([A, B, A + s, B + 8], fill=INK, outline=INK)
        pen.rectangle([A + s, B, A + 2 * s, B + 8], fill="white", outline=INK)
        pen.text((A, B - 25), "0", fill=INK, font=small)
        pen.text((A + 2 * s, B - 25), "10 m", fill=INK, font=small, anchor="ra")
        rows = (
            ("dig", "What was found"),
            ("joint", f"Both networks: {q['score']['joint']:.2f}"),
            ("extend", f"The rule: {q['score']['extend']:.2f}"),
        )
        for y, (k, t_) in enumerate(rows):
            Y = top + y * (side + gap + line) + line
            pen.text((X, Y - 29), t_, fill=INK, font=small)
            o.paste(Image.open(OUT / f"{tag}_{k}.png").convert("RGB").resize((side, side), 1), (X, Y))
            pen.rectangle([X, Y, X + side - 1, Y + side - 1], outline=(181, 196, 191), width=2)
    o.save(OUT / "fig_cases.jpg", quality=90, optimize=True)
    print("fig_cases.jpg", o.size)


def steps(samples=4):
    """How the two networks answer the median dig: what was found, the chance of a wall, the guess with noise,
    two steps, the plan; and four finished samples. The same noise as in the test."""
    import torch

    import eval_dig as E
    import mean_start as H
    import train_period as tp
    from diffusion_pilot import T_STEPS, cosine_alpha_bar

    info = json.loads((OUT / "case.json").read_text(encoding="utf-8"))["median"]
    s, g, X, ids, M, F = next(E.sites([info["site"]]))
    j, b = info["j"], info["box"]
    c = M[j][1]
    m = H.load(E.joint())
    ab = torch.tensor(cosine_alpha_bar(), dtype=torch.float32, device=tp.dev)
    ts = np.linspace(T_STEPS - 1, 0, 50).round().astype(int)
    ts = ts[ts <= m.t0]
    print("steps", len(ts), "from", ts[0])
    C = torch.from_numpy(np.stack([c] * samples)).to(tp.dev).float()
    f = torch.from_numpy(np.stack([F[j]] * samples)).to(tp.dev).float()
    z = torch.stack(
        [torch.randn(3, 128, 128, generator=torch.Generator().manual_seed(77 + 1000 * j + q)) for q in range(samples)]
    ).to(tp.dev)
    pin, val = tp.pins(C)

    def grey(q, name):  # q: 0 no wall, 1 wall; blue: the pinned evidence
        a = np.stack([np.clip(255 * (1 - q), 0, 255).astype(np.uint8)] * 3, -1)
        a[c[0]] = FOUND
        save(Image.fromarray(a[b[0] : b[2], b[1] : b[3]]).resize(((b[3] - b[1]) * 6, (b[2] - b[0]) * 6), 0), name)

    save(tile(c[0], c[1], box=b), "step_0.png")
    with torch.no_grad():
        p1 = m.mean(C, f)
        grey(p1[0, 0].cpu().numpy(), "step_1.png")
        x = ab[ts[0]].sqrt() * (p1 * 2 - 1) + (1 - ab[ts[0]]).sqrt() * z
        grey((x[0, 0].cpu().numpy() + 1.5) / 3, "step_2.png")
        for n, t in enumerate(ts):
            a = ab[t]
            p = ab[ts[n + 1]] if n + 1 < len(ts) else torch.tensor(1.0, device=tp.dev)
            x = torch.where(pin, a.sqrt() * val + (1 - a).sqrt() * z, x)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=tp.dev == "cuda"):
                e = m(x, torch.full((samples,), float(t), device=tp.dev), C, f).float()
            x0 = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(-1, 1)
            e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            x = p.sqrt() * x0 + (1 - p).sqrt() * e
            if n + 1 in (14, 28):
                grey((x[0, 0].cpu().numpy() + 1.5) / 3, f"step_{3 + (n + 1 == 28)}.png")
    w = torch.where(pin, val, x)[:, 0].cpu().numpy() > 0
    # the answers of the test itself. On another processor the same noise can end a little differently
    have = E.load("joint", s)[0][j, :samples, 0]
    for q in range(samples):
        save(tile(c[0], c[1], add=(have[q] & ~c[1]), box=b), f"sample_{q}.png")
    save(tile(c[0], c[1], add=(w[0] & ~c[1]), box=b), "step_5.png")
    print(
        "wall cells that differ from the test:",
        [int(((w[q] ^ have[q]) & ~c[1]).sum()) for q in range(samples)],
        "of",
        [int((have[q] & ~c[1]).sum()) for q in range(samples)],
    )


def _digs():
    """The 150 test digs as next_dig.py saw them, on a grid of 160: (the building of each dig, its proposals,
    the digs, the buildings, the facts, the test, the chance of a wall by the plain network)."""
    import eval_dig as E
    import mean_start as H
    import next_dig as D
    import squares

    q, z = json.loads(squares.TEST.read_text(encoding="utf-8")), np.load(D.RUNS / "test_160.npz")
    P = np.unpackbits(z["P"], axis=-1)[..., :160].astype(bool)
    _, C, X, F, _ = D.cases("test", 160)
    who = [(site, ids[i]) for site, _, _, ids, M, _ in E.sites() for i, _ in M]
    net, views = H.split(q["name"])
    m = H.load(H.nets(net)[0][0] + (f"x{views}" if views > 1 else ""), 160)
    return who, P, C, X, F, q, lambda c, f: H.prob(m, c[None], f[None])[0, 0]


def certain():
    """The same dig as the app shows it: it knows only the walls that were found, and every proposed wall is
    shaded by the chance that the app writes on it.
    The few floors that a label marks as excavated are drawn grey like the rest: white dots there would need
    an explanation of their own."""
    import eval_dig as E
    import from_plan as fp
    import from_report as fr
    import place_test as PT
    import sure

    info, J = json.loads((OUT / "case.json").read_text(encoding="utf-8"))["median"], sure.load()
    n = 0
    for (
        s,
        g,
        X,
        ids,
        M,
        F,
    ) in E.sites():  # the place of the dig in the test, because it is also the seed of the noise there
        if s == info["site"]:
            break
        n += len(M)
    j = info["j"]
    i, c = M[j]
    fr.WEIGHTS, fp.SIDE = J["weights"], J["side"]
    w, k = c[0], PT.known(J["rule"], (s, "", c, X[i].astype(bool), F[j]), n + j)
    ys, xs = np.where(k)
    y, x = ys.min(), xs.min()
    b = np.s_[y : ys.max() + 1, x : xs.max() + 1]
    Z, A, H = fr.around((w[b], (k & ~w)[b], {}), F[j], seed=n + j)
    _, t, v, d = Z[0]
    q = dict(share=fp.share(A), seen=v)
    if H is not None:
        q["chance"] = fp.put(H, d[0] - fp.PAD, d[1] - fp.PAD, len(v), np.uint8)
    p = sure.percent(q["share"], v, J["coef"], q.get("chance"))
    m = 32  # the proposal may pass the edge of the test's grid
    home = lambda a, T=bool: fp.put(a, y - d[0] + m, x - d[1] + m, 128 + 2 * m, T)
    add, p = home(t[0] & ~v), home(p, np.uint8)
    w, k, hid = (np.pad(q, m) for q in (w, k, X[i][0] & ~w))
    box = frame(w, add, hid)
    im = tile(w, w, votes=np.where(add, np.clip(np.ceil(p / 12.5), 1, 8), 0).astype(int), truth=hid, box=box)
    import app_test as T
    import next_dig as D
    import squares

    # the square that the system advises here, when the excavated ground is known: the same one as in the test
    _, P, C, _, F_, q, chance = _digs()
    at = (
        squares.advise(chance(C[n + j], F_[n + j]), D.inside(P[n + j]), C[n + j][1])
        if q["pass"]["G-1"] and q["pass"]["G-2"]
        else None
    )
    if at:
        y, x = ((squares.CELLS * o - o_ + m - e) * 6 for o, o_, e in zip(at, T.middle(c, 160)[1], box))
        ImageDraw.Draw(im).rectangle(
            (x, y, x + squares.SIDE * squares.CELLS * 6, y + squares.SIDE * squares.CELLS * 6), outline=INK, width=6
        )
    save(im, "median_sure.png")
    (OUT / "sure.json").write_text(json.dumps(dict(square=bool(at))), encoding="utf-8")
    print(
        "proposed wall cells by chance:",
        {f"{a}-{a + 20}%": int((add & (p >= a) & (p < a + 20 + (a == 80))).sum()) for a in range(0, 100, 20)},
    )


def nextdig(s=6):
    """Where to dig next, on the test dig whose gain is the median among the plans that may be shown: before
    the advised square is opened, and after."""
    import eval_dig as E
    import lines
    import next_dig as D
    import squares

    who, P, C, X, F, q, chance = _digs()
    score = lambda p, c, t, on: (lines.f1(E.binary(p, q["threshold"], c)[0], t[0], on) or [np.nan])[0]
    rows = []
    for j, (c, t, f) in enumerate(zip(C, X, F)):
        if who[j][0] not in OPEN:
            continue
        p = chance(c, f)
        at = squares.advise(p, D.inside(P[j]), c[1])
        if at is None:
            continue
        c2 = D.dug(c, t, D.square(at, 160))
        p2 = chance(c2, f)
        a, b = score(p, c, t, ~c[1]), score(p2, c2, t, ~c[1])
        if np.isfinite(a + b):
            rows.append((b - a, j, at, a, b, p, p2, c2))
    gain, j, at, a, b, p, p2, c2 = sorted(rows, key=lambda r: r[0])[len(rows) // 2]
    c, t = C[j], X[j]
    box = frame(t[0], c[0], D.square(at, 160))
    side = (box[2] - box[0]) * s
    im = Image.new("RGB", (2 * side + 40, side), "white")
    for k, (d, v) in enumerate(((c, p), (c2, p2))):
        one = tile(d[0], d[1], votes=np.where(d[0], 0, np.floor(8 * v)).astype(int), truth=t[0] & ~d[1], box=box, s=s)
        y, x = ((squares.CELLS * o - e) * s for o, e in zip(at, box))
        ImageDraw.Draw(one).rectangle(
            (x, y, x + squares.SIDE * squares.CELLS * s, y + squares.SIDE * squares.CELLS * s), outline=INK, width=6
        )
        im.paste(one, (k * (side + 40), 0))
    save(im, "fig_next.jpg")
    info = dict(name=named(*who[j]), before=round(float(a), 2), after=round(float(b), 2), n=len(rows))
    (OUT / "next.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(info)


def large(side=560, gap=26):
    """Two buildings of the test on 30 to 60 m: the case with the median score, and the building with the
    lowest scores. The proposals are drawn again with the seeds of the test. -> fig_large.jpg"""
    import big_test as b
    from real_dig import extend

    D = json.loads((b.O / "results.json").read_text())
    key = next(k for k in D if k.startswith("mosaic:"))
    f, Q = np.array([q["f1"] for q in D[key]]), b.cases("test")
    assert [[q[0], q[1]] for q in Q] == [c[:2] for c in D["cases"]]
    names = [q[0] for q in Q]
    low = min(set(names), key=lambda n: f[[m == n for m in names]].mean())
    picks = [int(np.argsort(f)[len(f) // 2]), next(i for i, q in enumerate(Q) if q[0] == low and q[1] == "window")]
    m, stride = b.load(key.split(":", 1)[1]), json.loads((b.O / "choice.json").read_text())["stride"]
    title = ImageFont.truetype("arialbd.ttf", 27)
    head = ["Walls that were found", "The rule: walls extended", "First proposal of the networks", "The real building"]
    o = Image.new("RGB", (4 * side + 3 * gap, 44 + 2 * side + gap), "white")
    for x, t in enumerate(head):
        ImageDraw.Draw(o).text((x * (side + gap) + 4, 4), t, fill=INK, font=title)
    info = []
    for y, i in enumerate(picks):
        n, kind, w, v = Q[i]
        P, R = b.fill(m, v, b.K, 500 + i, stride)[0, 0] > 0, extend(np.stack([v, v]), 24, 8)
        box, one = frame(w, v, P | v), lambda **k: tile(v, box=box, s=4, **k).resize((side, side), 1)  # noqa: E731
        real = tile(np.zeros_like(v), plain=(w, np.zeros_like(w), np.zeros_like(w)), box=box, s=4).resize(
            (side, side), 1
        )
        for x, im in enumerate([one(), one(add=R & ~v), one(add=P & ~v), real]):
            o.paste(im, (x * (side + gap), 44 + y * (side + gap)))
        info.append(
            dict(
                name=n,
                dig=kind,
                score=round(float(f[i]), 3),
                rule=round(float(D["extend"][i]["f1"]), 3),
                side_m=(box[2] - box[0]) / 4,
                long_m=max(b.plans("test")[names[::3].index(n)][1].shape) / 4,
                each=[round(float(f[j]), 3) for j, q in enumerate(names) if q == n],
            )
        )
    o.save(OUT / "fig_large.jpg", quality=90, optimize=True)
    (OUT / "large.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("fig_large.jpg", o.size, info)


def train():
    """Left: what the model learned from (rule-made plans, four building groups). Right: what it is tested on
    (real, public domain)."""
    from groups_data import make, real

    for g, k in ((1, "roman"), (2, "byzantine"), (3, "church"), (4, "islamic")):
        X = make(g, 3, 4242)
        for i, t in enumerate(X):
            save(tile(plain=t, s=3), f"train_{k}_{i}.png")
    R = real()
    for s in OPEN:
        g, X, ids = R[s]
        for i in range(min(4, len(X))):
            save(tile(plain=X[i], s=3), f"test_{s}_{i}.png")


# only sites written for the project and Butler 1913 (public domain) are used here
SITES = ROOT / "data" / "restricted" / "app_sites"
SHEETS = ("early_roman_galilee", "byzantine_negev", "early_islamic_negev", "mamluk_village")


def jpg(src, name, crop=None, w=1536):
    """A painting or a render as JPEG. crop: fractions (x0, y0, x1, y1)."""
    if not Path(src).exists():
        return print("missing:", Path(src).relative_to(ROOT))
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop([round(c * q) for c, q in zip(crop, (im.width, im.height) * 2)])
    if im.width > w:
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    OUT.mkdir(parents=True, exist_ok=True)
    im.save(OUT / name, quality=90, optimize=True)
    print(name, im.size)


def square(src, name, crop=(0, 0, 1, 1), side=640):
    """A picture of the app as a square PNG, on the grey that means "unknown" on every plan of the talk."""
    if not Path(src).exists():
        return print("missing:", Path(src).relative_to(ROOT))
    im = Image.open(src).convert("RGB")
    im = im.crop([round(c * q) for c, q in zip(crop, (im.width, im.height) * 2)])
    im.thumbnail((side, side), Image.LANCZOS)
    Z = Image.new("RGB", (side, side), (215, 219, 221))
    Z.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    save(Z, name)


def numbered(site, name, crop, tag, side=640, size=46):
    """The measured plan of a site as a square PNG. One number that is written both in the report and on the
    plan (tag) is drawn large, on its spot."""
    square(SITES / site / "plan_walls.png", name, crop, side)
    assert tag in {
        q.get("name") for q in json.loads((SITES / site / "built.json").read_text(encoding="utf-8"))["links"]
    }, f"the report does not mention {tag}"
    im = Image.open(OUT / name).convert("RGB")
    w, h = Image.open(SITES / site / "plan_walls.png").size
    x0, y0, x1, y1 = (c * q for c, q in zip(crop, (w, h) * 2))
    k = min(side / (x1 - x0), side / (y1 - y0), 1)
    dx, dy = (side - (x1 - x0) * k) / 2, (side - (y1 - y0) * k) / 2
    for q in json.loads((SITES / site / "plan.json").read_text(encoding="utf-8")).get("loci", []):
        if q["kind"] + q["num"] == tag:
            label(im, ((q["x"] * w - x0) * k + dx, (q["y"] * h - y0) * k + dy), tag, size)
    save(im, name)


def label(im, at, text, size):
    """The green tag of a number, centred on a point of a picture."""
    pen, font, (x, y) = ImageDraw.Draw(im), ImageFont.truetype("segoeuib.ttf", size), at
    a, b = pen.textlength(text, font=font) / 2 + 10, size * 0.62
    pen.rounded_rectangle([x - a, y - b, x + a, y + b], 10, fill=(44, 110, 73))
    pen.text((x, y), text, fill="white", font=font, anchor="mm")


def raised(site, sheet, view, name, tag, size=43):
    """The same number on a picture of the 3D model, at the place where the app marks it."""
    import mesh, paint_period as pp, render3d

    pp.SITES = SITES
    v = pp.scene(site, sheet)
    eye, look, *_ = pp.camera(v.S, v.info, v.plan, v.part, view)
    p = next(p for p in mesh.pinned(v.S) if p.get("name") == tag)
    im = Image.open(OUT / name).convert("RGB")
    x, y, _ = render3d.project([*p["at"][0], max(p["top"][0])], eye, look, 40, im.size)[0]
    label(im, (x, y), tag, size)
    im.save(OUT / name, quality=90, optimize=True)
    print(name, tag, round(x), round(y))


def certain_map(site, shape=(360, 290), pad=1.5):
    """The certainty map of the app, close to the building and without the frame of the advised square, which
    the talk explains later."""
    import sure as chance
    from from_report import certainty

    with np.load(SITES / site / "plan.npz") as z:
        q = {k: z[k] for k in z.files}
    im = certainty(q["plan"], q["seen"], chance.shown(q, str(q["key"]))[0])
    ys, xs = np.where(q["plan"][0] | q["seen"])
    k = im.width / len(q["seen"])
    (y0, y1), (x0, x1) = ((a.min() * k - pad * 4 * k, (a.max() + 1) * k + pad * 4 * k) for a in (ys, xs))
    h = max(y1 - y0, (x1 - x0) * shape[1] / shape[0])
    w, y, x = h * shape[0] / shape[1], (y0 + y1) / 2, (x0 + x1) / 2
    save(im.crop([round(v) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)]), "flow_votes.png")


def collect():
    for k in SHEETS:
        # from close by the stone, the roof and the dress are visible
        near = SITES / "demo_farm" / f"paint_{k}_house.png"
        jpg(near if near.exists() else SITES / "demo_farm" / f"paint_{k}.png", f"period_{k}.jpg", w=1100)
    dig, sheet = SITES / "demo_dig", "byzantine_negev"
    jpg(dig / f"paint_{sheet}.png", "hero_paint.jpg")
    jpg(dig / f"src_{sheet}.png", "hero_src.jpg")
    jpg(dig / f"paint_{sheet}_house.png", "flow_paint.jpg", w=900)
    jpg(dig / f"src_{sheet}_house.png", "flow_src.jpg", w=900)
    numbered("demo_dig", "flow_plan.png", (0.05, 0.08, 0.95, 0.77), "L244")
    raised("demo_dig", sheet, "house", "flow_src.jpg", "L244")
    certain_map("demo_dig")
    # built from the text and the plan, as the slide says ("butler_xix" is from the text alone)
    xix, h = SITES / "butler_xix_plan", "byzantine_hauran_front"
    jpg(xix / f"paint_{h}.png", "xix_front.jpg")
    seen = json.loads((xix / f"paint_{h}.json").read_text(encoding="utf-8"))
    (OUT / "xix_front.json").write_text(json.dumps({k: seen[k] for k in ("openings", "there")}), encoding="utf-8")
    church, h = SITES / "demo_church", "byzantine_hauran_land"  # README: the church among the real hills
    if (church / f"paint_{h}.png").exists():
        jpg(church / f"paint_{h}.png", "fig_land.jpg")
        seen = json.loads((church / f"paint_{h}.json").read_text(encoding="utf-8"))
        (OUT / "land.json").write_text(json.dumps({k: seen[k] for k in ("openings", "there")}), encoding="utf-8")
    out = ROOT / "08_reconstruction" / "out"
    for f, name in (
        ("_map.png", "quarter_map.jpg"),
        ("view_src.png", "quarter_src.jpg"),
        ("view_paint.png", "quarter_paint.jpg"),
    ):
        jpg(out / "quarter" / f, name)
    save(Image.open(xix / "rooms.png").convert("RGB"), "xix_rooms.png")
    sections()
    text_vs_real()


def sections(site="butler_xix_plan", period="byzantine_hauran", ppm=59.0, side=(880, 920), ground=60):
    """House XIX cut open along the line of Butler's own section, and his section, at the same scale and on
    the same ground line.

    ppm: pixels per metre in the scan of his section, from the two rooms with a written width (2.65 m = 160
    px, 8.30 m = 490 px).
    The line A-B passes through the large room, between its west wall and the arch, and looks at the arch.
    """
    import match
    import period as sheets
    import section
    from from_report import build, load_plan, origin

    where = SITES / site
    facts = json.loads((where / "facts.json").read_text(encoding="utf-8"))
    plan, more = load_plan(where)
    sheet = sheets.sheets()[period]
    scene, info = build(
        plan,
        facts["facts"],
        says=facts["says"],
        high=match.storey(facts, sheet.get("arched")),
        roof=sheet["roof"],
        corbel=bool(sheet.get("stairs")),
        **more,
    )
    ((axis, arch, start, _),) = info["arches"]
    room = np.where(match.arched(plan, match.link(plan, facts["facts"]))[0]["core"])[0]
    cut, source, zero = section.cut(scene, axis, (start + arch - 0.4) / 2, 1)
    ours = section.draw(cut, source)
    left = 20 + (np.where(scene.foot["foot"].any(1))[0].min() * scene.res - zero - 0.3) * section.PX
    # the south wall of the large room is about 1 m thick
    right = 20 + (origin(plan) + (room.max() + 1) * 0.25 + 1.05 - zero) * section.PX
    # without the bar: the caption says that the scale is the same
    ours = ours.crop((round(left), 0, round(right), ours.height - 58))
    ours = ours.resize([round(v * ppm / section.PX) for v in ours.size], Image.LANCZOS)
    his = (
        Image.open(ROOT / "08_reconstruction" / "out" / "deck" / "xix_section_l.png")
        .convert("RGB")
        .crop((58, 40, 852, 922))
    )  # the ground line is at row 860 of the scan
    for im, below, name in ((ours, 2, "xix_ours.png"), (his, 922 - 860, "xix_section.png")):
        page = Image.new("RGB", side, "white")
        page.paste(im, ((side[0] - im.width) // 2, side[1] - ground - (im.height - below)))
        save(page, name)
    print("house XIX:", info["chambers"], "rooms, roof at", round(info["peak"] - 0.45, 2), "m")


def text_vs_real(w=740, h=450):
    """Best, median and worst of the houses built from a real text alone (results/real_text/test.json), each
    beside the real plan."""
    import real_text as R

    rows = json.loads((ROOT / "08_reconstruction/results/real_text/test.json").read_text(encoding="utf-8"))["rows"]
    q = sorted(((r["own"], r["name"]) for r in rows if r["own"]), reverse=True)
    T, note = R.truths(), []

    def panel(wall, court, col, name):
        ys, xs = np.where(wall)
        b = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        a = np.full((*wall[b].shape, 3), 255, np.uint8)
        if court is not None:
            a[court[b]] = (246, 226, 190)
        a[wall[b]] = col
        k = min((w - 40) / a.shape[1], (h - 40) / a.shape[0])
        im = Image.fromarray(a).resize((round(a.shape[1] * k), round(a.shape[0] * k)), 0)
        Z = Image.new("RGB", (w, h), "white")
        Z.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
        save(Z, name)

    for i, (f, n) in enumerate((q[0], q[len(q) // 2], q[-1])):
        t = np.load(R.O / n / "plan.npz")["plan"][0] > 0
        panel(t[0], t[2], TEXT, f"words_{i}_text.png")
        panel(T[n], None, INK, f"words_{i}_real.png")
        note.append(dict(name=n, score=f, of=len(q)))
    (OUT / "words.json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    print(note)


BUTLER = (
    "Plans, map and descriptions: H. C. Butler, Syria, Division II, Section A, Part 3 (Leiden 1913), public domain."
)
MODELS = {
    "model_dig": (
        SITES / "demo_dig" / "model.bin",
        "An excavated house, and the walls that the networks propose",
        "Blue: walls that were found. Orange: walls that the networks propose, darker where a wall is more likely. Green: written in the report. Sand: rules for height, roof and openings.",
        "The report and the plan were written for this project.",
    ),
    "model_house": (
        SITES / "butler_xix_plan" / "model.bin",
        "House XIX, Umm idj-Djimal",
        "Blue: walls measured on the plan of 1913. Green: taken from the description. Sand: rules for height, roof and openings. The model of this project added no wall here: the plan shows the whole house. One end of it follows lines that Butler himself drew as conjecture.",
        BUTLER,
    ),
    "model_quarter": (
        ROOT / "08_reconstruction" / "out" / "quarter" / "model.bin",
        "The quarter at the East Gate, Umm idj-Djimal",
        "Blue: walls from detailed plans. Purple: only the outline is known, from the map of 1905. Orange: rooms and courts that the model proposes inside an outline.",
        BUTLER,
    ),
}


def models():
    """Three 3D models, each one HTML file that opens in any browser without a network: a spare for the live
    demonstration. Their reports may be published: invented for the project, or in the public domain."""
    sys.path.insert(0, str(ROOT / "08_reconstruction" / "app"))
    import terrain
    from export import model_page

    for name, (src, title, note, source) in MODELS.items():
        if not src.exists():
            print("missing:", src.relative_to(ROOT))
            continue
        page = model_page(
            src.read_bytes(),
            title,
            source,
            "en",
            note,
            terrain.NOTICE if terrain.of(src.parent) else "",
            free=True,
        )
        (ROOT / "slides" / f"{name}.html").write_text(page, encoding="utf-8", newline="\n")
        print(name, f"{len(page) / 1e6:.1f} MB")


def report(site="demo_dig"):
    """The file that the app saves for one site (in Hebrew), for a reader who does not run the app. ->
    ../report_demo.html"""
    if not site.startswith(("demo_", "butler_")):
        raise SystemExit("only a site that was invented for the project, or a public-domain one")
    sys.path.insert(0, str(ROOT / "08_reconstruction" / "app"))
    import export
    import server

    s = server.status(site)
    page = export.page(s, server.OUT / site, s["title"], s["source"])
    (ROOT / "slides" / "report_demo.html").write_text(page, encoding="utf-8", newline="\n")
    print("report_demo", f"{len(page) / 1e6:.1f} MB")


def turn(site="demo_dig", per=9, colors=160):
    """A short animation of one 3D model: the layers appear one after another, by their source. ->
    visuals/final/turn.gif and turn.jpg (four of its moments)."""
    sys.path.insert(0, str(ROOT / "08_reconstruction" / "app"))
    from export import model_page

    b = SITES / site / "model.bin"
    if not b.exists():
        return print("missing:", b.name, "of", site)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "m.html").write_text(model_page(b.read_bytes(), site, "", "en"), encoding="utf-8")
        subprocess.run(
            ["node", "turn.mjs", str(t / "m.html"), str(t / "f"), "--frames", str(per)],
            cwd=Path(__file__).parent,
            check=True,
        )
        k = json.loads((t / "f" / "turn.json").read_text())
        F = [Image.open(t / "f" / f"f_{i:03d}.png").convert("RGB") for i in range(k["frames"])]
    w, h = F[0].size
    wall = Image.new("RGB", (w, h * len(k["layers"])))
    for i in range(len(k["layers"])):
        wall.paste(F[(i + 1) * per - 1], (0, i * h))
    # one palette for the whole animation, so colours do not flicker
    pal = wall.quantize(colors)
    Q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in F]
    long = [1100 if i % per == per - 1 else 110 for i in range(len(Q))]  # every layer stays for a moment
    long[-1] = 3500
    Q[0].save(OUT / "turn.gif", save_all=True, append_images=Q[1:], duration=long, loop=0, optimize=True)
    L = k["layers"]
    pick = [F[(L.index(x) + 1) * per - 1] for x in (1, 2, 3, "look") if x in L]
    still = Image.new("RGB", (2 * w + 10, 2 * h + 10), "white")
    for i, f in enumerate(pick[:4]):
        still.paste(f, (i % 2 * (w + 10), i // 2 * (h + 10)))
    still.save(OUT / "turn.jpg", quality=88)
    print("turn.gif", len(Q), "frames", f"{(OUT / 'turn.gif').stat().st_size / 1e6:.1f} MB")


NINE = {
    1: ("jer_1_damascus_gate", "front"),
    2: ("jer_2_sisters_of_zion", "front"),
    3: ("jer_3a_bethesda", "site"),
    4: ("jer_4_alexander_nevsky", "site"),
    5: ("jer_5a_holy_sepulchre", "site"),
    6: ("jer_6_cardo", "front"),
    7: ("jer_7_nea", "site"),
    8: ("jer_8_holy_zion", "site"),
    9: ("jer_9_gallicantu", "site"),
}


def nine(shape=(1000, 427)):
    """The nine places that the user of the app asked for, one painting each, cut to the shape of the slide."""
    for n, (site, view) in NINE.items():
        folder = ROOT / "data" / "external" / "jerusalem_nine" / "paint" / site
        found = [
            p
            for p in sorted(folder.glob("paint_*.png"))
            if p.stem.endswith("_front") == (view == "front") and not p.stem.endswith("_house")
        ]
        if not found:
            print("missing:", site, view)
            continue
        im = Image.open(found[-1]).convert("RGB")
        h = im.width * shape[1] / shape[0]
        top = (im.height - h) * (0.42 if view == "front" else 0.5)
        im.crop([0, round(top), im.width, round(top + h)]).resize(shape, Image.LANCZOS).save(
            OUT / f"nine_{n}.jpg", quality=88, optimize=True
        )
        print(f"nine_{n}.jpg", found[-1].name)


def demo(site="demo_dig"):
    """A recorded demonstration of the running app, for the case that the live one is not possible. -> ../demo.mp4"""
    subprocess.run(["node", "demo.mjs", str(ROOT / "slides" / "demo.mp4"), "--site", site], cwd=HERE, check=True)


# seconds in ../demo.mp4: the plan is found, the facts, a number of the report on the model, a click on a
# proposed wall, eight proposals, the painting
MOMENTS = (8, 20, 42, 64, 71, 87)


def app(w=860, gap=10):
    """Six moments of the recorded demonstration, each with its caption. -> fig_app.jpg"""
    o = None
    with tempfile.TemporaryDirectory() as t:
        for i, at in enumerate(MOMENTS):
            f = Path(t) / f"{i}.png"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    str(at),
                    "-i",
                    str(ROOT / "slides" / "demo.mp4"),
                    "-frames:v",
                    "1",
                    "-y",
                    str(f),
                ],
                check=True,
            )
            with Image.open(f) as im:
                a = im.convert("RGB").resize((w, round(w * im.height / im.width)), 1)
            o = o or Image.new("RGB", (3 * w + 4 * gap, 2 * a.height + 3 * gap), (205, 212, 210))
            o.paste(a, (gap + i % 3 * (w + gap), gap + i // 3 * (a.height + gap)))
    o.save(OUT / "fig_app.jpg", quality=88, optimize=True)
    print("fig_app.jpg", o.size)


def curve(boot=5000):
    """How close the building gets to the house that the facts describe, by the number of facts. The band:
    90%, bootstrap over the houses. -> fig_curve.jpg"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((ROOT / "08_reconstruction/results/info_curve/rows.json").read_text())
    levels = ["none", "size", "1", "2", "3", "5", "all"]
    names = [
        "nothing",
        "outer size,\nnumber of rooms",
        "+ 1 room",
        "+ 2 rooms",
        "+ 3 rooms",
        "+ 5 rooms",
        "+ all rooms",
    ]
    A = {(q["site"], q["id"], q["level"]): q for q in rows}
    H = sorted({k[:2] for k in A})
    own, other = (np.array([[A[(*h, v)][k] for v in levels] for h in H]) for k in ("own", "other"))
    lo, hi = np.percentile(own[np.random.default_rng(0).integers(len(H), size=(boot, len(H)))].mean(1), (5, 95), axis=0)
    ink, grey, orange = ([v / 255 for v in c] for c in (INK, (95, 111, 120), MODEL))
    plt.rcParams.update({"font.family": ["Bahnschrift", "Arial"], "font.size": 15})
    f, ax = plt.subplots(figsize=(12.8, 4.9), dpi=125)
    x = np.arange(len(levels))
    ax.fill_between(x, lo, hi, color=orange, alpha=0.16, lw=0)
    ax.plot(x, own.mean(0), color=orange, lw=2.4, marker="o", ms=8, mec="white", mew=1.6, zorder=3)
    ax.plot(x, other.mean(0), color=grey, lw=2.4, marker="o", ms=8, mec="white", mew=1.6, zorder=2)
    for i, v in enumerate(own.mean(0)):
        ax.annotate(f"{v:.2f}", (i, v), (0, 10), textcoords="offset points", ha="center", color=ink)
        if i:  # without facts the two are the same point
            ax.annotate(
                f"{other.mean(0)[i]:.2f}",
                (i, other.mean(0)[i]),
                (0, -22),
                textcoords="offset points",
                ha="center",
                color=grey,
            )
    ax.annotate(
        "the house that\nthe facts describe",
        (x[-1], own.mean(0)[-1]),
        (30, 0),
        textcoords="offset points",
        va="center",
        color=ink,
    )
    ax.annotate(
        "other houses\nof the same site",
        (x[-1], other.mean(0)[-1]),
        (30, 0),
        textcoords="offset points",
        va="center",
        color=ink,
    )
    ax.set(xlim=(-0.35, len(levels) + 0.25), ylim=(0.465, 0.735), xticks=x, yticks=[0.5, 0.6, 0.7])
    ax.set_xticklabels(names, color=ink)
    ax.set_yticklabels(["0.5", "0.6", "0.7"], color=grey)
    ax.set_ylabel("closeness of the walls (F1)", color=grey)
    ax.grid(axis="y", color=(0.83, 0.87, 0.85), lw=1)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    f.tight_layout()
    f.savefig(OUT / "fig_curve.jpg", pil_kwargs=dict(quality=90, optimize=True))
    print("fig_curve.jpg", len(H), "houses", [round(float(v), 3) for v in own.mean(0)])


# data-id of a slide -> figure of README.md
FIGS = dict(flow="flow", data="data", methods="methods", sure="sure", periods="periods", xix="house", fail="fail")
# only the pictures of the slide: its text speaks about other slides
CROPS = dict(periods=(110 / 1920, 176 / 1080, 1290 / 1920, 924 / 1080))


def readme(shots):
    """Figures of README.md: the slides themselves, so that both always show the same numbers. shots: folder
    of `node export.mjs final --shots DIR`."""
    from final_parts import NO

    for key, name in FIGS.items():
        jpg(Path(shots) / f"s{NO(key):02d}.png", f"fig_{name}.jpg", crop=CROPS.get(key, (0, 0, 1, 0.945)), w=1600)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    what = sys.argv[1]
    if what == "case":
        case(*sys.argv[2:3])
    elif what == "readme":
        readme(sys.argv[2])
    else:
        dict(
            three=three,
            steps=steps,
            sure=certain,
            next=nextdig,
            train=train,
            large=large,
            app=app,
            curve=curve,
            collect=collect,
            nine=nine,
            models=models,
            report=lambda: report(*sys.argv[2:3]),
            turn=lambda: turn(*sys.argv[2:3]),
            demo=lambda: demo(*sys.argv[2:3]),
        )[what]()

"""Pictures, numbers and charts of the final talk (final.tpl.html). Loaded by build_decks.context(); only
UPPER-CASE names reach the templates.

Every number is read from a result file of the repository. A number whose test has not run yet shows as a grey
"…" and a picture that is not drawn yet as a dashed box, so a missing result can never look like a result.
Pictures: final_assets.py.
FINAL_RESULTS=<file> reads another results file (only for checking the layout).
"""

import base64
import html
import io
import json
import os
import re
from pathlib import Path

from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent.parent
_PIC = _ROOT / "visuals" / "final"
_DIG = Path(os.environ.get("FINAL_RESULTS") or _ROOT / "06_layout_prior" / "results" / "dig_v3" / "results.json")
_R08 = _ROOT / "08_reconstruction" / "results"
_INK, _INK2, _GRID, _GREY = "#15222A", "#465761", "#D3DDD9", "#7F8C94"
# same colours as render3d.SRC
FOUNDC, TEXTC, MODELC, RULEC, MOODC, MAPC = "#285AAA", "#3C966E", "#EB821E", "#D9BD68", "#B9C7B4", "#B2A0CD"
_RAMP = ["#FDECDB", "#FBD9B7", "#F8C492", "#F4AD6B", "#EE9545", "#E07B20", "#C16210", "#9C4A07"]
MISSING = []


def _uri(im, jpg, q=88):
    b = io.BytesIO()
    if jpg:
        im.convert("RGB").save(b, "JPEG", quality=q, optimize=True)
    else:
        im.save(b, "PNG", optimize=True)
    return f"data:image/{'jpeg' if jpg else 'png'};base64,{base64.b64encode(b.getvalue()).decode()}"


def FIG(name, w, h=None, alt="", crop=None, style=""):
    """A picture of visuals/final at w x h px on the slide, or a dashed box while it does not exist."""
    p = _PIC / name
    if not p.exists():
        MISSING.append(name)
        return f'<div style="width:{w}px;height:{h or round(w * 2 / 3)}px;border:3px dashed #B5C4BF;display:flex;align-items:center;justify-content:center;{style}"><span style="font-size:20px;color:#7F8C94">{html.escape(name)}</span></div>'
    im = Image.open(p)
    jpg = p.suffix == ".jpg"
    if crop:
        im = im.crop([round(c * s) for c, s in zip(crop, (im.width, im.height) * 2)])
    h = h or round(w * im.height / im.width)
    # the middle, in the shape of the box: never stretched
    cut = min(im.width, round(im.height * w / h)), min(im.height, round(im.width * h / w))
    x, y = (im.width - cut[0]) // 2, (im.height - cut[1]) // 2
    im = im.crop((x, y, x + cut[0], y + cut[1]))
    if im.width > 1.6 * w:  # twice the slide size is enough for a sharp picture
        im = im.convert("RGB").resize((round(1.6 * w), round(1.6 * h)), Image.LANCZOS)
    return f'<img src="{_uri(im, jpg)}" alt="{html.escape(alt)}" style="width:{w}px;height:{h}px;object-fit:cover;{"" if jpg else "image-rendering:pixelated;"}{style}">'


def _load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


_D = _load(_DIG)
# precision, recall and the amount of wall, measured after the verdicts
_WIDE = _load(_DIG.with_name("describe.json"))
# the same question on real excavation plans: averages only
_REAL = _load(_DIG.with_name("real_dig.json"))
# R-1, R-2: after the training on broken walls, as the app works
_WORN = _load(_ROOT / "06_layout_prior" / "results" / "app_v4" / "real.json")
# F-1..F-4: after a short training on other real plans
_TUNE = _load(_ROOT / "06_layout_prior" / "results" / "app_v4" / "field.json")
# A-1, A-2: a second, more careful round of that training
_TWO = _load(_ROOT / "06_layout_prior" / "results" / "app_v4" / "field_two.json")
# O-1, O-2: the user draws a line around the excavated ground
_LINE = _load(_ROOT / "06_layout_prior" / "results" / "app_v4" / "outline.json")
# K-1 to K-7: which eight proposals the app shows
_EIGHT = _load(_ROOT / "06_layout_prior" / "results" / "options" / "test.json")
# G-1 to G-3: which square to dig next
_NEXT = _load(_ROOT / "06_layout_prior" / "results" / "next_dig" / "test_160.json")
# O-1 to O-4: doors and windows written back after the painting
_OPEN = _load(_R08 / "openings" / "results.json")
_OPENED = _load(_R08 / "openings" / "results_2.json")  # the same views again, with the painter of today
# M-1 to M-4: which room of the plan a sentence describes
_WORDS = _load(_R08 / "match" / "test.json")
# why the networks lose their advantage on real excavations
_WHY = _load(_DIG.with_name("why_real.json"))
_CASE = _load(_PIC / "case.json") or {}
# the percentage that the app writes on a proposed wall, on the test buildings
_SURE = _load(_R08 / "place" / "sure_test.json")
# the same percentage on plans of real excavations: averages only
_FIELD = _load(_R08 / "place" / "sure_real.json")
# U-1, U-2, U-3: a correction that also looks at how broken the found walls are
_AGAIN = _load(_R08 / "place" / "field.json")
# E-1, E-2, E-3: a simpler correction, the same step for every wall. Neither one is in the app
_STEP = _load(_R08 / "place" / "excavation.json")
# measured after the tests: the same networks when nobody tells them any facts
_BARE = _load(_DIG.with_name("no_facts.json"))
# the main test as the app works: nobody says which ground was excavated
_APPLIKE = _load(_ROOT / "06_layout_prior" / "results" / "app_v4" / "results_2.json")
_SUREBARE = _load(_R08 / "place" / "sure_bare.json")
# T-1, T-2: a calibration of its own for a building without any fact. The app uses it only when both passed
_OWN = _load(_R08 / "place" / "trust_bare.json")
_OWNREAL = _load(_R08 / "place" / "real_bare.json")
_FIRST = _FIELD
if _OWN and _OWNREAL and all(_OWN["pass"].values()) and _OWN["weights"] == _SURE["weights"]:
    # nobody told the networks anything about the real plans, so there the app uses the second calibration
    _FIELD = dict(_OWNREAL["real"]["after"], weights=_OWNREAL["weights"])
# the app on 16 plans of the approved reports: counts only
_APPROVED = _load(_R08 / "approved" / "summary.json")
_NONE = '<span style="color:#7F8C94">…</span>'
# a slide with one real excavation, if one was chosen. The file is outside the repository
_EXAMPLE = _ROOT / "data" / "restricted" / "real_slide" / "slide.html"


def EXAMPLE():
    """The place of the slide with a real excavation, or nothing when none was chosen. The permission covers the PDF
    and the PowerPoint, so the page on the site only says where the slide is. build_decks.build puts the slide itself
    into a copy of the page outside the repository, and export.mjs makes the two files from that copy."""
    if not _EXAMPLE.exists():
        return ""
    return """<section class="slide" data-id="example">
<h2>A real excavation, from the report to the painting</h2>
<div class="abs note" style="left:110px;top:300px;width:1240px">
<p class="t-l">This slide is in the <a href="https://github.com/ssen2803/arch-to-image/blob/main/slides/final.pdf">PDF</a> and in the <a href="https://github.com/ssen2803/arch-to-image/blob/main/slides/final.pptx">PowerPoint</a> of the talk.</p>
<p class="t-s" style="margin-top:18px">It shows the published plan of a real excavation and what the system built from it, courtesy of the Israel Antiquities Authority. The permission covers these two files, so the pictures are not on this page.</p>
</div>
<aside>The pictures of this slide are only in the PDF and in the PowerPoint.</aside>
</section>"""


def EXAMPLESLIDE():
    """The slide itself, for the copy that becomes the PDF and the PowerPoint."""
    return _EXAMPLE.read_text(encoding="utf-8") if _EXAMPLE.exists() else ""


def EXAMPLED(without, shown):
    """One of two texts: while no real excavation is shown, and when one is. {} in the second is the number of the
    slide."""
    return shown.replace("{}", str(NO("example"))) if _EXAMPLE.exists() else without


def NO(key):
    """The number of a slide, by its data-id in the template: what refers to a slide stays right when slides move."""
    t = Path(__file__).with_name("final.tpl.html").read_text(encoding="utf-8").replace("{{ EXAMPLE() }}", EXAMPLE())
    return re.findall(r'<section class="slide[^"]*" data-id="(\w+)"', t).index(key) + 1


def _get(d, path):
    for k in path.split("/"):
        if d is None:
            return None
        d = d[int(k)] if isinstance(d, list) else d.get(k)
    return d


def V3(path, fmt="{:.2f}", k=1.0):
    """A number of the test on 150 digs, e.g. V3('means/diffusion/pick')."""
    v = _get(_D, path)
    if v is None:
        MISSING.append("dig_v3:" + path)
        return _NONE
    return fmt.format(v * k)


def R08(file, path, fmt="{:.2f}", k=1.0):
    v = _get(_load(_R08 / file), path)
    if v is None:
        MISSING.append(file + ":" + path)
        return _NONE
    return fmt.format(v * k)


def BARE(path, fmt="{:.2f}", k=1.0):
    """A number of the tests without any facts, e.g. BARE('main/joint/f1')."""
    v = _get(_BARE, path)
    if v is None:
        MISSING.append("no_facts:" + path)
        return _NONE
    return fmt.format(v * k)


def CASE(path, tag="median"):
    v = _get(_CASE.get(tag), path)
    return _NONE if v is None else html.escape(str(v))


# inside the program north is the top of the picture. On a plan of a church, whose apse is in the east, that reads
# as a mistake
_SIDES = {
    "in the north-west": "at the top left",
    "in the north-east": "at the top right",
    "in the south-west": "at the bottom left",
    "in the south-east": "at the bottom right",
    "in the north": "at the top",
    "in the south": "at the bottom",
    "in the west": "on the left",
    "in the east": "on the right",
}


def FACTS(n=2):
    """The first facts that the networks got in the example. All of them do not fit on a slide."""
    said = CASE("words")
    for a, b in _SIDES.items():
        said = said.replace(a, b)
    said = re.split(r"(?<=\.) ", said)
    return " ".join(said[:n]) + (" …" if len(said) > n else "")


# name on the slide, one line, colour. Our trained diffusion model has the colour that means "proposed by the
# model" everywhere.
METHODS6 = [
    ("extend", "Rule", "extend every broken wall in a straight line", "written rule"),
    ("nearest", "Look-up", "copy the most similar of 32,000 training plans", "retrieval"),
    ("llm", "Language model", "Gemma 4 26B draws the rooms after two examples", "few-shot"),
    ("regress", "Plain network", "gives every place the chance of a wall", "trained by me"),
    ("diffusion", "Diffusion", "draws a building, starting from noise", "trained by me"),
    ("joint", "Both networks", "diffusion draws from the plain network’s guess", "trained by me"),
]
ROUND1 = (
    "before",
    "Diffusion, round 1",
    "trained on random gaps in the walls, not on excavation-shaped ones",
    "trained by me",
)


def _ci(arm, key="pick"):
    """Mean over the four building groups and its 90% interval (bootstrap over buildings within a group)."""
    import numpy as np

    if not _D or arm not in _D["means"]:
        return None
    G = [[x for r in _D["rows"].values() if r["group"] == g for x in r[arm][key] if x is not None] for g in range(1, 5)]
    r = np.random.default_rng(0)
    b = np.mean([np.array(g)[r.integers(len(g), size=(4000, len(g)))].mean(1) for g in G if g], 0)
    return float(np.mean([np.mean(g) for g in G if g])), float(np.quantile(b, 0.05)), float(np.quantile(b, 0.95))


def BAR(width, meters=32.0, long=10, at="left:22px;top:18px", back="none"):
    """A scale bar on a plan. width: of the picture on the slide, meters: of the ground that it shows."""
    s = width * long / meters / 2
    return (
        f'<svg style="position:absolute;{at};background:{back}" viewBox="-8 -4 {2 * s + 40:.0f} 42" width="{2 * s + 40:.0f}" height="42" role="img" aria-label="Scale bar, {long} metres">'
        f'<rect x="1" y="24" width="{s:.1f}" height="8" fill="{_INK}" stroke="{_INK}" stroke-width="1.5"/><rect x="{1 + s:.1f}" y="24" width="{s:.1f}" height="8" fill="#fff" stroke="{_INK}" stroke-width="1.5"/>'
        f'<text x="0" y="17" font-size="19">0</text><text x="{2 * s:.1f}" y="17" font-size="19" text-anchor="middle">{long} m</text></svg>'
    )


def SUREWIDE():
    """How many metres the picture of the percentages shows: final_assets.py draws every cell of 25 cm with 6 pixels."""
    from PIL import Image

    return Image.open(_PIC / "median_sure.png").size[0] / 24


def APPLIKE(path, fmt="{:.2f}"):
    """A number of the main test as the app works, e.g. APPLIKE('means/app/pick')."""
    v = _get(_APPLIKE, path)
    if v is None:
        MISSING.append("app_v4:" + path)
        return _NONE
    return fmt.format(v)


def HILO(w=300):
    """A strong and a weak completion, one above the other. They are chosen by their rank (final_assets.py case)."""
    o = []
    for tag, gap, alt, rank in (
        ("high", 16, "A completion that is mostly right", "Nine of ten digs score lower."),
        ("low", 20, "A completion that is mostly wrong", "Nine of ten digs score higher."),
    ):
        q = _CASE.get(tag)
        if not q:
            MISSING.append("case.json:" + tag)
            continue
        name = html.escape(q["name"][0].upper() + q["name"][1:])
        o.append(
            f'<div style="display:flex;gap:22px;margin-top:{gap}px"><div style="border:2px solid var(--line);position:relative;flex:0 0 {w + 4}px">'
            f"{FIG(tag + '_joint.png', w, w, alt)}{BAR(w, q['side_m'], at='left:0;bottom:0', back='#fff')}</div>"
            f'<p class="t-xs"><b>{name}</b><br>Score {q["score"]["joint"]:.2f}, rule {q["score"]["extend"]:.2f}.<br>{rank}</p></div>'
        )
    return "".join(o)


def SIX(w=1700):
    """Six columns: the answer of each method on one dig, and its score on all digs. One number for each
    method; rooms, wall area and real plans are in the README."""
    n, gap = len(METHODS6), 22
    cw = (w - gap * (n - 1)) // n
    H, o = 212, []
    C = {a: _ci(a, "one" if a == "llm" else "pick") for a, *_ in METHODS6}
    top = 1.18 * max([c[2] for c in C.values() if c], default=1)
    for a, name, line, tag in METHODS6:
        us, c = a == "joint", C[a]
        if c:
            m, lo, hi = c
            y = lambda v: H - v / top * H  # noqa: E731
            mid = cw / 2 - 30
            bar = (
                f'<svg viewBox="0 0 {cw} {H + 8}" width="{cw}" height="{H + 8}" role="img" aria-label="{html.escape(name)}: {m:.2f}">'
                f'<path data-tip="{html.escape(name)}: {m:.2f}&#10;90% interval {lo:.2f} to {hi:.2f}" d="M{mid - 34} {H} V{y(m) + 4:.1f} a4 4 0 0 1 4 -4 h60 a4 4 0 0 1 4 4 V{H} z" fill="{MODELC if us else _GREY}"/>'
                f'<line x1="{mid}" x2="{mid}" y1="{y(hi):.1f}" y2="{y(lo):.1f}" stroke="{_INK}" stroke-width="2.5"/>'
                f'<text x="{mid + 48}" y="{y(m) + 14:.1f}" font-size="38" font-weight="600">{m:.2f}</text>'
                f'<line x1="0" x2="{cw}" y1="{H}" y2="{H}" stroke="{_INK}" stroke-width="2.5"/></svg>'
            )
        else:
            MISSING.append("dig_v3:" + a)
            bar = f'<div style="height:{H + 8}px;border:3px dashed #B5C4BF;display:flex;align-items:center;justify-content:center"><span style="font-size:20px;color:#7F8C94">not tested yet</span></div>'
        o.append(
            f'<div style="width:{cw}px"><figure>{FIG(f"median_{a}.png", cw, cw, name + ": answer on the example dig")}</figure>'
            f'<h4 style="margin-top:12px;font-size:25px;{"color:#A65207" if us else ""}">{name}</h4><p class="t-xs mut" style="min-height:58px;margin-top:2px">{line}</p>{bar}</div>'
        )
    return f'<div style="display:flex;gap:{gap}px">{"".join(o)}</div>'


def _pairs(G, w, h):
    """What was promised and what was there, for five equal groups of proposed walls."""
    x0, y0, y1 = 96, h - 84, 30
    s = (w - x0 - 10) / len(G)
    b = min(58, s * 0.38)
    Y = lambda v: y0 - (y0 - y1) * v  # noqa: E731
    o = [
        f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="Promised and observed share of correct walls in five groups">'
    ]
    for v in (0, 0.25, 0.5, 0.75, 1):
        o.append(
            f'<line class="gl" x1="{x0}" x2="{w - 10}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/><text class="ax" x="{x0 - 12}" y="{Y(v) + 7:.1f}" font-size="22" text-anchor="end">{100 * v:.0f}%</text>'
        )
    for k, (p, q) in enumerate(G):
        x = x0 + s * (k + 0.5)
        for v, dx, col, what in ((p, -b / 2 - 4, _GREY, "the app said"), (q, b / 2 + 4, MODELC, "it was there")):
            o.append(
                f'<path data-tip="{what}: {100 * v:.0f}%" d="M{x + dx - b / 2:.1f} {y0} V{Y(v) + 4:.1f} a4 4 0 0 1 4 -4 h{b - 8:.1f} a4 4 0 0 1 4 4 V{y0} z" fill="{col}"/><text x="{x + dx:.1f}" y="{Y(v) - 8:.1f}" font-size="24" font-weight="600" text-anchor="middle">{100 * v:.0f}</text>'
            )
    o.append(
        f'<line class="bl" x1="{x0}" x2="{w - 10}" y1="{y0}" y2="{y0}"/><text x="{x0 + s / 2:.0f}" y="{y0 + 32}" font-size="22" text-anchor="middle">least likely</text><text x="{x0 + s * (len(G) - 0.5):.0f}" y="{y0 + 32}" font-size="22" text-anchor="middle">most likely</text>'
        f'<text x="{(x0 + w) / 2:.0f}" y="{h - 12}" font-size="24" text-anchor="middle">all proposed walls, in five equal groups</text></svg>'
    )
    return "".join(o)


def PROMISED(w=910, h=430):
    """What the app promises on a proposed wall and how often it was true, for five equal groups of walls
    (criterion S-1)."""
    if not _SURE:
        MISSING.append("place:sure_test")
        return f'<div style="width:{w}px;height:{h}px;border:3px dashed #B5C4BF;display:flex;align-items:center;justify-content:center"><span style="font-size:20px;color:#7F8C94">promise and truth: not tested yet</span></div>'
    return _pairs(_SURE["groups"], w, h)


def _field():
    """What happened to the percentage on plans of real excavations, or None when it was not measured for the
    same networks."""
    return _FIELD if _FIELD and _SURE and _FIELD["weights"] == _SURE["weights"] else None


def PROVEN():
    """The later tests for which git proves that the pass marks came before the results."""
    q = ["larger buildings", "the comparisons of a report with its plan"]
    if _load(_DIG.with_name("second_seed.json")):
        q.append("the second training")
    if _OWN:
        q.append("the percentages without facts")
    return "the later tests only: " + ", ".join(q[:-1]) + " and " + q[-1]


def own():
    """What the second calibration did on the test buildings, when the app uses it."""
    return _OWN["test"]["after"] if _FIELD is not _FIRST else None


def INFIELD():
    """The percentage on plans of real excavations: how wrong it was, and what was done about it."""
    q = _field()
    if not q:
        MISSING.append("place:sure_real")
        return ""
    p, t = 100 * q["promised"], 100 * q["there"]
    if abs(p - t) < 5:
        return f"On {q['plans']} plans of <b>real excavations</b> it said {p:.0f}% on average, and the wall was there in {t:.0f}% of the places."
    was = f"On {q['plans']} plans of <b>real excavations</b> it was too {'high' if p > t else 'low'}: it said {p:.0f}% on average, and the wall was there in <b>{t:.0f}%</b> of the places."
    return was + " The app says so next to the number."


def _tried():
    """Two corrections of that percentage were tested on the same networks, and each of them missed one of its
    pass marks."""
    return all(
        q and _SURE and q["weights"] == _SURE["weights"] and not all(q["pass"].values()) for q in (_AGAIN, _STEP)
    )


def PROMISE():
    """The percentage that the app writes on every proposed wall, checked on buildings it never saw (criterion S-1)."""
    if not _SURE:
        MISSING.append("place:sure_test")
        return f"On the test buildings the percentage was off by {_NONE} points on average (my pass mark: 10)."
    bare = own() or _SUREBARE
    return (
        f"On {_SURE['buildings']} test buildings, with facts from the whole building, it was off by <b>{100 * _SURE['gap']:.0f} points</b>, all walls together (my pass mark: 10)"
        + (
            (f"; without facts by <b>{100 * bare['gap']:.0f}</b>" if bare else "")
            + f". Inside one building it is off by {100 * _SURE['each']:.0f} points on average."
            if _SURE["pass"]["S-1"]
            else ", so the app shows only darker and lighter, without a number."
        )
    )


def WHY(w=1000, rowh=74):
    """The controlled experiment behind the two networks: same diffusion model, different starts. Development
    buildings."""
    t = _load(_ROOT / "06_layout_prior" / "results" / "dig_v3" / "joint" / "dev.json")
    if not t:
        MISSING.append("dig_v3/joint/dev.json")
        return ""
    s, c = t["start"]["facts"], t["control"]
    return BARS3(
        [
            ("from noise", s["from noise"]["shown"], _GREY),
            ("from an empty guess", c["flat"]["shown"], _GREY),
            ("from another building’s guess", c["other"]["shown"], _GREY),
            ("from the vote of its own answers", c["own"]["shown"], _GREY),
            ("from the plain network’s guess", s["800"]["shown"], MODELC),
            ("the plain network, alone", s["plain"]["shown"], _GREY),
        ],
        w=w,
        rowh=rowh,
        xmax=0.8,
        label_w=400,
    )


def SUREKEY(w=430):
    s = w / 8
    return (
        f'<svg viewBox="0 0 {w} 64" width="{w}" height="64" role="img" aria-label="Key: how likely a wall is">'
        + "".join(
            f'<rect x="{k * s + 1:.1f}" y="0" width="{s - 2:.1f}" height="26" fill="{_RAMP[k]}"/>' for k in range(8)
        )
        + f'<text x="0" y="54" font-size="22">a guess</text><text x="{w}" y="54" font-size="22" text-anchor="end">likely</text></svg>'
    )


def SQUAREKEY():
    """The dark frame on the certainty picture, only when final_assets.py drew one."""
    q = _load(_PIC / "sure.json")
    if not q or not q.get("square") or not NEXTDIG():
        return ""
    one = '<div style="display:flex;align-items:center;gap:12px;margin-left:{}px"><i style="display:inline-block;width:40px;height:40px;border:{}px solid #15222A;flex:0 0 auto"></i><span class="t-s" style="line-height:1.15;white-space:nowrap">{}</span></div>'
    return one.format(36, 4, "where to<br>dig next") + one.format(30, 1.5, "the real<br>walls")


def KEY(items, size=24):
    """Colour key. items: [(colour, text)]."""
    return (
        '<div style="display:flex;flex-wrap:wrap;gap:10px 34px">'
        + "".join(
            f'<span style="display:inline-flex;align-items:center;font-size:{size}px"><i style="display:inline-block;width:{size}px;height:{size}px;background:{c};margin-right:12px;flex:0 0 auto"></i>{t}</span>'
            for c, t in items
        )
        + "</div>"
    )


def BARS3(rows, w=760, rowh=84, xmax=1.0, fs=26, label_w=250):
    """Horizontal bars with one value each. rows: (label, value, colour)."""
    h = rowh * len(rows) + 12
    X = lambda v: label_w + (w - label_w - 90) * v / xmax  # noqa: E731
    o = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">']
    for i, (lab, v, col) in enumerate(rows):
        cy = rowh * (i + 0.5) + 6
        o.append(
            f'<text x="{label_w - 18}" y="{cy + 9:.1f}" font-size="{fs}" text-anchor="end">{html.escape(lab)}</text>'
        )
        if v is None:
            MISSING.append("bar:" + lab)
            o.append(f'<text class="ax" x="{label_w + 14}" y="{cy + 9:.1f}" font-size="{fs}">…</text>')
            continue
        o.append(
            f'<path data-tip="{html.escape(lab)}: {v:.2f}" d="M{label_w} {cy - 13:.1f} H{X(v) - 4:.1f} a4 4 0 0 1 4 4 v18 a4 4 0 0 1 -4 4 H{label_w} z" fill="{col}"/>'
            f'<text x="{X(v) + 14:.1f}" y="{cy + 10:.1f}" font-size="{fs + 4}" font-weight="600">{v:.2f}</text>'
        )
    o.append(f'<line class="bl" x1="{label_w}" x2="{label_w}" y1="0" y2="{h}"/></svg>')
    return "".join(o)


def INPUTS(w=760):
    """The same buildings with three kinds of input (round 2 if it has run, else the corrected score of round 1)."""
    r2, r1 = _load(_R08 / "plan_input" / "results_2.json"), _load(_R08 / "plan_input" / "results.json")
    s = _get(r2, "summary") or _get(r1, "summary/corrected") or {}
    return BARS3(
        [
            ("nothing at all", _get(_load(_R08 / "plan_input" / "nothing.json"), "closeness"), _GREY),
            ("facts only, no plan", s.get("text"), TEXTC),
            ("plan only", s.get("plan"), FOUNDC),
            ("plan and facts", s.get("both"), MODELC),
        ],
        w=w,
    )


def AGREE(short=False):
    """How much a report and its own plan say the same: counts on the approved plans (loci/apart_real.json)."""
    q = _load(_R08 / "loci" / "apart_real.json")
    if not q:
        MISSING.append("loci/apart_real.json")
        return ""
    a, b, p = q["own"], q["other"], lambda v: f"{100 * v:.0f}%"
    if short:
        return f"On {a['asked']} real plans, that is {p(a['of_report_on_plan'])} of the report’s numbers."
    n = _load(_R08 / "loci" / "near.json")
    return (
        f"<b>In real reports the two overlap in part:</b> {p(a['of_report_on_plan'])} of the report’s numbers are on its plan, and {p(a['of_plan_in_report'])} the other way round ({a['asked']} plans; with another excavation {p(b['of_report_on_plan'])}). "
        + (
            f"<b>But the text follows the ground:</b> two numbers of one sentence are {n['ratio']:.2f} times as far apart as two others ({n['plans']} plans)."
            if n
            else ""
        )
    )


def INPUTSCAP():
    """Which buildings INPUTS() shows."""
    n = _get(_load(_R08 / "plan_input" / "results_2.json"), "summary/n")
    return (
        f"The {n} test buildings, new digs. The facts are as few as in a real report, but computed from the building."
        if n
        else "16 houses of Shivta that the model never saw."
    )


# ------------------------------------------------------------------ sentences that depend on the registered
# test (V-1 to V-7)
_VS = {
    "V-1": "round 1",
    "V-2": "the rule",
    "V-3": "the look-up",
    "V-4": "the language model",
    "V-5": "the plain network",
}


def _v(k):
    return _get(_D, "verdict/" + k)


def _together():
    """Did the two networks pass J-1 and J-2 (better than diffusion alone, not worse than the plain network)?"""
    return all(_v(k) and _v(k)["ok"] for k in ("J-1", "J-2"))


def TITLE6():
    if not _v("J-1"):
        return "Six methods, the same 150 excavations"
    return (
        "Diffusion lost to a plain network, then caught up with its help"
        if _together() and not _v("V-5")["ok"]
        else "Six methods, the same 150 excavations"
    )


def VERDICT6():
    if not _v("J-1"):
        return "The result of the registered test comes here."
    return (
        "<b>I had expected diffusion to come close to the plain network. It lost clearly.</b> Now the plain network guesses first and diffusion draws from its guess, and together they are level with the plain network. "
        "Diffusion adds no accuracy. It adds several plans whose walls close."
        "<br><b>This test is easier than real use:</b> the networks know which ground was excavated, and facts from the whole building. "
        f"As the app works they score <b>{APPLIKE('means/app/pick')}</b>, without facts <b>{BARE('app/app/f1')}</b>, and the rule {APPLIKE('means/extend/pick')}."
    )


def _several():
    """Could the plain network give several answers too? With noise on its guess it can: K-5 and K-6."""
    if not _EIGHT:
        return ""
    m, ok = _EIGHT["means"], _EIGHT["pass"]
    return (
        "I checked whether the plain network can give several answers too, with noise on its guess. "
        + (
            "Its set of eight describes the unknown even better, by the usual measure. "
            if _EIGHT["new_plain"]["ged"]["lo"] > 0
            else ""
        )
        + (
            f"But its walls do not close: it leaves {m['plain']['ends']:.1f} loose wall ends in a hundred metres, and the two networks together leave {m['new']['ends']:.1f}. A plan like that cannot carry a roof. "
            if ok["K-6"]
            else ""
        )
    )


# What follows it in the notes may be left out: everything together is longer than the 15 minutes of the talk
MORE = "\n\nIf there is time: "


def NOTES6():
    return (
        "Here are six ways to fill the gap, all on the same hundred and fifty excavations. The pictures show one of them. It is the median of the ninety that I may show, so it is not a lucky one. "
        "The first is a simple rule: extend every broken wall. The second copies the most similar training plan. The third is a language model that got two examples. "
        "The fourth is a plain network that I trained. It gives every place the chance of a wall. The fifth is my diffusion model. Before the run I wrote down that I expected it to come close to the plain network. It lost clearly. "
        "I looked for the reason on other buildings, and found it in the first steps, where the general layout is decided. So now the plain network makes the first guess, and diffusion draws a building from it. "
        "Together they get the score of the plain network. So what diffusion adds is not accuracy. It gives several plans whose walls close. "
        "I trained the last stage of both networks again, with another seed, and the picture stayed the same. "
        "Three honest remarks. All the methods except the rule were also told facts, and I computed these facts from the complete building, so they say more than a real report. "
        + f"Without any facts the two networks together get {BARE('main/joint/f1')}, the plain network alone {BARE('main/regress/f1')}, and the rule {BARE('main/extend/f1')}. "
        + f"In this test they also know which ground was excavated. The app does not know it, and there the two networks get {APPLIKE('means/app/pick')} with facts and {BARE('app/app/f1')} without, and the rule {APPLIKE('means/extend/pick')}. "
        + "And on eight real excavation plans no network beats the simple rule."
        + MORE
        + "in the pictures the last one looks better, because the plain network leaves blots. But one simple cleaning step removes the blots, and then both find about the same share of the hidden rooms. "
        + _several()
        + "I had the idea of joining the networks after I saw the result on these buildings, so I chose its settings on other buildings and tested once."
    )


def TWICE():
    """The same test after a second training of the last stage of both networks."""
    q = _load(_DIG.with_name("second_seed.json"))
    if not q:
        MISSING.append("dig_v3/second_seed.json")
        return ""
    f, most = q["f1"], max(abs(v) for v in q["move"].values())
    return (
        f"<b>Not one lucky training.</b> I trained the last stage of both networks again, with another seed. In the test of slide {NO('methods')} no score moved by more than {most:.2f}: "
        f"plain network {f['regress'][1]:.2f}, diffusion {f['diffusion'][1]:.2f}, both {f['joint'][1]:.2f}."
    )


def TITLE7():
    q = _field()
    if not _SURE or not _SURE["pass"]["S-1"]:
        return "How sure is the system of each wall, and is it right about that?"
    # the limit of the claim belongs in the title
    return f"Percentages: off by {100 * _SURE['gap']:.0f} points on published buildings" + (
        f", by {100 * q['gap']:.0f} on real digs" if q and q["gap"] >= 0.05 else ""
    )


def SUREDIGS():
    """Which excavations were counted: the app gives percentages only for a building that fits into one grid
    of the networks."""
    return (
        f", on the {_SURE['digs']} simulated excavations that are up to 30 metres long. For a longer building the app gives no percentages, and the other {_SURE['cases'] - _SURE['digs']} are longer"
        if _SURE
        else ", on the simulated excavations"
    )


def SURESRC():
    n = (
        f"{_SURE['digs']} of the 150 simulated digs: the app gives percentages up to 30 m, the other {_SURE['cases'] - _SURE['digs']} are longer."
        if _SURE
        else "The simulated excavations."
    )
    return (
        n
        + " The chart: with facts. Counted: proposed walls over 0.75 m from a found one, every building alike."
        + (" Next square: all 150 digs, excavated ground known, wall lines only." if NEXTDIG() else "")
    )


def NOTES7(more=False):
    """The notes about the percentages. more: the part that may be left out."""
    q, g = _field(), _get(_SURE, "groups")
    if not g:
        return ""
    each, there = _SURE.get("each"), q and abs(q["promised"] - q["there"]) >= 0.05
    if more:
        t = MORE + "the percentages of the app hold for all the buildings together."
        if each:
            t += f" Inside one building the number is off by {100 * each:.0f} points on average."
        if _SUREBARE:
            t += f" Without any facts the percentage {'was' if own() else 'is'} too high: the app said {100 * _SUREBARE['promised']:.0f} percent on average, and {100 * _SUREBARE['there']:.0f} percent of the walls were there."
        if own():
            t += f" It had been calibrated with facts. So I calibrated it once more without any fact, on the development buildings only, and now it is off by {100 * own()['gap']:.0f} points on the test buildings. The app uses this one when the report gives no facts."
        if there and _tried():
            u, e = _AGAIN, _STEP["walls"]
            t += (
                f" I tried two ways to correct the number on real excavations, each time on a report that the correction had not seen. On average both helped: from {100 * u['before']['gap']:.0f} points to {100 * u['after']['gap']:.0f} and to {100 * e['after']['gap']:.0f}. "
                "But the first one was worse at telling right walls from wrong ones, and for the second I could not show that it helps in every single plan. So neither is in the app."
            )
            if own():
                t += f" The calibration without facts learned nothing from these plans, and there it brought the number from {100 * _FIRST['gap']:.0f} points down to {100 * _FIELD['gap']:.0f}."
        return t + (
            " The percentage comes from the first network, the one that says where walls are likely. I had planned something else: to count how many of the eight answers agree. "
            "That failed. All eight start from the same guess, so they agree too easily."
        )
    t = (
        f"I sorted all the proposed walls from the least likely to the most likely, in five equal groups. In the lowest group the app said {100 * g[0][0]:.0f} percent, and {100 * g[0][1]:.0f} percent of the walls were there. "
        f"In the highest group it said {100 * g[-1][0]:.0f}, and {100 * g[-1][1]:.0f} percent were there."
    )
    t += " As in the other tests, the networks also got facts that I computed from the complete building."
    if there:
        t += f" On plans of real excavations the number was too {'high' if q['promised'] > q['there'] else 'low'}: it said {100 * q['promised']:.0f} percent on average, and {100 * q['there']:.0f} percent were there."
        t += " The app writes the warning next to the number."
    return t


def NEXTDIG():
    """The practical use of an honest uncertainty: where another square would teach the most. Only if its test
    passed."""
    if not _get(_NEXT, "pass/G-1") or not _NEXT["pass"]["G-2"]:
        return ""
    return (
        '<div class="note g" style="margin-top:14px"><p class="t-s"><b>It can also say where to dig next.</b> In simulated digs a square of 5 \u00d7 5 m where the network is least sure improved the plan '
        f"{_NEXT['ratio']:.1f} times as much as a random square.</p></div>"
    )


def NOTESNEXT():
    return (
        f"And this has a use. The app can mark the square of five by five metres where the network is least sure. In the simulated excavations I opened that square in the real buildings, and the plan improved {_NEXT['ratio']:.1f} times as much as with a random square. "
        if NEXTDIG()
        else ""
    )


def _word(q, no="changed nothing clear"):
    """What a difference with its 90% interval says, in words."""
    return "helped" if q["lo"] > 0 else "made it worse" if q["hi"] < 0 else no


def REALROW():
    """The row about real excavations on the slide of failures. What the extra trainings gave is in the notes and in
    the README."""
    r = _get(_REAL, "passed QA/f1") or {}
    best = max((r[k] for k in ("regress", "diffusion pick", "joint pick") if k in r), default=None)
    told = (
        f"no network beat the simple rule: {best:.2f} against {r['extend']:.2f}, on the eight plans that were read right"
        if best is not None
        else _NONE
    )
    return (
        "<tr><td><b>Complete the plans of real excavations</b></td>"
        f"<td>{told}</td><td>the app shows the rule's answer too, and warns that its percentages are too high there</td></tr>"
    )


def WORDSLINE():
    """How often the system finds the room that a sentence describes, on the test buildings. Empty until the
    registered test has run and passed."""
    if not _get(_WORDS, "pass/M-1"):
        return ""
    q = _WORDS[_WORDS["pick"] + ": words"]
    return (
        f"<br><br><b>Tested on {_WORDS['buildings']} other buildings: {100 * q['sure']:.0f}% of the rooms that it named were the right ones.</b> It found {100 * q['found']:.0f}% of the rooms."
        + (
            f" In the approved reports it found only {_APPROVED['rooms_linked'] - _APPROVED['rooms_by_number']} of {_APPROVED['rooms_described']} by their words."
            if _APPROVED
            else ""
        )
    )


# the measured doors and windows in the view from the front, and how many the painting kept. Not every one is
# large enough to be measured, so the slide gives no number when none is lost
_FRONT = _load(_PIC / "xix_front.json")


def FRONT():
    if not _FRONT:
        return "The walls come from his plan, the storeys from his words, the rest from rules for the region."
    n, k = _FRONT["openings"], _FRONT["there"]
    return (
        "Every door and window that the 3D model shows from here is still in the painting."
        if k == n
        else f"The painting keeps {k} of the {n} doors and windows measured here."
    )


def NOTESFRONT():
    if not _FRONT:
        return ""
    n, k = _FRONT["openings"], _FRONT["there"]
    return (
        "Every door and window that the 3D model has on this side is still in the painting."
        if k == n
        else f"The painting kept {k} of the {n} doors and windows measured on this side."
    )


def NOTESWORDS():
    if not WORDSLINE():
        return ""
    q, m = _WORDS[_WORDS["pick"] + ": words"], _WORDS["model: words"]
    return MORE + (
        f"I tested the numbers on the left separately. A language model described rooms of {_WORDS['buildings']} other real buildings, without dimensions, and my program looked for each room on the plan. "
        f"{100 * q['sure']:.0f} percent of its answers were right. The language model, with the same data, was right in {100 * m['sure']:.0f} percent. "
        + (
            f"But archaeologists write differently. In the approved reports this way found only {_APPROVED['rooms_linked'] - _APPROVED['rooms_by_number']} of {_APPROVED['rooms_described']} rooms. There the numbers do the work: {_APPROVED['places_joined']} places were joined to the text by their number. "
            if _APPROVED
            else ""
        )
    )


def WORDSNOTE():
    return " In the test, a language model wrote the sentences." if WORDSLINE() else ""


def _windows():
    """(doors and windows of one house, how many the painter kept by itself) in the last test, once the correction
    stays."""
    r = (_get(opened(), "rows") or {}).get("butler_xix_plan/byzantine_hauran_house")
    return (r["openings"], r["raw"]) if r and _OPEN["stays"] else None


def PAINTROW():
    """The row about the painter that erased windows. Empty until the test has run."""
    w = _windows()
    if not w:
        return ""
    gone = f"all {w[0]}" if not w[1] else f"{w[0] - w[1]} of the {w[0]}"
    return f"<tr><td><b>Let the painting model paint freely</b></td><td>it erased {gone} doors and windows of a house</td><td>they are written back after the painting</td></tr>"


def opened():
    """The last test of doors and windows: the repeat with the painter of today, or the first one."""
    return _OPENED or _OPEN


def few():
    """The paintings that lost more than the pass mark allows (75% in every painting): [(kept, all)]."""
    r = [(q["held"], q["openings"]) for q in opened()["rows"].values()]
    return sorted((v for v in r if v[0] < 0.75 * v[1]), key=lambda v: v[0] / v[1])


def _few(short=False):
    """'one painting kept only 4 of its 6', or how many such paintings there are and the worst one."""
    v = few()
    return (
        f"one {'' if short else 'painting '}kept only {v[0][0]} of {'' if short else 'its '}{v[0][1]}"
        if len(v) == 1
        else f"{len(v)} paintings kept less than three quarters, the worst {v[0][0]} of {v[0][1]}"
    )


def NOTESPAINT():
    w = _windows()
    if not w:
        return ""
    miss = f"But {_few()}, so one of my two pass marks was missed. " if few() else ""
    return f"The painting model erased small windows, because they are smaller than the cells it works with. In one house {'none' if not w[1] else w[1]} of the {w[0]} stayed. So every door and window of the 3D model is now written back after the painting. In a test of {opened()['paintings']} paintings {100 * opened()['share']['held']:.0f} percent of them stayed that way, against {100 * opened()['share']['raw']:.0f} percent without it. {miss}"


# people and animals: round 1, and round 2 when it has run
_FIG1, _FIG2 = (_load(_R08 / "figures" / f) for f in ("results.json", "results_2.json"))


def _seen(q):
    """Percent of the close-ups in which the detector finds a person, and a sheep or a goat."""
    return tuple(round(100 * _get(q, f"summary/{k}/after")) for k in ("person", "sheep"))


def FIGSLIDE():
    p, s = _seen(_FIG2 or _FIG1)
    if not _FIG2:
        return f"People are recognised in <b>{p}%</b> of the close-ups, sheep in only <b>{s}%</b>."
    a, b = _seen(_FIG1)
    return f"An independent detector finds the people in <b>{p}%</b> of the close-ups (first round {a}%), and sheep or goats in <b>{s}%</b> (first round {b}%). I asked for 70%."


def NOTESFIG():
    old, new = _seen(_FIG1), _seen(_FIG2) if _FIG2 else None
    if not new:
        return "And an independent detector recognises the people in most close-ups. It does not recognise most of the sheep, so that part failed and I am still working on it."
    q = _FIG2["summary"]["pass"]
    return (
        f"And an independent detector finds the people in {new[0]} percent of the close-ups{'' if q['D1'] else ', which is below my mark of seventy'}; in the first round it was {old[0]}. The sheep failed at first, with only {old[1]} percent. "
        f"The painter had received animals that were built of small steps, and gave them spikes. Now it receives smooth ones, and the detector finds {new[1]} percent{'.' if q['D2'] else ', which is still below my mark of seventy.'}"
    )


def NOTESREAL(more=False):
    """The notes about real excavations. more: the story of the trainings, which may be left out."""
    q = _get(_WORN, "all/R-1")
    e = {k: _get(_WHY, f"shape/{k}/ends_per_m") for k in ("real", "development")}
    ends = f", with {e['real'] / e['development']:.0f} times more wall ends in every metre" if all(e.values()) else ""
    if not more:
        solved = _word(q) == "helped" if q else False
        solved = solved or _get(_TUNE, "pass/F-2") or _get(_TWO, "pass/A-2")
        n = sum(map(bool, (q, _get(_TUNE, "all/f1"), _get(_TWO, "pass"))))
        return (
            f"The first row is the most important one. On published buildings the networks win clearly. On eight plans of real excavations they did not beat a simple rule. The walls there are broken and crooked{ends}, and my networks had learned clean, whole walls. "
            + (
                f"I tried {['', 'one more training, and it', 'two more trainings, and they', 'three more trainings, and they'][n]} did not solve this. "
                if n and not solved
                else ""
            )
        )
    t = (
        MORE
        + "I checked why the networks lose on real excavations. It is not the size of the excavation and not its angle. "
    )
    if q:
        t += "So I trained again on walls that are drawn broken. " + {
            "helped": "It helped. ",
            "made it worse": "On real plans it made the result worse. ",
        }.get(_word(q), "On real plans it changed nothing that I can be sure of. ")
    f = _get(_TUNE, "all/f1")
    if f:
        t += (
            "Then I trained it for a few minutes on real plans, always testing on reports it had not seen. "
            + (
                f"When only the walls are known, nothing changed: {f['tuned']:.2f}"
                if abs(f["tuned"] - f["base"]) < 0.015
                else f"When only the walls are known, it went from {f['base']:.2f} to {f['tuned']:.2f}"
            )
            + f", and the simple rule gets {f['rule']:.2f}. "
            + (
                "So on real excavations the network is now better than the rule. "
                if _TUNE["pass"]["F-2"]
                else ""
                if _TUNE["pass"].get("F-4")
                else "So this problem is still open. "
            )
        )
        g = _get(_TUNE, "outline/all/f1")
        if g and _TUNE["pass"].get("F-4"):
            t += (
                f"When the user draws a line around the ground that was excavated, the network gets {g['tuned']:.2f}, and the rule {max(g['rule'], f['rule']):.2f} at best. On all {_TUNE['plans']} plans that gain is clear"
                + (
                    ". "
                    if _get(_TUNE, "outline/passed QA/F-4/lo") > 0
                    else f". On the {_get(_TUNE, 'outline/passed QA/plans')} plans whose walls were checked it is not certain. "
                )
            )
            if not _get(_TWO, "pass"):
                t += "But it forgot some of what it knew about whole buildings, so this network is not in the app. "
        if _get(_TWO, "pass"):
            a = _TWO["all"]["f1"]
            t += "I then repeated the training more carefully, so that it does not forget. " + (
                f"With the outline, what the app shows went from {a['base pair outline']:.2f} to {a['tuned pair outline']:.2f}"
                + (
                    f", and the rule gets {a['rule walls']:.2f}. "
                    if _TWO["pass"]["A-2"]
                    else ". That is not clearly better than the rule. "
                )
                if _TWO["pass"]["A-1"]
                else "It no longer forgot, but what the app shows did not clearly improve, so the app keeps the older network. "
            )
    elif q:
        t += "This problem is still open. "
    return t


def answers():
    """The last slide: the three parts of the research question, each with its answer from the result files."""
    kept, raw = (f"{100 * opened()['share'][k]:.0f}%" for k in ("held", "raw"))
    bare, f = own() or _SUREBARE, _get(_WORN, "all/f1")
    assert _v("V-2")["ok"] and _together() and f["app"] < f["extend"] and _SURE["pass"]["S-1"], "the answers changed"
    right = (
        f"Partly. On published buildings it scores {V3('means/joint/pick')} when a plain network guesses first, and a simple rule {V3('means/extend/pick')}. "
        f"On {_WORN['all']['plans']} real plans it did not beat the rule: {f['app']:.2f} against {f['extend']:.2f}, as the app works."
    )
    sure = (
        f"On published buildings, yes: off by {100 * _SURE['gap']:.0f} points with facts from the whole building"
        + (f", by {100 * bare['gap']:.0f} without. " if bare else ". ")
        + (
            f"On real plans it was {100 * _FIELD['gap']:.0f} points too {'high' if _FIELD['promised'] > _FIELD['there'] else 'low'}, and the app says so."
            if _FIELD["gap"] > 0.1
            else f"On real plans it was off by {100 * _FIELD['gap']:.0f}."
        )
    )
    same = (
        "Yes. The networks cannot move a wall that was found. Doors and windows are written back into the painting: "
        f"{kept} of {opened()['openings']} stay, {raw} without that."
        + (f" {_few()[0].upper()}{_few()[1:]}." if few() else "")
    )
    return ("Is it right?", right), ("Does it say how sure it is?", sure), ("Does what was found stay?", same)


def ANSWERS():
    return "".join(f"<li><b>{q}</b> {a}</li>" for q, a in answers())


def NOTESEND():
    """The same three answers, spoken."""
    f, bare = _get(_WORN, "all/f1"), own() or _SUREBARE
    return (
        f"My research question had three parts. Is the completion right? Partly. On published buildings it scores {V3('means/joint/pick')}, when the plain network guesses first and diffusion draws from that guess, "
        f"and a simple rule gets {V3('means/extend/pick')}. On real excavations it did not beat the rule: as the app works it scored {f['app']:.2f} on {_WORN['all']['plans']} plans, and the rule {f['extend']:.2f}. So the app shows the answer of the rule too. "
        f"Does it say how sure it is? On published buildings, yes: the number was off by {100 * _SURE['gap']:.0f} points, and without facts by {100 * bare['gap']:.0f}. "
        + (
            f"On real excavations it was {100 * _FIELD['gap']:.0f} points too {'high' if _FIELD['promised'] > _FIELD['there'] else 'low'}, and the app writes that next to it. "
            if _FIELD["gap"] > 0.1
            else f"On real excavations it was off by {100 * _FIELD['gap']:.0f} points. "
        )
        + "Does what was found stay? Yes. The networks cannot move a wall that was found, and the doors and windows are written back into the painting."
    )


def SHEETS():
    """How many statements the period sheets hold: (all, with a source, assumptions), counted by the list that
    the readers see."""
    import sys

    sys.path.insert(0, str(_ROOT / "08_reconstruction" / "src"))
    from sheet_sources import counts

    c = counts()
    return sum(c.values()), c["documented"] + c["regional"], c["assumed"]


def CHECK_FINAL():
    """List of what is still missing; build_decks prints it after the build."""
    return sorted(set(MISSING))

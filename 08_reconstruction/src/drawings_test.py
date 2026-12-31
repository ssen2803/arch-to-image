"""האם המערכת מפרידה בין התוכנית לבין חתכים, חזיתות ופרטים שמצוירים לידה. הקריטריונים:
results/drawings/criteria.md, ולסיבוב השני criteria_2.md.

איורים אמיתיים: 26 איורים מ-Butler 1913 (נחלת הכלל, results/drawings/figures.json), חצי לפיתוח וחצי למבחן.
ביקורת: תוכניות שאין לידן שום ציור. 20 תוכניות של באטלר שנחתכו מהאיורים, ו-24 תוכניות מלאכותיות.
הסיבוב השני (dev2, test2): לוחות ואיורים מארבעה ספרים אחרים (results/drawings/figures_2.json), וההפרדה פועלת
לבד רק כשמודל השפה ו-CLIP מסכימים.
alone2: אותן תוכניות רגילות ואותן תשובות של מודל השפה, עם הדעה השנייה.
--paper: אותן תשובות, אבל כשמוחקים ביד את מה שמחוץ לתוכנית משתמשים בגוון של הנייר ולא בלבן. המדידה שנרשמה מראש
מחקה בלבן, ובסריקה אפורה זה הופך את הנייר לקיר (notes.md).
    python src/drawings_test.py dev|test|alone|dev2|test2|alone2 [--redo] [--paper] [--only NAME...]
"""

import argparse, json, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
import from_plan as fp

R = Path(__file__).resolve().parents[1]
OUT = R / "results/drawings"
BOOK = R.parent / "data/external/butler_ummeljimal"
SOURCES = R.parent / "data/external/period_sources"
# פיקסלים למטר בתוכניות של הספר, כשהעמוד מוצג בהגדלה של 2.6. בסיבוב השני הצד הארוך של האיור הוא SIDE פיקסלים,
# וקנה המידה נקבע כאילו הצד הארוך של התוכנית הוא LONG מטרים
PPM, SCALE, SEED, SIDE, LONG = (
    18.4,
    2.6,
    9300,
    1500,
    20.0,
)


def figure(q, doc):
    im = doc[q["page"]].render(scale=SCALE).to_pil().convert("L")
    w, h = im.size
    return im.crop([round(c * s) for c, s in zip(q["crop"], (w, h) * 2)])


def ask(p):
    """מה שהמערכת קוראת מהתמונה, בדיוק כמו ביישום: קודם אם מצויר בה חתך, ורק אז איפה כל ציור."""
    import read_plan_vlm as rv

    v = rv.read_plan(Path(p))
    return dict(
        section=v["contains_section_drawing"],
        style=v["wall_drawing_style"],
        bar_m=v["scale_bar_total_m"],
        drawings=fp.pictured(p, v),
    )


def measure(p, a, width_m, box=None, split="plan", paper=False):
    """קירות בלי הפרדה, עם הפרדה, ובתוכנית שנחתכה ביד (box). שיעורים מתוך מה שנמצא בתוכנית שנחתכה ביד.
    בסיבוב השני יש באיור כמה תיבות, ואדם מוחק בו את כל מה שמחוץ להן. חיתוך של חלק מתוכנית משנה את מה
    שהאלגוריתם קורא כקיר."""
    m = lambda q, f=p, w=width_m: (
        fp.walls(f, dict(width_m=w, style=a["style"], **q)) or dict(mask=np.zeros(Image.open(f).size[::-1], bool))
    )["mask"]
    old, new = m({}), m(dict(drawings=a["drawings"], split=split))
    H, W = old.shape
    if box is None:
        n = max(1, int(old.sum()))
        return dict(walls=n, got=round(float((new & old).sum()) / n, 4))
    best, k, c = np.zeros_like(old), np.zeros_like(old), Path(p).with_name("cut.png")
    for b in [box] if np.ndim(box) == 1 else box:
        x0, y0, x1, y1 = [round(v * s) for v, s in zip(b, (W, H) * 2)]
        k[y0:y1, x0:x1] = True
    if np.ndim(box) == 1:
        Image.open(p).crop((x0, y0, x1, y1)).save(c)
        best[y0:y1, x0:x1] = m({}, c, width_m * (x1 - x0) / W)
    else:
        g = np.asarray(Image.open(p).convert("L"))
        Image.fromarray(np.where(k, g, np.median(g) if paper else 255).astype(np.uint8)).save(c)
        best = m({}, c) & k
    n = max(1, int(best.sum()))
    return dict(
        walls=n,
        got=round(float((new & best).sum()) / n, 4),
        got_before=round(float((old & best).sum()) / n, 4),
        extra=round(float((new & ~k).sum()) / n, 4),
        extra_before=round(float((old & ~k).sum()) / n, 4),
    )


def figures(part):
    import pypdfium2 as pdf

    if part.endswith("2"):
        yield from plates(part, pdf)
        return
    q = json.loads((OUT / "figures.json").read_text(encoding="utf-8"))
    d = pdf.PdfDocument(str(BOOK / "butler1913_umm_idj_djimal.pdf"))
    for n in q[part]:
        yield n, figure(q["figures"][n], d), q["figures"][n]["plan"], None


def plates(part, pdf):
    q = json.loads((OUT / "figures_2.json").read_text(encoding="utf-8"))
    D = {}
    for n in q[part]:
        f = q["figures"][n]
        b = f["book"]
        d = D.get(b) or D.setdefault(b, pdf.PdfDocument(str(SOURCES / b / f"{b}.pdf")))
        w, h = d[f["page"]].get_size()
        x0, y0, x1, y1 = f["crop"]
        im = d[f["page"]].render(scale=SIDE / max((x1 - x0) * w, (y1 - y0) * h)).to_pil().convert("L")
        W, H = im.size
        im = im.crop([round(v * s) for v, s in zip(f["crop"], (W, H) * 2)])
        yield n, im, f["plan"], max(max((b[2] - b[0]) * im.width, (b[3] - b[1]) * im.height) for b in f["plan"]) / LONG


def alone():
    import synth_plans as sp

    k = {m["name"]: m["ppm"] for m in json.loads((BOOK / "geometry/meta.json").read_text(encoding="utf-8"))}
    for f in sorted((BOOK / "crops").glob("*.png")):
        yield f.stem, Image.open(f).convert("L"), None, k[f.stem]
    for i in range(24):
        p = sp.make_plan(SEED + i, style=sp.ALL_STYLES2[i % len(sp.ALL_STYLES2)], realism=True)
        yield f"synthetic_{SEED + i}", p.image.convert("L"), None, p.px_per_m


def summary(part, C):
    n = np.array([c["walls"] for c in C], float)
    t = lambda k: round(float((np.array([c[k] for c in C]) * n).sum() / n.sum()), 4)
    if part.startswith("alone"):
        g = np.array([c["got"] for c in C])
        return dict(
            plans=len(C),
            asked=sum(c["section"] for c in C),
            whole=int((g >= 0.99).sum()),
            criteria={"V-3" if part == "alone" else "W-4": bool((g >= 0.99).mean() >= 0.95)},
        )
    if part.endswith("2"):
        import drawings as dr

        A = [c for c in C if dr.agreed(c["drawings"])]
        w = lambda L, k: round(float(sum(c[k] * c["walls"] for c in L) / max(1, sum(c["walls"] for c in L))), 4)
        s = dict(
            figures=len(C),
            asked=sum(c["section"] for c in C),
            alone=len(A),
            got=w(A, "got"),
            good=sum(c["got"] >= 0.9 for c in A),
            extra_before=w(A, "extra_before"),
            extra=w(A, "extra"),
            forced=dict(got=w(C, "got"), good=sum(c["got"] >= 0.9 for c in C)),
        )
        return dict(
            s,
            criteria={
                "W-1": len(A) >= 0.6 * len(C),
                "W-2": bool(A) and s["got"] >= 0.95 and s["good"] >= 0.9 * len(A),
                "W-3": s["extra"] <= 0.1 * s["extra_before"],
            },
        )
    g = np.array([c["got"] for c in C])
    s = dict(
        figures=len(C),
        asked=sum(c["section"] for c in C),
        got=t("got"),
        good=int((g >= 0.9).sum()),
        extra_before=t("extra_before"),
        extra=t("extra"),
    )
    return dict(
        s,
        criteria={
            "V-1": bool(s["got"] >= 0.95 and (g >= 0.9).mean() >= 0.84),
            "V-2": bool(s["extra"] <= 0.1 * s["extra_before"]),
        },
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("part", choices=("dev", "test", "alone", "dev2", "test2", "alone2"))
    a.add_argument("--redo", action="store_true", help="לשאול שוב את מודל השפה")
    a.add_argument("--only", nargs="*", default=[], help="רק האיורים האלה, והאחרים נשארים כמו שהיו")
    a.add_argument("--paper", action="store_true", help="למחוק ביד בגוון של הנייר. נשמר ב-PART_repaired.json")
    a.add_argument("--out", default=str(OUT))
    a = a.parse_args()
    f = Path(a.out) / f"{a.part}{'_repaired' * a.paper}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    e = OUT / f"{a.part}.json" if a.paper else OUT / "alone.json" if a.part == "alone2" and not f.exists() else f
    old = {} if a.redo or not e.exists() else {c["name"]: c for c in json.loads(e.read_text(encoding="utf-8"))["cases"]}
    C, t = [], time.time()
    with tempfile.TemporaryDirectory() as d:
        for n, im, box, ppm in alone() if a.part.startswith("alone") else figures(a.part):
            if a.only and n not in a.only:
                C += [old[n]] if n in old and not a.paper else []
                continue
            p = Path(d) / "p.png"
            im.save(p)
            q = {k: old[n][k] for k in ("section", "style", "bar_m", "drawings")} if n in old else ask(p)
            if a.part == "alone2" and q["drawings"]:
                import drawings as dr

                q["drawings"] = [dict(d, seen=s) for d, s in zip(q["drawings"], dr.judge(im, q["drawings"]))]
            C.append(
                dict(
                    name=n,
                    **q,
                    **measure(
                        p, q, im.width / (ppm or PPM), box, split=None if a.part == "alone2" else "plan", paper=a.paper
                    ),
                )
            )
            print(
                f"{time.time() - t:.0f}s",
                n,
                {k: v for k, v in C[-1].items() if k not in ("name", "drawings")},
                [x["kind"] for x in q["drawings"]],
                flush=True,
            )
            have = {c["name"] for c in C}
            f.write_text(
                json.dumps(
                    dict(
                        what="הפרדה בין תוכנית לציורים אחרים",
                        part=a.part,
                        **summary(a.part, C),
                        cases=C + [c for k, c in old.items() if k not in have and not a.paper],
                    ),
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )  # תשובות שכבר התקבלו לא אובדות באמצע ריצה
    print(summary(a.part, C))


if __name__ == "__main__":
    main()

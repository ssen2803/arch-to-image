"""כנסייה אחת, שלוש תמונות: מה שהמערכת קיבלה, השחזור שבאטלר צייר ב-1913, והשחזור שהמערכת בנתה, מאותו כיוון.

המערכת קיבלה את התוכנית ופסקה אחת מהדו"ח. מהטקסט היא קראה "church" וגג דו-שיפועי מעץ; מהתוכנית היא מדדה קירות,
אפסיס ועמודים.
זו לא בדיקה: גובה הקירות ושיפוע הגג הם כלל, והכלל נמדד בחתכים מאותו ספר (src/church.py).
  python src/fig_church.py
      ../visuals/final/fig_church.jpg. צריך אתר demo_church שנבנה מ-examples/southeast_church
"""

import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "06_layout_prior/src")]
E = R / "examples/southeast_church"
OUT = R.parent / "visuals/final/fig_church.jpg"
H = 620


def built(name="demo_church", sheet="byzantine_hauran"):
    """אותה סצנה כמו ב-paint_period.py, בלי הציור."""
    import from_report as fr, period, terrain

    O = fr.SITES / name
    U = json.loads((O / "facts.json").read_text(encoding="utf-8"))["facts"]
    plan, more = fr.load_plan(O)
    s = period.told(period.sheets()[sheet], U)
    use = fr.use_of(O, U)
    return (
        *fr.build(
            plan,
            U,
            roof=s["roof"],
            corbel=bool(s.get("stairs")),
            stucco=s.get("rough", 1) < 0.5,
            land=None,
            place=terrain.of(O),
            use=fr.styled(use, s),
            **more,
        ),
        plan,
        s,
    )


def ours(size=(880, 640), **k):
    """חזית כמו בשרטוט: מצלמה רחוקה עם זווית צרה, מול הכניסה, בלי אנשים ובעלי חיים."""
    import figures, from_report as fr, render3d

    S, info, plan, s = built(**k)
    S = figures.without(S)
    render3d.look_of(s)
    P = np.array(fr.points(plan, info))
    c = (P.min(0) + P.max(0)) / 2
    a = np.radians(info["front"])
    wide = np.ptp(P[:, :2] @ [np.cos(a), np.sin(a)])
    d = 160.0
    c[2] *= 0.93
    fov = 2 * np.degrees(np.arctan(wide * 0.69 / d))
    q = render3d.Render(S).shoot(render3d.orbit(c, d, info["front"], 4), c.tolist(), fov, size, 2, (-0.62, 0.35, 0.5))
    return Image.fromarray(q["rgb"])


def sheet(parts, gap=36, bar=64):
    """שלוש תמונות באותו גובה, וכותרת מעל כל אחת."""
    f = ImageFont.truetype("arial.ttf", 26)
    P = [(t, im.convert("RGB").resize((round(im.width * H / im.height), H), Image.LANCZOS)) for t, im in parts]
    W = [max(im.width, int(f.getlength(t))) for t, im in P]
    q = Image.new("RGB", (sum(W) + gap * (len(P) + 1), H + bar + gap), "white")
    d = ImageDraw.Draw(q)
    x = gap
    for (t, im), w in zip(P, W):
        d.text((x + w // 2, bar // 2), t, fill=(40, 40, 40), font=f, anchor="mm")
        q.paste(im, (x + (w - im.width) // 2, bar))
        x += w + gap
    return q


if __name__ == "__main__":
    import from_report as fr

    p = Image.open(fr.SITES / "demo_church/plan_walls.png")
    sheet(
        [
            ("Input: plan, walls found", p),
            ("Restored by H. C. Butler, 1913", Image.open(E / "restored_1913.png")),
            ("Restored by the system", ours()),
        ]
    ).save(OUT, quality=90)
    print(OUT, Image.open(OUT).size)

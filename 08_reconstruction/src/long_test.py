"""האם עובדות בדו"ח ארוך נמצאות גם כשהן באמצע ובסוף. הקריטריונים: results/long/criteria.md.   python
src/long_test.py run"""

import json, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R.parent / "02_layout_pipeline/src")]
import report as rp

TEXTS = dict(
    farm="reports/demo_farm_season1.txt",
    dig="examples/dig/report_1.txt",
    house_xix="examples/house_xix/report_1.txt",
    church="examples/southeast_church/report_1.txt",
)
OUT = R / "results/long"
SIZE = 20_000
PART = 2300  # PART: הגודל של חלק, בערך כמו 9,000 התווים שהיו ביישום בזמן הבדיקה
# טקסט שהומצא, בלי שום עובדה על מבנה: אין בו חדר, חצר, מידה של מבנה, מתקן או תקופה
FILL = [
    "The fill below the topsoil was loose and grey, and it was sieved in full.",
    "Most of the sherds are small and worn, and their edges are rounded.",
    "The bowls have a thin rim that turns outward and a low ring base.",
    "Several cooking pots carry soot on the lower part of the body.",
    "The jars were made of a coarse orange clay with white grits.",
    "A few handles have a shallow groove along their length.",
    "The lamps are broken, and only their nozzles could be drawn.",
    "Two bronze coins were cleaned, but their legends could not be read.",
    "The glass is greenish and full of bubbles.",
    "Fragments of basalt grinding stones were collected on the surface.",
    "The animal bones belong mostly to sheep and goats.",
    "Charcoal samples were taken and have not yet been dated.",
    "The layer was cut by a modern pipe trench.",
    "Roots of old olive trees disturbed the upper deposits.",
    "The soil changed to a reddish clay toward the bottom of the probe.",
    "Flint flakes appeared in small numbers in every basket.",
    "The ware is well fired and sounds clear when struck.",
    "Similar vessels are known from many sites in the region.",
    "The potter smoothed the outer face with a wet cloth.",
    "Red slip survives in patches on three of the plates.",
    "The decoration consists of combed bands and shallow notches.",
    "An iron nail and a bone needle were found in the same basket.",
    "The stones in this deposit were unworked and of mixed sizes.",
    "Work was halted for two days because of rain.",
    "The baskets were numbered in the order in which they were opened.",
    "The drawings were inked after the season ended.",
    "A thin layer of ash covered part of the deposit.",
    "The deposit above it was sterile.",
    "No complete vessel could be restored from the sherds.",
    "The section was cleaned and photographed again at the end of the season.",
]


def longer(text, seed, size=SIZE):
    """המשפטים של הדו"ח, לפי הסדר, בשלוש קבוצות בתוך טקסט ממולא: בהתחלה, באמצע ובסוף."""
    r = np.random.default_rng(seed)
    S = rp.sentences(text.strip())
    n = len(S)
    groups = [S[n * i // 3 : n * (i + 1) // 3] for i in range(3)]
    room = max(0, size - sum(map(len, S))) // 2

    def fill():
        o, k = [], 0
        while k < room:
            for i in r.permutation(len(FILL)):
                if k >= room:
                    break
                o.append(FILL[i])
                k += len(FILL[i]) + 1
        return [" ".join(o[i : i + 7]) for i in range(0, len(o), 7)]

    return "\n".join([" ".join(groups[0]), *fill(), " ".join(groups[1]), *fill(), " ".join(groups[2])])


def keys(F):
    return sorted(
        {
            (f["kind"], tuple(f["v"]) if f.get("v") else (), f.get("name", "") if f["kind"] != "period" else "")
            for f in F
        }
    )


def compare(short, long):
    a, b = set(keys(short)), set(keys(long))
    return dict(facts=len(a), found=len(a & b), extra=len(b - a))


def main():
    O = {}
    for i, (k, f) in enumerate(TEXTS.items()):
        t = (R / f).read_text(encoding="utf-8")
        L = longer(t, i)
        short = rp.read(t, 1)[0]
        keep = rp.WINDOW
        rp.WINDOW = PART
        a = time.time()
        parts = rp.read(L, 1)[0]
        sec = round(time.time() - a)
        rp.WINDOW = 10**9
        try:
            once = rp.read(L, 1)[0]
        except json.JSONDecodeError:
            once = []  # התשובה נקטעה גם אחרי חלוקה
        finally:
            rp.WINDOW = keep
        O[k] = dict(
            short_chars=len(t), long_chars=len(L), seconds=sec, parts=compare(short, parts), once=compare(short, once)
        )
        print(k, O[k], flush=True)
    m = lambda a, q: float(np.mean([d[a][q] / (d[a]["facts"] if q == "found" else 1) for d in O.values()]))
    s = dict(
        parts_found=m("parts", "found"),
        parts_extra=m("parts", "extra"),
        once_found=m("once", "found"),
        once_extra=m("once", "extra"),
    )
    s["verdicts"] = {
        "L-1": s["parts_found"] >= 0.85,
        "L-2": s["parts_extra"] <= 1,
        "L-3": s["parts_found"] > s["once_found"],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps(dict(texts=O, **s), indent=1), encoding="utf-8")
    print(s)


if __name__ == "__main__":
    main()

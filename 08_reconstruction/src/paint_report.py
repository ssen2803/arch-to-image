"""ציור סצנה שנבנתה מדו"ח. כל אריח מתואר לפי מה שיש בו בסצנה; הבנייה והלבוש מגיליון התקופה, ונשמרים עם המקורות."""

import json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))


def sheet(period):
    """תיאור הבנייה והלבוש מגיליון התקופה, והפריטים שהשתמשנו בהם עם המקור ודרגת הוודאות."""
    d = json.loads((R / f"periods/{period}.json").read_text(encoding="utf-8"))
    use = lambda k, g: [q for q in d[k] if q["prompt"] and q["grade"] in g]
    b = use("buildings", ("documented", "regional"))[:4]
    p = use("people", ("documented", "regional", "assumed"))[:1]
    return d["period"], ", ".join(q["prompt"] for q in b), ", ".join(q["prompt"] for q in p) or "villagers", b + p


if __name__ == "__main__":
    from paint import pipe
    from paint_view import content, tiled

    O = R / "out/reports" / sys.argv[1]
    per, build, people, used = sheet("byzantine_negev")
    t = time.time()
    z = np.load(O / "view.npz")
    f = content("an ancient farm in the Negev desert", per, build, people)
    (O / "prompt.json").write_text(
        json.dumps(dict(whole=f(z["mat"]), used=used), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    tiled(pipe(), Image.open(O / "rgb.png"), z["depth"], f, 0.5, 0, 1.0, mat=z["mat"]).save(O / "paint.png")
    print(f(z["mat"]), round(time.time() - t), "s")

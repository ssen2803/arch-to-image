"""מה ענו מי שבדקו שחזורים ביישום: כמה אתרים נבדקו, ומה התשובות לכל שאלה.

ספירות בלבד. שמות של אתרים והערות לא יוצאים מכאן, כי הם יכולים לספר על חפירה שלא פורסמה.

python src/reviews.py [--prefix iaa_] [--out FILE]
"""

import argparse, json, os, sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "app"))
import labels as L

SITES = Path(os.environ.get("RECON_SITES") or R.parent / "data/restricted/app_sites")


def count(D, prefix=""):
    """התשובות נספרות רק אצל מי שמתחום הארכאולוגיה. בדיקה של מישהו אחר נספרת בנפרד."""
    Q = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(D).glob(f"{prefix}*/review.json"))]
    pro = [q for q in Q if q["role"] != "other"]
    return dict(
        sites=len(pro),
        dug=sum(q["role"] == "dug" for q in pro),
        with_note=sum(bool(q["note"]) for q in pro),
        answers={k: {v: sum(q["answers"].get(k) == v for q in pro) for v in L.ANSWER} for k in L.ASKED},
        others=len(Q) - len(pro),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    q = count(SITES, a.prefix)
    print(
        f"checked by an archaeologist: {q['sites']}, of them by who dug the site: {q['dug']}, by others: {q['others']}"
    )
    for k, v in q["answers"].items():
        print(f"{k:6}", "  ".join(f"{t} {n}" for t, n in v.items()))
    if a.out:
        a.out.write_text(json.dumps(q, indent=1) + "\n", encoding="utf-8")

"""תיוג תוכניות שהורדו ידנית, לפי רשימת הורדה מסודרת.

הסקריפט לא מוריד שום דבר. הוא רק משייך קבצים שכבר הורדו לשורות ברשימה.
כל קובץ משויך קודם לפי השם המקורי שהאתר נותן לו, <היתר>_<איור>. קובץ שאין לו
שם כזה משויך לפי סדר ההורדה (זמן השמירה), לשורות שעדיין לא שויכו.
בלי --apply הסקריפט רק מציג את השיוך. עם --apply הוא מעביר כל קובץ לתיקיית
התוכניות בשם <מזהה>_fig<איור>.

הפלט כולל רק שמות קבצים, גודל ורזולוציה. תוכן התמונות לא מוצג.
"""

import argparse, csv, re, shutil, sys
from pathlib import Path
from PIL import Image

EXT = {".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default="data/restricted/approved/plans/order.csv")
    ap.add_argument("--src", default=str(Path.home() / "Downloads"))
    ap.add_argument("--since", default=None, help="רק קבצים שנשמרו אחרי השעה הזו, בפורמט HH:MM של היום")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    order = list(csv.DictReader(open(a.order, encoding="utf-8")))
    dest = Path(a.order).parent
    todo = [r for r in order if not any(dest.glob(f"{r['id']}_fig{r['fig']}.*"))]

    files = [p for p in Path(a.src).iterdir() if p.suffix.lower() in EXT and p.is_file()]
    if a.since:
        import datetime as dt

        h, m = map(int, a.since.split(":"))
        t0 = dt.datetime.now().replace(hour=h, minute=m, second=0).timestamp()
        files = [p for p in files if p.stat().st_mtime >= t0]
    files.sort(key=lambda p: p.stat().st_mtime)

    plan, free = [], list(todo)
    # שלב 1: שיוך לפי השם המקורי <היתר>_<איור>
    rest = []
    for p in files:
        m = re.fullmatch(r"(\d+)_(\d+)", p.stem)
        hit = None
        if m:
            hit = next((r for r in free if m.group(1) in r["permits"].split() and m.group(2) == r["fig"]), None)
        if hit:
            plan.append((p, hit, "שם"))
            free.remove(hit)
        elif m and any(m.group(1) in r["permits"].split() for r in order):
            print(f"מדלג: {p.name} כבר תויג או שהאיור לא ברשימה")
        elif m:
            print(f'אזהרה: {p.name} לא שייך לאף דו"ח מאושר. לא נגעתי בו.')
        else:
            rest.append(p)
    # שלב 2: קבצים בלי שם מזהה משויכים לפי סדר ההורדה
    for p, r in zip(rest, free):
        plan.append((p, r, "סדר"))
    for p in rest[len(free) :]:
        print(f"עודף: {p.name} נשאר בלי שיוך")

    for p, r, how in sorted(plan, key=lambda x: int(x[1]["n"])):
        try:
            with Image.open(p) as im:
                size = f"{im.size[0]}x{im.size[1]}"
        except Exception:
            size = "לא נפתח כתמונה"
        target = dest / f"{r['id']}_fig{r['fig']}{p.suffix.lower()}"
        print(f"{r['n']:>2}. {p.name} -> {target.name} | {size} | לפי {how}")
        if a.apply:
            shutil.move(str(p), target)
    left = [r for r in todo if r not in [x[1] for x in plan]]
    print(
        f"שויכו {len(plan)}, חסרים {len(left)}"
        + (": " + ", ".join(f"{r['id']} איור {r['fig']}" for r in left) if left else "")
    )
    if not a.apply and plan:
        print("זו הייתה רק הצגה. כדי להעביר את הקבצים מריצים שוב עם --apply")


if __name__ == "__main__":
    sys.exit(main())

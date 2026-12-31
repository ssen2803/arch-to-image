"""האם התרגום מעברית שומר על העובדות: אותה פסקה בעברית ובאנגלית, ואותן עובדות צריכות לצאת משתיהן. קריטריונים:
results/hebrew/criteria.md

python src/hebrew_test.py dev       # חמש פסקאות שעליהן מותר לשנות את ההנחיה. צריך Ollama
python src/hebrew_test.py test      # שתים-עשרה פסקאות, פעם אחת
python src/hebrew_test.py after     # חמש פסקאות עם תאריכים, אחרי שנוספה בדיקה של לפנה"ס ולסה"נ. לא חלק מהמבחן
"""

import json, sys, time
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import hebrew as h, report as rp

O = R / "results/hebrew"


def same(want, f):
    """האם העובדה f היא זו שברשימה: אותו סוג, ומה שכתוב ברשימה (שם, מספרים, כיוון) זהה."""
    return (
        f["kind"] == want["kind"]
        and want.get("name", "") in f.get("name", "").lower()
        and (
            "v" not in want
            or len(f["v"]) == len(want["v"])
            and all(
                abs(a - b) < 1e-6
                for a, b in zip(f["v"], sorted(want["v"], reverse=True) if len(want["v"]) == 2 else want["v"])
            )
        )
        and want.get("loc") in (None, f.get("loc"))
    )


def judge(case, F):
    """(אילו עובדות נמצאו, מה יצא ולא היה צריך לצאת)"""
    never = [f for f in F if f.get("name", f["kind"]) in case.get("never", []) or f["kind"] in case.get("never", [])]
    numbers = [
        f
        for f in F
        if f["v"]
        and any(w["kind"] == f["kind"] and "v" in w for w in case["facts"])
        and not any(same(w, f) for w in case["facts"])
    ]
    names = [
        f
        for f in F
        if f["kind"] in ("period", "material")
        and any(w["kind"] == f["kind"] for w in case["facts"])
        and not any(same(w, f) for w in case["facts"])
    ]
    return [any(same(w, f) for f in F) for w in case["facts"]], [
        f"{f['kind']} {f.get('name', '')} {f['v']}" for f in never + numbers + names
    ]


def main(part):
    from extract_layout_local import chat

    C = json.loads((O / "cases.json").read_text(encoding="utf-8"))[part]
    Q, t = [], time.time()
    for c in C:
        T = h.translate(c["he"], chat)
        en = " ".join(e for _, e, ok in T if ok)
        q = dict(
            id=c["id"],
            sentences=len(T),
            passed=sum(ok for *_, ok in T),
            translation=[[e, ok, h.wrong(he, e)] for he, e, ok in T],
        )
        for k, text in (("he", en), ("en", c["en"])):
            got, extra = judge(c, rp.read(text, 1)[0] if text else [])
            q[k] = dict(found=got, extra=extra)
        q["lost"] = [w for w, a, b in zip(c["facts"], q["he"]["found"], q["en"]["found"]) if b and not a]
        Q.append(q)
        print(
            c["id"],
            f"{q['passed']}/{q['sentences']} sentences",
            "he",
            sum(q["he"]["found"]),
            "en",
            sum(q["en"]["found"]),
            "of",
            len(c["facts"]),
            "lost",
            q["lost"],
            "extra",
            q["he"]["extra"],
            f"{time.time() - t:.0f}s",
            flush=True,
        )
    s, both = (
        sum(q["sentences"] for q in Q),
        sum(a and b for q in Q for a, b in zip(q["he"]["found"], q["en"]["found"])),
    )
    n = {k: sum(map(sum, (q[k]["found"] for q in Q))) for k in ("he", "en")}
    new = [x for q in Q for x in q["he"]["extra"] if x not in q["en"]["extra"]]
    S = dict(
        facts=sum(len(c["facts"]) for c in C),
        found=n,
        sentences=s,
        passed=sum(q["passed"] for q in Q) / s,
        kept=both / max(1, n["en"]),
        wrong=new,
    )
    S["pass"] = {"H-1": S["passed"] >= 0.9, "H-2": S["kept"] >= 0.9, "H-3": len(new) <= 1}
    print("RESULT", json.dumps(S, ensure_ascii=False))
    (O / f"{part}.json").write_text(json.dumps(dict(summary=S, rows=Q), ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])

"""חילוץ Layout מטקסט במודל מקומי (Ollama), כך שהטקסט לא יוצא מהמחשב.

זה המסלול לדו"חות האמיתיים (תנאי 4 באישור): אותו פרומפט, אותה סכמה ואותו מאמת כמו
ב-extract_layout.py, אבל הבקשה נשלחת רק ל-localhost.

הפלט נשמר ליד תיקיית הפלט שבוחרים (למשל data/restricted/...), ולמסך מודפס רק סיכום מספרי:
תקין או לא, מספר ניסיונות, זמן ומספר אלמנטים לכל מחלקה. לא מודפסים טקסט, ציטוטים או הודעות
שגיאה, כי הן עלולות לצטט את הדו"ח. הפירוט נשמר בקובץ ה-meta, בתיקייה המוגבלת בלבד.

שימוש:
    python 02_layout_pipeline/src/extract_layout_local.py data/restricted/approved/texts/<ID>.txt \
        --out-dir data/restricted/approved/layouts_local --model gemma4:26b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_layout import PROMPT_PATH, check, feedback_message, neutral_id, user_message  # noqa: E402
from layout_core import api_schema, errors_only  # noqa: E402

OLLAMA_CHAT = "http://127.0.0.1:11434/api/chat"  # ב-Windows הכתובת localhost מוסיפה שתי שניות לכל פנייה


def chat(
    model: str, messages: list, schema: dict, num_ctx: int, timeout: int, num_predict: int = 16384, stop=None, **options
) -> dict:
    # stop: פונקציה שמקבלת את מה שנכתב עד עכשיו ואומרת אם לעצור. אז התשובה נקראת תוך כדי הכתיבה, ו-done_reason
    # הוא 'stuck'. כך גם כשהשרת הפסיק את המודל כי הוא חזר על אותה אות, ומה שנכתב לפני כן נשאר כשהוא ידוע
    # options: temperature, seed ועוד, במקום ברירות המחדל
    # think=False: במודלים עם מצב חשיבה (gemma4) החשיבה אכלה כ-29 אלף טוקנים בבדיקה, והתוכן חזר ריק
    # use_mmap: בלעדיו כל המודל נטען לזיכרון נעול (15 GB), ו-Windows מפיל את התשובה כשאין מספיק ממנו
    body = {
        "model": model,
        "messages": messages,
        "stream": stop is not None,
        "format": schema,
        "think": False,
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict, "use_mmap": True, **options},
    }
    req = urllib.request.Request(
        OLLAMA_CHAT, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    again = "repeat limit"  # token repeat limit reached
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if again in e.read().decode("utf-8", "ignore"):
            return dict(message=dict(role="assistant", content=""), done_reason="stuck")
        raise
    with r:
        if stop is None:
            return json.loads(r.read())
        text, last, size = "", {}, 0
        for line in r:
            last = json.loads(line)
            if again in last.get("error", ""):
                last = dict(done_reason="stuck")
                break
            if last.get("error"):
                raise OSError(last["error"])
            text += last.get("message", {}).get("content", "")
            if len(text) - size >= 100 and not last.get("done"):  # בודקים כל 100 תווים, לא כל טוקן
                size = len(text)
                if stop(text):
                    last["done_reason"] = "stuck"  # יציאה מה-with סוגרת את החיבור, והשרת מפסיק לכתוב
                    break
        return {**last, "message": {"role": "assistant", "content": text}}


def extract_local(text: str, source_id: str, model: str, attempts: int, num_ctx: int, timeout: int):
    messages = [
        {"role": "system", "content": PROMPT_PATH.read_text(encoding="utf-8")},
        {"role": "user", "content": user_message(text, source_id)},
    ]
    meta = {"model": model, "backend": "Ollama (localhost), format=json_schema", "attempts": []}
    layout, valid = {}, False
    for attempt in range(1, attempts + 1):
        t0 = time.perf_counter()
        resp = chat(model, messages, api_schema(), num_ctx, timeout)
        content = resp.get("message", {}).get("content", "")
        rec = {
            "attempt": attempt,
            "seconds": round(time.perf_counter() - t0, 1),
            "prompt_tokens": resp.get("prompt_eval_count"),
            "output_tokens": resp.get("eval_count"),
            "done_reason": resp.get("done_reason"),
            "content_chars": len(content),
        }
        try:
            layout = json.loads(content)
            errs = errors_only(check(layout, text))
            rec.update({"parse_ok": True, "n_errors": len(errs), "errors": [str(e) for e in errs]})
        except Exception as exc:  # JSON שבור, או מבנה שהמאמת לא מצליח לקרוא
            errs = None
            rec.update({"parse_ok": False, "n_errors": None, "errors": [f"{type(exc).__name__}: {exc}"]})
        meta["attempts"].append(rec)
        if errs == []:
            valid = True
            break
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {
                "role": "user",
                "content": feedback_message(errs)
                if errs
                else "The output could not be parsed as a layout. Return only the full corrected JSON object.",
            }
        )
    meta["valid"] = valid
    return layout, meta


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="טקסט חפירה -> ArchLayout JSON במודל מקומי (Ollama)")
    ap.add_argument("reports", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--timeout", type=int, default=3600, help="שניות לבקשה אחת")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.model.replace(":", "_").replace("/", "_")

    for report in args.reports:
        out = args.out_dir / f"{report.stem}.layout.{tag}.json"
        if out.exists() and not args.force:
            print(f"{report.stem}: קיים, מדלג")
            continue
        text = report.read_text(encoding="utf-8")
        t0 = time.perf_counter()
        try:
            layout, meta = extract_local(text, neutral_id(text), args.model, args.attempts, args.num_ctx, args.timeout)
        except Exception as exc:
            print(f"{report.stem}: נכשל בתקשורת עם Ollama ({type(exc).__name__})")
            continue
        out.write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8")
        out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        els = layout.get("elements", []) if isinstance(layout, dict) else []
        counts = dict(Counter(e.get("class", "?") for e in els if isinstance(e, dict)))
        last = meta["attempts"][-1]
        print(
            f"{report.stem}: {'תקין' if meta['valid'] else 'לא תקין'} | ניסיונות {len(meta['attempts'])} | "
            f"{time.perf_counter() - t0:.0f} ש' | שגיאות בניסיון האחרון {last['n_errors']} ({last['done_reason']}) | "
            f"טוקנים {last['prompt_tokens']}/{last['output_tokens']} | אלמנטים {counts}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

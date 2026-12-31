# שלב 2: טקסט ← Layout מרחבי

> **זה שלב הביניים (נובמבר 2026).** במערכת הסופית המידע מהדו"ח הוא רשימת עובדות עם ציטוט, והמקום של הקירות בא מהתוכנית: ראו [08_reconstruction](../08_reconstruction/). מכאן היא עדיין משתמשת בחיבור למודל השפה המקומי ([src/extract_layout_local.py](src/extract_layout_local.py)).

השלב הזה הופך תיאור טקסטואלי של חפירה ארכיאולוגית לקובץ JSON שמייצג Layout במבט-על. הקובץ מכיל, לכל אלמנט, תיבה (bounding box), מחלקה ורמת ראיה, ובנוסף יחסים מרחביים בין האלמנטים. ממנו נגזרים שלושה תוצרים ששלב 3 (דיפוזיה) ושלב 4 (הערכת CV) צורכים.

```
טקסט חפירה ──► [Claude + פרומפט מובנה + structured outputs] ──► layout.json
                        ▲                                  │
                        └──── משוב שגיאות (עד 3 סבבים) ◄── מאמת: סכמה + גיאומטריה + עקיבות
layout.json ──► schematic.png (איור מקודד-ראיות)
            ──► seg.png      (מסכת 5 מחלקות → ControlNet-seg / GT ל-mIoU)
            ──► boxes.json   (תיבות מנורמלות + phrases → GLIGEN / GT ל-AP)
```

## מבנה התיקייה

<div dir="rtl">

| נתיב | תוכן |
|---|---|
| &lrm;[ontology.md](ontology.md)&lrm; | 5 המחלקות, כללי גבול, רמות ראיה, מערכת צירים, היחסים, מונחים ותכונות (1.2) |
| &lrm;[schema/arch_layout.schema.json](schema/arch_layout.schema.json)&lrm; | הסכמה המוגדרת (JSON Schema 2020-12), גרסה 1.2 |
| &lrm;[schema/thesaurus.json](schema/thesaurus.json)&lrm; | אוצר המונחים: 31 מונחים בהיררכיה מתחת ל-4 המחלקות, עם צורות עבריות, ו-8 חומרים |
| &lrm;[prompts/text_to_layout_system.md](prompts/text_to_layout_system.md)&lrm; | הפרומפט המובנה למודל, כולל כללי מיפוי מעברית ודוגמה |
| &lrm;[src/layout_core.py](src/layout_core.py)&lrm; | ליבה: אימות, גיאומטריה, המרה לקואורדינטות תמונה |
| &lrm;[src/extract_layout.py](src/extract_layout.py)&lrm; | טקסט ← Layout בעזרת Claude, עם לולאת תיקון |
| &lrm;[src/validate_layout.py](src/validate_layout.py)&lrm; | אימות קובצי Layout משורת הפקודה |
| &lrm;[src/render_layout.py](src/render_layout.py)&lrm; | רינדור לאיור, למסכה ולתיבות, עם סדר סטרטיגרפי, גיזום של אלמנטים מוסתרים ואזורי אי-ודאות |
| &lrm;[src/compare_layouts.py](src/compare_layouts.py)&lrm; | מדידת הזיות של המחלץ מול gold: אלמנטים מומצאים, מיקום מומצא, IoU, גיזום של מוסתרים, יחסים |
| &lrm;[src/render_period.py](src/render_period.py)&lrm; | מפת תקופה וחתך אנכי מתוך תיארוך וגבהים (סכמה 1.2) |
| &lrm;[examples/](examples/)&lrm; | 8 תיאורים ו-8 Layouts מאומתים (gold) עם הרינדורים שלהם |
| &lrm;[tests/](tests/)&lrm; | 68 בדיקות, כולל בדיקות שליליות שמוודאות שהמאמת תופס שגיאות |

</div>

## גרסת סכמה 1.2: מונחים, תכונות ושדות לטופולוגיית אתר

- &rlm;**`term` לכל אלמנט:** מונח מתוך אוצר מונחים סגור, עם `basis` (stated או inferred). המונח צריך להיות ספציפי בדיוק כמו הטקסט, ולא יותר. מונח שמסומן stated ולא מופיע בציטוט מסומן כ**ספציפיות-יתר**.
- **`attributes`:** חומר, גובה שהשתמר ומספר נדבכים, כל אחד עם basis.
- **שדות אופציונליים לטופולוגיית אתר:** זהות אתר ודו"ח, עיגון לרשת ישראל, תיארוך, גבהים ושלב לכל אלמנט.
- **ביקורת עצמית:** הכלל מצא ספציפיות-יתר ב-8 מתוך 35 האלמנטים ב-gold של 1.1, ו-gold תוקן. הפירוט נמצא ב-[ontology.md](ontology.md), סעיף 9.

## גרסת סכמה 1.1: מידע חסר והסתרה

**`position` לכל אלמנט:**

<div dir="rtl">

| ערך | מתי |
|---|---|
| `stated` | הדו"ח ממקם את האלמנט ביחס לשטח |
| `relative` | המיקום נגזר מיחס לאלמנט אחר |
| `unspecified` | הטקסט לא אומר איפה האלמנט |

</div>

אלמנט `unspecified` לא מצויר בנקודה מומצאת. הוא מוצג כאזור אי-ודאות, שהוא החיתוך של כל היחסים שכן נאמרו, ונזכר בפרומפט. ראו ex06.

&rlm;**`under`:** אלמנט שנמצא מתחת לאחר ונאטם על ידו.
- המנוע מחשב סדר סטרטיגרפי מתוך `cuts`, `on` ו-`under`, ודוחה מעגלים.
- אלמנט שמכוסה לגמרי נגזם מהמסכה, מהתיבות ומהפרומפט. באיור הוא מופיע בקו מנוקד עם הכיתוב "(below)". ראו ex07.

**מדידת המחלץ:**

```bash
python src/compare_layouts.py --all    # כל examples/*/layout.pred.json מול layout.gold.json (כולל מדדי מונחים)
```

## פקודות

```bash
pip install -r requirements.txt

python src/validate_layout.py examples/*/layout.gold.json      # אימות
python src/render_layout.py   examples/*/layout.gold.json      # רינדור
python src/render_period.py   examples/ex08_two_phases/layout.gold.json --section x 3.0   # מפות תקופה וחתך
python -m pytest tests -q                                       # בדיקות

python src/extract_layout.py examples/ex01_iron_age_room/report.he.txt --dry-run   # הצגת הבקשה בלבד
python src/extract_layout.py examples/*/report.he.txt          # המרה אמיתית (דורש ANTHROPIC_API_KEY)
python src/extract_layout_cli.py examples/*/report.he.txt --model opus   # בלי מפתח API, דרך Claude Code במצב headless
```

## הדוגמאות

התיאורים **סינתטיים**. הם נכתבו בסגנון דו"חות "חדשות ארכיאולוגיות" לצורך הדגמה, ואינם דו"חות אמיתיים. כל Layout עובר את המאמת ללא שגיאות וללא אזהרות.

&rlm;ex06 ו-ex07 נוספו כדי לכסות שני מקרי קצה: מידע חסר והסתרה סטרטיגרפית. ex08 מדגימה את שדות 1.2: תיארוך, גבהים, שלבים ועיגון לרשת ישראל.

<div dir="rtl">

| דוגמה | תקופה | שטח | אלמנטים | יחסים | מה היא מדגימה |
|---|---|---|---|---|---|
| ex01_iron_age_room | ברזל ב' | &lrm;5×5&lrm; | 2 קירות, רצפה, טאבון | 6 | המקרה הבסיסי: פינת קירות מחוברת, `on`, `adjacent_to` |
| ex02_chalcolithic_pits | כלקולית | &lrm;10×6&lrm; | רצפה, 4 בורות, מתקן | 8 | `cuts`, `inside`, בור שנמשך מעבר לגבול; ממצאים ← unmapped |
| ex03_byzantine_winepress | ביזנטית | &lrm;8×6&lrm; | רצפה, קיר, מתקן, 2 בורות | 6 | כלל הגבול: בור איגום מטויח הוא מתקן; תעלה ומפלס ← unmapped |
| ex04_hellenistic_two_rooms | הלניסטית | &lrm;9×6&lrm; | 4 קירות, 2 רצפות, 2 מתקנים | 10 | פתח כרווח בין קטעי קיר; קיר שדוד **היפותטי** |
| ex05_roman_courtyard | רומית | &lrm;6×6&lrm; | 3 קירות, רצפה, בור, מתקן | 11 | קטע קיר חשוף לצד המשך **משוער** (`inferred`); מפולת ← unmapped |
| ex06_underspecified_pit | פרסית | &lrm;5×5&lrm; | קיר, בור | 0 | **מידע חסר:** הטקסט לא אומר איפה הבור. הוא מסומן `unspecified` ומוצג כאזור אי-ודאות |
| ex07_sealed_silo | לא ידועה | &lrm;6×6&lrm; | רצפה, טאבון, 2 בורות | 4 | **הסתרה:** ממגורה `under` רצפה נגזמת מהמבט; אפר קבור ← unmapped; בור שחותך את הרצפה נראה |
| ex08_two_phases | ברזל ב' ופרסית | &lrm;6×6&lrm; | 2 קירות, 2 רצפות, בור | 7 | **שני שלבי בנייה:** מפת תקופה לכל שלב, וחתך אנכי. רצפת העפר מתקופת הברזל נראית במלואה במפה של התקופה שלה, ובמפה הפרסית היא מופיעה כ-earlier |

</div>

בכל תיקיית דוגמה יש:
- `report.he.txt`: הטקסט.
- `layout.gold.json`: ה-Layout.
- `layout.gold.schematic.png`, `layout.gold.seg.png`, `layout.gold.boxes.json`: שלושת הרינדורים.

## הערות

- &rlm;**Gold ולא רק דוגמאות:** שמונת ה-Layouts הוכנו ידנית ואומתו, והם משמשים gold standard למדידת המחלץ: `layout.pred.json` (Opus) ו-`layout.pred_sonnet.json` מול `layout.gold.json`.
- **המחלץ הורץ על 8 הדוגמאות (24.11.2026)** דרך Claude Code במצב headless (`extract_layout_cli.py`), בשני מודלים, בלי עריכה ועם מזהים ניטרליים. בריצה קודמת נשלח שם התיקייה כמזהה, והוא רמז על המקרה; התוצאות המדווחות הן מהריצה הנקייה. ההרצה הישירה מול ה-API (`extract_layout.py`) עדיין לא נבדקה, כי אין מפתח.
- **מודל ו-fallback:** הסקריפט משתמש ב-`claude-opus-5-5`. מופעל בו fallback בצד השרת (`fallbacks: "default"`): אם מסווג בטיחות דוחה בקשה, היא רצה מחדש על מודל חלופי. אפשר להסיר את שני השדות האלה ב-`build_request`.
- **אילוצים שמוסרים מסכמת ה-API:** מסכמת ה-API מוסרים אילוצים שהשירות עשוי לא לתמוך בהם, כמו `minimum` ו-`pattern`. הם נאכפים מקומית, כך שהקפדנות נשמרת.
- **מגבלות v1:**
  - תיבות מיושרות לצירים בלבד, ולכן קירות אלכסוניים מקורבים.
  - אין ייצוג של מפלסים או של שכבות סטרטיגרפיות.
  - תעלות ומפולות אינן מחלקות באונטולוגיה.

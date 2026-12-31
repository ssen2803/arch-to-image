# &rlm;06_layout_prior: מה כל קובץ עושה

נבנה מהשורה הראשונה של כל קובץ (`python tools/index_code.py`). איך הכול מתחבר: [README של השלב](../README.md).

## מה שהיישום טוען

<div dir="rtl">

| קובץ | |
|---|---|
| [`byz_house.py`](byz_house.py) | מחולל בתי מגורים ביזנטיים (32x32 מ', 0.25 מ' לתא), מכויל לפי מדידות של שבטה בלבד. |
| [`dev_dig.py`](dev_dig.py) | מדד פיתוח להשלמת חפירות: אותם בתים ואותן חפירות לכל המודלים. אף מבנה כאן אינו בפסיקה של מבחן כלשהו, ואף אחד לא באימון. |
| [`diffusion_pilot.py`](diffusion_pilot.py) | פיילוט: דיפוזיה מותנית (DDPM) על רשת הפריסה. נתונים סינתטיים בלבד. |
| [`diffusion_v2.py`](diffusion_v2.py) | גרסה 2 של דיפוזיית הפריסה (שלב 4). נתונים סינתטיים בלבד. |
| [`dig_masks.py`](dig_masks.py) | איך חפירה נראית למודל: מה נחפר, מה נמצא, ומה לא ידוע. לאימון facts_v3 ולבדיקות. |
| [`eval_dig.py`](eval_dig.py) | שש שיטות על אותה משימה: להשלים מבנה אמיתי שנחפר בחלקו. קריטריונים: [dig_v3/criteria.md](../results/dig_v3/criteria.md) |
| [`eval_mau.py`](eval_mau.py) | מבחן נוסף ל-groups_v1 על 12 הבתים מהספר של Mau. קריטריונים: [groups_v1/criteria_mau.md](../results/groups_v1/criteria_mau.md) |
| [`facts2_data.py`](facts2_data.py) | עובדות מודל 2: מה דו"ח מתאר, ואיפה זה בתוכנית. כל עובדה היא שורה עם סוג, ערכים וכיוון, ולכל חפץ גם מסכה של מקומו. |
| [`facts2_model.py`](facts2_model.py) | מודל העובדות 2. ההבדל מהראשון: כל עובדה מצביעה על המקום שלה (Ground), וההצבעה נלמדת מול המקום האמיתי של החפץ. |
| [`facts_data.py`](facts_data.py) | עובדות כמו שדו"ח מוסר אותן, מחושבות מתוך תוכנית. כל עובדה היא שורה: סוג, שני ערכים, כיוון. |
| [`facts_model.py`](facts_model.py) | מודל העובדות: הדיפוזיה של period_v1, ומקשר שמחבר כל עובדה לאזור בתוכנית בקשב צולב (רזולוציות 16 ו-8). |
| [`groups_data.py`](groups_data.py) | ארבע קבוצות של תקופה וסוג מבנה: בית רומי, בית ביזנטי, כנסייה ביזנטית, בית אסלאמי קדום. |
| [`house_stats.py`](house_stats.py) | מדדים זהים לבית אמיתי ולבית מחולל: מסכת קיר (ורצפה) ב-0.25 מ' -> חדרים, חצר, צדדים עם חדרים, צפיפות קיר. |
| [`lines.py`](lines.py) | F1 של קווי הקיר: כמה מאורך הקירות במקום הנכון. לא מתגמל עיבוי או מילוי, בניגוד ל-F1 של תאים, שבו "הכול קיר" מקבל 0.62. |
| [`mean_start.py`](mean_start.py) | שתי הרשתות יחד: הרשת הרגילה אומרת איפה קירות סבירים, והדיפוזיה מציירת מזה בניין אחד שלם. |
| [`multi_data.py`](multi_data.py) | נתונים רב-תקופתיים: 32x32 מ', 128x128, ערוצים קיר / בתוך הבית / חצר, ותווית תקופה. |
| [`period_data.py`](period_data.py) | נתוני ניסוי התקופה: אריחים של 32x32 מ' (128x128), מסכות, מחולל ביקורת, וסטי המבחן האמיתיים. |
| [`pompeii_osm.py`](pompeii_osm.py) | קירות אמיתיים מפומפיי (OpenStreetMap, רישיון ODbL) -> קווים במטרים, ותמונת בדיקה. |
| [`prior_data.py`](prior_data.py) | נתונים לפיילוט של מצפין-מפענח שלומד מבנה של פריסות (בלי שום חומר מהדו"חות האמיתיים). |
| [`prior_diverse.py`](prior_diverse.py) | מחולל של פריסות מגוונות שאינן שייכות לאף טיפוס. משמש לאימון התווית "לא ידוע" בלבד. |
| [`prior_eval.py`](prior_eval.py) | מדדים להשלמה, ושני baselines: בלי השלמה, ושליפת התוכנית הדומה ביותר מסט האימון. |
| [`prior_model.py`](prior_model.py) | מצפין-מפענח קטן (U-Net מאפס) שמשלים פריסה חלקית. |
| [`prior_types.py`](prior_types.py) | שלושה טיפוסי צעצוע, כתחליף סינתטי ל"תקופות", כדי לבדוק כפיית טיפוס לפני שיש תוכניות אמיתיות. |
| [`real_dig.py`](real_dig.py) | מבחן על חפירות אמיתיות, בלי תיוג: מסתירים חלק מהקירות שנמצאו ובודקים אם השיטה מנחשת אותם. קריטריונים: [dig_v3/criteria.md](../results/dig_v3/criteria.md), מבחן ב |
| [`speed.py`](speed.py) | על מעבד עם ליבות מהירות וליבות חסכוניות, Windows הריץ את לולאת האימון על החסכוניות, וכרטיס המסך עבד רק ב-44%. כאן התהליך עובר לליבות המהירות (91%). תהליכי העזר שמכינים אצוות עוברים לחסכוניות, כדי לא להתחרות בו. |
| [`squares.py`](squares.py) | ריבוע חפירה של 5 על 5 מטר על התוכנית: איפה מותר להציע אותו, ואיפה הוא ילמד הכי הרבה. הבדיקה: next_dig.py, [next_dig/criteria.md](../results/next_dig/criteria.md) |
| [`train_facts.py`](train_facts.py) | אימון והערכה של מודל העובדות. קריטריונים: [facts_v1/criteria.md](../results/facts_v1/criteria.md). נקטע וממשיך מהמצב השמור. |
| [`train_facts2.py`](train_facts2.py) | facts2: מודל שמקבל את מה שהדו"ח מתאר, ומצביע לכל עובדה על מקומה בתוכנית. קריטריונים: [facts_v2/criteria.md](../results/facts_v2/criteria.md). נקטע וממשיך. |
| [`train_facts3.py`](train_facts3.py) | facts_v3: אותו מודל כמו facts_v2, ממשיך ממנו, אבל לומד להשלים חפירות: תעלה, חור באמצע, ריבועים של 5 מ', ורעש של קריאת תוכנית (dig_masks.py). |
| [`train_groups.py`](train_groups.py) | groups_v1: מודל שלומד את הייחודיות של ארבע קבוצות (תקופה + סוג מבנה). קריטריונים: [groups_v1/criteria.md](../results/groups_v1/criteria.md) |
| [`train_multi.py`](train_multi.py) | מודל רב-תקופתי: אותה רשת ואותו זמן כמו period_v1, עם תווית תקופה. בלי הצהרה בטקסט התווית היא UNK. קריטריונים: [multi_v1/criteria.md](../results/multi_v1/criteria.md). שלבים: אימון (--train), הערכה מול period ו-generic (--eval). |
| [`train_multi2.py`](train_multi2.py) | multi_v2: multi_v1 ועוד בתים וכנסיות אמיתיים מצפון סוריה, ותווית שנייה לסוג המבנה. קריטריונים: [multi_v2/criteria.md](../results/multi_v2/criteria.md) |
| [`train_period.py`](train_period.py) | ניסוי התקופה: אותו מודל, אותן דקות, אותן מסכות. ההבדל היחיד הוא מחולל הבתים (period / generic). |
| [`train_periods.py`](train_periods.py) | ניסוי תווית "תקופה" על שלושה טיפוסי צעצוע (בלי שום חומר מהדו"חות האמיתיים). |
| [`train_prior.py`](train_prior.py) | אימון והערכה של PriorNet על פריסות סינתטיות בלבד (בלי שום חומר מהדו"חות האמיתיים). |
| [`wide.py`](wide.py) | הרצת מודל העובדות על רשת גדולה מ-32 מ'. הרשת עצמה לא תלויה בגודל, אבל המקום של כל עובדה מקודד כחלק מצלע הרשת. כאן המקום נמדד באותם מטרים כמו באימון, כך ש"5 מ' מהמרכז" מקבל אותו קידוד. ברשת של 128 תאים התוצאה זהה בדיוק. |

</div>

## אימון, ניסויים ומבחנים

<div dir="rtl">

| קובץ | |
|---|---|
| [`app_test.py`](app_test.py) | השלמה במצב של היישום: ידועים רק הקירות שנמצאו. לא ידוע מה נחפר ואיפה המבנה יושב. קריטריונים: [app_v4/criteria_2.md](../results/app_v4/criteria_2.md), criteria_3.md |
| [`app_view.py`](app_view.py) | מה שהיישום רואה באמת: הקירות שנמדדו על התוכנית. מה בדיוק נחפר, ואיפה המבנה יושב, לא ידוע. |
| [`butler_plans.py`](butler_plans.py) | תוכניות באטלר (Umm idj-Djimal, 1913, רשות הציבור) -> מסכות קירות במטרים. |
| [`butler_syria.py`](butler_syria.py) | Butler 1903 (צפון סוריה): תוכניות שלמות -> קירות ופנים במטרים. מקומי בלבד. |
| [`constantinople.py`](constantinople.py) | כנסיות קושטא -> תאים של 0.25 מ' (קיר, פנים). van Millingen 1912, Project Gutenberg 29077 (נחלת הכלל בארה"ב). |
| [`describe_dig.py`](describe_dig.py) | תיאור של המבחן הראשי אחרי הפסיקה, לא פסיקה חדשה: דיוק, כיסוי ורוחב הקיר המוצע בכל שיטה, והציון לפי סוג החפירה. -> results/dig_v3/describe.json |
| [`diagnose_ink.py`](diagnose_ink.py) | כמה קיר יש בנתונים וכמה המודל מצייר: בודק אם multi מצייר יותר מדי קירות, ואם זה בא מאחד המקורות. |
| [`diagnose_multi.py`](diagnose_multi.py) | למה multi_v1 נכשל: שינון או חוסר אימון? אותו מדד על דוגמאות מהאימון, על דוגמאות חדשות מאותו מקור, ועל מבנים אמיתיים. פער גדול בין אימון לחדש = שינון. ציון נמוך בשניהם = חוסר אימון. אבחון בלבד, לא קריטריון. פלט: results/multi_v1/diagnosis.json |
| [`eval_place.py`](eval_place.py) | מבחן משלים: אותן 150 חפירות, כשלא יודעים איפה המבנה יושב. קריטריונים: [dig_v3/criteria_place.md](../results/dig_v3/criteria_place.md) |
| [`facts_kinds.py`](facts_kinds.py) | איזה סוג עובדה תורם לשחזור? בדיקה על המודל המאומן של facts_v2, בלי אימון. תוכנית הבדיקה: [facts_kinds/criteria.md](../results/facts_kinds/criteria.md). נקטע וממשיך. |
| [`facts_probe.py`](facts_probe.py) | בדיקה מהירה לפני בניית מודל: האם עובדות מהסוג שטקסט מוסר (מספר חדרים, מידות חוץ, חצר) מכילות מידע שעוזר לשחזור? 16 דגימות לכל מסכה מהמודל הביזנטי, ובחירה של הדגימה שמתאימה ביותר לעובדות האמיתיות. בלי אימון. העובדות נלקחות מהתוכנית, ולכן זה גבול עליון לטקסט מושלם. |
| [`facts_sparse.py`](facts_sparse.py) | כמה המודל משתפר כשהעובדות דלות כמו בדו"חות אמיתיים? בלי אימון. תוכנית: [facts_sparse/criteria.md](../results/facts_sparse/criteria.md). נקטע וממשיך. |
| [`field_tune.py`](field_tune.py) | התאמה לחפירות אמיתיות: ממשיכים לאמן את הרשת הרגילה כמה דקות, חצי מכל אצווה על תוכניות מצוירות וחצי על תוכניות של חפירות אמיתיות, ובודקים רק על תוכניות שלא השתתפו. קריטריונים: [app_v4/criteria_4.md](../results/app_v4/criteria_4.md) |
| [`field_two.py`](field_two.py) | סבב שני של ההתאמה לחפירות אמיתיות. בסבב הראשון (field_tune.py) היא עזרה רק כשהשטח שנחפר ידוע, והרשת שכחה מבנים שלמים. קריטריונים: [app_v4/criteria_6.md](../results/app_v4/criteria_6.md) |
| [`groups_gate.py`](groups_gate.py) | מבחן סף לפני האימון: האם סימני ההיכר של המחולל קיימים במבנים אמיתיים? |
| [`jordan_cairo.py`](jordan_cairo.py) | ירדן (Brünnow-Domaszewski 1905) וקהיר (Briggs 1924) -> תאים של 0.25 מ' (קיר, פנים). מקומי בלבד. |
| [`mau_pompeii.py`](mau_pompeii.py) | בתים רומיים מפומפיי -> תאים של 0.25 מ' (קיר, פנים). Mau, Pompeii: Its Life and Art, 1899, נחלת הכלל. |
| [`next_dig.py`](next_dig.py) | איפה כדאי לחפור עוד: הריבוע שילמד הכי הרבה על שאר המבנה. קריטריונים: [next_dig/criteria.md](../results/next_dig/criteria.md) |
| [`no_facts.py`](no_facts.py) | כמה העובדות מהדו"ח תורמות בשני המבחנים על 50 המבנים. |
| [`options_test.py`](options_test.py) | שמונה ההצעות שהיישום מראה: האם הן מתארות את מה שלא ידוע, או שהן כמעט אותה הצעה. קריטריונים: [options/criteria.md](../results/options/criteria.md) |
| [`outline_test.py`](outline_test.py) | מה נותן הכלי שמקיף את השטח שנחפר ("השטח שנחפר" ביישום). קריטריונים: [app_v4/criteria_5.md](../results/app_v4/criteria_5.md) |
| [`period_catalog.py`](period_catalog.py) | איחוד קטלוגי התקופות + בדיקת עקביות + טבלת כיסוי. פלט: data/period_catalog/catalog.csv, coverage.md |
| [`period_gate.py`](period_gate.py) | שער התקופה: תווית תקופה ניתנת למודל רק אם התקופה הוצהרה בטקסט. בכל ספק: UNK. |
| [`period_signature.py`](period_signature.py) | האם יש בנתונים חתימה של תקופה, או רק חתימה של אתר ומקור? |
| [`period_verdict.py`](period_verdict.py) | הפסיקה של [period_v1/criteria.md](../results/period_v1/criteria.md), מתוך שני קובצי results.json. |
| [`real_gap.py`](real_gap.py) | פער בין תוכניות אמיתיות לפריסות סינתטיות. מדפיס סיכומים מצרפיים בלבד. הרצה מתיקיית הפרויקט. |
| [`samples.py`](samples.py) | 30 ממבני המבחן שמותר לפרסם, כדי לבדוק שיטה בלי להוריד דבר: 19 מאום אל-ג'ימאל (Butler 1913) ו-11 מפומפיי (OpenStreetMap). |
| [`second_seed.py`](second_seed.py) | האם המסקנות של המבחן הראשי נשארות כשמאמנים שוב את השלב האחרון של שתי הרשתות, בזרע אחר? |
| [`shivta_link.py`](shivta_link.py) | חיבור בתי שבטה: לוח צבעוני (55-81) <-> תוכנית כללית <-> טבלת הטקסט. |
| [`shivta_plan.py`](shivta_plan.py) | התוכנית הכללית של שבטה (Roehl 2010, Beilage) -> בתים נפרדים במטרים. |
| [`shivta_units.py`](shivta_units.py) | טבלת המבנים של שבטה הביזנטית, מתוך הטקסט של Röhl 2010 (עבודת דוקטור, אוניברסיטת קלן, גישה פתוחה). |
| [`syria_geometry.py`](syria_geometry.py) | סוריה הביזנטית -> תאים של 0.25 מ' (קיר, פנים). כנסיות ובתים מ-Butler 1903, סרג'ילה ודלוזה מ-Butler 1920. מקומי בלבד. |
| [`train_facts4.py`](train_facts4.py) | אימונים על מה שהיישום רואה באמת (app_view.py): קירות בלבד, בלי לדעת מה נחפר ואיפה המבנה יושב, ברשת של 40 מ'. קריטריונים: [app_v4/criteria_2.md](../results/app_v4/criteria_2.md), criteria_3.md. נקטע וממשיך. עותקים נשמרים בדרך לבחירה על מבני הפיתוח (app_test.py). |
| [`train_multi3.py`](train_multi3.py) | multi_v3: multi_v2 ועוד ירדן (רומית, אסלאמית קדומה) וקהיר (ממלוכית). קריטריונים: [multi_v3/criteria.md](../results/multi_v3/criteria.md) |
| [`train_text.py`](train_text.py) | אימון המשך לטקסט בלבד. קריטריונים: [text_v1/criteria.md](../results/text_v1/criteria.md). נקטע וממשיך. |
| [`type_card.py`](type_card.py) | כרטיס טיפוס: מגורים ביזנטיים. כל טווח נמדד ממקור; אין כאן ערך מהזיכרון. פלט: data/period_catalog/type_card_byz_house.json |
| [`why_real.py`](why_real.py) | ניתוח שגיאות: למה היתרון של הרשתות נעלם בחפירות אמיתיות. לתיאור בלבד, אחרי הפסיקה של real_dig.py. -> results/dig_v3/why_real.json |
| [`worn_view.py`](worn_view.py) | מה שהיישום רואה כשהתוכנית היא של חפירה אמיתית: קירות עבים, שבורים לחתיכות, לא לגמרי ישרים, ולפעמים גם קיר משלב אחר. |

</div>

# 08_reconstruction: מה כל קובץ עושה

נבנה מהשורה הראשונה של כל קובץ (`python tools/index_code.py`). איך הכול מתחבר: [README של השלב](../README.md).

## מה שהיישום טוען

<div dir="rtl">

| קובץ | |
|---|---|
| [`church.py`](church.py) | כנסייה: איפה בתוכנית האולם, האפסיס ושורות העמודים, ואיזה גג מונח מעליהם. הכול כלל ולא ממצא: בתוכנית רואים קירות, לא גג. |
| [`city.py`](city.py) | העיר שמסביב: כשהאתר עמד בתוך עיר, בתים וסמטאות במקום שדות ועצים. |
| [`compound.py`](compound.py) | מתחם: תוכנית חפירה שיש בה כמה מבנים. כל מבנה מושלם לבד, וכולם נכנסים לאותה סצנה. |
| [`describe.py`](describe.py) | מה משפט אחד מדו"ח אומר על חדר: תארים, מקום בבניין, מספר החדר, והיחס שלו לחדרים אחרים. בלי מודל שפה, רק לפי המילים. |
| [`detail.py`](detail.py) | חידוד אחרי הציור: דמויות, עדרים וגת מצוירים שוב, כל אחד בחלון קטן ומוגדל. |
| [`drawings.py`](drawings.py) | כמה ציורים בתמונה אחת. ליד התוכנית מצויר לפעמים חתך, חזית או פרט, והקווים שלהם נראים לאלגוריתם כמו קירות. |
| [`features.py`](features.py) | ממצאים שהדו"ח מזכיר -> עצמים בסצנה. המידות, הכיוון והמרחק נקראים מהציטוט עצמו; מה שלא נאמר נשאר ברירת מחדל ונרשם. |
| [`fidelity.py`](fidelity.py) | האם הציור שומר על קווי המבנה ועל הפתחים? קריטריונים: [fidelity/criteria.md](../results/fidelity/criteria.md), [openings/criteria.md](../results/openings/criteria.md). נקטע וממשיך. |
| [`figures.py`](figures.py) | אנשים ובעלי חיים חלקים, במקום הגושים שבסצנה. |
| [`from_plan.py`](from_plan.py) | תוכנית חפירה (תמונה) -> הקירות שנחפרו, במטרים ובמקומם. הכלים הם של שלב 07, והכול רץ על המחשב הזה. |
| [`from_report.py`](from_report.py) | השרשרת המלאה: דו"חות -> עובדות -> כמה תוכניות אפשריות -> סצנה עם מקורות -> ציור. |
| [`gate.py`](gate.py) | שער של עיר, קשת מונומנטלית ורחוב עמודים: מבנים ציבוריים שהכללים של בית לא מתאימים להם. |
| [`hebrew.py`](hebrew.py) | דו"ח בעברית -> אנגלית, משפט אחר משפט, במודל המקומי. כל שאר השלבים קוראים את התרגום. |
| [`loci.py`](loci.py) | המספרים שמחברים את הדו"ח לתוכנית. |
| [`match.py`](match.py) | איזה חדר בתוכנית הוא איזה חדר בטקסט: קשר ישיר בין צורה למילים. |
| [`mesh.py`](mesh.py) | סצנה -> מלבנים שהדפדפן מסובב בזמן אמת (app/viewer.js), בלי כרטיס מסך ובלי ספריות. |
| [`mosaic.py`](mosaic.py) | מבנה גדול מ-32 מטר, שהוא גודל הרשת שהמודל למד. בכל צעד של הדיפוזיה המודל רץ על ריבועים חופפים של 32 מ', והניבויים מתמצעים לרשת אחת. |
| [`open_file.py`](open_file.py) | קובץ של דו"ח (txt, docx, pdf) -> טקסט. מ-PDF גם תמונה קטנה של כל עמוד, ומ-Word התמונות שבו, כדי שהמשתמש יבחר משם את תוכנית החפירה. |
| [`paint.py`](paint.py) | ציור: רינדור + עומק -> Stable Diffusion 1.5 עם ControlNet-depth, במצב img2img. מותאם ל-6GB. |
| [`paint_period.py`](paint_period.py) | אותה תוכנית, תקופה לבחירה: רינדור בצבע האבן של הגיליון וציור לפי פרטי הבנייה והלבוש שלו. |
| [`paint_view.py`](paint_view.py) | ציור מבט ב-1536x1024. A: אריחים ישירות מהרינדור. B: ציור כללי ב-768x512 ואז חידוד באריחים, כדי שהסגנון יהיה אחיד. |
| [`paint_xl.py`](paint_xl.py) | ציור במודל גדול יותר: Stable Diffusion XL עם ControlNet-depth, מותאם ל-6GB. |
| [`period.py`](period.py) | בחירת גיליון תקופה. רק לפי מה שהטקסט מצהיר או מה שהמשתמש בחר; בלי הצהרה אין תקופה, ואין ברירת מחדל. |
| [`quarter.py`](quarter.py) | שכונה שלמה: שער המזרח של אום אל-ג'ימאל (examples/east_gate). הדגמה של אתר עם כמה מבנים, שלכל אחד מהם תיעוד בדרגה אחרת. |
| [`refine.py`](refine.py) | תיקון בסבבים: ההצעות הכי מתאימות לעובדות -> רעש חלקי -> יצירה מחדש עם אותן עובדות -> בחירה. |
| [`relate.py`](relate.py) | מה ליד מה: יחסים בין חללים מהטקסט -> סידור במטרים, בלי להניח שהבית הוא מלבן מלא. |
| [`render3d.py`](render3d.py) | רינדור סצנת עמודות על ה-GPU: צבע מואר, עומק, נורמלים, חומר ומקור. כל פיקסל הוא קרן שמתקדמת עד הפגיעה הראשונה. |
| [`report.py`](report.py) | דו"ח אחד או יותר -> עובדות מאומתות של מבנה אחד -> שורות למודל העובדות (facts_v2). |
| [`run_folder.py`](run_folder.py) | מריץ תיקייה שלמה של דו"חות ותוכניות דרך המערכת. כל זוג נהיה אתר ביישום, ולמסך יוצאות רק ספירות. |
| [`scene.py`](scene.py) | תוכנית (מסכות קיר ורצפה) -> סצנה תלת-ממדית. כל עמודה בקרקע היא עד K מקטעי גובה מלאים [lo, hi) עם חומר ומקור. |
| [`section.py`](section.py) | חתך: שרטוט של המבנה כשהוא חתוך לאורכו, כמו בדו"ח חפירה. מה שנחתך מקווקו, ומאחוריו רואים את החדרים. |
| [`sketch.py`](sketch.py) | קשר ישיר בין מילה לצורה: כל חצר וחדר שהדו"ח נותן להם מידות מונחים כמלבן בכיוון שנכתב, והמודל משלים סביבם את שאר הקירות. |
| [`straight.py`](straight.py) | יישור ההצעות של המודל: קיר מטושטש של תאים הופך לקטע ישר בעובי אחיד. הקירות שנמצאו לא משתנים בכלל, והם העוגן: קיר שממשיך קיר שנמצא יושב על אותו קו ומקבל אותו עובי. |
| [`sure.py`](sure.py) | כמה סביר שקיר מוצע היה שם באמת. היישום מראה מספר אחד: באיזה אחוז מהמקרים היה קיר אמיתי, עד חצי מטר מהמקום. |
| [`terrain.py`](terrain.py) | פני השטח סביב האתר: המיקום לפי נקודת הציון שבדו"ח, והגבהים ממפת Copernicus DEM (30 מ') ששמורה במחשב. |
| [`town.py`](town.py) | כל היישוב: מבני שבטה במקומם בתוכנית הכללית של Röhl, שלוש הכנסיות, הבריכות והסביבה. נשמר במטמון. |
| [`turn.py`](turn.py) | המבנה עומד לאורך הצירים של הסצנה. |
| [`writing.py`](writing.py) | כתב שהצייר ממציא. Stable Diffusion למד גם מתמונות של מאגרי תמונות, ולכן לפעמים הוא כותב על קיר מוצל או על חצר את סימן המים שלהם, או אותיות בלי מובן. |
| [`app/export.py`](../app/export.py) | דו"ח שחזור בקובץ אחד: הציור, מה נחפר ומה הוצע, העובדות עם הציטוטים, והמקורות של המראה. |
| [`app/labels.py`](../app/labels.py) | השמות בעברית של העובדות, התקופות והדרגות. מקור אחד לדף של היישום ולדו"ח שמורידים. |
| [`app/server.py`](../app/server.py) | אפליקציה מקומית: דו"חות -> עובדות -> תלת-ממד -> ציור. מאזינה רק ל-127.0.0.1, ושום טקסט לא יוצא מהמחשב. |

</div>

## אימון, ניסויים ומבחנים

<div dir="rtl">

| קובץ | |
|---|---|
| [`along_test.py`](along_test.py) | מספרים שכתובים לאורך קיר, ברבע סיבוב: [loci/criteria_along.md](../results/loci/criteria_along.md) ו-criteria_along_2.md. דורש את מודל השפה המקומי. |
| [`apart_test.py`](apart_test.py) | מה לא מסכים בין הדו"ח לתוכנית: [loci/criteria_apart.md](../results/loci/criteria_apart.md), ובסבב השני [loci/criteria_apart_2.md](../results/loci/criteria_apart_2.md). |
| [`big_test.py`](big_test.py) | מבנים אמיתיים שגדולים מהרשת של המודל (יותר מ-29.5 מ' ועד 60 מ'). הקריטריונים נרשמו מראש: [big/criteria.md](../results/big/criteria.md) |
| [`clean_test.py`](clean_test.py) | מה הדיפוזיה מוסיפה אחרי אותו ניקוי שהיישום עושה לכל הצעה (straight.py). קריטריונים: [straight/criteria_2.md](../results/straight/criteria_2.md) |
| [`closeness.py`](closeness.py) | כמה התוכנית קרובה לבית האמיתי: F1 של קירות (סובלנות 0.5 מ') אחרי יישור זווית והזזה. בסיס: אותו חישוב מול בית אמיתי אחר. |
| [`complete.py`](complete.py) | חפירה חלקית -> השלמה של המודל -> תלת-ממד. האמת ידועה, כי הבית של שבטה מוסתר בכוונה. |
| [`compound_test.py`](compound_test.py) | בדיקת אתרים עם כמה מבנים, על מבני הפיתוח האמיתיים. הקריטריונים: [compound/criteria.md](../results/compound/criteria.md). |
| [`diagnose_text.py`](diagnose_text.py) | אילו עובדות המודל מפספס, על 12 בתי הכיול בלבד (לא על הבתים השמורים). |
| [`draw_plan.py`](draw_plan.py) | ציור מלאכותי של תוכנית חפירה מתוך בית שהאמת שלו ידועה: אבן אחר אבן, סרגל, חץ צפון, תוויות, גבהים וגבול חפירה. |
| [`drawings_fit.py`](drawings_fit.py) | מאמן את השכבה של הדעה השנייה (drawings.judge): האם ציור אחד הוא תוכנית. CLIP עצמו לא משתנה. |
| [`drawings_test.py`](drawings_test.py) | האם המערכת מפרידה בין התוכנית לבין חתכים, חזיתות ופרטים שמצוירים לידה. הקריטריונים: [drawings/criteria.md](../results/drawings/criteria.md), ולסיבוב השני criteria_2.md. |
| [`eval_text_model.py`](eval_text_model.py) | המודל שאומן לטקסט מול facts_v2, 16 בתי שבטה. קריטריונים: [06_layout_prior/results/text_v1/criteria.md](../../06_layout_prior/results/text_v1/criteria.md). |
| [`fidelity2.py`](fidelity2.py) | נאמנות הציור באריחים. קריטריונים: [fidelity/criteria_2.md](../results/fidelity/criteria_2.md). |
| [`field_sure.py`](field_sure.py) | שני ניסיונות לתקן את האחוז שליד קיר מוצע בתוכניות של חפירות אמיתיות, שבהן הוא גבוה מדי. |
| [`fig_church.py`](fig_church.py) | כנסייה אחת, שלוש תמונות: מה שהמערכת קיבלה, השחזור שבאטלר צייר ב-1913, והשחזור שהמערכת בנתה, מאותו כיוון. |
| [`fig_eval.py`](fig_eval.py) | האם גלאי חיצוני רואה אדם או כבשה במקום שבו הסצנה שמה אותם. קריטריונים: [figures/criteria.md](../results/figures/criteria.md) (סבב 1) ו-criteria_2.md (סבב 2). |
| [`hebrew_test.py`](hebrew_test.py) | האם התרגום מעברית שומר על העובדות: אותה פסקה בעברית ובאנגלית, ואותן עובדות צריכות לצאת משתיהן. קריטריונים: [hebrew/criteria.md](../results/hebrew/criteria.md) |
| [`info_curve.py`](info_curve.py) | קרבה לבית האמיתי לפי כמות המידע בטקסט. קריטריונים: [info_curve/criteria.md](../results/info_curve/criteria.md). נקטע וממשיך. |
| [`join_test.py`](join_test.py) | סגירת פתחים בקירות מוצעים (straight.joined): כמה חדרים נכונים היא מוסיפה, ומה קורה למקום הקירות. קריטריונים: [straight/criteria.md](../results/straight/criteria.md). |
| [`loci_test.py`](loci_test.py) | כמה מהחיבורים בין מספר בדו"ח למספר על התוכנית נכונים. הקריטריונים: [loci/criteria.md](../results/loci/criteria.md). |
| [`long_test.py`](long_test.py) | האם עובדות בדו"ח ארוך נמצאות גם כשהן באמצע ובסוף. הקריטריונים: [long/criteria.md](../results/long/criteria.md). |
| [`near_test.py`](near_test.py) | האם מספרים שהדו"ח מזכיר באותו משפט גם קרובים זה לזה על התוכנית. הקריטריונים: [loci/criteria_near.md](../results/loci/criteria_near.md). |
| [`offset_test.py`](offset_test.py) | כמה מההשלמה נשענת על כך שהבית תמיד במרכז הרשת? הסבר: [position/notes.md](../results/position/notes.md). |
| [`openings_test.py`](openings_test.py) | האם הפתחים נשארים בציור, והאם התיקון לא מכער אותו. קריטריונים: [openings/criteria.md](../results/openings/criteria.md). כל שלב נקטע וממשיך. |
| [`paint_report.py`](paint_report.py) | ציור סצנה שנבנתה מדו"ח. כל אריח מתואר לפי מה שיש בו בסצנה; הבנייה והלבוש מגיליון התקופה, ונשמרים עם המקורות. |
| [`painters.py`](painters.py) | איזה מודל מצייר טוב יותר, וכמה חופש לתת לו. קריטריונים: [painters/criteria.md](../results/painters/criteria.md). כל שלב נקטע וממשיך. |
| [`place_test.py`](place_test.py) | איך מניחים חפירה ברשת של המודל, ומה מספרים לו שכבר נחפר. על מבני הפיתוח האמיתיים, בלי עובדות. התוצאה בוחרת את הכללים של היישום. |
| [`plan_dev.py`](plan_dev.py) | בחירת ההגדרה של "ידוע שאין קיר" בתוכנית חפירה, על בתי שבטה שאינם במבחן (20 בתים). קירות גלויים אמיתיים, בלי ציור ובלי קריאה. |
| [`plan_input.py`](plan_input.py) | המבחן של [plan_input/criteria.md](../results/plan_input/criteria.md): ציור של חפירה חלקית -> קירות -> השלמה, מול טקסט בלבד. |
| [`plan_input2.py`](plan_input2.py) | סבב 2 של plan_input: כל 50 מבני המבחן, חפירות חדשות, הקוד של היישום. קריטריונים: [plan_input/criteria_2.md](../results/plan_input/criteria_2.md) |
| [`plan_pick.py`](plan_pick.py) | איזו הצעה להציג? כללי בחירה בין 32 דגימות, על 20 בתי שבטה של הפיתוח (לא בתי המבחן), שתי חפירות לכל בית. נקטע וממשיך. |
| [`read2_test.py`](read2_test.py) | הקריאה השנייה של המספרים שעל התוכנית, מול הראשונה: [loci/criteria_read_2.md](../results/loci/criteria_read_2.md). |
| [`read_scans.py`](read_scans.py) | קריאת קירות מ-20 תוכניות סרוקות של Butler (1913), מול ההמרה שנבדקה ביד בשלב 06. קריטריונים: [read_scans/criteria.md](../results/read_scans/criteria.md) |
| [`real_text.py`](real_text.py) | תיאור אמיתי -> תוכנית -> השוואה לשרטוט של אותו ארכאולוג. קריטריונים: [real_text/criteria.md](../results/real_text/criteria.md). |
| [`reviews.py`](reviews.py) | מה ענו מי שבדקו שחזורים ביישום: כמה אתרים נבדקו, ומה התשובות לכל שאלה. |
| [`ring_test.py`](ring_test.py) | בית שידוע רק קו המתאר שלו: איזו רשת מציעה חדרים כמו בבתים אמיתיים? ברובע (quarter.py) יש שישה מבנים כאלה. כאן אותה פעולה על מבני הפיתוח, שהתוכנית שלהם ידועה. זו בחירה, לא מבחן. |
| [`sheet_sources.py`](sheet_sources.py) | כל הטענות של גיליונות התקופה והמקור של כל אחת, בקובץ אחד שקוראים אנשים. נבנה מהגיליונות עצמם -> periods/README.md |
| [`text_to_plan.py`](text_to_plan.py) | האם הבית שנבנה מהטקסט מתאים לטקסט. קריטריונים: [text_to_plan/criteria.md](../results/text_to_plan/criteria.md). |
| [`text_to_plan2.py`](text_to_plan2.py) | סיבוב שני: הגברת העובדות בזמן היצירה. קריטריונים: [text_to_plan/criteria_2.md](../results/text_to_plan/criteria_2.md). |
| [`text_to_plan3.py`](text_to_plan3.py) | סיבוב שלישי: תיקון בסבבים. קריטריונים: [text_to_plan/criteria_3.md](../results/text_to_plan/criteria_3.md). |
| [`text_to_plan4.py`](text_to_plan4.py) | סיבוב רביעי: ציון שכולל את כיוון החצר. קריטריונים: [text_to_plan/criteria_4.md](../results/text_to_plan/criteria_4.md). |
| [`text_to_plan5.py`](text_to_plan5.py) | סיבוב חמישי: קריטריונים ב-[text_to_plan/criteria_5.md](../results/text_to_plan/criteria_5.md). |
| [`text_to_plan6.py`](text_to_plan6.py) | סיבוב שישי: מבנים שלא נבדקו. קריטריונים: [text_to_plan/criteria_6.md](../results/text_to_plan/criteria_6.md). |
| [`try_house.py`](try_house.py) | הבית הראשון שנבנה בתלת-ממד: בית משבטה מארבעה כיוונים, עם עומק ועם מקור של כל חלק. לבדיקה בעין. |
| [`try_sketch.py`](try_sketch.py) | פיתוח על בתי שבטה שאינם במבחן. |
| [`views.py`](views.py) | מבטים קבועים על היישוב כולו (town.py): צבע, עומק ומקור של כל חלק. לבדיקה בעין. |
| [`words_test.py`](words_test.py) | האם המערכת יודעת איזה חדר בתוכנית הוא החדר שהטקסט מתאר? קריטריונים: [match/criteria.md](../results/match/criteria.md) |
| [`writing_fit.py`](writing_fit.py) | השכבה שמזהה כתב בציורים (writing.py). לוקחת קטעים מציורים שלנו, מדביקה על חצי מהם מילה דהויה, ולומדת להבדיל. שום כתב שהצייר המציא באמת לא נכנס לאימון: הוא נשמר לבדיקה. |

</div>

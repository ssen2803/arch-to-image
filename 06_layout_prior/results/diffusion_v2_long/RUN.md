# הוראות לריצה הלילית

הקריטריונים לריצה נמצאים ב-[criteria.md](criteria.md).

## לפני ההפעלה (צ'ק ליסט)

<div dir="rtl">

| מה | איך בודקים |
|---|---|
| המחשב מחובר לחשמל | `Win32_Battery`: הערך BatteryStatus=2 אומר שהוא על חשמל |
| כרטיס המסך פנוי | `nvidia-smi`: אין תהליך python שתופס אותו |
| אין הפעלה מחדש ממתינה של Windows Update | המפתח `RebootRequired` לא קיים |
| הבדיקות עוברות | `pytest 06_layout_prior/tests`: 48 מתוך 48 |
| יש מקום בדיסק | נדרש פחות מ-1GB, והמשקולות נשמרות ב-`runs/` |

</div>

מה שהמשתמש צריך לדאוג לו:
- המכסה נשאר פתוח.
- אפליקציית Claude נשארת פתוחה. התהליך רץ מתוכה, ואם האפליקציה נסגרת הוא עלול להיסגר איתה.
- המחשב מונח על משטח קשה.

את השינה האוטומטית התהליך מונע בעצמו, כל עוד הוא רץ. הוא לא משנה שום הגדרה של המערכת.

## ההפעלה

```powershell
$root = (git rev-parse --show-toplevel)
$out = "$root\06_layout_prior\results\diffusion_v2_long"
$p = Start-Process -FilePath "$root\.venv\Scripts\python.exe" -ArgumentList @('-X','utf8','06_layout_prior/src/diffusion_v2.py','--minutes','420','--cw-rare-only','--eval-at','75,150,225,300,375','--out','06_layout_prior/results/diffusion_v2_long','--ckpt','06_layout_prior/runs/diffusion_v2_long_ema.pt','--resume') -WorkingDirectory $root -RedirectStandardOutput "$out\run_stdout.log" -RedirectStandardError "$out\run_stderr.log" -WindowStyle Hidden -PassThru
$p.Id | Set-Content "$out\pid.txt"
```

הדגל `--resume` מופיע כבר בהפעלה הראשונה:
- כשאין קובץ מצב, הריצה מתחילה מאפס.
- אם הריצה נעצרה באמצע, הרצה של אותה פקודה ממשיכה מהשמירה האחרונה. היא מאבדת לכל היותר 5,000 צעדים, כ-25 דקות.

אחרי כשלוש דקות בודקים ש-`train.log` מציג את מאגר המסכות ואת 1,000 הצעדים הראשונים.

## זמנים

<div dir="rtl">

| שלב | זמן |
|---|---|
| הכנת נתונים | 2 דקות |
| אימון | 420 דקות |
| שש נקודות אימות | כ-31 דקות. כל נקודה לקחה 5.2 דקות במדידה (`val_ref.json`) |
| בדיקה סופית על סט הבדיקה | כ-45 דקות |

</div>

**בסך הכול:** כ-8.3 שעות משעת ההפעלה. הפעלה ב-22:30 מסתיימת בערך ב-06:50.

## בבוקר

1. **הריצה הסתיימה?**
   - כן, אם `results.json` קיים ו-`train.log` מסתיים ב"נשמר".
   - אם לא, בודקים ב-`run_stderr.log` מה קרה, ומפעילים שוב את אותה פקודה.
2. **עקומת האימות:** הקובץ `val_curve.json`, נקודה לכל 75 דקות של אימון.
3. **בדיקת שחזור:** נקודת 150 הדקות מול `results/diffusion_v2_rareonly/val_ref.json`.
4. **הקריטריונים:** L1 עד L3 והפסיקה, ואחריהם C1 עד C5 על סט הבדיקה. כולם בסוף `train.log`.
5. **סיכום:** נכתב ב-`summary.md`, וממשיכים לפי "מה עושים בבוקר" ב-criteria.md.

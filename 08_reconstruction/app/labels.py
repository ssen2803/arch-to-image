"""השמות בעברית של העובדות, התקופות והדרגות. מקור אחד לדף של היישום ולדו"ח שמורידים."""

import re
from period import ORDER, STONE

KIND = dict(
    size="מידות המבנה",
    rooms="מספר חדרים",
    court="חצר",
    room="חדר",
    columns="עמודים",
    apse="אפסיס",
    wall_width="עובי קיר",
    feature="מתקן",
    period="תקופה",
    material="חומר הקירות",
    use="סוג המבנה",
    roof="הגג",
    dome="כיפה",
    cover="כיסוי הגג",
    paving="ריצוף",
    eye="פתח בראש הגג",
    height="גובה",
    setting="הסביבה",
)
FEAT = dict(
    stairs="מדרגות",
    cistern="בור מים",
    winepress="גת",
    oil_press="בית בד",
    oven="תנור",
    stable="אורווה",
    upper_story="קומה עליונה",
    roof_tiles="רעפים",
    mosaic="פסיפס",
    pool="בריכה",
    tower="מגדל",
    square="כיכר מרוצפת",
)
USE = dict(
    church="כנסייה",
    synagogue="בית כנסת",
    monastery="מנזר",
    mosque="מסגד",
    fort="מצודה",
    bath="בית מרחץ",
    villa="וילה",
    farm="בית חווה",
    house="בית מגורים",
    gate="שער",
    street="רחוב",
)
HALL = dict(church="אולם הכנסייה", synagogue="אולם בית הכנסת")
ROOF = dict(gable="דו-שיפועי", flat="שטוח", vault="של קמרונות אבן, שטוח מלמעלה")
PART = dict(arch="קשת", tower="מגדל", gate="השער")  # למה שייך גובה שכתוב בדו"ח
LOC = dict(
    N="צפון",
    S="דרום",
    E="מזרח",
    W="מערב",
    NE="צפון-מזרח",
    NW="צפון-מערב",
    SE="דרום-מזרח",
    SW="דרום-מערב",
    center="מרכז",
)
PER = {
    "byzantine": "ביזנטית",
    "early roman": "רומית קדומה",
    "late roman": "רומית מאוחרת",
    "iron age": "תקופת הברזל",
    "early islamic": "מוסלמית קדומה",
    "mamluk": "ממלוכית",
    "crusader": "צלבנית",
    "hellenistic": "הלניסטית",
    "ottoman": "עות'מאנית",
}
AGE = PER | {
    "crusaders": "צלבנית",
    "frankish": "פרנקית",
    "aelia capitolina": "איליה קפיטולינה",
    "iron age": "הברזל",
    "roman": "רומית",
    "early byzantine": "ביזנטית קדומה",
    "late byzantine": "ביזנטית מאוחרת",
    "hasmonean": "חשמונאית",
    "ptolemaic": "תלמיית",
    "seleucid": "סלאוקית",
    "persian": "פרסית",
    "nabataean": "נבטית",
    "nabatean": "נבטית",
    "umayyad": "אומיית",
    "abbasid": "עבאסית",
    "fatimid": "פאטמית",
    "ayyubid": "איובית",
    "late ottoman": "עות'מאנית מאוחרת",
    "early ottoman": "עות'מאנית קדומה",
    "turkish": "טורקית",
    "late roman-byzantine": "רומית מאוחרת עד ביזנטית",
    "iron age i": "הברזל 1",
    "iron age ii": "הברזל 2",
    "bronze age": "הברונזה",
    "early bronze age": "הברונזה הקדומה",
    "middle bronze age": "הברונזה התיכונה",
    "late bronze age": "הברונזה המאוחרת",
    "chalcolithic": "כלקוליתית",
    "neolithic": "נאוליתית",
}
PARTS = dict(early="תחילת ", mid="אמצע ", late="סוף ")


def age(n):
    """שם של תקופה או של מאה בעברית, או שניהם יחד ("Roman period, in the second century CE"). שם שלא מוכר נשאר
    כמו שהוא כתוב בדו"ח."""
    q = [one_age(p) for p in re.split(r"\s*[,;(]\s*", n.strip().rstrip(")")) if p]
    return ", ".join(q) if q and all(q) else n


def one_age(n):
    m = re.fullmatch(
        r"(?:(?:in|from|during) )?(?:the )?(?:(early|mid|late)[ -])?(\w+)[ -]centur(?:y|ies)(?: (ce|ad|bce|bc))?",
        n.lower().strip(),
    )
    k = m and (
        ORDER.index(m[2]) + 1
        if m[2] in ORDER
        else int(re.match(r"\d+", m[2])[0])
        if re.fullmatch(r"\d+(?:st|nd|rd|th)", m[2])
        else 0
    )
    if k:
        return f"{PARTS.get(m[1], '')}המאה ה-{k}{' לפני הספירה' if m[3] in ('bce', 'bc') else ''}"
    return AGE.get(re.sub(r"^(?:in |from |during )?(?:the )?", "", n.lower().strip()).removesuffix(" period").strip())


REG = dict(
    negev_highlands="הר הנגב",
    galilee="הגליל",
    transjordan="עבר הירדן",
    southern_hauran="דרום החורן",
    judean_foothills="שפלת יהודה והשומרון",
    judah="יהודה",
    judean_hills="הרי יהודה",
    jerusalem="ירושלים",
)
GRADE = dict(documented="מתועד", regional="מאתר אחר מהתקופה", assumed="השערה")
VIEW = dict(house="המבנה מקרוב", front="מול הכניסה, בגובה העיניים", court="החצר מלמעלה", land="האתר בתוך הנוף")
# מה שואלים את מי שבודק את השחזור ביישום, לפי סדר העבודה של המערכת. התשובות נשמרות ב-review.json של האתר
ASKED = dict(
    scale="קנה המידה והצפון",
    walls="הקירות שנמצאו בתוכנית",
    links='המקום שאליו חובר כל משפט מהדו"ח',
    what="סוג המבנה והתקופה",
    plan="הקירות שהמערכת הציעה",
    look="הגובה, הגג, הדלתות והחלונות",
    paint="הציור: האבן, הצמחים, בעלי החיים והלבוש",
)
ANSWER = dict(yes="מתאים", part="מתאים בחלקו", no="לא מתאים", unknown="אי אפשר לדעת")
ROLE = dict(
    dug="חופר או חופרת של האתר",
    arch="ארכאולוג או ארכאולוגית שלא חפרו כאן",
    other="לא מתחום הארכאולוגיה",
)
SIZE = dict(small="קטן", large="גדול", narrow="צר וארוך")


def number(v):
    return f"{float(v):g}"


def fact(f):
    """עובדה אחת במילים, כמו שהיא מוצגת למשתמש."""
    v, k = f.get("v") or [], f["kind"]
    s = (
        " × ".join(map(number, v)) + " מ'"
        if len(v) == 2
        else number(v[0]) + (" מ'" if k in ("wall_width", "apse") else "")
        if v
        else ""
    )
    if k == "height":
        return f"גובה · {PART[f['name']]}{' ברוחב ' + number(v[0]) + ' מ' + chr(39) if len(v) == 2 else ''} · {number(v[-1])} מ'"
    if k == "court" and f.get("outside"):
        return "חצר מחוץ למבנה · " + LOC[f["outside"]]
    many = k == "room" and f.get("n", 1) > 1
    word = SIZE.get(f.get("word"), "") + " (מידות משוערות)" if k == "room" and not v and f.get("word") in SIZE else ""
    head = f"{f['n']} חדרים" if many else KIND.get(k, k)
    name = (
        FEAT.get(f.get("name"), f.get("name", ""))
        if k == "feature"
        else age(f.get("name", ""))
        if k == "period"
        else STONE[f["name"]][2]
        if k == "material"
        else USE.get(f.get("name"), "")
        if k == "use"
        else ROOF.get(f.get("name"), "")
        if k == "roof"
        else "בתוך עיר"
        if k == "setting"
        else "עופרת"
        if k == "cover"
        else "לוחות אבן"
        if k == "paving"
        else word
    )
    return " · ".join(x for x in (head, name, s, LOC.get(f.get("loc"), "")) if x)


def sheet(s):
    return f"{PER.get(s['period'], s['period'])}, לפי {REG.get(s['region'], s['region'])}"


def why(t, S):
    """לפי מה נבחרה התקופה (period.choose), עם שמות בעברית במקום השמות הפנימיים של הגיליונות, האזורים והתקופות."""
    a, _, b = t.rpartition(": ")
    t = a + ": " + " / ".join(sheet(S[k]) if k in S else age(k) for k in b.split(", ")) if a else t
    return re.sub(r"\b(?:" + "|".join(REG) + r")\b", lambda m: REG[m[0]], t)


def painting(key, S, made=None):
    """שם של ציור לפי שם הקובץ שלו: תקופה, אזור ומבט. made: מה שנמדד עליו, כמה מקווי המבנה וכמה מהפתחים נשמרו
    בו (fidelity), האם נשאר בו כתב שהצייר המציא (writing), ובכמה המצלמה עלתה (from_report.stand)."""
    made = made or {}
    kept, n = made.get("kept"), made.get("openings")
    say = " ו-".join(
        x
        for x in (
            f"{round(100 * kept)}% מקווי המבנה" if kept is not None else "",
            f"{made['there']} מ-{n} הפתחים" if n else "",
        )
        if x
    )
    view = next((v for v in VIEW if key.endswith("_" + v)), None)
    k = key[: -len(view) - 1] if view else key
    return (
        (("" if sheet(S[k]).startswith("תקופ") else "תקופה ") + sheet(S[k]) if k in S else "עתיק כללי, בלי תקופה")
        + (
            " · "
            + (
                "לאורך הרחוב, בגובה העיניים"
                if made.get("along")
                else VIEW[view]
                if not made.get("raised")
                else f"מול הכניסה, ממקום גבוה: המדרון הסתיר את המבנה, ולכן המצלמה עלתה {made['raised']} מ'"
            )
            if view
            else " · כל האתר"
        )
        + (f" · גרסה {made['seed']}" if made.get("seed", 1) > 1 else "")
        + (f" · נשמרו בו {say}" if say else "")
        + (" · ייתכן שהצייר הוסיף בו כתב שלא קיים. אפשר לנסות גרסה אחרת" if (made.get("written") or [0, 0])[1] else "")
    )


ILLUSTRATION = "הסידור מקיים את מה שכתוב, אבל במבחן על 11 בתים אמיתיים סידור לפי טקסט בלבד לא היה קרוב יותר לבית הנכון מאשר לבתים אחרים. בלי תוכנית חפירה או מידות זו המחשה בלבד."
TILES = 'המודל למד מבנים של עד 30 מטר. מבנה גדול יותר הושלם בחלקים חופפים, בלי המידות והחדרים שכתובים בדו"ח. במבחן על 17 מבנים כאלה ההשלמה הייתה טובה מכלל פשוט (0.36 לעומת 0.18), אבל גם קיר שכמעט כל ההצעות הסכימו עליו היה שם רק ב-58% מהמקומות. לכן לא כתוב ליד הקירות כמה הם סבירים.'
# התקופות שיש להן מחולל תוכניות (06_layout_prior/src/groups_data.py). אחרות: רק המראה מתאים
LEARNED = ("early roman", "late roman", "byzantine", "early islamic")
RULED = "בלי הרשתות: רק הקירות שנמצאו, מוארכים בקו ישר. קיר שנקטע ממשיך עד 4.5 מטר, ושני קירות שפונים זה לזה מתחברים. בחפירות אמיתיות (12 תוכניות) הכלל הפשוט הזה היה טוב לפחות כמו הרשתות, ולכן כדאי להשוות."


def notes(c):
    """מה חשוב לדעת על המבנה שנבנה. c: check.json, ועליו built.json."""
    if not c:
        return []
    o = [ILLUSTRATION] if c["how"] == "relate" or c["how"] == "sketch" and c.get("sized") is False else []
    if c["how"] == "plan" and c.get("whole"):
        o.append(
            f'קירות בתוכנית: {number(c["dug_m2"])} מ"ר. לפי הבחירה שלך רואים בה את המבנה כולו, ולכן לא נוסף אף קיר. '
            + (
                ""
                if c.get("gate") or c.get("street")
                else (
                    'נשאר פתוח לשמיים רק חלל שהדו"ח מתאר כחצר, או חלל רחב מאוד בלי עמודים.' if c.get("courts") else ""
                )
                if c.get("hall")
                else "המערכת הציעה רק איזה חלל היה חצר פתוחה."
                if c.get("courts")
                else ""
                if c.get("yard")
                else "לפי המודל אין בה חצר פנימית."
            )
        )
    elif c["how"] == "plan":
        o.append(
            f'קירות שנחפרו: {number(c["dug_m2"])} מ"ר. קירות שהמערכת הוסיפה: {number(c["added_m2"])} מ"ר.'
            if c.get("completed")
            else f"התוכנית גדולה מ-{c.get('limit', 30)} מטר, ולכן לא הושלמה: מוצג רק מה שנחפר."
        )
    if c.get("tiles"):
        o.append(TILES)
    if c.get("yard"):
        o.append('לפי הדו"ח החצר נמצאת מחוץ למבנה, ולכן לא נפתחה חצר בתוכו.')
    if c.get("buildings", 1) > 1 or c.get("lone"):
        o.append(
            f"מבנים בתוכנית: {c['buildings']}. {'כל אחד נבנה' if c.get('whole') else 'כל אחד הושלם'} לבד, בלי העובדות מהטקסט, כי אי אפשר לדעת לאיזה מבנה כל אחת שייכת. מתקנים שהטקסט מזכיר נבנו במבנה שהשטח הסגור שלו הגדול ביותר, והוא גם זה שמצויר במבט מקרוב."
            + (f" מבנים שגדולים מ-{c.get('limit', 30)} מטר ולא הושלמו: {c['left']}." if c.get("left") else "")
            + (f" שברי קיר שלא שייכים לאף מבנה: {c['lone']}. הם מוצגים כפי שנחפרו." if c.get("lone") else "")
        )
    if c.get("use") in HALL:
        if c.get("hall"):
            o.append(
                f"{HALL[c['use']]} נבנה גבוה מהחדרים שלידו, עם גג {ROOF[c['hall']]}. "
                + (
                    'סוג הגג כתוב בדו"ח. הגובה הוא כלל.'
                    if c.get("hall_from") == "text"
                    else "בתוכנית לא רואים גג. הסוג והגובה הם כלל, לפי כנסיות שנמדדו באתרים אחרים."
                )
            )
        else:
            o.append("לא נמצא בתוכנית אולם מתאים, ולכן המבנה קורה בגג שטוח כמו בית.")
    if c.get("dome"):
        o.append('הכיפה כתובה בדו"ח. הגודל, המקום והגובה שלה הם כלל.')
    if c.get("lead"):
        o.append('הגג המשופע מכוסה בעופרת, כי כך כתוב בדו"ח.')
    if c.get("paved"):
        o.append('הריצוף באבן כתוב בדו"ח. הגודל והסידור של הלוחות הם כלל.')
    if c.get("round"):
        o.append(
            "החלק העגול זוהה לפי מעגל העמודים שבתוכנית. הגג החרוטי שלו, הגובה והחלונות הם כלל."
            + (' הפתח העגול בראש הגג כתוב בדו"ח, והגודל שלו הוא כלל.' if c.get("eye") else "")
        )
    if c.get("gate"):
        g = c["gate"]
        n, said = len(g["lanes"]), sum(v["text"] for v in g["lanes"])
        o.append(
            f"השער נבנה כגוש אבן אחד, עם {'מעבר מקומר אחד' if n == 1 else f'{n} מעברים מקומרים'}{' ומגדלים בצדדים' if g['tower'] else ''}. "
            + (
                'גובה הקשתות כתוב בדו"ח. '
                if said == n
                else f'הגובה כתוב בדו"ח רק ל-{said} מהקשתות, והשאר לפי כלל. '
                if said
                else "גובה הקשתות הוא כלל. "
            )
            + (
                (
                    'גובה המגדלים הוא הגובה שכתוב בדו"ח. אם זה הגובה ששרד, הם היו גבוהים יותר.'
                    if g["tower_text"]
                    else "גובה המגדלים הוא כלל."
                )
                if g["tower"]
                else "מה שמעל הקשתות הוא כלל."
            )
        )
    elif c.get("use") == "gate":
        o.append("בתוכנית לא נמצא מעבר שפתוח משני הצדדים, ולכן המבנה נבנה בכללים של בית.")
    if c.get("street"):
        o.append(
            "המעברים שבין העמודים לחנויות קורו בגג שטוח, והרחוב ממשיך עד קצה התמונה. הגובה וההמשך של הרחוב הם כלל."
        )
    elif c.get("use") == "street":
        o.append("בתוכנית לא נמצאה שורה של עמודים שמאחוריה קיר, ולכן הרחוב נבנה בכללים של בית.")
    if c.get("city"):
        o.append(
            "הבתים והסמטאות מסביב הם אווירה מומצאת, כי אין במערכת תוכנית של העיר. רק חומר הקירות וסוג הגג שלהם באים מהתקופה."
        )
    if c.get("ruled"):
        o.append(
            "לפי הבחירה שלך המבנה נבנה בלי הרשתות: רק הקירות שנמצאו, מוארכים בקו ישר. האחוזים נבדקו על ההצעות של הרשתות, ולכן אין כאן אחוזים."
            + (" החצר היא לפי ההצעה הראשונה שלהן." if c.get("courts") else "")
        )
    elif c.get("option"):
        o.append(
            f"נבנתה הצעה {c['option'] + 1} מתוך {c['options']}, לפי הבחירה שלך. הצעה 1 היא זו שהמערכת דירגה ראשונה."
        )
    if c.get("sized") is False:
        o.append('אין בדו"חות אף מידה, ולכן כל הגדלים הם הערכה.')
    if c.get("guessed"):
        o.append(f"{c['guessed']} חדרים תוארו במילים בלבד. הגודל שלהם הוא הערכה לפי בתים מתועדים.")
    if c.get("court_guessed"):
        o.append("גודל החצר לא כתוב, והוא הערכה.")
    if c.get("all_floors"):
        o.append('מספר החדרים בדו"ח הוא של כל הקומות, ולכן לא הוחל על קומת הקרקע.')
    return o


def field(real):
    """מה קרה לאחוזים בתוכניות של חפירות אמיתיות (sure.field)."""
    return (
        ""
        if not real
        else " בחפירות אמיתיות זה {}: ב-{} תוכניות כאלה הובטחו {}%, והקיר היה שם ב-{}% מהמקומות.".format(
            "גבוה מדי" if real[0] > real[1] else "נמוך מדי", real[2], real[0], real[1]
        )
    )


def dig(q):
    """הסבר על הריבוע שכדאי לחפור בו עוד. q: מה שנמדד עליו (squares.tested), או None כשהוא לא מסומן."""
    return (
        ""
        if not q
        else f" במסגרת הכהה המודל הכי פחות בטוח. בבדיקה על {q['n']} מבנים אמיתיים, חפירה בריבוע כזה של 5 על 5 מטר שיפרה את ההשלמה פי {q['ratio']:.1f} מריבוע אקראי. נמדדו קווי הקיר בלבד."
    )


def likely(q):
    """מה אומר האחוז שליד הקירות המוצעים, ועל מה הוא נשען. q: sure.shown ו-sure.checked."""
    o = (
        f" כ-{q['expect']}% מהקירות המוצעים כאן צפויים להיות עד חצי מטר מקיר אמיתי."
        if q.get("expect") is not None
        else ""
    )
    t = f" האחוז כויל על {q['n']} מבנים אמיתיים."
    if q.get("test"):
        t += " בבדיקה על {} מבנים אחרים הוא סטה ב-{} נקודות על כולם יחד, וב-{} נקודות בתוך בניין אחד.".format(
            *q["test"]
        )
        t += " גם שם לא הייתה אף עובדה." if q.get("told") is False else " שם הרשתות קיבלו עובדות מהמבנה השלם."
    if q.get("bare"):
        t += " בלי אף עובדה הובטחו {}%, והקיר היה שם ב-{}% מהמקומות.".format(*q["bare"])
    return o + field(q.get("real")), t


def sure_map(q, square):
    """הכיתוב של מפת הביטחון: קודם איך קוראים אותה, אחר כך כמה להאמין לה, ובסוף איך זה נמדד."""
    if not q:
        return "כמה המודל בטוח בכל קיר. כחול: נחפר. כתום: הוצע, כהה יותר ככל שיש קיר באותו מקום ביותר הצעות." + dig(
            square
        )
    a, b = likely(q)
    return "כמה סביר כל קיר. כחול: נחפר. כתום: הוצע, כהה יותר ככל שהקיר סביר יותר." + a + dig(square) + b


def rooms(q):
    """הכיתוב של rooms.png: איזה משפט מתאר איזה חדר. q: הרשימה links שב-built.json, לפי סדר המספרים שבתמונה."""
    return (
        'החדרים שזוהו בתוכנית לפי המילים בדו"ח'
        + (" ולפי המספרים שכתובים עליה" if any(f.get("by") for f in q) else "")
        + ('. מתחת למספר כתוב השם של החדר בדו"ח' if any(f.get("name") for f in q) else "")
        + ":\n"
        + "\n".join(
            f'{i}. \u2068{f["quote"]}\u2069 ({number(f["area"])} מ"ר{" יחד" if f["rooms"] > 1 else ""}{"; לפי המספר" if f.get("by") else ""})'
            for i, f in enumerate(q, 1)
        )
    )


def apart(q):
    """ההבדלים בין הדו"ח לתוכנית (loci.apart), ומה כתוב עליהם ביישום ובדו"ח השמור. מספר שעל התוכנית בלי אות ושהדו"ח
    לא מזכיר הוא לפעמים גובה או נקודת ציון, ולכן הוא נספר לבד ולא מסומן. beside: מה אומר near של loci.apart.
    slipsay: כמה אפשר לסמוך על slips."""
    import loci

    P = [p for p in q["plan"] if not p["name"].isdigit()]
    bare, f, s = len(q["plan"]) - len(P), loci.follows(), loci.trusted() if q["slips"] else {}
    slipsay = beside = ""
    if s:
        slipsay = (
            "מספרים קרובים הם לפעמים שני מקומות שונים, ולכן זה רק רמז לבדיקה. "
            f"במספור של {s['real']} תוכניות אמיתיות, שורה כזאת הייתה מראה את המספר הנכון ב-{100 * s['found']:.0f}% מהטעויות האפשריות בספרה אחת. "
            f"במבחן על {s['made']} תוכניות מלאכותיות היו בממוצע גם {s['extra']:.3g} שורות מיותרות לתוכנית."
        )
    if f and any(r["near"] for r in q["report"]):
        beside = (
            "ליד המספר כתוב מי מוזכר איתו באותו משפט ונמצא על התוכנית. כדאי לחפש אותו לידם: "
            f"ב-{f['plans']} תוכניות אמיתיות, המרחק בין שני מספרים של אותו משפט היה בממוצע {f['ratio']:.2f} מהמרחק בין מספרים אחרים."
        )
    n = lambda k: {0: "אף מספר", 1: "מספר אחד"}.get(k, f"{k} מספרים")
    if not q["both"] + len(q["plan"]):
        say = f'בדו"ח מוזכרים {n(len(q["report"]))}, אבל על התוכנית לא נקרא אף מספר. לכן אי אפשר להשוות ביניהם.'
        return dict(q, say=say if q["report"] else "", plan=P, beside=beside, slipsay=slipsay)
    say = f'בדו"ח וגם על התוכנית: {n(q["both"])}. רק בדו"ח: {n(len(q["report"]))}. רק על התוכנית: {n(len(P))}. '
    say += (
        'הבדל הוא לא תמיד טעות. מקום שכתוב רק בדו"ח יכול להיות בשטח חפירה אחר או בתוכנית אחרת, ומספר שהמערכת קראה לא '
        "נכון נראה כאן כמו הבדל. לכן כדאי להשוות למקור."
    )
    if bare:
        say += f' על התוכנית יש עוד {n(bare)} בלי אות, שהדו"ח לא מזכיר. אולי אלה גבהים, ולא מקומות.'
    return dict(q, say=say, plan=P, beside=beside, slipsay=slipsay)


def built(name, plan, c=None):
    """כיתוב לכל תמונה של המבנה. plan: האם הועלתה תוכנית חפירה. c: check.json, שבו כתוב איזו הצעה נבנתה."""
    n, k = (c or {}).get("options", 8), (c or {}).get("option", 0) + 1
    easy = bool((c or {}).get("ruled"))
    which = " נבנתה ההצעה שבלי הרשתות." if easy else f" נבנתה הצעה {k}."
    q = (c or {}).get("trust")
    return {
        "found.png": "מה שנחפר, לפי התוכנית. הגובה שנשמר לא נקרא ממנה.",
        "rgb.png": "השחזור, מאותה נקודת מבט" if plan else "המבנה בתלת-ממד",
        "src.png": "מה מקור כל חלק",
        "rooms.png": rooms((c or {}).get("links") or []),
        "section.png": "חתך: המבנה כאילו נחתך לאורכו. מקווקו: מה שהחתך עובר דרכו, בצבע של המקור שלו. הסרגל הוא 5 מטרים.",
        "sure.png": sure_map(q, (c or {}).get("next")),
        "ruled.png": RULED + (" זו ההצעה שנבנתה." if easy else ""),
        "layouts.png": (
            f"{n} הצעות למה שהיה מעבר לחפירה. הראשונה היא המומלצת, והאחרות מראות דרכים שונות להשלים את המבנה. כחול: נחפר. כתום: הוצע. צהוב: חצר."
            if plan
            else f"{n} הצעות שמתאימות לטקסט, לפי הסדר שבו המערכת דירגה אותן. צהוב: חצר."
        )
        + which,
    }[name]


def took(s):
    """משך בעברית, מעוגל לחצי דקה."""
    if s < 50:
        return f"כ-{max(10, round(s / 10) * 10)} שניות"
    return {1: "כדקה", 1.5: "כדקה וחצי", 2: "כשתי דקות", 2.5: "כשתי דקות וחצי"}.get(
        round(s / 30) / 2
    ) or f"כ-{round(s / 60)} דקות"

"""אפליקציה מקומית: דו"חות -> עובדות -> תלת-ממד -> ציור. מאזינה רק ל-127.0.0.1, ושום טקסט לא יוצא מהמחשב.

.venv/Scripts/python.exe 08_reconstruction/app/server.py        ואז http://127.0.0.1:8808
"""

import base64, io, json, os, re, secrets, shutil, statistics, subprocess, sys, threading, time, urllib.request, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from PIL import Image

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R / "app")]
import export, hebrew, labels, loci, period, terrain

OUT = R.parent / "data/restricted/app_sites"
EXAMPLES = R / "examples"
PORT = 8808
LLM = "gemma4:26b"
PY = [sys.executable, "-W", "ignore", "-X", "utf8"]
NAME = re.compile(r"[a-z0-9_]{1,40}")
FILES = re.compile(
    r"(?:rgb|src|layouts|ruled|found|sure|rooms|section|plan_walls|parts|(?:paint|rgb|src)_[a-z_]{1,40})\.png"
)
MAX = 2_000_000
MAX_IMAGE = 40_000_000
MAX_FILE = 140_000_000
LEAF = re.compile(r"[a-f0-9]{16}/[tp]_[1-9]\d{0,3}\.png")
KEEP = 6
NORTH = ("up", "up-right", "right", "down-right", "down", "down-left", "left", "up-left")
JOB = dict(name=None, step=None, kind=None, state="idle", started=0, error=None, at=1, of=1, usual=None)
LOCK = threading.Lock()
key = lambda f: f"{f['src']}|{f['kind']}|{f.get('name', '')}|{f['quote']}"


def load(p, d):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else d


def reports(n):
    return sorted((OUT / n).glob("report_*.txt"))


def texts(n):
    """מה שהשלבים קוראים: הדו"חות, או התרגום לאנגלית של דו"ח בעברית."""
    return [hebrew.text_of(p, OUT / n, i) for i, p in enumerate(reports(n), 1)]


def there(n):
    return bool(reports(n)) or (OUT / n / "plan_image.png").exists()


# --demo, להצגה לפני קהל: ברשימה רק אתרי ההדגמה, ואתרים שנפתחו מאז שהשרת עלה
SHOW, HIDE = ("demo_", "butler_"), set()


def picture(s):
    """תמונה של תוכנית שהמשתמש בחר -> תמונה נקייה, עד 5000 פיקסלים. קובץ שאינו תמונה נדחה."""
    im = Image.open(
        io.BytesIO(base64.b64decode(s.split(",", 1)[-1], validate=True)), formats=("PNG", "JPEG", "TIFF", "BMP", "WEBP")
    )
    if im.size[0] * im.size[1] > 80_000_000:
        raise ValueError("image")
    import open_file

    im = open_file.flat(im)
    im.thumbnail((5000, 5000))
    return im


def opened(name, data):
    """קובץ של דו"ח (txt, docx, pdf) -> הטקסט שבו. נשארים גם העמודים של PDF והתמונות של Word, כדי לבחור מהם את
    התוכנית (open_file.py). נשמרים שישה הקבצים האחרונים, על המחשב הזה בלבד."""
    k = Path(str(name)).suffix.lower()
    b = base64.b64decode(data.split(",", 1)[-1], validate=True)
    S = OUT / "_open"
    i = secrets.token_hex(8)
    D = S / i
    if k not in (".pdf", ".docx", ".txt"):
        raise ValueError("kind")
    D.mkdir(parents=True)
    (D / f"file{k}").write_bytes(b)
    old = sorted((d for d in S.iterdir() if d.is_dir() and d != D), key=lambda d: d.stat().st_mtime)[: -KEEP + 1]
    for d in old:
        shutil.rmtree(d, ignore_errors=True)
    p = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(R / "src/open_file.py"), str(D / f"file{k}"), str(D)],
        capture_output=True,
        timeout=180,
    )
    q = load(D / "text.json", None)
    if p.returncode or q is None:
        shutil.rmtree(D, ignore_errors=True)
        raise ValueError("file")
    if not q.get("shown"):
        shutil.rmtree(D, ignore_errors=True)
    return dict(q, id=i if q.get("shown") else None, text=q["text"][:MAX])


def leaf(path):
    """תמונה של עמוד: t_ קטנה, p_ גדולה. הגדולה מצוירת בפעם הראשונה שמבקשים אותה."""
    f = OUT / "_open" / path
    n = int(re.search(r"_(\d+)\.png$", path)[1])
    if (
        not f.exists()
        and f.name[0] == "p"
        and (f.parent / "file.pdf").exists()
        and n <= load(f.parent / "text.json", {}).get("pages", 0)
    ):
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-X",
                "utf8",
                str(R / "src/open_file.py"),
                str(f.parent / "file.pdf"),
                str(f.parent),
                "--page",
                str(n),
            ],
            capture_output=True,
            timeout=120,
        )
    return f.read_bytes() if f.exists() else None


def strokes(v):
    """משיכות המברשת על תמונת התוכנית (from_plan.marked). כל ערך נבדק, כי הוא נשמר ונקרא שוב."""
    if not isinstance(v, list) or len(v) > 1000:
        raise ValueError("marks")
    o = [
        dict(
            tool=k["tool"],
            r=round(float(k["r"]), 4),
            pts=[[round(float(x), 4), round(float(y), 4)] for x, y in k["pts"]],
        )
        for k in v
    ]
    if sum(len(k["pts"]) for k in o) > 60_000 or any(
        k["tool"] not in ("none", "wall", "open", "blank", "dug")
        or not 0.0005 <= k["r"] <= 0.2
        or len(k["pts"]) < (3 if k["tool"] == "dug" else 1)
        or not all(-1 <= c <= 20 for q in k["pts"] for c in q)
        for k in o
    ):
        raise ValueError("marks")
    return o


def fixes(a):
    """מה שהמשתמש קבע על התוכנית במקום מה שנקרא: אורך הסרגל או רוחב התמונה במטרים, כיוון הצפון, האם יש בה כמה
    מבנים (gap: המרווח במטרים שמפריד ביניהם), האם רואים בה את המבנה כולו (whole), האם למדוד רק את התוכנית בלי
    הציורים שלידה (split: 'plan', 'all', או None כשלא בחר), ומה סימן על התמונה."""
    o = {k: float(a[k]) if a.get(k) else None for k in ("bar_m", "width_m", "gap")}
    n, b = a.get("north") or None, a.get("buildings") or None
    s = a.get("split") or None
    if (
        any(v is not None and not 0.1 <= v <= 1000 for v in o.values())
        or o["gap"]
        and not 0.5 <= o["gap"] <= 20
        or n not in (None, *NORTH)
        or b not in (None, "one", "many")
        or s not in (None, "plan", "all")
    ):
        raise ValueError("plan")
    return dict(o, north=n, buildings=b, whole=a.get("whole") is True, split=s, marks=strokes(a.get("marks") or []))


def fresh():
    """תיקייה לאתר חדש. שני אתרים באותה שנייה מקבלים שמות שונים."""
    b = time.strftime("site_%Y%m%d_%H%M%S")
    for s in (b, *(f"{b}_{i}" for i in range(2, 100))):
        try:
            (OUT / s).mkdir(parents=True)
            return s
        except FileExistsError:
            pass
    raise ValueError("name")


def stale(D):
    """האם המשתמש שינה עובדות, תוכנית, מיקום, סוג מבנה או הצעה אחרי שהמבנה נבנה."""
    t = lambda f: (D / f).stat().st_mtime if (D / f).exists() else 0
    return bool(t("rgb.png")) and max(
        t(f) for f in ("drop.json", "plan_user.json", "place.json", "pick.json", "use.json", "around.json")
    ) > t("rgb.png")


def asked(s):
    """על מה אפשר לשאול את מי שבודק את האתר הזה: רק על חלקים שיש בו."""
    c = s["check"] or {}
    has = dict(
        scale=s["plan"],
        walls=s["plan"],
        links=s["loci"] or c.get("links"),
        what=True,
        plan=s["built"] and not c.get("whole") and (c.get("how") != "plan" or c.get("completed")),
        look=s["built"],
        paint=s["paints"],
    )
    return [k for k in labels.ASKED if has[k]]


def review(D, s):
    """מה ענה מי שבדק את השחזור (review.json), ומה אפשר לשאול. old: משהו נבנה או צויר אחרי הבדיקה."""
    p = D / "review.json"
    q = load(p, {})
    made = [f.stat().st_mtime for f in (D / "rgb.png", *D.glob("paint_*.png")) if f.exists()]
    return dict(q, ask=asked(s), old=bool(q) and max(made, default=0) > p.stat().st_mtime)


def commands(n, step, a):
    """[(שם השלב, הפקודה, האם כישלון שלה עוצר את ההמשך)]."""
    base = [*PY, str(R / "src/from_report.py"), n, *map(str, reports(n))]
    size = ["--size", *map(str, a["size"])] if a.get("size") else []
    paint = lambda v: (
        "paint",
        [
            *PY,
            str(R / "src/paint_period.py"),
            n,
            "--view",
            v,
            *(["--period", a["period"]] if a.get("period") else []),
            *(["--seed", str(a["seed"])] if a.get("seed") else []),
        ],
        True,
    )
    build = ("build", base + size + ["--reuse"], True)
    if step == "facts":
        return [
            ("facts", base + ["--facts-only"], True),
            ("facts", ["ollama", "stop", LLM], False),
        ]  # הזיכרון לא מספיק למודל השפה ולציור יחד
    return dict(build=[build], paint=[paint(a.get("view", "site"))], all=[build, paint("site"), paint("second")])[step]


def usual(n, kind, took=None):
    """כמה זמן השלב לוקח בדרך כלל במחשב הזה: החציון של שבע הפעמים האחרונות שהוא הצליח, או None. קריאה נמדדת
    לכל חלק של הדו"ח, כי דו"ח ארוך נקרא בחלקים."""
    import report as rp

    k = sum(-(-rp.weight(t) // rp.WINDOW) for t in texts(n)) or 1 if kind == "facts" else 1
    f = OUT / "_times.json"
    q = load(f, {})
    if took is not None:
        q[kind] = [*q.get(kind, []), round(took / k, 1)][-7:]
        f.write_text(json.dumps(q), encoding="utf-8")
    return labels.took(statistics.median(q[kind]) * k) if q.get(kind) else None


def read(n):
    """האם כל הדו"חות של האתר כבר נקראו."""
    return all((OUT / n / f"facts_{i}.json").exists() for i in range(1, len(reports(n)) + 1))


def kind(n, step):
    """כשהדו"חות כבר נקראו, שלב הקריאה רק מודד את התוכנית מחדש, וזה עניין של שניות."""
    return "measure" if step == "facts" and read(n) else step


WHY = {
    "NO_SIZE": "NO_SIZE",
    "NO_SCALE": "NO_SCALE",
    "NO_WALLS": "NO_WALLS",
    "COARSE": "COARSE",
    "TOO_BIG": "TOO_BIG",
    "urllib.error.": "LLM",
    "TimeoutError": "LLM",
}  # מה כתוב ביומן, ומה אומרים למשתמש. ברשת פונים רק למודל השפה שבמחשב


def run(n, step, a):
    err = None
    C = commands(n, step, a)
    real = [c for c in C if c[2]]
    with open(OUT / n / f"{step}.log", "w", encoding="utf-8") as log:
        for name, c, must in C:
            if must and err:
                continue
            if must:
                now, k = time.time(), kind(n, name)
                u = usual(n, k)
                with LOCK:
                    JOB.update(
                        step=name,
                        kind=k,
                        at=1 + next(i for i, q in enumerate(real) if q[1] is c),
                        of=len(real),
                        started=now,
                        usual=u,
                    )
            log.flush()
            begin = log.tell()
            try:
                p = subprocess.run(
                    c,
                    cwd=R,
                    env=dict(os.environ, RECON_SITES=str(OUT)),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=3600,
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                err = err or (type(e).__name__ if must else None)
                continue
            if p.returncode and must:
                t = (OUT / n / f"{step}.log").read_bytes()[begin:].decode("utf-8", "ignore")
                err = next((e for q, e in WHY.items() if q in t), "FAILED")
            elif must:
                usual(n, k, time.time() - now)
    with LOCK:
        JOB.update(state="error" if err else "done", error=err)


def start(n, step, a):
    with LOCK:
        if JOB["state"] == "running":
            return False
        JOB.update(
            name=n,
            step="build" if step == "all" else step,
            kind=None,
            state="running",
            started=time.time(),
            error=None,
            at=1,
            of=1,
            usual=None,
        )
    threading.Thread(target=run, args=(n, step, a), daemon=True).start()
    return True


def every(n):
    """כל העובדות מכל הדו"חות, גם אלה שבוטלו, כדי שאפשר יהיה להחזיר אותן."""
    import report as rp

    off = set(load(OUT / n / "drop.json", []))
    o = []
    if not read(n):
        return o  # הקריאה עוד לא הסתיימה
    for i, (p, t) in enumerate(zip(reports(n), texts(n)), 1):
        q = load(OUT / n / f"facts_{i}.json", None)
        q = rp.verified(q["raw"], t, i)[0] if q.get("raw") else q["facts"]
        q += rp.skipped(t, q, i)
        he = hebrew.parts(p, OUT / n, i)
        o += [dict(rp.told(f), key=key(f), off=key(f) in off, he=hebrew.origin(f["quote"], he)) for f in q]
    return o


def title(n):
    """השם שהמשתמש נתן, או התאריך והשעה שבהם האתר נפתח."""
    m = re.match(r"site_(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)", n)
    return load(OUT / n / "about.json", {}).get("title") or (f"{m[3]}.{m[2]}.{m[1]} {m[4]}:{m[5]}" if m else n)


def examples():
    return [
        dict(id=d.name, **load(d / "about.json", {})) for d in sorted(EXAMPLES.glob("*")) if (d / "about.json").exists()
    ]


def networks(name):
    """'plain+draw@700~2,4,a,4.pt' -> ['plain', 'draw']: הקבצים שצריך להתקין. הצעד והסגנון אחרי @ לא חלק מהשם
    (mean_start.nets)."""
    return re.sub(r"(?<=\d)x\d+$", "", name.replace(".pt", "").partition("@")[0]).split("+")


def used():
    """השמות של שתי הרשתות של היישום, כפי שהם כתובים ב-from_report.py. הקובץ נקרא כטקסט, כי ייבוא שלו טוען את
    torch והדף היה מחכה."""
    s = (R / "src/from_report.py").read_text(encoding="utf-8")
    return re.findall(r"^(?:WEIGHTS|SKETCHER) = ['\"](.+?)['\"]", s, re.M)


def health():
    """מה חסר במחשב הזה כדי שכל השלבים יעבדו. בלי לטעון מודלים."""
    hub = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub"
    w = used()
    try:
        llm = (
            "ok"
            if any(
                m["name"].startswith(LLM)
                for m in json.loads(urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2).read())[
                    "models"
                ]
            )
            else "no_model"
        )
    except (OSError, ValueError, KeyError):
        llm = "off"
    q = dict(
        llm=llm,
        gpu="ok" if shutil.which("nvidia-smi") else "none",
        weights="ok"
        if len(w) == 2 and all((R.parent / f"06_layout_prior/runs/{f}.pt").exists() for v in w for f in networks(v))
        else "none",
        plans="ok" if (R.parent / "07_plan_measure/models/plan_graph_v5.pkl").exists() else "none",
        painter="ok"
        if all(
            any(hub.glob(f"models--{m}/snapshots/*"))
            for m in ("stable-diffusion-v1-5--stable-diffusion-v1-5", "lllyasviel--control_v11f1p_sd15_depth")
        )
        else "none",
    )
    return dict(q, ready=all(v == "ok" for v in q.values()))


def status(n):
    D = OUT / n
    S = period.sheets()
    m = load(D / "facts.json", dict(facts=[], clash=[]))
    F = every(n)
    hit, miss = period.declared([f for f in F if not f["off"]], period.place(" ".join(texts(n))))
    lost = [he for i, p in enumerate(reports(n), 1) for he, _, ok in hebrew.parts(p, D, i) or [] if not ok]
    plan = (D / "plan_image.png").exists()
    check = load(D / "check.json", None)
    b = load(D / "built.json", {})
    he = {f["quote"]: f["he"] for f in F if f.get("he")}
    check = check and dict(check, **b, facts=check["facts"] + b.get("rows", []))
    check and check.update(links=[dict(q, quote=he.get(q["quote"], q["quote"])) for q in b.get("links", [])])
    im = lambda f: dict(file=f.name, t=f.stat().st_mtime)
    by = lambda f: f.with_name(f.name.replace("paint_", "src_", 1))
    paints = [
        dict(
            im(f),
            cap=labels.painting(f.stem[6:], S, q := load(f.with_suffix(".json"), {})),
            info=dict(q, why=labels.why(q.get("why", ""), S)),
            src=im(by(f)) if by(f).exists() else None,
        )
        for f in sorted(D.glob("paint_*.png"))
    ]
    with LOCK:
        j = dict(JOB, seconds=round(time.time() - JOB["started"]) if JOB["started"] else 0)
    both = (
        (load(D / "plan.json", {}).get("loci") or [], [p.read_text(encoding="utf-8") for p in reports(n)])
        if plan and (D / "plan_walls.png").exists()
        else None
    )  # המספרים שעל התוכנית, והדו"חות
    o = dict(
        name=n,
        title=title(n),
        source=load(D / "about.json", {}).get("source"),
        notes=labels.notes(check),
        place=terrain.site(D),
        use=dict(
            said=next(
                (f["name"] for f in sorted(F, key=lambda f: -f.get("n", 0)) if f["kind"] == "use" and not f["off"]), ""
            ),
            user=load(D / "use.json", ""),
        ),
        around=dict(
            said="city" if any(f["kind"] == "setting" and not f["off"] for f in F) else "",
            user=load(D / "around.json", ""),
        ),
        reports=len(reports(n)),
        read=read(n),
        lost=lost,
        stale=stale(D),
        facts=[dict(f, text=labels.fact(f)) for f in F],
        clash=m["clash"],
        check=check,
        layout=load(D / "layout.json", None),
        plan=dict(
            load(D / "plan.json", {}),
            image=im(D / "plan_walls.png") if (D / "plan_walls.png").exists() else None,
            parts=im(D / "parts.png") if (D / "parts.png").exists() else None,
            marks=load(D / "plan_user.json", {}).get("marks") or [],
        )
        if plan
        else None,
        loci=loci.joined(*both) if both else [],
        apart=labels.apart(loci.apart(*both)) if both else None,
        features=load(D / "features.json", []),
        declared=hit,
        no_sheet=miss,
        periods={
            k: dict(
                label=labels.sheet(s),
                period=s["period"],
                region=s["region"],
                years=s["years"],
                learned=s["period"] in labels.LEARNED,
            )
            for k, s in sorted(S.items(), key=lambda t: (t[1]["years"], t[0]))
        },
        built=[
            dict(im(D / f), cap=labels.built(f, plan, check))
            for f in (
                "found.png",
                "rgb.png",
                "rooms.png",
                "section.png",
                "src.png",
                "sure.png",
                "layouts.png",
                "ruled.png",
            )
            if (D / f).exists()
        ],
        paints=paints,
        model=im(D / "model.bin") if (D / "model.bin").exists() else None,
        job=j,
    )
    return dict(o, review=review(D, o))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass  # בלי יומן: שמות אתרים לא נשמרים

    def out(self, code, body, kind="application/json; charset=utf-8", name=None):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in (
            ("Content-Type", kind),
            ("Content-Length", str(len(b))),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            (
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self'",
            ),
            *([("Content-Disposition", f'attachment; filename="{name}"')] if name else []),
        ):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(b)

    def local(self):
        return self.headers.get("Host") in (
            f"127.0.0.1:{PORT}",
            f"localhost:{PORT}",
        )  # חוסם אתר חיצוני שמנסה לפנות לשרת

    def do_GET(self):
        if not self.local():
            return self.out(403, dict(error="host"))
        q = self.path.split("?")[0].strip("/").split("/")
        if q == [""]:
            return self.out(
                200,
                (Path(__file__).parent / "index.html")
                .read_text(encoding="utf-8")
                .replace(
                    "/*LABELS*/null",
                    json.dumps(
                        {k: getattr(labels, k) for k in ("KIND", "FEAT", "GRADE", "USE", "ASKED", "ANSWER", "ROLE")},
                        ensure_ascii=False,
                    ),
                )
                .replace("/*MODEL_CSS*/", export.MODEL_CSS)
                .replace("/*VIEWER*/", (Path(__file__).parent / "viewer.js").read_text(encoding="utf-8"))
                .encode(),
                "text/html; charset=utf-8",
            )
        if q == ["icon.svg"]:
            return self.out(200, (Path(__file__).parent / "icon.svg").read_bytes(), "image/svg+xml")
        if q == ["api", "sites"]:
            return self.out(
                200,
                [
                    dict(name=d.name, title=title(d.name))
                    for d in sorted(OUT.glob("*"), key=lambda d: d.name)
                    if there(d.name) and d.name not in HIDE
                ],
            )
        if q == ["api", "examples"]:
            return self.out(200, examples())
        if q == ["api", "health"]:
            return self.out(200, health())
        if len(q) == 3 and q[:2] == ["api", "export"] and NAME.fullmatch(q[2]) and there(q[2]):
            s = status(q[2])
            return self.out(
                200,
                export.page(s, OUT / q[2], s["title"], s["source"]).encode(),
                "text/html; charset=utf-8",
                f"reconstruction_{q[2]}.html",
            )
        if len(q) == 3 and q[:2] == ["api", "model"] and NAME.fullmatch(q[2]) and (OUT / q[2] / "model.bin").exists():
            return self.out(200, (OUT / q[2] / "model.bin").read_bytes(), "application/octet-stream")
        if (
            len(q) == 3
            and q[:2] == ["api", "model_page"]
            and NAME.fullmatch(q[2])
            and (OUT / q[2] / "model.bin").exists()
        ):
            return self.out(
                200,
                export.model_page(
                    (OUT / q[2] / "model.bin").read_bytes(),
                    title(q[2]),
                    load(OUT / q[2] / "about.json", {}).get("source") or "",
                    ground=terrain.NOTICE if terrain.of(OUT / q[2]) else "",
                ).encode(),
                "text/html; charset=utf-8",
                f"model_{q[2]}.html",
            )
        if len(q) == 3 and q[0] == "api" and q[1] == "site" and NAME.fullmatch(q[2]) and there(q[2]):
            return self.out(200, status(q[2]))
        if (
            len(q) == 3
            and q[0] == "img"
            and NAME.fullmatch(q[1])
            and FILES.fullmatch(q[2])
            and (OUT / q[1] / q[2]).exists()
        ):
            return self.out(200, (OUT / q[1] / q[2]).read_bytes(), "image/png")
        if q[0] == "leaf" and LEAF.fullmatch("/".join(q[1:])) and (b := leaf("/".join(q[1:]))):
            return self.out(200, b, "image/png")
        self.out(404, dict(error="not found"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        cap = MAX_IMAGE if self.path == "/api/new" else MAX_FILE if self.path == "/api/open" else MAX
        body = self.rfile.read(min(max(n, 0), cap))  # קוראים גם בקשה שתיחסם, אחרת Windows מנתק לפני שהתשובה מגיעה
        if (
            not self.local()
            or self.headers.get("Content-Type") != "application/json"
            or self.headers.get("Origin") not in (None, f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}")
        ):
            return self.out(403, dict(error="origin"))
        if not 0 < n <= cap:
            return self.out(413, dict(error="size"))
        try:
            a = json.loads(body)
            return self.out(*self.act(self.path.strip("/"), a))
        except (KeyError, ValueError, TypeError, AttributeError) as e:
            return self.out(400, dict(error=type(e).__name__))

    def act(self, path, a):
        if path == "api/new":
            T = [t for t in a.get("reports") or [] if isinstance(t, str) and t.strip()]
            P = a.get("plan")
            if len(T) > 8 or not T and P is None or sum(map(len, T)) > MAX:
                return 400, dict(error="reports")
            if P is not None:
                try:
                    im, fix = picture(P["data"]), fixes(P)
                except (OSError, ValueError, KeyError, AttributeError, Image.DecompressionBombError):
                    return 400, dict(error="plan")
            s = fresh()
            [(OUT / s / f"report_{i}.txt").write_text(t, encoding="utf-8") for i, t in enumerate(T, 1)]
            w = str(a.get("title") or "").strip()[:80]
            if w:
                (OUT / s / "about.json").write_text(json.dumps(dict(title=w), ensure_ascii=False), encoding="utf-8")
            if P is not None:
                im.save(OUT / s / "plan_image.png")
                (OUT / s / "plan_user.json").write_text(json.dumps(fix), encoding="utf-8")
            return (200, dict(name=s)) if start(s, "facts", {}) else (409, dict(error="busy", name=s))
        if path == "api/open":
            try:
                return 200, opened(a["name"], a["data"])
            except (OSError, ValueError, KeyError, AttributeError, subprocess.TimeoutExpired):
                return 400, dict(error="file")
        if path == "api/example":  # אתר חדש מאחת הדוגמאות שבמאגר, כאילו המשתמש העלה אותה
            if a["id"] not in {q["id"] for q in examples()}:
                return 404, dict(error="site")
            s = fresh()
            [shutil.copy(f, OUT / s / f.name) for f in (EXAMPLES / a["id"]).glob("*.*")]
            return (200, dict(name=s)) if start(s, "facts", {}) else (409, dict(error="busy", name=s))
        s = a["name"]
        if not NAME.fullmatch(s) or not there(s):
            return 404, dict(error="site")
        if path == "api/plan":  # תיקון קנה המידה או הצפון: הקירות נמדדים מחדש, בלי לקרוא שוב את הטקסט
            if not (OUT / s / "plan_image.png").exists():
                return 404, dict(error="site")
            (OUT / s / "plan_user.json").write_text(json.dumps(fixes(a)), encoding="utf-8")
            return (200, dict(ok=True)) if start(s, "facts", {}) else (409, dict(error="busy"))
        if path == "api/use":  # סוג המבנה: שם מהרשימה, null כשהוא לא ידוע, וריק כדי לחזור למה שכתוב בדו"ח
            if a["use"] not in (None, "", *labels.USE):
                return 400, dict(error="use")
            (OUT / s / "use.json").write_text(json.dumps(a["use"]), encoding="utf-8")
            return 200, dict(ok=True)
        if path == "api/around":  # מה היה מסביב: עיר, שדות, או ריק כדי לחזור למה שכתוב בדו"ח
            if a["around"] not in ("", "city", "fields"):
                return 400, dict(error="around")
            (OUT / s / "around.json").write_text(json.dumps(a["around"]), encoding="utf-8")
            return 200, dict(ok=True)
        if path == "api/place":  # המיקום: נקודת ציון או קו רוחב וקו אורך. טקסט ריק מחזיר למה שכתוב בדו"ח
            p = OUT / s / "place.json"
            t = str(a.get("text") or "").strip()[:80]
            if not t:
                p.unlink(missing_ok=True)
                return 200, dict(ok=True)
            q = terrain.typed(t)
            if q is None:
                return 400, dict(error="place")
            p.write_text(json.dumps(dict(lat=q[0], lon=q[1], quote=t), ensure_ascii=False), encoding="utf-8")
            return 200, dict(ok=True)
        if path == "api/review":  # מה אומר מי שמכיר את האתר. בלי תשובות ובלי הערה הבדיקה נמחקת
            p, A, w = OUT / s / "review.json", a["answers"], a.get("role")
            t = str(a.get("note") or "").strip()[:2000]
            if not A and not t:
                p.unlink(missing_ok=True)
                return 200, dict(ok=True)
            if (
                not A.keys() <= labels.ASKED.keys()
                or not set(A.values()) <= labels.ANSWER.keys()
                or w not in labels.ROLE
            ):
                return 400, dict(error="review")
            q = dict(answers=A, role=w, note=t, date=time.strftime("%d.%m.%Y"))
            p.write_text(json.dumps(q, ensure_ascii=False), encoding="utf-8")
            return 200, dict(ok=True)
        if path == "api/drop":
            K = {f["key"] for f in every(s)}
            (OUT / s / "drop.json").write_text(
                json.dumps([k for k in a["keys"] if k in K], ensure_ascii=False), encoding="utf-8"
            )
            return 200, dict(ok=True)
        if path == "api/run":
            step = a["step"]
            o = {}
            if step not in ("facts", "build", "paint", "all"):
                return 400, dict(error="step")
            if (
                a.get("pick") is not None
            ):  # הצעה אחרת מתוך אלה שמוצגות: נבנית בלי להריץ את המודל שוב (from_report.settle)
                c, i = load(OUT / s / "check.json", {}), a["pick"]
                if step != "build" or type(i) is not int or not (0 <= i < c.get("options", 1) or i == c.get("simple")):
                    return 400, dict(error="pick")
                with LOCK:
                    busy = JOB["state"] == "running"
                if busy:
                    return 409, dict(error="busy")
                (OUT / s / "pick.json").write_text(json.dumps(dict(i=i, of=c.get("of"))), encoding="utf-8")
                a["size"] = c.get("estimate")  # אותם נתונים, כדי שההצעות יישארו אותן הצעות
            if a.get("size"):
                o["size"] = [float(v) for v in a["size"]]
                assert_ = len(o["size"]) == 2 and all(2 <= v <= 30 for v in o["size"])
            if a.get("size") and not assert_:
                return 400, dict(error="size")
            if (
                step == "all"
                and not a.get("period")
                and len(period.declared([f for f in every(s) if not f["off"]], period.place(" ".join(texts(s))))[0]) > 1
            ):
                return 400, dict(error="choose")
            if step in ("paint", "all"):
                o["view"] = a["view"] if a.get("view") in labels.VIEW else "site"
                o["period"] = a.get("period") or None
                if o["period"] and o["period"] not in period.sheets():
                    return 400, dict(error="period")
                if step == "paint" and not (OUT / s / "plan.npz").exists():
                    return 400, dict(error="build first")
                if o["view"] == "land" and not terrain.of(OUT / s):
                    return 400, dict(error="no_map")
                if a.get("seed") is not None:  # גרסה אחרת של אותו ציור: אותו מבט, רעש התחלתי אחר
                    if type(a["seed"]) is not int or not 1 <= a["seed"] <= 5:
                        return 400, dict(error="seed")
                    o["seed"] = a["seed"]
            return (200, dict(ok=True)) if start(s, step, o) else (409, dict(error="busy"))
        return 404, dict(error="not found")


class Server(ThreadingHTTPServer):
    # ב-Windows ההפך מאפשר לשני שרתים להאזין לאותו פורט
    allow_reuse_address = False
    daemon_threads = True


def main(argv):
    url = f"http://127.0.0.1:{PORT}"
    show = lambda: webbrowser.open(url) if "--open" in argv else None
    try:
        h = Server(("127.0.0.1", PORT), H)
    except OSError:
        print("The app is already running:", url, flush=True)
        show()
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    HIDE.update(d.name for d in OUT.glob("*") if "--demo" in argv and not d.name.startswith(SHOW))
    print("Running at", url, "- close this window to stop", flush=True)
    show()
    h.serve_forever()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

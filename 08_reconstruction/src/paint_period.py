"""אותה תוכנית, תקופה לבחירה: רינדור בצבע האבן של הגיליון וציור לפי פרטי הבנייה והלבוש שלו.

  python src/paint_period.py NAME                       # התקופה שהדו"ח מצהיר עליה
  python src/paint_period.py NAME --period mamluk_village
סוג הגג וצבע האבן באים מהגיליון. התוכנית והגבהים זהים בכל התקופות.
"""

import argparse, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from PIL import Image
from scipy import ndimage as ni
import city, compound, figures, match, mesh, period, render3d, scene as sc, terrain
from detail import group, refine
from fidelity import hold, kept, openings
from from_report import SITES, aim, build, court_points, frame, load_plan, points, stand, styled, sunny, use_of
from paint_view import LESS, PAINTER, SEED, STRENGTH, Painters, content, tiled, whole
from render3d import look_of
from writing import Reader

# רק מה שנבנה, ורק במבט לחצר
SEEN = dict(cistern="round stone well opening", oven="small domed clay oven", stairs="stone staircase in courtyard")
NOUN = dict(
    church="church",
    synagogue="synagogue",
    monastery="monastery",
    mosque="mosque",
    fort="fort",
    bath="bathhouse",
    villa="villa",
    house="house",
    gate="city gate",
    street="colonnaded street",
)  # הכיתוב למודל הציור. סוג לא ידוע: חווה, כמו הנוף שסביב המבנה
VIEWS = ("site", "house", "front", "court", "land")
SIZE = (1536, 1024)
COL = render3d.COL.clone()
PRESS = "ancient winepress built of pale limestone, square treading floor covered with worn white plaster, low stone border and a small square collecting vat, seen from a high angle"
LAND = dict(
    what="פני השטח, לפי מיקום האתר. זה השטח של היום",
    prompt="",
    grade="documented",
    source=f"Copernicus DEM GLO-30, 30 מ'. {terrain.NOTICE}",
)
HALL = dict(what="גג האולם: כלל כללי לכנסיות. אין לתקופה הזאת מקור", grade="assumed", source=None)
CITY = dict(what="בתי העיר שמסביב. כולם מומצאים: אין במערכת תוכנית של העיר", prompt="", grade="assumed", source=None)


def camera(S, info, plan, part, view):
    """(עין, נקודת מבט, כיוון השמש, האם זה מבט לתוך חצר)."""
    one = plan if part is None or view in ("site", "land") else compound.focus(plan, part, view == "court")
    near = court_points(one) if view == "court" else None
    if view == "front":
        return *stand(S, points(one, dict(peak=info["peak"])), info), False
    if view == "land":
        c = terrain.vista(points(plan, {}), S.far)
        return *c, terrain.light(*c), False
    if near:
        return *frame(near, el=64, az=205, margin=0.97), (-0.42, 0.3, 0.72), True
    return (
        *(
            frame(points(one, info), **aim(info))
            if view == "site"
            else frame(points(one, dict(peak=info["peak"])), el=58, **aim(info, 205.0))
        ),
        sunny(info),
        False,
    )


def words(s, info, use, view, court):
    """מה נאמר למודל הציור, ומה מהגיליון נכנס לזה: (הארגומנטים של content, מבנים, אנשים)."""
    said = lambda k: [q for q in s[k] if q["prompt"]]
    name = use and use["name"]
    b = [
        q
        for q in said("buildings")
        if not (name == "church" and any(w in q["prompt"] for w in ("roof", "stairs", "basilica")))
    ][:4]
    c = said("people")[:1]  # לכנסייה יש גג משלה, והוא מתואר לפי הסצנה
    if name in ("gate", "street"):
        b = []  # פרטי הבנייה של הגיליון הם של בתים
    n = len(info.get("lanes") or [])
    more = [
        w
        for w, k in (
            (f"{n} arched passages" if n > 1 else "arched passage", n),
            ("two massive towers with battlements", info.get("tower")),
            ("rows of stone columns", name == "street"),
            ("covered walks", name == "street"),
            ("pale stone dome", info.get("dome")),
            (
                "round church with conical roof" + (", round opening at its top" if use and use.get("eye") else ""),
                info.get("round"),
            ),
        )
        if k and not court
    ]
    parts = [
        *more,
        *(SEEN[q["name"]] for q in info["features"] if court and q["placed"] and q["name"] in SEEN),
        *(q["prompt"] for q in b[: 2 if court else 4]),
    ]
    return (
        (
            f"an ancient {NOUN.get(name, 'farm')} in {s['place']}",
            s["period"],
            ", ".join(parts) or ("stone walls" if name in ("church", "gate", "street") else "stone walls, flat roofs"),
            ", ".join(q["prompt"] for q in c) or "villagers",
            s.get("stone_word", "stone"),
            s.get("ground_word", "smooth sandy earth"),
            dict(land="wide landscape view", front="eye-level view").get(view, "aerial view"),
            "houses" if NOUN.get(name, "house") in ("house", "villa") else NOUN[name],
            *(
                ["grey lead" if s.get("lead") else "clay tile", "paved with large stone slabs"]
                if s.get("paved")
                else ["grey lead"]
                if s.get("lead")
                else []
            ),
        ),
        b,
        c,
    )


def mown(S, eye, far=20.0, high=0.6, plot=50.0):
    """במבט מגובה העיניים תא של 12.5 ס"מ ליד המצלמה הוא כמה פיקסלים, וכל דבר נמוך נראה כמו ערימה של קוביות.
    לכן צמח נמוך לא מופיע שם, וגם לא חלקה מגודרת (plot: מ"ר לפחות), שמסתירה את הדלתות. שניהם אווירה, לא
    מהדו"ח. עצים ושיחים גבוהים נשארים."""
    y, x = np.mgrid[: S.n[0], : S.n[1]] * S.res
    near = np.hypot(x - eye[0], y - eye[1]) < far
    q = np.isin(S.mat, (sc.LEAF, sc.GRASS))
    top = np.where(q, S.hi - S.g, 0).max(0)
    n, k = ni.label(q.any(0))
    low = np.r_[False, ni.maximum(top, n, range(1, k + 1)) < high][n] if k else np.zeros(S.n, bool)
    q &= low & near
    f = np.isin(S.mat, (sc.RUBBLE, sc.GRAIN, sc.SOIL, sc.VINE)) & (S.src == sc.MOOD)
    n, k = ni.label(ni.binary_fill_holes(f.any(0)), np.ones((3, 3)))
    if k:
        i = range(1, k + 1)
        q |= f & np.r_[False, (ni.sum(near, n, i) > 0) & (ni.sum(n > 0, n, i) * S.res**2 > plot)][n]
    for v in (S.lo, S.hi, S.mat, S.src):
        v[q] = 0
    return S


def scene(name, want=None):
    """האתר כמו שהוא נבנה לפי גיליון התקופה, לפני שבוחרים מבט. want: תקופה, או None לפי הדו"ח."""
    O = SITES / name
    J = json.loads((O / "facts.json").read_text(encoding="utf-8"))
    U = J["facts"]
    plan, more = load_plan(O)
    use = use_of(O, U)
    key, s, why = period.choose(U, want, J.get("places", []))
    s = period.told(s, U)
    arch = s.get("arched") if J.get("arched") else None
    S, info = build(
        plan,
        U,
        says=J.get("says"),
        roof=s["roof"],
        high=match.storey(J, arch),
        corbel=bool(s.get("stairs")),
        stucco=s.get("rough", 1) < 0.5,
        land=s.get("land"),
        place=terrain.of(O),
        use=styled(use, s),
        **more,
    )
    return SimpleNamespace(S=S, info=info, sheet=s, key=key, why=why, arch=arch, use=use, plan=plan, part=more["part"])


def shot(name, view="site", want=None, size=SIZE, fine=2, seed=0):
    """מבט אחד של אתר, מצולם ומוכן לציור. want: תקופה, או None לפי הדו"ח. fine: כמה דגימות לפיקסל בכל כיוון.
    seed: הבגדים וגוני הצמר, אותו מספר כמו ב-refine."""
    v = scene(name, want)
    S, info, s, key, why, arch, use, plan = v.S, v.info, v.sheet, v.key, v.why, v.arch, v.use, v.plan
    eye, look, sun, court = camera(city.without(S) if view == "front" else S, info, plan, v.part, view)
    S = city.cleared(S, eye, points(plan, {})) if view == "front" else S
    render3d.COL[:] = COL
    look_of(s)
    bare = figures.without(S)
    T = render3d.Render(mown(bare, eye) if view == "front" else bare)
    dress = next((v["dress"] for v in s["people"] if v.get("dress")), None)
    bare = T.shoot(eye, look, 40, size, fine, sun)
    bare = whole(bare) if view in ("site", "house") else bare
    o, _ = figures.draw(bare, (eye, look, 40), size, S.marks, dress or figures.DRESS, sun, seed)
    torch.cuda.empty_cache()
    say, b, c = words(s, info, use, view, court)
    seen = "seen from the front" if view == "front" else "seen from a high angle"
    press = (
        ()
        if view == "front"
        else [
            ("winepress", (*v["at"], 0.3), 11.0, PRESS)
            for v in info["features"]
            if v["name"] == "winepress" and v["placed"]
        ]
    )
    W = group(
        S.marks,
        (eye, look, 40),
        size,
        o["depth"],
        ", ".join(v["prompt"] for v in c) or "villagers in simple clothes",
        press,
        seen,
    )
    used = (
        b
        + c
        + ([CITY] if info.get("city") else [])
        + (
            s["plants"]
            + s["animals"]
            + ([dict(what=s["land"]["note"], prompt="", grade="assumed", source=None)] if s["land"].get("note") else [])
            if s.get("land")
            else []
        )
        + ([LAND] if S.far else [])
        + ([dict(arch, prompt="")] if arch else [])
        + ([dict(s["stairs"], prompt="")] if s.get("stairs") and info.get("stairs") else [])
        + ([dict(s.get("church") or HALL, prompt="")] if info.get("hall") and info["hall_from"] == "rule" else [])
    )
    return SimpleNamespace(
        period=key or "neutral",
        key=(key or "neutral") + ("" if view == "site" else "_" + view),
        why=why,
        S=S,
        info=info,
        T=T,
        o=o,
        bare=bare,
        im=Image.fromarray(o["rgb"]),
        tag=city.tagged(bare["mat"], bare["src"]) if info.get("city") else None,
        cam=(eye, look, 40),
        sun=sun,
        say=say,
        f=content(*say),
        W=W,
        dress=dress,
        used=used,
    )


def second(O):
    """המבט השני של "בנייה וציור ברצף": מול הכניסה כשידוע איפה החזית (כנסייה עם אפסיס, שער), לאורך הרחוב ברחוב
    עמודים, ואחרת המבנה מקרוב. מבט שני מלמעלה על מבנה יחיד כמעט זהה לראשון."""
    f = O / "built.json"
    b = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    return "front" if b.get("front") is not None or b.get("street") else "house"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--period", action="append")
    a.add_argument("--view", default="site", choices=(*VIEWS, "second"))
    a.add_argument("--strength", type=float, default=STRENGTH)
    a.add_argument("--painter", default=PAINTER, choices=("sd15", "xl"))
    a.add_argument("--seed", type=int, default=SEED)
    a.add_argument("--less", type=float, default=LESS)
    a.add_argument("--to", type=Path)
    a = a.parse_args()
    O = SITES / a.name
    a.view = second(O) if a.view == "second" else a.view
    D = a.to or O
    D.mkdir(parents=True, exist_ok=True)
    p = Painters()  # --to: ניסיון. התמונות נשמרות בצד, והאתר לא משתנה
    for w in a.period or [None]:
        t = time.time()
        u = 100 * (a.seed - SEED)
        v = shot(a.name, a.view, w, seed=u)
        k = v.key
        v.im.save(D / f"rgb_{k}.png")
        render3d.source_image(v.o).save(D / f"src_{k}.png")
        empty = Image.fromarray(v.bare["rgb"])
        read = Reader()
        q = read.look(
            tiled(
                p.get(a.painter),
                empty,
                v.bare["depth"],
                v.f,
                a.strength,
                a.seed,
                1.0,
                mat=v.bare["mat"],
                read=read,
                less=a.less,
                tag=v.tag,
            )
        )
        # קודם בלי אנשים ובעלי חיים, גם במילים: כשהם היו שם, הצייר הפך שיחים לאנשים. refine מוסיף כל אחד
        # במקומו. גם הכתב נבדק לפני כן: דמות קטנה עם צל נראית לגלאי כמו אות
        q.save(D / f"base_{k}.png")
        q = refine(
            p.get("sd15"), hold(empty, q, v.bare), v.T, v.cam, v.sun, v.W, seed=u, marks=v.S.marks, dress=v.dress
        )
        q.save(D / f"paint_{k}.png")
        share, doors = kept(v.o if v.tag is None else city.apart(v.o), v.im, q), openings(v.im, q, v.o)
        (D / f"win_{k}.json").write_text(json.dumps(v.W), encoding="utf-8")
        if a.view != "land" and not a.to:
            mesh.save(v.S, O / "model.bin", v.cam[:2], period=v.period)
        (D / f"paint_{k}.json").write_text(
            json.dumps(
                dict(
                    period=k,
                    why=v.why,
                    kept=share,
                    **doors,
                    painter=a.painter,
                    strength=a.strength,
                    seed=a.seed,
                    raised=v.info.get("raised", 0) if a.view == "front" else 0,
                    along=v.info.get("along", False),
                    written=[read.first, read.left],
                    prompt=v.f(v.bare["mat"] if v.tag is None else v.tag),
                    used=v.used,
                ),
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(
            k,
            "|",
            v.why,
            round(time.time() - t),
            "s",
            "kept",
            share,
            doors,
            "written",
            read.first,
            read.left,
            flush=True,
        )


if __name__ == "__main__":
    import speed

    speed.fast()
    main()

"""שלושה טיפוסי צעצוע, כתחליף סינתטי ל"תקופות", כדי לבדוק כפיית טיפוס לפני שיש תוכניות אמיתיות.

  courtyard - מבנה חצר: אגפי חדרים סביב חצר פתוחה (מ-prior_data).
  hall      - אולם אורכי: מסדרון מרכזי, ושורת חדרים משני צדיו, עם פתחים אל המסדרון.
  cluster   - צבר: 3 עד 6 חדרים מלבניים שנצמדים זה לזה בלי תכנון כולל, ובלי חצר.

אלה טיפוסים מופשטים שנכתבו לניסוי. הם לא שחזור של תקופה כלשהי, ואין בהם חומר מהדו"חות.
כל פריסה עוברת את המאמת של שלב 1, כמו בשאר הפיילוט.
"""

from __future__ import annotations

import random

from prior_data import (
    FLOORS,
    _Builder,
    _furnish,
    _row_of_rooms,
    _wall_segment_with_door,
    errors_only,
    generate,
    validate,
)

TYPES = ["courtyard", "hall", "cluster"]
_OFFSET = {"hall": 20_000_000, "cluster": 30_000_000}


def _hall(b: _Builder):
    rng, S = b.rng, b.S
    t = rng.uniform(0.6, 0.9)
    ti = t * 0.85
    along_x = rng.random() < 0.5  # ציר האולם
    L = rng.uniform(10.0, min(S + 2.0, 15.5))
    hw = rng.uniform(2.0, 2.8)  # רוחב המסדרון
    d1, d2 = rng.uniform(2.6, 3.6), rng.uniform(2.6, 3.6)
    Wt = t + d1 + ti + hw + ti + d2 + t
    a0 = rng.uniform(-1.5, S - L + 1.5)
    a1 = a0 + L
    c0 = rng.uniform(-1.0, max(-1.0, S - Wt + 1.0))
    hs = c0 + t + d1 + ti  # תחילת המסדרון בציר הרוחב
    he = hs + hw

    def long_wall(fixed, s0, s1, th, door=False):  # קיר לאורך הציר
        _wall_segment_with_door(b, along_x, fixed, s0, s1, th, door)

    def short_wall(fixed, s0, s1, th, door=False):  # קיר בניצב לציר
        _wall_segment_with_door(b, not along_x, fixed, s0, s1, th, door)

    long_wall(c0, a0, a1, t)
    long_wall(c0 + Wt - t, a0, a1, t)
    entrance_end = rng.choice([0, 1])
    for end, fixed in ((0, a0), (1, a1 - t)):
        short_wall(fixed, c0 + t, hs, t)
        short_wall(fixed, hs, he, t, door=end == entrance_end)
        short_wall(fixed, he, c0 + Wt - t, t)

    # שתי שורות חדרים; הקיר שבין כל שורה למסדרון נושא את הפתחים
    _row_of_rooms(b, horizontal=along_x, a0=a0 + t, a1=a1 - t, r0=c0 + t, r1=c0 + t + d1, wall_at=c0 + t + d1, ti=ti)
    _row_of_rooms(b, horizontal=along_x, a0=a0 + t, a1=a1 - t, r0=he + ti, r1=he + ti + d2, wall_at=he, ti=ti)

    x0, x1, y0, y1 = (a0 + t, a1 - t, hs, he) if along_x else (hs, he, a0 + t, a1 - t)
    if rng.random() < 0.7:
        sub, phr = rng.choice([FLOORS[1], FLOORS[2]])
        b.add("floor", x0, y0, x1, y1, subtype=sub, phrase=phr)
    if rng.random() < 0.5:
        _furnish(b, max(x0, 0), max(y0, 0), min(x1, S), min(y1, S), n_inst=rng.randint(1, 2), n_pit=0)


def _cluster(b: _Builder):
    rng, S = b.rng, b.S
    t = rng.uniform(0.55, 0.85)
    rooms: list[tuple[float, float, float, float]] = []
    w, h = rng.uniform(3.0, 5.0), rng.uniform(3.0, 5.0)
    x0, y0 = rng.uniform(S / 2 - w, S / 2), rng.uniform(S / 2 - h, S / 2)
    rooms.append((x0, y0, x0 + w, y0 + h))
    target = rng.randint(3, 6)
    for _ in range(60):
        if len(rooms) >= target:
            break
        rx0, ry0, rx1, ry1 = rng.choice(rooms)
        side = rng.choice("NSEW")
        w, h = rng.uniform(2.5, 5.0), rng.uniform(2.5, 5.0)
        if side in "EW":
            ny0 = rng.uniform(ry0 - h + 1.5, ry1 - 1.5)
            nx0 = rx1 - t if side == "E" else rx0 - w + t  # הקיר המשותף חופף
            cand = (nx0, ny0, nx0 + w, ny0 + h)
        else:
            nx0 = rng.uniform(rx0 - w + 1.5, rx1 - 1.5)
            ny0 = ry1 - t if side == "N" else ry0 - h + t
            cand = (nx0, ny0, nx0 + w, ny0 + h)
        if cand[0] < -1.5 or cand[1] < -1.5 or cand[2] > S + 1.5 or cand[3] > S + 1.5:
            continue
        if any(
            min(cand[2], r[2]) - max(cand[0], r[0]) > t + 0.05 and min(cand[3], r[3]) - max(cand[1], r[1]) > t + 0.05
            for r in rooms
        ):
            continue  # חפיפה של יותר מקיר משותף
        rooms.append(cand)

    for x0, y0, x1, y1 in rooms:
        door_side = rng.choice("NSEW")
        _wall_segment_with_door(b, True, y0, x0, x1, t, door=door_side == "S")
        _wall_segment_with_door(b, True, y1 - t, x0, x1, t, door=door_side == "N")
        _wall_segment_with_door(b, False, x0, y0 + t, y1 - t, t, door=door_side == "W")
        _wall_segment_with_door(b, False, x1 - t, y0 + t, y1 - t, t, door=door_side == "E")
        ix0, iy0, ix1, iy1 = x0 + t, y0 + t, x1 - t, y1 - t
        if rng.random() < 0.7:
            sub, phr = rng.choice(FLOORS[:3])
            b.add("floor", ix0, iy0, ix1, iy1, subtype=sub, phrase=phr)
        if rng.random() < 0.4:
            _furnish(b, max(ix0, 0), max(iy0, 0), min(ix1, S), min(iy1, S), n_inst=1, n_pit=rng.choice([0, 0, 1]))


def _generate_toy(kind: str, seed: int, max_tries: int = 50) -> dict:
    rng = random.Random(_OFFSET[kind] + seed)
    build = {"hall": _hall, "cluster": _cluster}[kind]
    for _ in range(max_tries):
        S = rng.choice([12, 14, 16])
        b = _Builder(S, rng)
        build(b)
        if len([e for e in b.elements if e["class"] == "wall"]) < 4:
            continue
        layout = {
            "schema_version": "1.1",
            "source": {
                "id": f"{kind}_{seed:05d}",
                "language": "en",
                "period": "synthetic typology",
                "context": f"{kind} building (toy typology)",
            },
            "area": {"label": "synthetic", "width_m": S, "height_m": S, "dims_source": "stated"},
            "elements": b.elements,
            "relations": [],
            "unmapped_mentions": [],
        }
        if not errors_only(validate(layout)):
            return layout
    raise RuntimeError(f"לא נוצרה פריסת {kind} תקינה עבור seed={seed}")


def generate_any(kind: str, seed: int) -> dict:
    if kind in _OFFSET:
        return _generate_toy(kind, seed)
    return generate(kind, seed)

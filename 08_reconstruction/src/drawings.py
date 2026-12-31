"""כמה ציורים בתמונה אחת. ליד התוכנית מצויר לפעמים חתך, חזית או פרט, והקווים שלהם נראים לאלגוריתם כמו קירות.

  find():  מודל השפה המקומי אומר איפה כל ציור ומה הוא
  judge(): דעה שנייה ממודל אחר (CLIP): תוכנית או לא. כששניהם מסכימים על כל ציור, הדף ממליץ למשתמש להפריד
  apart(): כל קו שייך לציור אחד, ולכן טעות קטנה בתיבה לא חותכת קיר
  wipe():  התמונה בלי הציורים האחרים. מה שנמדד הוא התוכנית בלבד
הקריטריונים והתוצאות: results/drawings.
"""

import base64, io, json, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ni

KINDS = ("plan", "section", "elevation", "detail", "photo", "map")
SCHEMA = dict(
    type="object",
    properties=dict(
        drawings=dict(
            type="array",
            items=dict(
                type="object",
                properties=dict(
                    kind=dict(type="string", enum=list(KINDS)),
                    box_2d=dict(type="array", items=dict(type="integer"), minItems=4, maxItems=4),
                ),
                required=["kind", "box_2d"],
            ),
        )
    ),
    required=["drawings"],
)
PROMPT = """This is a figure from an excavation report. It may hold several separate drawings: a plan (walls seen from above), sections (a vertical cut that shows heights), elevations (a facade seen from the front), details, photos, a location map.
Detect every separate drawing. For each one give its kind and its bounding box box_2d = [ymin, xmin, ymax, xmax], normalized to 0-1000.
The box of a drawing holds the whole drawing and nothing of the drawings beside it. Ignore titles, the scale bar and the north arrow."""
OLLAMA = "http://127.0.0.1:11434/api/chat"
LAYER = Path(__file__).resolve().parents[1] / "results/drawings/layer.json"
EYE = []
SURE = 0.5  # ציון קרוב לאפס מזה הוא "לא יודע"


def find(p, side=1024, model="gemma4:26b", timeout=900):
    """[{kind, box: (x0, y0, x1, y1) בפיקסלים}]. הכול במודל שרץ על המחשב הזה."""
    im = Image.open(p).convert("RGB")
    w, h = im.size
    k = side / max(w, h)
    if k < 1:
        im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "PNG")
    body = dict(
        model=model,
        stream=False,
        think=False,
        format=SCHEMA,
        options=dict(temperature=0, num_ctx=8192, num_predict=700, use_mmap=True),
        messages=[dict(role="user", content=PROMPT, images=[base64.b64encode(b.getvalue()).decode()])],
    )
    with urllib.request.urlopen(
        urllib.request.Request(OLLAMA, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}),
        timeout=timeout,
    ) as r:
        q = json.loads(json.loads(r.read())["message"]["content"])
    return clean(
        [
            dict(
                kind=d["kind"],
                box=[
                    d["box_2d"][1] / 1000 * w,
                    d["box_2d"][0] / 1000 * h,
                    d["box_2d"][3] / 1000 * w,
                    d["box_2d"][2] / 1000 * h,
                ],
            )
            for d in q["drawings"]
        ],
        w,
        h,
    )


def clean(L, w, h):
    """תיבות בתוך התמונה, שאינן ריקות."""
    o = []
    for d in L:
        a, b, c, e = d["box"]
        x0, x1 = (int(min(max(v, 0), w)) for v in (min(a, c), max(a, c)))
        y0, y1 = (int(min(max(v, 0), h)) for v in (min(b, e), max(b, e)))
        if x1 - x0 > 0.02 * w and y1 - y0 > 0.02 * h:
            o.append(dict(kind=d["kind"], box=[x0, y0, x1, y1]))
    return o


def alone(im, box, m=0.03, side=224):
    """ציור אחד באמצע ריבוע לבן, בניגודיות מלאה. כך CLIP רואה את הקווים, ולא את גוון הנייר או את הציורים שליד."""
    x0, y0, x1, y1 = box
    k = m * max(x1 - x0, y1 - y0)
    g = np.asarray(
        im.crop(
            [round(max(0, x0 - k)), round(max(0, y0 - k)), round(min(im.width, x1 + k)), round(min(im.height, y1 + k))]
        ).convert("L"),
        float,
    )
    lo, hi = np.percentile(g, (1, 99))
    c = Image.fromarray(np.clip((g - lo) / max(1, hi - lo) * 255, 0, 255).astype(np.uint8))
    n = max(c.size)
    o = Image.new("L", (n, n), 255)
    o.paste(c, ((n - c.width) // 2, (n - c.height) // 2))
    return np.asarray(o.resize((side, side), Image.LANCZOS).convert("RGB"))


def judge(im, L):
    """ציון לכל ציור, וחיובי = תוכנית: CLIP ומעליו שכבה לינארית אחת (drawings_fit.py). על המעבד, כי הכרטיס
    תפוס במודל השפה."""
    if not L:
        return []
    import writing

    q = json.loads(LAYER.read_text(encoding="utf-8"))
    if not EYE:
        EYE.append(writing.Eye())
        EYE[0].at = "cpu"
    return [round(float(v), 2) for v in EYE[0]([alone(im, d["box"]) for d in L]) @ np.array(q["w"]) + q["b"]]


def agreed(L):
    """האם מודל השפה (kind) ו-CLIP (seen) אומרים אותו דבר על כל ציור, ויש גם תוכנית וגם ציור אחר."""
    return (
        bool(others(L))
        and len(others(L)) < len(L)
        and all("seen" in d and (d["seen"] > SURE if d["kind"] == "plan" else d["seen"] < -SURE) for d in L)
    )


def inside(b, L):
    """האם המרכז של תיבה (תווית של לוקוס) נמצא בציור אחר, ולא בתוכנית."""
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    at = lambda k: any(
        d["box"][0] <= x <= d["box"][2] and d["box"][1] <= y <= d["box"][3]
        for d in L or []
        if (d["kind"] == "plan") == k
    )
    return bool(L) and any(d["kind"] == "plan" for d in L) and at(False) and not at(True)


def others(L):
    return [d for d in L or [] if d["kind"] != "plan"]


def ink(g):
    lo, hi = np.percentile(g, (1, 99))
    return g < (lo + hi) / 2


def apart(g, L, far=0.2):
    """מה מהציור לא שייך לתוכנית, כמסכה. None כשאין מה להפריד.
    התיבות שמודל השפה נותן הן בערך, ולכן כל קו שמחוץ להן מצטרף לציור שאפשר להגיע ממנו אליו ברווחים הקטנים
    ביותר (הצפה מתוך התיבות). קו שנוגע בשני ציורים שייך לזה שיש בו יותר ממנו. קו שרחוק מכל ציור אחר (far מהצד
    הארוך) נשאר."""
    if not others(L) or len(others(L)) == len(L):
        return None
    i = ink(g)
    seed = np.zeros(g.shape, np.int32)
    b = np.zeros(g.shape, bool)
    size = lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])
    for d in sorted(L, key=size, reverse=True):
        x0, y0, x1, y1 = d["box"]
        seed[y0:y1, x0:x1] = 1 if d["kind"] == "plan" else 2
        b[y0:y1, x0:x1] |= d["kind"] != "plan"  # היכן ששתי תיבות חופפות קובעת הקטנה
    seed[~i] = 0
    if not (seed == 1).any() or not (seed == 2).any():
        return None
    w = ni.watershed_ift(np.minimum(ni.distance_transform_edt(~i) * 4, 65535).astype(np.uint16), seed, np.ones((3, 3)))
    T, n = ni.label(i, np.ones((3, 3)))
    c = lambda m: np.bincount(T.ravel(), m.ravel().astype(float), n + 1)
    out = (c(w == 2) > c(w == 1)) & (
        ni.minimum(ni.distance_transform_edt(~b), T, np.arange(n + 1)) <= far * max(g.shape)
    )
    out[0] = False
    return out[T]


def wipe(g, L, keep=()):
    """(התמונה בלי הציורים האחרים, מה נמחק). keep: תיבות (x0, x1, y0, y1) שנשארות, כמו הסרגל."""
    m = apart(g, L)
    if m is None or not m.any():
        return g, None
    stay = ink(g) & ~m
    m = ni.binary_dilation(m, iterations=2)
    for d in others(L):
        x0, y0, x1, y1 = d["box"]
        m[y0:y1, x0:x1] = True  # גם האפור הבהיר שבין הקווים
    m &= ~ni.binary_dilation(stay, iterations=2)
    for x0, x1, y0, y1 in keep:
        m[max(0, y0 - 3) : y1 + 4, max(0, x0 - 3) : x1 + 4] = False
    o = g.copy()
    o[m] = np.median(g[~ink(g)])
    return o, m  # בגוון של הנייר. לבן בתוך סריקה אפורה הופך את כל הנייר שנשאר לקיר

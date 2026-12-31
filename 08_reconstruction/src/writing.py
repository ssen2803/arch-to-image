"""כתב שהצייר ממציא. Stable Diffusion למד גם מתמונות של מאגרי תמונות, ולכן לפעמים הוא כותב על קיר מוצל או על
חצר את סימן המים שלהם, או אותיות בלי מובן.
מילים שאסור לצייר, מרקם וצל בהיר לא מנעו את זה (results/painters/notes.md). לכן בודקים אחרי הציור, ואריח שיש
בו כתב מצויר שוב ברעש אחר.

הגלאי: מודל הראייה CLIP ViT-L/14 שכבר נמצא בתוך מסנן הבטיחות של Stable Diffusion, ומעליו שכבה לינארית אחת.
writing_fit.py מאמן אותה על קטעים של ציורים שלנו, עם מילים דהויות שהודבקו עליהם ובלעדיהן."""

import json
from pathlib import Path
import numpy as np, torch

LAYER = Path(__file__).parents[1] / "results/painters/writing.json"
SIDE, STEP = (
    224,
    56,
)  # גודל הקטע שהמודל רואה, והמרחק בין קטעים. במרחק כפול אחד מ-11 אריחים עם כתב לא נמצא, כי המילה נחתכה בין שני קטעים
MEAN, STD = (torch.tensor(v)[:, None, None] for v in ((0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)))


class Eye:
    """המאפיינים של קטעי תמונה: 1024 מספרים לכל קטע. המודל עולה לכרטיס רק לזמן הבדיקה, כי הצייר צריך את המקום."""

    def __init__(self):
        self.net = None
        self.at = "cuda" if torch.cuda.is_available() else "cpu"

    @torch.inference_mode()
    def __call__(self, crops):
        if self.net is None:
            from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
            from paint import BASE_MODEL

            self.net = StableDiffusionSafetyChecker.from_pretrained(
                BASE_MODEL,
                subfolder="safety_checker",
                variant="fp16",
                use_safetensors=True,
                dtype=torch.float16 if self.at == "cuda" else torch.float32,
            ).vision_model.eval()
        self.net.to(self.at)
        out = [
            self.net(
                ((torch.from_numpy(np.stack(crops[i : i + 16])).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD).to(
                    self.at, self.net.dtype
                )
            )
            .pooler_output.float()
            .cpu()
            .numpy()
            for i in range(0, len(crops), 16)
        ]
        self.net.to("cpu")
        torch.cuda.empty_cache()
        return np.concatenate(out)


def cut(im):
    """התמונה בקטעים חופפים."""
    a = np.asarray(im.convert("RGB"))
    at = lambda n: [round(v) for v in np.linspace(0, n - SIDE, int(np.ceil((n - SIDE) / STEP)) + 1)]
    return [a[y : y + SIDE, x : x + SIDE] for y in at(a.shape[0]) for x in at(a.shape[1])]


class Reader:
    """first: בכמה אריחים היה כתב בציור הראשון. left: בכמה אריחים של הציור הגמור הוא עדיין שם."""

    def __init__(self, eye=None):
        q = json.loads(LAYER.read_text(encoding="utf-8"))
        self.w, self.b, self.most = np.array(q["w"]), q["b"], q["most"]
        self.eye = eye or Eye()
        self.first = self.left = 0

    def __call__(self, ims):
        """לכל תמונה: הציון של הקטע שנראה הכי כמו כתב. מעל most זה כתב."""
        c = [cut(im) for im in ims]
        s = self.eye([q for k in c for q in k]) @ self.w + self.b
        at = np.cumsum([0, *map(len, c)])
        return [float(s[i:j].max()) for i, j in zip(at, at[1:])]

    def fix(self, Q, draw, more=(10, 20)):
        """Q: {אריח: ציור}. draw(אריח, כמה להוסיף לרעש): ציור אחר של אותו אריח. אריח עם כתב מצויר שוב עד
        פעמיים, ונשאר הציור שהכי פחות נראה כמו כתב."""
        S = dict(zip(Q, self(list(Q.values()))))
        self.first = sum(s > self.most for s in S.values())
        for m in more:
            bad = [i for i in Q if S[i] > self.most]
            if not bad:
                break
            print("כתב באריחים", {i: round(S[i], 1) for i in bad}, flush=True)
            new = {i: draw(i, m) for i in bad}
            for i, s in zip(bad, self([new[i] for i in bad])):
                if s < S[i]:
                    Q[i], S[i] = new[i], s
        return Q

    def look(self, im, t=768, o=256):
        from paint_view import tiles

        self.left = sum(s > self.most for s in self([im.crop((x, y, x + t, y + t)) for x, y in tiles(*im.size, t, o)]))
        return im

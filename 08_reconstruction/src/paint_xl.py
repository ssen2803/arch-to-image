"""ציור במודל גדול יותר: Stable Diffusion XL עם ControlNet-depth, מותאם ל-6GB.

מה שחוזר מ-pipe נכנס ל-paint.paint במקום הצינור של SD 1.5, ושאר הקוד לא משתנה.
המשקלים נשמרים ב-8 סיביות, וכל שכבה מומרת ל-16 רק בזמן שהיא מחשבת. ל-SDXL אין מסנן בטיחות משלו, ולכן כל תמונה
עוברת במסנן של SD 1.5.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2] / "03_controlled_generation/src")]
from generate import BASE_MODEL

sys.path.insert(0, str(Path(__file__).parent))  # generate מקדים את התיקייה שלו, ויש בה קובץ אחר בשם fidelity
BASE, VAE, CONTROL = (
    "stabilityai/stable-diffusion-xl-base-1.0",
    "madebyollin/sdxl-vae-fp16-fix",
    "xinsir/controlnet-depth-sdxl-1.0",
)
PIN = {
    BASE: "462165984030d82259a11f4367a4eed129e94a7b",
    VAE: "207b116dae70ace3637169f1ddd2434b91b3a8cd",
    CONTROL: "961552fa2913e3aa82cdfb32cb51bf182d95207c",
}  # הגרסאות שנבדקו
TILE = 1024  # הגודל שעליו המודל אומן


class Painter:
    """צינור של SDXL שמתנהג כמו זה של SD 1.5: יחד עם כל תמונה חוזרת גם התשובה של מסנן הבטיחות."""

    tile = TILE

    def __init__(self, p, guard):
        self.p, self.guard = p, guard

    def __call__(self, **k):
        o = self.p(**k)
        return SimpleNamespace(images=o.images, nsfw_content_detected=self.guard(o.images))


def guard():
    """מסנן הבטיחות של SD 1.5, על המעבד. תמונות -> רשימה של כן ולא."""
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPImageProcessor

    c = (
        StableDiffusionSafetyChecker.from_pretrained(
            BASE_MODEL, subfolder="safety_checker", variant="fp16", use_safetensors=True, local_files_only=True
        )
        .float()
        .eval()
    )
    f = CLIPImageProcessor.from_pretrained(BASE_MODEL, subfolder="feature_extractor", local_files_only=True)

    @torch.no_grad()
    def check(ims):
        return c(
            images=[np.asarray(i, np.float32) / 255 for i in ims], clip_input=f(ims, return_tensors="pt").pixel_values
        )[1]

    return check


def fit(p, device="cuda"):
    """הצינור -> אותו צינור, קטן מספיק ל-6GB: משקלים ב-8 סיביות, רק החלק שעובד נמצא על הכרטיס, והתמונה מפוענחת
    בחלקים."""
    from diffusers import UniPCMultistepScheduler

    p.scheduler = UniPCMultistepScheduler.from_config(p.scheduler.config)
    for m in (p.unet, p.controlnet):
        m.enable_layerwise_casting(
            storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.float16 if device == "cuda" else torch.float32
        )
    p.vae.enable_tiling()
    p.set_progress_bar_config(disable=True)
    if device == "cuda":
        p.enable_model_cpu_offload()
    return p


def folder(name):
    """התיקייה שבה המשקלים שמורים. לא מוריד כלום: אם הם לא במחשב, זו שגיאה שאומרת איך להביא אותם."""
    from huggingface_hub.constants import HF_HUB_CACHE

    d = Path(HF_HUB_CACHE) / f"models--{name.replace('/', '--')}" / "snapshots" / PIN[name]
    if not d.exists():
        raise FileNotFoundError(f"{name} is not on this computer. To get it: hf download {name} --revision {PIN[name]}")
    return str(d)


def pipe():
    from diffusers import AutoencoderKL, ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline

    load = lambda kind, name, **k: kind.from_pretrained(folder(name), dtype=torch.float16, use_safetensors=True, **k)
    return Painter(
        fit(
            load(
                StableDiffusionXLControlNetImg2ImgPipeline,
                BASE,
                variant="fp16",
                vae=load(AutoencoderKL, VAE),
                controlnet=load(ControlNetModel, CONTROL),
            )
        ),
        guard(),
    )

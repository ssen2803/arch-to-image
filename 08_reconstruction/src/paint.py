"""ציור: רינדור + עומק -> Stable Diffusion 1.5 עם ControlNet-depth, במצב img2img. מותאם ל-6GB."""

import sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2] / "03_controlled_generation/src")]
from generate import BASE_MODEL, run_with_retry

sys.path.insert(0, str(Path(__file__).parent))  # generate מקדים את התיקייה שלו, ויש בה קובץ אחר בשם fidelity
STYLE = "archaeological reconstruction illustration, detailed watercolor and ink painting, soft warm sunlight, highly detailed"
NEG = "modern building, car, road, asphalt, glass window, tiled red roof, pitched roof, electricity pole, text, letters, watermark, signature, frame, border, blurry, lowres, deformed, ruins, collapsed wall, photo"


def pipe(controls=("lllyasviel/control_v11f1p_sd15_depth",)):
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, UniPCMultistepScheduler

    c = [
        ControlNetModel.from_pretrained(m, dtype=torch.float16, variant="fp16", use_safetensors=True) for m in controls
    ]
    p = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        BASE_MODEL, controlnet=c if len(c) > 1 else c[0], dtype=torch.float16, variant="fp16", use_safetensors=True
    )
    p.scheduler = UniPCMultistepScheduler.from_config(p.scheduler.config)
    p.enable_model_cpu_offload()
    p.set_progress_bar_config(disable=True)
    return p


def room(p, most=77):
    """בדיקה אם תיאור נכנס למודל הציור יחד עם הסגנון. מה שעובר 77 סימנים נחתך מהסוף, וקודם נעלם הסגנון."""
    t = getattr(getattr(p, "p", p), "tokenizer", None)
    return (lambda s: len(t(f"{s}, {STYLE}", truncation=False)["input_ids"]) <= most) if t else (lambda s: True)


def gentle(p, level):
    """פחות חופש לצייר במקום שאין בו מה לצייר. level: מפה של העוצמה המותרת בכל פיקסל. כל עוד הרעש גדול ממנה,
    אחרי כל צעד הנקודות האלה חוזרות לתמונה המקורית עם הרעש ההתחלתי, ולכן הציור שלהן מתחיל מאוחר יותר.
    גם הזיכרון של UniPC חוזר: הוא מחשב כל נקודה מחדש מהצעד הקודם (last_sample), ובלי זה הוא ביטל את ההחזרה.
    הרעיון: Differential Diffusion (Levin & Fried 2023, arXiv 2306.00950). בלעדיו הופיעו על קרקע ריקה חורבות,
    אנשים ובקתה, ועל קירות חלקים קשתות וחלונות. מחזיר מה להוסיף לקריאה, ופונקציה שמחזירה את הלוח למצבו."""
    lev = torch.nn.functional.max_pool2d(torch.from_numpy(np.ascontiguousarray(level)).float()[None, None], 8)[0, 0]
    s = getattr(p, "p", p).scheduler
    add, start = s.add_noise, {}  # משבצת של 8 פיקסלים מקבלת את החופש של הפיקסל הכי חופשי בה

    def first(z, e, t):
        start.update(z=z, e=e)
        return add(z, e, t)  # הצייר קורא לזה פעם אחת, לפני הצעד הראשון

    def step(q, i, t, kw):
        T, k = s.timesteps, s.step_index
        if k < len(T) and float(T[k]) > 1000 * float(lev.min()):
            m = float(T[k]) > 1000 * lev
            z, e = start["z"], start["e"]
            put = lambda old, new: torch.where(m.to(old.device), new.to(old), old)

            def noisy(k):
                a, b = s._sigma_to_alpha_sigma_t(s.sigmas[k])
                return a.to(z) * z + b.to(z) * e

            kw["latents"], s.last_sample = put(kw["latents"], noisy(k)), put(s.last_sample, noisy(k - 1))
        return kw

    s.add_noise = first
    return dict(callback_on_step_end=step, callback_on_step_end_tensor_inputs=["latents"]), lambda: s.__dict__.pop(
        "add_noise", None
    )


def paint(
    p,
    rgb,
    control,
    prompt,
    strength=0.6,
    seed=0,
    scale=1.0,
    steps=30,
    guidance=7.0,
    avoid="",
    gabled=False,
    never=None,
    level=None,
):
    """gabled: בתמונה יש גג רעפים משופע (כנסייה), ולכן הוא לא ברשימה של מה שאסור לצייר. never: רשימה אחרת
    במקום NEG, לתמונה שאין בה מבנה. level: מפה של העוצמה בכל פיקסל, במקום שהיא קטנה מ-strength (gentle)."""
    more, done = gentle(p, level) if level is not None and level.min() < strength else ({}, lambda: None)
    try:
        im, used = run_with_retry(
            p,
            seed,
            **more,
            prompt=f"{prompt}, {STYLE}",
            negative_prompt=(
                never
                or (
                    NEG.replace("pitched roof, ", "").replace(
                        "tiled red roof, ", "" if "lead roof" not in prompt else "tiled red roof, "
                    )
                    if gabled
                    else NEG
                )
            )
            + avoid,
            image=rgb,
            control_image=control,
            strength=strength,
            num_inference_steps=max(steps, int(steps / strength)),
            guidance_scale=guidance,
            controlnet_conditioning_scale=scale,
        )
        return im
    except RuntimeError as e:
        if "ריקה" not in str(e):
            raise
        print("מסנן הבטיחות פסל את כל הניסיונות, נשאר הרינדור", flush=True)
        return rgb
    finally:
        done()


if __name__ == "__main__":
    O = Path(__file__).parents[1] / "out/house"
    t = time.time()
    p = pipe()
    a = sys.argv[1]
    r, d = Image.open(O / f"rgb{a}.png"), Image.open(O / f"depth{a}.png")
    print("load", round(time.time() - t))
    PR = "aerial view of a Byzantine stone courtyard house in the Negev desert, flat plastered roofs, limestone ashlar walls, inner courtyard with stairs"
    Z = Image.new("RGB", (1536, 1024))
    Z.paste(r, (0, 0))
    for k, s in enumerate((0.45, 0.65, 0.85), 1):
        t = time.time()
        im = paint(p, r, d, PR, s)
        im.save(O / f"paint{a}_{int(s * 100)}.png")
        Z.paste(im, (k % 2 * 768, k // 2 * 512))
        print(s, round(time.time() - t, 1), "s", torch.cuda.max_memory_allocated() >> 20, "MB")
    Z.save(O / "paint_sheet.png")

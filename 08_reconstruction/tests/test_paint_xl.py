"""הצינור של SDXL עם רשתות זעירות ומשקלים אקראיים: בודק את החיבור, לא את הציור. בלי כרטיס מסך ובלי הורדות."""

import sys
from pathlib import Path
import numpy as np, pytest, torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import paint, paint_view, paint_xl as xl


@pytest.fixture(scope="module")
def tiny():
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        EulerDiscreteScheduler,
        StableDiffusionXLControlNetImg2ImgPipeline,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    try:
        tok = CLIPTokenizer.from_pretrained(xl.BASE_MODEL, subfolder="tokenizer", local_files_only=True)
    except OSError:
        pytest.skip("SD 1.5 is not on this computer")
    torch.manual_seed(0)
    net = dict(
        block_out_channels=(32, 64),
        layers_per_block=1,
        attention_head_dim=(2, 4),
        use_linear_projection=True,
        addition_embed_type="text_time",
        addition_time_embed_dim=8,
        transformer_layers_per_block=(1, 1),
        projection_class_embeddings_input_dim=80,
        cross_attention_dim=64,
        norm_num_groups=8,
    )
    u = UNet2DConditionModel(
        sample_size=16,
        in_channels=4,
        out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        **net,
    )
    c = ControlNetModel.from_unet(u, conditioning_embedding_out_channels=(16, 16, 32, 32))
    v = AutoencoderKL(
        block_out_channels=(16, 16, 16, 16),
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        latent_channels=4,
        norm_num_groups=8,
        sample_size=128,
    )
    t = CLIPTextConfig(
        vocab_size=49408,
        hidden_size=32,
        intermediate_size=37,
        num_attention_heads=4,
        num_hidden_layers=3,
        projection_dim=32,
        bos_token_id=49406,
        eos_token_id=49407,
    )
    return StableDiffusionXLControlNetImg2ImgPipeline(
        vae=v,
        text_encoder=CLIPTextModel(t),
        text_encoder_2=CLIPTextModelWithProjection(t),
        tokenizer=tok,
        tokenizer_2=tok,
        unet=u,
        controlnet=c,
        scheduler=EulerDiscreteScheduler(
            beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", steps_offset=1
        ),
    )


def view(w=128, h=128):
    a = np.full((h, w, 3), 190, np.uint8)
    a[h // 4 : h // 2, w // 4 : w // 2] = 90
    return Image.fromarray(a)


def test_it_paints_through_the_same_door_as_before(tiny):
    """אותה פונקציה, אותו גודל, ואותו זרע נותן אותו ציור. המשקלים נשמרים ב-8 סיביות."""
    p = xl.Painter(xl.fit(tiny, "cpu"), lambda ims: [False] * len(ims))
    f = lambda s, k=0.6: np.asarray(paint.paint(p, view(), view(), "a stone house " * 60, k, s, 0.8, 4), int)
    a, b, c = f(0), f(0), f(1)
    assert (
        a.shape == (128, 128, 3)
        and (a == b).all()
        and (a != c).any()
        and torch.float8_e4m3fn in {q.dtype for q in tiny.unet.parameters()}
        and torch.float8_e4m3fn in {q.dtype for q in tiny.controlnet.parameters()}
    )


def test_a_flagged_picture_is_painted_again_and_never_returned(tiny):
    """תמונה שהמסנן פסל לא חוזרת: מנסים זרע אחר, ואם כולן נפסלו נשאר הרינדור."""
    n = []
    first = lambda ims: [n.append(1) or len(n) == 1]
    r = view()
    q = paint.paint(xl.Painter(tiny, first), r, r, "x", 0.6, 0, 0.8, 4)
    assert len(n) == 2 and q is not r
    assert paint.paint(xl.Painter(tiny, lambda ims: [True]), r, r, "x", 0.6, 0, 0.8, 4) is r


def test_the_filter_looks_at_every_picture():
    try:
        g = xl.guard()
    except OSError:
        pytest.skip("SD 1.5 is not on this computer")
    assert [bool(v) for v in g([view(), view(64, 64)])] == [False, False]


def test_tiles_are_as_large_as_the_painter_likes(monkeypatch):
    seen = []
    monkeypatch.setattr(paint_view, "paint", lambda p, rgb, *a, **k: seen.append(rgb.size) or rgb)
    im = view(1536, 1024)
    z = np.full((1024, 1536), 50.0)
    paint_view.tiled(xl.Painter(None, None), im, z, "x", 0.5, 0, 1.0)
    assert seen == [(1024, 1024)] * 2
    seen.clear()
    q = paint_view.tiled(object(), im, z, "x", 0.5, 0, 1.0)
    assert seen == [(768, 768)] * 6 and np.abs(np.asarray(q, int) - np.asarray(im, int)).max() <= 1

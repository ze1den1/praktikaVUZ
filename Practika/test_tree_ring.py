from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import DPMSolverMultistepScheduler

from inverse_stable_diffusion import InversableStableDiffusionPipeline
from optim_utils import (
    set_random_seed,
    get_watermarking_pattern,
    get_watermarking_mask,
    inject_watermark,
    eval_watermark,
    transform_img,
)

MODEL_ID = "sd2-community/stable-diffusion-2-1-base"
SEED = 42
STEPS = 10
DEVICE = "cuda"

OUTPUT_DIR = Path("outputs/tree_ring_test")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Параметры Tree-Ring
args = SimpleNamespace(
    w_seed=999999,
    w_pattern="rand",
    w_mask_shape="circle",
    w_radius=10,
    w_channel=0,
    w_injection="complex",
    w_measurement="l1_complex",
)

prompt = (
    "A highly detailed photograph of a red fox standing "
    "in a snowy pine forest, natural lighting, realistic photography"
)

print("GPU:", torch.cuda.get_device_name(0))

# Загружаем модель
scheduler = DPMSolverMultistepScheduler.from_pretrained(
    MODEL_ID,
    subfolder="scheduler",
)

pipe = InversableStableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    scheduler=scheduler,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
).to(DEVICE)

pipe.set_progress_bar_config(disable=False)

# Создаём целевой паттерн
print("\nСоздаём паттерн Tree-Ring...")
gt_patch = get_watermarking_pattern(pipe, args, DEVICE)

# Получаем одинаковые начальные латенты
set_random_seed(SEED)
initial_latents = pipe.get_random_latents(height=512, width=512)

watermarking_mask = get_watermarking_mask(
    initial_latents, args, DEVICE
)

# Генерация без водяного знака
print("\nГенерация контрольного изображения...")
with torch.inference_mode():
    result_no_w = pipe(
        prompt,
        height=512,
        width=512,
        num_inference_steps=STEPS,
        guidance_scale=7.5,
        latents=initial_latents.clone(),
    )

image_no_w = result_no_w.images[0]
image_no_w.save(OUTPUT_DIR / "without_watermark.png")

# Внедряем Tree-Ring
print("\nВнедряем водяной знак...")
marked_latents = inject_watermark(
    initial_latents.clone(),
    watermarking_mask,
    gt_patch,
    args,
)

# Генерация с водяным знаком
print("\nГенерация маркированного изображения...")
with torch.inference_mode():
    result_w = pipe(
        prompt,
        height=512,
        width=512,
        num_inference_steps=STEPS,
        guidance_scale=7.5,
        latents=marked_latents,
    )

image_w = result_w.images[0]
image_w.save(OUTPUT_DIR / "with_watermark.png")

# Подготавливаем пустой текстовый embedding
text_embeddings = pipe.get_text_embedding("")

# Восстанавливаем латенты контрольного изображения
print("\nОбратная диффузия: контрольное изображение...")
img_no_w = transform_img(image_no_w).unsqueeze(0)
img_no_w = img_no_w.to(dtype=text_embeddings.dtype, device=DEVICE)

with torch.inference_mode():
    image_latents_no_w = pipe.get_image_latents(
        img_no_w, sample=False
    )

    reversed_latents_no_w = pipe.forward_diffusion(
        latents=image_latents_no_w,
        text_embeddings=text_embeddings,
        guidance_scale=1,
        num_inference_steps=STEPS,
    )

# Восстанавливаем латенты маркированного изображения
print("\nОбратная диффузия: маркированное изображение...")
img_w = transform_img(image_w).unsqueeze(0)
img_w = img_w.to(dtype=text_embeddings.dtype, device=DEVICE)

with torch.inference_mode():
    image_latents_w = pipe.get_image_latents(
        img_w, sample=False
    )

    reversed_latents_w = pipe.forward_diffusion(
        latents=image_latents_w,
        text_embeddings=text_embeddings,
        guidance_scale=1,
        num_inference_steps=STEPS,
    )

# Оцениваем водяной знак
no_w_metric, w_metric = eval_watermark(
    reversed_latents_no_w,
    reversed_latents_w,
    watermarking_mask,
    gt_patch,
    args,
)

print("\n" + "=" * 50)
print("РЕЗУЛЬТАТЫ TREE-RING")
print("=" * 50)
print(f"Ошибка без watermark: {no_w_metric:.6f}")
print(f"Ошибка с watermark:   {w_metric:.6f}")
print(f"Отношение ошибок:      {no_w_metric / max(w_metric, 1e-12):.4f}")
print("Ожидаемая тенденция: ошибка с watermark меньше.")
print("Изображения:", OUTPUT_DIR.resolve())

torch.cuda.empty_cache()

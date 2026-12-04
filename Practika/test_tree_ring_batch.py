from pathlib import Path
from types import SimpleNamespace
import csv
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
SEEDS = [42, 123, 456, 789, 2026]
STEPS = 10
DEVICE = "cuda"

OUTPUT_DIR = Path("outputs/tree_ring_batch")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

scheduler = DPMSolverMultistepScheduler.from_pretrained(
    MODEL_ID, subfolder="scheduler"
)

pipe = InversableStableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    scheduler=scheduler,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
).to(DEVICE)

pipe.set_progress_bar_config(disable=False)

print("\nСоздаём паттерн Tree-Ring...")
gt_patch = get_watermarking_pattern(pipe, args, DEVICE)

text_embeddings = pipe.get_text_embedding("")

results = []

for index, seed in enumerate(SEEDS, start=1):
    print(f"\n{'=' * 50}")
    print(f"ЭКСПЕРИМЕНТ {index}/{len(SEEDS)} | SEED = {seed}")
    print("=" * 50)

    set_random_seed(seed)
    initial_latents = pipe.get_random_latents(height=512, width=512)

    watermarking_mask = get_watermarking_mask(
        initial_latents, args, DEVICE
    )

    marked_latents = inject_watermark(
        initial_latents.clone(),
        watermarking_mask,
        gt_patch,
        args,
    )

    print("Генерация контрольного изображения...")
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
    image_no_w.save(OUTPUT_DIR / f"seed_{seed}_without.png")

    print("Генерация маркированного изображения...")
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
    image_w.save(OUTPUT_DIR / f"seed_{seed}_with.png")

    print("Обратная диффузия...")
    img_no_w = transform_img(image_no_w).unsqueeze(0)
    img_no_w = img_no_w.to(dtype=text_embeddings.dtype, device=DEVICE)

    img_w = transform_img(image_w).unsqueeze(0)
    img_w = img_w.to(dtype=text_embeddings.dtype, device=DEVICE)

    with torch.inference_mode():
        latents_no_w = pipe.get_image_latents(img_no_w, sample=False)
        reversed_no_w = pipe.forward_diffusion(
            latents=latents_no_w,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=STEPS,
        )

        latents_w = pipe.get_image_latents(img_w, sample=False)
        reversed_w = pipe.forward_diffusion(
            latents=latents_w,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=STEPS,
        )

    no_w_metric, w_metric = eval_watermark(
        reversed_no_w,
        reversed_w,
        watermarking_mask,
        gt_patch,
        args,
    )

    results.append({
        "seed": seed,
        "no_watermark_error": no_w_metric,
        "watermark_error": w_metric,
        "watermark_detected": w_metric < no_w_metric,
        "error_ratio": no_w_metric / max(w_metric, 1e-12),
    })

    print(f"Ошибка без watermark: {no_w_metric:.6f}")
    print(f"Ошибка с watermark:   {w_metric:.6f}")
    print(f"Обнаружен: {'ДА' if w_metric < no_w_metric else 'НЕТ'}")

    del result_no_w, result_w
    del initial_latents, marked_latents
    del latents_no_w, latents_w, reversed_no_w, reversed_w
    torch.cuda.empty_cache()

csv_path = OUTPUT_DIR / "results.csv"

with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

detected = sum(r["watermark_detected"] for r in results)

print("\n" + "=" * 55)
print("ИТОГИ ПЯТИ ЭКСПЕРИМЕНТОВ")
print("=" * 55)

for r in results:
    print(
        f"Seed {r['seed']}: "
        f"без={r['no_watermark_error']:.4f} | "
        f"с={r['watermark_error']:.4f} | "
        f"{'ОБНАРУЖЕН' if r['watermark_detected'] else 'НЕ ОБНАРУЖЕН'}"
    )

print(f"\nУспешных обнаружений: {detected}/{len(results)}")
print("CSV:", csv_path.resolve())
print("Изображения:", OUTPUT_DIR.resolve())

del pipe
torch.cuda.empty_cache()

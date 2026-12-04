from pathlib import Path
from types import SimpleNamespace
from io import BytesIO
import csv

import numpy as np
import torch
from PIL import Image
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

OUTPUT_DIR = Path("outputs/tree_ring_attacks")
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


def jpeg_attack(image, quality):
    """JPEG compression without temporary files."""
    buffer = BytesIO()
    image.convert("RGB").save(
        buffer, format="JPEG", quality=quality
    )
    buffer.seek(0)
    return Image.open(buffer).convert("RGB").copy()


def vae_attack(image, pipe):
    """One VAE encode/decode roundtrip."""
    tensor = transform_img(image).unsqueeze(0)
    tensor = tensor.to(device=DEVICE, dtype=pipe.vae.dtype)

    with torch.inference_mode():
        encoded = pipe.vae.encode(tensor).latent_dist.mode()
        encoded = encoded * pipe.vae.config.scaling_factor

        decoded = pipe.vae.decode(
            encoded / pipe.vae.config.scaling_factor
        ).sample

    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    array = (
        decoded[0].permute(1, 2, 0)
        .cpu().numpy() * 255
    ).round().astype(np.uint8)

    return Image.fromarray(array)


def reverse_image(image, pipe, text_embeddings):
    tensor = transform_img(image).unsqueeze(0)
    tensor = tensor.to(
        device=DEVICE,
        dtype=text_embeddings.dtype
    )

    with torch.inference_mode():
        image_latents = pipe.get_image_latents(
            tensor, sample=False
        )

        reversed_latents = pipe.forward_diffusion(
            latents=image_latents,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=STEPS,
        )

    return reversed_latents.float()


def evaluate_pair(
    image_no_w,
    image_w,
    pipe,
    text_embeddings,
    watermarking_mask,
    gt_patch,
):
    reversed_no_w = reverse_image(
        image_no_w, pipe, text_embeddings
    )
    reversed_w = reverse_image(
        image_w, pipe, text_embeddings
    )

    # FFT и сравнение выполняются в float32.
    no_w_metric, w_metric = eval_watermark(
        reversed_no_w,
        reversed_w,
        watermarking_mask,
        gt_patch,
        args,
    )

    return no_w_metric, w_metric


def main():
    print("GPU:", torch.cuda.get_device_name(0))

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

    text_embeddings = pipe.get_text_embedding("")

    results = []

    conditions = [
        "original",
        "jpeg_q90",
        "jpeg_q70",
        "vae_roundtrip",
    ]

    for index, seed in enumerate(SEEDS, start=1):
        print("\n" + "=" * 55)
        print(f"SEED {seed} | {index}/{len(SEEDS)}")
        print("=" * 55)

        set_random_seed(seed)

        initial_latents = pipe.get_random_latents(
            height=512, width=512
        )

        watermarking_mask = get_watermarking_mask(
            initial_latents, args, DEVICE
        )

        # Паттерн и внедрение в float32 для точности FFT.
        gt_patch = get_watermarking_pattern(
            pipe,
            args,
            DEVICE,
            shape=tuple(initial_latents.shape),
        )

        marked_latents = inject_watermark(
            initial_latents.float().clone(),
            watermarking_mask,
            gt_patch,
            args,
        ).to(dtype=initial_latents.dtype)

        print("Генерация без watermark...")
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

        print("Генерация с watermark...")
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

        # Сохраняем оригинальную пару.
        image_no_w.save(
            OUTPUT_DIR / f"seed_{seed}_original_no_w.png"
        )
        image_w.save(
            OUTPUT_DIR / f"seed_{seed}_original_w.png"
        )

        # Формируем варианты атак.
        attack_pairs = {
            "original": (image_no_w, image_w),
            "jpeg_q90": (
                jpeg_attack(image_no_w, 90),
                jpeg_attack(image_w, 90),
            ),
            "jpeg_q70": (
                jpeg_attack(image_no_w, 70),
                jpeg_attack(image_w, 70),
            ),
            "vae_roundtrip": (
                vae_attack(image_no_w, pipe),
                vae_attack(image_w, pipe),
            ),
        }

        for condition in conditions:
            print(f"\nПроверка: {condition}")

            attacked_no_w, attacked_w = attack_pairs[condition]

            # Сохраняем изображения после атак.
            condition_dir = OUTPUT_DIR / condition
            condition_dir.mkdir(exist_ok=True)

            attacked_no_w.save(
                condition_dir / f"seed_{seed}_no_w.png"
            )
            attacked_w.save(
                condition_dir / f"seed_{seed}_w.png"
            )

            no_w_error, w_error = evaluate_pair(
                attacked_no_w,
                attacked_w,
                pipe,
                text_embeddings,
                watermarking_mask,
                gt_patch,
            )

            detected = w_error < no_w_error

            results.append({
                "seed": seed,
                "condition": condition,
                "no_watermark_error": no_w_error,
                "watermark_error": w_error,
                "watermark_detected": detected,
                "error_ratio": (
                    no_w_error / max(w_error, 1e-12)
                ),
            })

            print(f"Без watermark: {no_w_error:.6f}")
            print(f"С watermark:   {w_error:.6f}")
            print(
                "Обнаружен:",
                "ДА" if detected else "НЕТ"
            )

        del result_no_w, result_w
        del initial_latents, marked_latents
        torch.cuda.empty_cache()

    # CSV с результатами.
    csv_path = OUTPUT_DIR / "attack_results.csv"

    with open(
        csv_path, "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    # Итоговая таблица по условиям.
    print("\n" + "=" * 65)
    print("ИТОГИ ПО ТИПАМ ИСКАЖЕНИЙ")
    print("=" * 65)

    for condition in conditions:
        subset = [
            row for row in results
            if row["condition"] == condition
        ]

        detected_count = sum(
            row["watermark_detected"] for row in subset
        )

        avg_no_w = np.mean([
            row["no_watermark_error"] for row in subset
        ])

        avg_w = np.mean([
            row["watermark_error"] for row in subset
        ])

        print(f"\n{condition}")
        print(f"Средняя ошибка без watermark: {avg_no_w:.4f}")
        print(f"Средняя ошибка с watermark:   {avg_w:.4f}")
        print(
            f"Обнаружений: {detected_count}/{len(subset)}"
        )

    print("\nCSV:", csv_path.resolve())
    print("Изображения:", OUTPUT_DIR.resolve())

    del pipe
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()


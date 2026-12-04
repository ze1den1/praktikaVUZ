from pathlib import Path
from io import BytesIO
import csv

import numpy as np
import torch
from PIL import Image
from diffusers import DPMSolverMultistepScheduler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from inverse_stable_diffusion import InversableStableDiffusionPipeline
from optim_utils import (
    set_random_seed, get_watermarking_pattern, get_watermarking_mask,
    inject_watermark, transform_img,
)

# Engineering pilot. Increase N_PAIRS before final scientific reporting.
MODEL_ID = "sd2-community/stable-diffusion-2-1-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_PAIRS = 100
BASE_SEED = 30000
SPLIT_SEED = 20261124
VALIDATION_FRACTION = 0.5
STEPS = 10
IMAGE_SIZE = 512
GUIDANCE_SCALE = 7.5
TARGET_FPR = 0.01
OUTPUT_DIR = Path("outputs/tree_ring_classifier")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ("original", "jpeg_q90", "jpeg_q70", "vae_roundtrip")
PROMPTS = [
    "A highly detailed photograph of a red fox in a snowy pine forest",
    "A cinematic photograph of a lighthouse on a rocky coast at sunset",
    "A realistic photograph of a small wooden cabin beside an alpine lake",
    "A close-up photograph of a monarch butterfly on a purple flower",
    "A documentary photograph of a busy street market in the rain",
    "A realistic photograph of a vintage train crossing a stone bridge",
    "A detailed photograph of a white horse standing in a green meadow",
    "A landscape photograph of dramatic mountains beneath cloudy skies",
    "A macro photograph of a dew-covered spider web in morning light",
    "A realistic photograph of a sailboat in a calm blue harbor",
    "A photograph of an old library with tall wooden bookshelves",
    "A wildlife photograph of an owl perched on a tree branch",
    "A realistic photograph of a red bicycle leaning against a brick wall",
    "A photograph of a field of sunflowers under a bright sky",
    "A cinematic photograph of a quiet snowy village at dusk",
    "A detailed photograph of a ceramic cup on a wooden table",
    "A realistic photograph of a waterfall in a dense green forest",
    "A street photograph of colorful houses on a narrow European lane",
    "A photograph of a brown bear walking through a forest",
    "A realistic photograph of a modern glass building at sunrise",
]

ARGS = type("Args", (), {
    "w_seed": 999999, "w_pattern": "rand", "w_mask_shape": "circle",
    "w_radius": 10, "w_channel": 0, "w_injection": "complex",
    "w_measurement": "l1_complex",
})()


def jpeg_attack(image, quality):
    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB").copy()


def vae_attack(image, pipe):
    tensor = transform_img(image).unsqueeze(0).to(
        device=DEVICE, dtype=pipe.vae.dtype
    )
    with torch.inference_mode():
        encoded = pipe.vae.encode(tensor).latent_dist.mode()
        encoded = encoded * pipe.vae.config.scaling_factor
        decoded = pipe.vae.decode(
            encoded / pipe.vae.config.scaling_factor
        ).sample
    decoded = (decoded / 2 + 0.5).clamp(0, 1)
    array = (
            decoded[0].permute(1, 2, 0).float().cpu().numpy() * 255
    ).round().astype(np.uint8)
    return Image.fromarray(array)


def make_attacks(image, pipe):
    return {
        "original": image,
        "jpeg_q90": jpeg_attack(image, 90),
        "jpeg_q70": jpeg_attack(image, 70),
        "vae_roundtrip": vae_attack(image, pipe),
    }


def reverse_image(image, pipe, text_embeddings):
    tensor = transform_img(image, target_size=IMAGE_SIZE).unsqueeze(0)
    tensor = tensor.to(device=DEVICE, dtype=text_embeddings.dtype)
    with torch.inference_mode():
        image_latents = pipe.get_image_latents(tensor, sample=False)
        recovered = pipe.forward_diffusion(
            latents=image_latents,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=STEPS,
        )
    return recovered.float()


def score_one_image(image, pipe, text_embeddings, mask, target_patch):
    """Independent per-image Tree-Ring error; lower means more likely marked."""
    recovered = reverse_image(image, pipe, text_embeddings)
    with torch.inference_mode():
        recovered_fft = torch.fft.fftshift(
            torch.fft.fft2(recovered), dim=(-1, -2)
        )
        return float(torch.abs(
            recovered_fft[mask] - target_patch[mask]
        ).mean().item())


def make_pair_split(n_pairs):
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(n_pairs)
    n_val = max(2, int(round(n_pairs * VALIDATION_FRACTION)))
    n_val = min(n_val, n_pairs - 2)
    val_ids = set(int(x) for x in order[:n_val])
    return {
        i: ("validation" if i in val_ids else "test")
        for i in range(n_pairs)
    }


def select_validation_threshold(y_val, errors_val):
    # sklearn expects larger scores to indicate the positive class.
    fpr, tpr, thresholds = roc_curve(y_val, -errors_val, pos_label=1)
    eligible = np.flatnonzero(fpr <= TARGET_FPR)
    if len(eligible) == 0:
        raise RuntimeError("Could not select a validation threshold.")
    best = eligible[np.argmax(tpr[eligible])]
    # Convert threshold from (-error) back to the original error direction.
    return float(-thresholds[best])


def evaluate_condition(rows, condition):
    subset = [r for r in rows if r["condition"] == condition]
    val = [r for r in subset if r["split"] == "validation"]
    test = [r for r in subset if r["split"] == "test"]

    y_val = np.asarray([r["label"] for r in val], dtype=int)
    e_val = np.asarray([r["score"] for r in val], dtype=float)
    y_test = np.asarray([r["label"] for r in test], dtype=int)
    e_test = np.asarray([r["score"] for r in test], dtype=float)

    if len(np.unique(y_val)) != 2 or len(np.unique(y_test)) != 2:
        raise RuntimeError(
            f"{condition}: both classes must be present in validation and test."
        )

    threshold = select_validation_threshold(y_val, e_val)
    predictions = (e_test <= threshold).astype(int)
    test_fpr = float(np.mean(predictions[y_test == 0] == 1))
    test_tpr = float(np.mean(predictions[y_test == 1] == 1))

    return {
        "condition": condition,
        "n_validation": len(val),
        "n_test": len(test),
        "validation_error_threshold": threshold,
        "test_roc_auc": float(roc_auc_score(y_test, -e_test)),
        "test_pr_auc": float(average_precision_score(y_test, -e_test)),
        "test_tpr_at_validation_threshold": test_tpr,
        "test_fpr_at_validation_threshold": test_fpr,
        "target_fpr": TARGET_FPR,
    }


def main():
    print("Device:", DEVICE)
    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        MODEL_ID, subfolder="scheduler"
    )
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        scheduler=scheduler,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(DEVICE)
    pipe.set_progress_bar_config(disable=True)

    # Detection assumes the original text prompt is unknown.
    text_embeddings = pipe.get_text_embedding("")
    split_by_pair = make_pair_split(N_PAIRS)
    rows = []

    for pair_id in range(N_PAIRS):
        seed = BASE_SEED + pair_id
        prompt_id = pair_id % len(PROMPTS)
        prompt = PROMPTS[prompt_id]
        split = split_by_pair[pair_id]
        print(
            f"\nPair {pair_id + 1}/{N_PAIRS}; seed={seed}; split={split}"
        )

        set_random_seed(seed)
        initial_latents = pipe.get_random_latents(
            height=IMAGE_SIZE, width=IMAGE_SIZE
        )
        mask = get_watermarking_mask(initial_latents, ARGS, DEVICE)
        target_patch = get_watermarking_pattern(
            pipe, ARGS, DEVICE, shape=tuple(initial_latents.shape)
        )
        marked_latents = inject_watermark(
            initial_latents.float().clone(), mask, target_patch, ARGS
        ).to(dtype=initial_latents.dtype)

        with torch.inference_mode():
            image_no_w = pipe(
                prompt, height=IMAGE_SIZE, width=IMAGE_SIZE,
                num_inference_steps=STEPS, guidance_scale=GUIDANCE_SCALE,
                latents=initial_latents.clone(),
            ).images[0]
            image_w = pipe(
                prompt, height=IMAGE_SIZE, width=IMAGE_SIZE,
                num_inference_steps=STEPS, guidance_scale=GUIDANCE_SCALE,
                latents=marked_latents,
            ).images[0]

        attacked_no_w = make_attacks(image_no_w, pipe)
        attacked_w = make_attacks(image_w, pipe)

        for condition in CONDITIONS:
            print(f"  scoring {condition}")
            # Each image is scored on its own; its paired image is not passed
            # to the detector and cannot influence its score.
            score_no_w = score_one_image(
                attacked_no_w[condition], pipe, text_embeddings, mask, target_patch
            )
            score_w = score_one_image(
                attacked_w[condition], pipe, text_embeddings, mask, target_patch
            )
            common = {
                "pair_id": pair_id,
                "seed": seed,
                "prompt_id": prompt_id,
                "condition": condition,
                "split": split,
            }
            rows.append({**common, "label": 0, "score": score_no_w})
            rows.append({**common, "label": 1, "score": score_w})
            print(f"    no watermark={score_no_w:.5f}; watermark={score_w:.5f}")

        del initial_latents, marked_latents
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    scores_path = OUTPUT_DIR / "image_scores.csv"
    with scores_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summaries = [evaluate_condition(rows, c) for c in CONDITIONS]
    summary_path = OUTPUT_DIR / "metrics_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nHELD-OUT TEST RESULTS (threshold selected on validation)")
    for item in summaries:
        print(f"\n{item['condition']}")
        print(f"  ROC-AUC: {item['test_roc_auc']:.4f}")
        print(f"  PR-AUC:  {item['test_pr_auc']:.4f}")
        print(
            "  TPR at validation threshold: "
            f"{item['test_tpr_at_validation_threshold']:.4f}"
        )
        print(
            "  FPR at validation threshold: "
            f"{item['test_fpr_at_validation_threshold']:.4f}"
        )
        print(
            f"  Validation error threshold: "
            f"{item['validation_error_threshold']:.6f}"
        )

    print("\nImage-level scores:", scores_path.resolve())
    print("Metrics summary:", summary_path.resolve())
    print(
        "\nPILOT WARNING: with N_PAIRS=100 and a 50/50 split, the test set "
        "contains only 50 unmarked images per condition. This is not enough "
        "for a reliable 1% FPR estimate. Increase N_PAIRS substantially "
        "before using these numbers as final research results."
    )

    del pipe
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

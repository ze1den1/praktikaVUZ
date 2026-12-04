"""
Tree-Ring large-scale evaluation.

Each image is scored independently. The detector score is the mean complex
Fourier error inside the keyed watermark mask; lower scores indicate stronger
evidence for the watermark.

The split is performed by pair_id, so the marked and unmarked members of a
matched pair always remain in the same split. Thresholds are selected on
validation only. Test metrics and pair-level bootstrap confidence intervals
are then calculated without tuning on test.

IMPORTANT:
- Default N_PAIRS=2000 gives 1000 validation pairs and 1000 test pairs.
- This means 1000 unmarked test images per condition, the minimum practical
  scale for a coarse empirical 1% FPR estimate. More is preferable.
- This is still an SD2.1 self-generated negative-control experiment, not
  generalization to arbitrary real-world images.
"""

from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import csv
import json
import random

import numpy as np
import torch
from PIL import Image
from diffusers import DPMSolverMultistepScheduler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from inverse_stable_diffusion import InversableStableDiffusionPipeline
from optim_utils import (
    set_random_seed,
    get_watermarking_pattern,
    get_watermarking_mask,
    inject_watermark,
    transform_img,
)


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

MODEL_ID = "sd2-community/stable-diffusion-2-1-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Final-scale default. For a short smoke test, temporarily set this to 20.
N_PAIRS = 2000
BASE_SEED = 30000
SPLIT_SEED = 20261124
VALIDATION_FRACTION = 0.5

STEPS = 10
IMAGE_SIZE = 512
GUIDANCE_SCALE = 7.5
TARGET_FPR = 0.01
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20261125
LOG_EVERY_PAIRS = 50  # progress message frequency; set 0 to disable

OUTPUT_DIR = Path("outputs/tree_ring_large_eval")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = ("original", "jpeg_q90", "jpeg_q70", "vae_roundtrip")

# Fixed prompt bank. Prompt IDs are recorded in the CSV.
# For the final study, freeze this list and document it in the report.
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
    "w_seed": 999999,
    "w_pattern": "rand",
    "w_mask_shape": "circle",
    "w_radius": 10,
    "w_channel": 0,
    "w_injection": "complex",
    "w_measurement": "l1_complex",
})()


# ---------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------

def jpeg_attack(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def vae_attack(image: Image.Image, pipe) -> Image.Image:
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
        decoded[0].permute(1, 2, 0).float().cpu().numpy() * 255
    ).round().astype(np.uint8)
    return Image.fromarray(array)


def make_attacks(image: Image.Image, pipe) -> dict:
    return {
        "original": image,
        "jpeg_q90": jpeg_attack(image, 90),
        "jpeg_q70": jpeg_attack(image, 70),
        "vae_roundtrip": vae_attack(image, pipe),
    }


# ---------------------------------------------------------------------
# Independent image-level detector
# ---------------------------------------------------------------------

def reverse_image(image: Image.Image, pipe, text_embeddings):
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


def score_one_image(
    image: Image.Image,
    pipe,
    text_embeddings,
    watermark_mask,
    target_patch,
) -> float:
    """One image -> one score. Lower score means more watermark-like."""
    recovered = reverse_image(image, pipe, text_embeddings)

    with torch.inference_mode():
        recovered_fft = torch.fft.fftshift(
            torch.fft.fft2(recovered), dim=(-1, -2)
        )
        score = torch.abs(
            recovered_fft[watermark_mask] - target_patch[watermark_mask]
        ).mean().item()

    return float(score)


# ---------------------------------------------------------------------
# Reproducible pair split
# ---------------------------------------------------------------------

def make_pair_split(n_pairs: int) -> dict:
    if n_pairs < 4:
        raise ValueError("N_PAIRS must be at least 4.")

    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(n_pairs)
    n_validation = int(round(n_pairs * VALIDATION_FRACTION))
    n_validation = min(max(n_validation, 2), n_pairs - 2)

    validation_ids = set(int(x) for x in order[:n_validation])
    return {
        pair_id: (
            "validation" if pair_id in validation_ids else "test"
        )
        for pair_id in range(n_pairs)
    }


# ---------------------------------------------------------------------
# Metrics and pair-level bootstrap
# ---------------------------------------------------------------------

def choose_threshold(y_validation, errors_validation) -> float:
    """
    Select the error threshold on validation only.
    Prediction rule: error <= threshold => watermark present.
    """
    fpr, tpr, thresholds = roc_curve(
        y_validation, -errors_validation, pos_label=1
    )
    eligible = np.flatnonzero(fpr <= TARGET_FPR)
    if len(eligible) == 0:
        raise RuntimeError("No validation threshold satisfies target FPR.")

    best_index = eligible[np.argmax(tpr[eligible])]
    return float(-thresholds[best_index])


def calculate_metrics(y_true, errors, threshold):
    predictions = (errors <= threshold).astype(int)
    negatives = (y_true == 0)
    positives = (y_true == 1)

    return {
        "roc_auc": float(roc_auc_score(y_true, -errors)),
        "pr_auc": float(average_precision_score(y_true, -errors)),
        "tpr_at_validation_threshold": float(
            np.mean(predictions[positives] == 1)
        ),
        "fpr_at_validation_threshold": float(
            np.mean(predictions[negatives] == 1)
        ),
    }


def bootstrap_pair_indices(n_pairs, rng):
    """Resample pair IDs, preserving one positive and one negative per pair."""
    return rng.integers(0, n_pairs, size=n_pairs)


def evaluate_one_condition(rows, condition):
    subset = [row for row in rows if row["condition"] == condition]

    val_pairs = sorted({
        int(row["pair_id"])
        for row in subset
        if row["split"] == "validation"
    })
    test_pairs = sorted({
        int(row["pair_id"])
        for row in subset
        if row["split"] == "test"
    })

    # Build a lookup once. Iterating over sampled IDs (rather than making
    # a set) is essential: bootstrap samples must retain duplicate draws.
    rows_by_pair = {}
    for row in subset:
        rows_by_pair.setdefault(int(row["pair_id"]), []).append(row)
    for pair_rows in rows_by_pair.values():
        pair_rows.sort(key=lambda r: int(r["label"]))

    def arrays_for_pairs(pair_ids):
        selected = []
        for pair_id in pair_ids:
            selected.extend(rows_by_pair[int(pair_id)])
        y = np.asarray([int(r["label"]) for r in selected], dtype=int)
        errors = np.asarray([float(r["score"]) for r in selected], dtype=float)
        return y, errors

    y_val, e_val = arrays_for_pairs(val_pairs)
    y_test, e_test = arrays_for_pairs(test_pairs)

    threshold = choose_threshold(y_val, e_val)
    point = calculate_metrics(y_test, e_test, threshold)

    rng = np.random.default_rng(
        BOOTSTRAP_SEED + CONDITIONS.index(condition)
    )
    bootstrap_values = {
        "roc_auc": [],
        "pr_auc": [],
        "tpr_at_validation_threshold": [],
        "fpr_at_validation_threshold": [],
    }

    # Resample validation and test pairs independently, with replacement.
    # Duplicate sampled pairs are retained. Threshold is recalibrated on
    # each validation bootstrap, never on test.
    val_pair_count = len(val_pairs)
    test_pair_count = len(test_pairs)

    for _ in range(BOOTSTRAP_REPLICATES):
        val_sample_positions = bootstrap_pair_indices(val_pair_count, rng)
        test_sample_positions = bootstrap_pair_indices(test_pair_count, rng)

        sampled_val_ids = [val_pairs[i] for i in val_sample_positions]
        sampled_test_ids = [test_pairs[i] for i in test_sample_positions]

        y_val_b, e_val_b = arrays_for_pairs(sampled_val_ids)
        y_test_b, e_test_b = arrays_for_pairs(sampled_test_ids)

        try:
            threshold_b = choose_threshold(y_val_b, e_val_b)
            metrics_b = calculate_metrics(y_test_b, e_test_b, threshold_b)
        except ValueError:
            continue

        for metric_name, value in metrics_b.items():
            bootstrap_values[metric_name].append(value)

    result = {
        "condition": condition,
        "validation_pairs": len(val_pairs),
        "test_pairs": len(test_pairs),
        "validation_threshold_error": threshold,
        "target_fpr": TARGET_FPR,
        "bootstrap_replicates_requested": BOOTSTRAP_REPLICATES,
        "bootstrap_replicates_valid": min(
            len(values) for values in bootstrap_values.values()
        ),
    }

    for metric_name, value in point.items():
        samples = np.asarray(bootstrap_values[metric_name], dtype=float)
        if len(samples) >= 20:
            lower, upper = np.percentile(samples, [2.5, 97.5])
        else:
            lower, upper = float("nan"), float("nan")

        result[f"test_{metric_name}"] = value
        result[f"test_{metric_name}_ci95_low"] = float(lower)
        result[f"test_{metric_name}_ci95_high"] = float(upper)

    return result


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("WARNING: CUDA unavailable; CPU execution will be very slow.")

    if N_PAIRS < 2000:
        print(
            "WARNING: N_PAIRS is below 2000. The held-out test set will "
            "contain fewer than 1000 unmarked images."
        )

    config = {
        "model_id": MODEL_ID,
        "device": DEVICE,
        "n_pairs": N_PAIRS,
        "base_seed": BASE_SEED,
        "split_seed": SPLIT_SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "steps": STEPS,
        "image_size": IMAGE_SIZE,
        "guidance_scale": GUIDANCE_SCALE,
        "target_fpr": TARGET_FPR,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "conditions": list(CONDITIONS),
        "prompts": PROMPTS,
        "watermark": {
            "w_seed": ARGS.w_seed,
            "w_pattern": ARGS.w_pattern,
            "w_mask_shape": ARGS.w_mask_shape,
            "w_radius": ARGS.w_radius,
            "w_channel": ARGS.w_channel,
            "w_injection": ARGS.w_injection,
            "w_measurement": ARGS.w_measurement,
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Third-party SD2.1 mirror; record exact model revision and "
            "file hashes separately before final publication."
        ),
    }

    config_path = OUTPUT_DIR / "experiment_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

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

    # The detector is evaluated with an empty prompt embedding, i.e. it
    # does not receive the generation prompt at detection time.
    text_embeddings = pipe.get_text_embedding("")

    split_by_pair = make_pair_split(N_PAIRS)
    scores_path = OUTPUT_DIR / "image_scores.csv"

    fieldnames = [
        "pair_id", "seed", "prompt_id", "condition",
        "split", "label", "score",
    ]

    # Checkpoint after every pair, so a long run does not lose all scores
    # if the process is interrupted. A fresh run starts a fresh CSV.
    with scores_path.open("w", newline="", encoding="utf-8-sig") as score_file:
        writer = csv.DictWriter(score_file, fieldnames=fieldnames)
        writer.writeheader()
        score_file.flush()

        for pair_id in range(N_PAIRS):
            seed = BASE_SEED + pair_id
            prompt_id = pair_id % len(PROMPTS)
            prompt = PROMPTS[prompt_id]
            split = split_by_pair[pair_id]

            if LOG_EVERY_PAIRS and (
                (pair_id + 1) % LOG_EVERY_PAIRS == 0
                or pair_id == 0
                or pair_id + 1 == N_PAIRS
            ):
                print(
                    f"Progress: {pair_id + 1}/{N_PAIRS} pairs "
                    f"({(pair_id + 1) / N_PAIRS:.0%})"
                )

            set_random_seed(seed)
            initial_latents = pipe.get_random_latents(
                height=IMAGE_SIZE, width=IMAGE_SIZE
            )

            watermark_mask = get_watermarking_mask(
                initial_latents, ARGS, DEVICE
            )
            target_patch = get_watermarking_pattern(
                pipe,
                ARGS,
                DEVICE,
                shape=tuple(initial_latents.shape),
            )

            marked_latents = inject_watermark(
                initial_latents.float().clone(),
                watermark_mask,
                target_patch,
                ARGS,
            ).to(dtype=initial_latents.dtype)

            with torch.inference_mode():
                image_no_w = pipe(
                    prompt,
                    height=IMAGE_SIZE,
                    width=IMAGE_SIZE,
                    num_inference_steps=STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    latents=initial_latents.clone(),
                ).images[0]

                image_w = pipe(
                    prompt,
                    height=IMAGE_SIZE,
                    width=IMAGE_SIZE,
                    num_inference_steps=STEPS,
                    guidance_scale=GUIDANCE_SCALE,
                    latents=marked_latents,
                ).images[0]

            attacked_no_w = make_attacks(image_no_w, pipe)
            attacked_w = make_attacks(image_w, pipe)

            pair_rows = []
            for condition in CONDITIONS:
                # The two images are evaluated separately.
                score_no_w = score_one_image(
                    attacked_no_w[condition],
                    pipe,
                    text_embeddings,
                    watermark_mask,
                    target_patch,
                )
                score_w = score_one_image(
                    attacked_w[condition],
                    pipe,
                    text_embeddings,
                    watermark_mask,
                    target_patch,
                )

                common = {
                    "pair_id": pair_id,
                    "seed": seed,
                    "prompt_id": prompt_id,
                    "condition": condition,
                    "split": split,
                }
                pair_rows.append({
                    **common, "label": 0, "score": score_no_w
                })
                pair_rows.append({
                    **common, "label": 1, "score": score_w
                })

            writer.writerows(pair_rows)
            score_file.flush()

            del initial_latents, marked_latents
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    # Reload exact persisted rows before computing metrics.
    rows = []
    with scores_path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    summaries = [
        evaluate_one_condition(rows, condition)
        for condition in CONDITIONS
    ]

    summary_path = OUTPUT_DIR / "metrics_summary_with_ci.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(summaries[0].keys())
        )
        writer.writeheader()
        writer.writerows(summaries)

    print("\nHELD-OUT TEST RESULTS")
    print("Thresholds were selected on validation only.")
    for result in summaries:
        print(f"\n{result['condition']}")
        for metric in (
            "roc_auc",
            "pr_auc",
            "tpr_at_validation_threshold",
            "fpr_at_validation_threshold",
        ):
            value = result[f"test_{metric}"]
            low = result[f"test_{metric}_ci95_low"]
            high = result[f"test_{metric}_ci95_high"]
            print(f"  {metric}: {value:.4f} (95% CI {low:.4f}, {high:.4f})")
        print(
            f"  validation threshold: "
            f"{result['validation_threshold_error']:.6f}"
        )

    print("\nSaved:")
    print("  Image-level scores:", scores_path.resolve())
    print("  Metrics + 95% CI:", summary_path.resolve())
    print("  Experiment config:", config_path.resolve())

    print(
        "\nInterpretation note: test TPR/FPR are measured at a threshold "
        "calibrated on validation to target 1% FPR. The observed test FPR "
        "may differ from 1%; do not tune the threshold on test."
    )
    print(
        "Scope note: negatives are unwatermarked SD2.1 outputs. This does "
        "not establish performance on real photographs or images from "
        "other generators."
    )

    del pipe
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

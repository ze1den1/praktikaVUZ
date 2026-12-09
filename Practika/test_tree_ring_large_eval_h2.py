"""Tree-Ring large-scale evaluation WITH the Crack-in-the-Bark attack [11].
This is test_tree_ring_large_eval.py from the project, extended with one new
condition, "crack_in_bark" (the surrogate+PGD attack of Lin & Juarez, USENIX
Security 2025). Everything else — matched-pair design, pair-level split,
validation-only threshold selection, metrics, pair-level bootstrap, CSV
checkpointing — is unchanged so results are directly comparable to the baseline.
H2 (Tree-Ring) read-out:
  "original"   = detection BEFORE attack   (= the clean baseline)
  "crack_in_bark" = detection AFTER the [11] attack
  criterion: TPR@validation-threshold (and ROC-AUC) of "crack_in_bark" < "original"
The existing "vae_roundtrip" condition is the plain encode/decode roundtrip that
[11] identifies as the weaker "regenerative" attack; keeping it shows the gap
between the weak and the [11] attacks.
configs/experiment.yaml disables SynthID (spring stage), so this script covers
only the Tree-Ring arm of H2.
"""
import os
os.environ["HF_HOME"] = r"D:\huggingface_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"D:\huggingface_cache\hub"

import safetensors.torch as _st

def _load_file_nommap(path, device="cpu", **kwargs):
    with open(path, "rb") as f:
        data = f.read()
    sd = _st.load(data)
    if device != "cpu":
        sd = {k: v.to(device) for k, v in sd.items()}
    return sd

_st.load_file = _load_file_nommap
# === ИСПРАВЛЕНИЕ 1: Добавляем external в sys.path ДО всех импортов ===
import sys
from pathlib import Path
_external_dir = Path(__file__).parent / "external"
if _external_dir.exists():
    sys.path.insert(0, str(_external_dir))
else:
    raise FileNotFoundError(f"Папка 'external' не найдена: {_external_dir}")
# ================================================================

from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import csv
import json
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
from tree_ring_crack_in_bark import (
    ARGS,
    generate_surrogate_training_set,
    train_surrogate,
    load_surrogate,
    compute_budget,
    crack_in_bark_attack,
    SURROGATE_CKPT,
)


# Experiment configuration
# ---------------------------------------------------------------------
MODEL_ID = "sd2-community/stable-diffusion-2-1-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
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
SURROGATE_TRAIN_PAIRS = 2000
SURROGATE_BASE_SEED = 40000
OUTPUT_DIR = Path("outputs/tree_ring_large_eval_h2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CONDITIONS = ("original", "jpeg_q90", "jpeg_q70", "vae_roundtrip", "crack_in_bark")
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

def make_attacks(image: Image.Image, pipe, surrogate=None, delta=None) -> dict:
    attacks = {
        "original": image,
        "jpeg_q90": jpeg_attack(image, 90),
        "jpeg_q70": jpeg_attack(image, 70),
        "vae_roundtrip": vae_attack(image, pipe),
    }
    if surrogate is not None and delta is not None:
        attacks["crack_in_bark"] = crack_in_bark_attack(
            image, pipe, surrogate, delta, device=DEVICE
        )
    return attacks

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

def score_one_image(image, pipe, text_embeddings, watermark_mask, target_patch) -> float:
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
        pair_id: ("validation" if pair_id in validation_ids else "test")
        for pair_id in range(n_pairs)
    }

# ---------------------------------------------------------------------
# Metrics and pair-level bootstrap
# ---------------------------------------------------------------------
def choose_threshold(y_validation, errors_validation) -> float:
    fpr, tpr, thresholds = roc_curve(y_validation, -errors_validation, pos_label=1)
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
        "tpr_at_validation_threshold": float(np.mean(predictions[positives] == 1)),
        "fpr_at_validation_threshold": float(np.mean(predictions[negatives] == 1)),
    }

def bootstrap_pair_indices(n_pairs, rng):
    return rng.integers(0, n_pairs, size=n_pairs)

def evaluate_one_condition(rows, condition):
    subset = [row for row in rows if row["condition"] == condition]
    val_pairs = sorted({int(row["pair_id"]) for row in subset if row["split"] == "validation"})
    test_pairs = sorted({int(row["pair_id"]) for row in subset if row["split"] == "test"})

    def arrays_for_pairs(pair_ids):
        chosen = set(pair_ids)
        selected = [row for row in subset if int(row["pair_id"]) in chosen]
        selected.sort(key=lambda r: (int(r["pair_id"]), int(r["label"])))
        y = np.asarray([int(r["label"]) for r in selected], dtype=int)
        errors = np.asarray([float(r["score"]) for r in selected], dtype=float)
        return y, errors

    y_val, e_val = arrays_for_pairs(val_pairs)
    y_test, e_test = arrays_for_pairs(test_pairs)
    threshold = choose_threshold(y_val, e_val)
    point = calculate_metrics(y_test, e_test, threshold)

    rng = np.random.default_rng(BOOTSTRAP_SEED + CONDITIONS.index(condition))
    bootstrap_values = {k: [] for k in point}
    val_pair_count, test_pair_count = len(val_pairs), len(test_pairs)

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
        "bootstrap_replicates_valid": min(len(v) for v in bootstrap_values.values()),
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
        print("WARNING: N_PAIRS < 2000; held-out test set has fewer than 1000 unmarked images.")

    config = {
        "model_id": MODEL_ID, "device": DEVICE, "n_pairs": N_PAIRS,
        "base_seed": BASE_SEED, "split_seed": SPLIT_SEED,
        "validation_fraction": VALIDATION_FRACTION, "steps": STEPS,
        "image_size": IMAGE_SIZE, "guidance_scale": GUIDANCE_SCALE,
        "target_fpr": TARGET_FPR, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED, "conditions": list(CONDITIONS),
        "prompts": PROMPTS,
        "surrogate_train_pairs": SURROGATE_TRAIN_PAIRS,
        "surrogate_base_seed": SURROGATE_BASE_SEED,
        "watermark": {k: getattr(ARGS, k) for k in
                      ("w_seed", "w_pattern", "w_mask_shape", "w_radius",
                       "w_channel", "w_injection", "w_measurement")},
        "attack": {"method": "crack_in_bark [11]", "pgd_steps": 200, "pgd_alpha": 0.05,
                   "budget_rule": "1_over_p", "target_label": "non-watermarked"},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Crack-in-the-Bark [11] condition added; eval framework unchanged.",
    }
    config_path = OUTPUT_DIR / "experiment_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    scheduler = DPMSolverMultistepScheduler.from_pretrained(MODEL_ID, subfolder="scheduler", local_files_only=True)
    pipe = InversableStableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    scheduler=scheduler,
    image_encoder=None,
    variant="fp16" if DEVICE == "cuda" else None,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
    local_files_only=True,
    )
    type(pipe)._optional_components = tuple(
    set(getattr(type(pipe), "_optional_components", ())) | {"image_encoder"}
    )
    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    text_embeddings = pipe.get_text_embedding("")

    # ── Surrogate: ИСПРАВЛЕНИЕ 2 — убрано троеточие, добавлена явная инициализация ──
    surrogate = None
    wm_tr = None
    wm_for_budget = None

    try:
        if SURROGATE_CKPT.exists():
            print(f"[surrogate] loading {SURROGATE_CKPT}")
            surrogate = load_surrogate(DEVICE)
            print("[surrogate] generating 50 pairs for budget computation...")
            wm_for_budget, _ = generate_surrogate_training_set(
                pipe, ARGS, n_pairs=50, prompts=PROMPTS,
                base_seed=SURROGATE_BASE_SEED + 100000, device=DEVICE,
            )
        elif SURROGATE_TRAIN_PAIRS > 0:
            print(f"[surrogate] generating {SURROGATE_TRAIN_PAIRS} training pairs...")
            wm_tr, unwm_tr = generate_surrogate_training_set(
                pipe, ARGS, n_pairs=SURROGATE_TRAIN_PAIRS, prompts=PROMPTS,
                base_seed=SURROGATE_BASE_SEED, device=DEVICE,
            )
            surrogate = train_surrogate(pipe, wm_tr, unwm_tr, device=DEVICE)
            wm_for_budget = wm_tr[:50]
        else:
            raise RuntimeError("No surrogate ckpt and SURROGATE_TRAIN_PAIRS=0.")
        print("[surrogate] OK")
    except Exception as e:
        print(f"[surrogate] FATAL: {e}")
        import traceback; traceback.print_exc()
        raise

    delta = compute_budget(pipe, wm_for_budget, device=DEVICE)

    split_by_pair = make_pair_split(N_PAIRS)
    scores_path = OUTPUT_DIR / "image_scores.csv"
    fieldnames = ["pair_id", "seed", "prompt_id", "condition", "split", "label", "score"]

    with scores_path.open("w", newline="", encoding="utf-8-sig") as score_file:
        writer = csv.DictWriter(score_file, fieldnames=fieldnames)
        writer.writeheader()
        score_file.flush()

        for pair_id in range(N_PAIRS):
            seed = BASE_SEED + pair_id
            prompt_id = pair_id % len(PROMPTS)
            prompt = PROMPTS[prompt_id]
            split = split_by_pair[pair_id]
            print(f"\nPair {pair_id + 1}/{N_PAIRS} | seed={seed} | split={split} | prompt_id={prompt_id}")

            set_random_seed(seed)
            initial_latents = pipe.get_random_latents(height=IMAGE_SIZE, width=IMAGE_SIZE)
            watermark_mask = get_watermarking_mask(initial_latents, ARGS, DEVICE)
            target_patch = get_watermarking_pattern(pipe, ARGS, DEVICE, shape=tuple(initial_latents.shape))
            marked_latents = inject_watermark(
                initial_latents.float().clone(), watermark_mask, target_patch, ARGS
            ).to(dtype=initial_latents.dtype)

            with torch.inference_mode():
                image_no_w = pipe(prompt, height=IMAGE_SIZE, width=IMAGE_SIZE,
                                  num_inference_steps=STEPS, guidance_scale=GUIDANCE_SCALE,
                                  latents=initial_latents.clone()).images[0]
                image_w = pipe(prompt, height=IMAGE_SIZE, width=IMAGE_SIZE,
                               num_inference_steps=STEPS, guidance_scale=GUIDANCE_SCALE,
                               latents=marked_latents).images[0]

            attacked_no_w = make_attacks(image_no_w, pipe, surrogate, delta)
            attacked_w = make_attacks(image_w, pipe, surrogate, delta)

            pair_rows = []
            for condition in CONDITIONS:
                print(f"  scoring {condition}")
                score_no_w = score_one_image(attacked_no_w[condition], pipe, text_embeddings, watermark_mask, target_patch)
                score_w = score_one_image(attacked_w[condition], pipe, text_embeddings, watermark_mask, target_patch)
                common = {"pair_id": pair_id, "seed": seed, "prompt_id": prompt_id,
                          "condition": condition, "split": split}
                pair_rows.append({**common, "label": 0, "score": score_no_w})
                pair_rows.append({**common, "label": 1, "score": score_w})
                print(f"    negative={score_no_w:.5f}; positive={score_w:.5f}")

            writer.writerows(pair_rows)
            score_file.flush()
            del initial_latents, marked_latents
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

    rows = []
    with scores_path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    summaries = [evaluate_one_condition(rows, c) for c in CONDITIONS]
    summary_path = OUTPUT_DIR / "metrics_summary_with_ci.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nHELD-OUT TEST RESULTS (threshold selected on validation only)")
    for result in summaries:
        print(f"\n{result['condition']}")
        for metric in ("roc_auc", "pr_auc", "tpr_at_validation_threshold", "fpr_at_validation_threshold"):
            value = result[f"test_{metric}"]
            low = result[f"test_{metric}_ci95_low"]
            high = result[f"test_{metric}_ci95_high"]
            print(f"  {metric}: {value:.4f} (95% CI {low:.4f}, {high:.4f})")
        print(f"  validation threshold: {result['validation_threshold_error']:.6f}")

    by = {r["condition"]: r for r in summaries}
    if "original" in by and "crack_in_bark" in by:
        before = by["original"]["test_tpr_at_validation_threshold"]
        after = by["crack_in_bark"]["test_tpr_at_validation_threshold"]
        print("\n=== H2 (Tree-Ring) read-out ===")
        print(f"  TPR@val-threshold BEFORE (original):      {before:.4f}")
        print(f"  TPR@val-threshold AFTER  (crack_in_bark): {after:.4f}")
        print(f"  H2 confirmed (TPR after < before): {bool(after < before)}")
        print(f"  Orientir [11]: ROC-AUC 0.993->0.153, TPR@1%FPR 0.968->0.04, PR-AUC 0.994->0.385")

    print("\nSaved:")
    print("  Image-level scores:", scores_path.resolve())
    print("  Metrics + 95% CI:", summary_path.resolve())
    print("  Experiment config:", config_path.resolve())

    del pipe
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
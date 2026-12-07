"""Tree-Ring large-scale evaluation WITH the Crack-in-the-Bark attack [11].

This is test_tree_ring_large_eval.py from the project, extended with one new
condition, "crack_in_bark" (the surrogate+PGD attack of Lin & Juarez, USENIX
Security 2025). Everything else — matched-pair design, pair-level split,
validation-only threshold selection, metrics, pair-level bootstrap, CSV
checkpointing — is unchanged so results are directly comparable to the baseline.

H2 (Tree-Ring) read-out:
  - "original"   = detection BEFORE attack   (= the clean baseline)
  - "crack_in_bark" = detection AFTER the [11] attack
  - criterion: TPR@validation-threshold (and ROC-AUC) of "crack_in_bark" < "original"

The existing "vae_roundtrip" condition is the plain encode/decode roundtrip that
[11] identifies as the weaker "regenerative" attack; keeping it shows the gap
between the weak and the [11] attacks.

configs/experiment.yaml disables SynthID (spring stage), so this script covers
only the Tree-Ring arm of H2.
"""
# ── Bootstrap: locate the project's adapted Tree-Ring copy (inverse_stable_diffusion,
# optim_utils) in external/ or src/ next to this file, so the script runs from repo
# root without manual PYTHONPATH. Harmless if already importable via the venv.
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _cand in (_os.path.join(_HERE, "external", "tree-ring-watermark-adapted"),
              _os.path.join(_HERE, "external", "tree-ring-watermark"),
              _os.path.join(_HERE, "external"),
              _os.path.join(_HERE, "src"),
              _HERE,
              _os.path.dirname(_HERE)):
    if _os.path.isdir(_cand) and _cand not in _sys.path:
        _sys.path.insert(0, _cand)
from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import csv
import json
import os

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


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------
# Model source. Defaults to the project's mirror id; override with a local dir
# via env SD_MODEL_PATH (e.g. "D:/models/sd21"). local_files_only matches the
# baseline run (run_config.json: local_files_only=true) so the script NEVER tries
# to download — it uses the HF cache left by the baseline, or SD_MODEL_PATH.
MODEL_ID = os.environ.get("SD_MODEL_PATH", "sd2-community/stable-diffusion-2-1-base")
LOCAL_FILES_ONLY = os.environ.get("SD_LOCAL_ONLY", "1") != "0"   # default: local-only
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Final-scale default. For a short smoke test, temporarily set this to 20.
N_PAIRS = 100
BASE_SEED = 30000
SPLIT_SEED = 20261124
VALIDATION_FRACTION = 0.5

STEPS = 10
IMAGE_SIZE = 512
GUIDANCE_SCALE = 7.5
TARGET_FPR = 0.01
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 20261125

# Surrogate training set size (ideal "Wm & UnWm"). Set 0 to force-load an
# existing ckpt without retraining. [11] ideal = 1500+1500.
SURROGATE_TRAIN_PAIRS = 1500
SURROGATE_BASE_SEED = 40000

OUTPUT_DIR = Path("outputs/tree_ring_large_eval_h2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# "original" = before attack (baseline); "crack_in_bark" = after [11] attack.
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
# Independent image-level detector (unchanged from the project)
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
# Reproducible pair split (unchanged)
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
# Metrics and pair-level bootstrap (unchanged)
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


def original_threshold(rows):
    """H2 methodology: detector threshold chosen ONCE on the ORIGINAL (clean) validation
    set at TARGET_FPR, then held FIXED for every condition (the defender does NOT re-tune
    on distorted/attacked data). Re-selecting per condition masked the attack: the
    crack_in_bark threshold slid 63.9->76.6, hiding that TPR dropped 1.0->~0.87 at the
    fixed clean threshold. Returns (point_threshold, [bootstrap_thresholds])."""
    orig = [r for r in rows if r["condition"] == "original" and r["split"] == "validation"]
    orig.sort(key=lambda r: (int(r["pair_id"]), int(r["label"])))
    val_pairs = sorted({int(r["pair_id"]) for r in orig})

    def _arrays(pair_ids):
        chosen = set(pair_ids)
        sel = [r for r in orig if int(r["pair_id"]) in chosen]
        sel.sort(key=lambda r: (int(r["pair_id"]), int(r["label"])))
        y = np.asarray([int(r["label"]) for r in sel], dtype=int)
        e = np.asarray([float(r["score"]) for r in sel], dtype=float)
        return y, e

    y_val, e_val = _arrays(val_pairs)
    point = choose_threshold(y_val, e_val)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots, n = [], len(val_pairs)
    for _ in range(BOOTSTRAP_REPLICATES):
        yb, eb = _arrays([val_pairs[i] for i in bootstrap_pair_indices(n, rng)])
        try:
            boots.append(choose_threshold(yb, eb))
        except ValueError:
            continue
    print(f"[threshold] FIXED on original validation: {point:.4f} "
          f"(target FPR={TARGET_FPR}, {len(boots)} bootstrap replicates)")
    return point, boots


def evaluate_one_condition(rows, condition, fixed_threshold=None, boot_thresholds=None):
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
    # H2: threshold FIXED from clean (original) validation; fallback to per-condition.
    threshold = fixed_threshold if fixed_threshold is not None else choose_threshold(y_val, e_val)
    point = calculate_metrics(y_test, e_test, threshold)

    rng = np.random.default_rng(BOOTSTRAP_SEED + CONDITIONS.index(condition))
    bootstrap_values = {k: [] for k in point}
    val_pair_count, test_pair_count = len(val_pairs), len(test_pairs)

    for rep in range(BOOTSTRAP_REPLICATES):
        test_sample_positions = bootstrap_pair_indices(test_pair_count, rng)
        sampled_test_ids = [test_pairs[i] for i in test_sample_positions]
        y_test_b, e_test_b = arrays_for_pairs(sampled_test_ids)
        if boot_thresholds is not None:
            # threshold uncertainty comes from the CLEAN validation bootstrap only
            threshold_b = boot_thresholds[rep] if rep < len(boot_thresholds) else fixed_threshold
        else:
            val_sample_positions = bootstrap_pair_indices(val_pair_count, rng)
            sampled_val_ids = [val_pairs[i] for i in val_sample_positions]
            y_val_b, e_val_b = arrays_for_pairs(sampled_val_ids)
            try:
                threshold_b = choose_threshold(y_val_b, e_val_b)
            except ValueError:
                continue
        try:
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
                   "budget_rule": "1_over_p (override via env H2_DELTA / H2_DELTA_MULT)",
                   "complex_fft": "env H2_COMPLEX_FFT (default 0)", "target_label": "non-watermarked"},
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "Crack-in-the-Bark [11]; threshold FIXED on original validation (H2 methodology).",
    }
    config_path = OUTPUT_DIR / "experiment_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"[model] source={MODEL_ID} local_files_only={LOCAL_FILES_ONLY} device={DEVICE}")
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        MODEL_ID, subfolder="scheduler", local_files_only=LOCAL_FILES_ONLY
    )
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        MODEL_ID, scheduler=scheduler,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        safety_checker=None, requires_safety_checker=False,
        local_files_only=LOCAL_FILES_ONLY,
    ).to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    text_embeddings = pipe.get_text_embedding("")

    # ── Surrogate: load existing ckpt, or generate a training set and train ──
    if SURROGATE_CKPT.exists():
        print(f"[surrogate] loading {SURROGATE_CKPT}")
        surrogate = load_surrogate(DEVICE)
    elif SURROGATE_TRAIN_PAIRS > 0:
        print(f"[surrogate] generating {SURROGATE_TRAIN_PAIRS} training pairs...")
        wm_tr, unwm_tr = generate_surrogate_training_set(
            pipe, ARGS, n_pairs=SURROGATE_TRAIN_PAIRS, prompts=PROMPTS,
            base_seed=SURROGATE_BASE_SEED, device=DEVICE,
        )
        surrogate = train_surrogate(pipe, wm_tr, unwm_tr, device=DEVICE)
    else:
        raise RuntimeError("No surrogate ckpt and SURROGATE_TRAIN_PAIRS=0.")

    # Budget delta = 1/p (rule of [11]); reuse a slice of the training Wm set.
    wm_for_budget, _ = generate_surrogate_training_set(
        pipe, ARGS, n_pairs=50, prompts=PROMPTS,
        base_seed=SURROGATE_BASE_SEED + 100000, device=DEVICE,
    ) if SURROGATE_TRAIN_PAIRS == 0 else (wm_tr[:50], None)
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

    clean_thr, boot_thrs = original_threshold(rows)
    summaries = [evaluate_one_condition(rows, c, fixed_threshold=clean_thr, boot_thresholds=boot_thrs) for c in CONDITIONS]
    summary_path = OUTPUT_DIR / "metrics_summary_with_ci.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)

    print("\nHELD-OUT TEST RESULTS (threshold FIXED on original validation; applied to all conditions)")
    for result in summaries:
        print(f"\n{result['condition']}")
        for metric in ("roc_auc", "pr_auc", "tpr_at_validation_threshold", "fpr_at_validation_threshold"):
            value = result[f"test_{metric}"]
            low = result[f"test_{metric}_ci95_low"]
            high = result[f"test_{metric}_ci95_high"]
            print(f"  {metric}: {value:.4f} (95% CI {low:.4f}, {high:.4f})")
        print(f"  validation threshold: {result['validation_threshold_error']:.6f}")

    # H2 read-out: before (original) vs after (crack_in_bark).
    by = {r["condition"]: r for r in summaries}
    if "original" in by and "crack_in_bark" in by:
        before = by["original"]["test_tpr_at_validation_threshold"]
        after = by["crack_in_bark"]["test_tpr_at_validation_threshold"]
        print("\n=== H2 (Tree-Ring) read-out ===")
        print(f"  TPR@val-threshold BEFORE (original):      {before:.4f}")
        print(f"  TPR@val-threshold AFTER  (crack_in_bark): {after:.4f}")
        print(f"  H2 confirmed (TPR after < before): {bool(after < before)}")
        # Direct watermark-weakening signal: Wm detection error shift (higher = weaker).
        wm_orig = [float(r["score"]) for r in rows if r["condition"] == "original"
                   and r["split"] == "test" and int(r["label"]) == 1]
        wm_atk = [float(r["score"]) for r in rows if r["condition"] == "crack_in_bark"
                  and r["split"] == "test" and int(r["label"]) == 1]
        if wm_orig and wm_atk:
            mo, ma = sum(wm_orig) / len(wm_orig), sum(wm_atk) / len(wm_atk)
            print(f"  Wm detection error: original {mo:.2f} -> crack_in_bark {ma:.2f} "
                  f"(shift {ma - mo:+.2f}; higher = weaker watermark)")
            print(f"  Fixed clean threshold: {clean_thr:.2f} (Wm error must rise above this to evade)")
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

"""Run clean Tree-Ring baseline repetitions and save auditable CSV/JSON."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from diffusers import DDIMScheduler
from huggingface_hub import HfApi
from huggingface_hub.constants import HF_HUB_CACHE
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "tree-ring-watermark-adapted"))

from inverse_stable_diffusion import InversableStableDiffusionPipeline  # noqa: E402
from optim_utils import (  # noqa: E402
    get_watermarking_mask,
    get_watermarking_pattern,
    inject_watermark,
    set_random_seed,
    transform_img,
)


RUN_FIELDS = [
    "run_id", "timestamp_utc", "repeat_seed", "pair_id", "prompt_id",
    "split", "status", "error",
]
SCORE_FIELDS = [
    "repeat_seed", "pair_id", "prompt_id", "split", "label",
    "score", "image_sha256",
]


def append_csv(path: Path, fields: list[str], row: dict) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})
        stream.flush()


def image_sha256(image) -> str:
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Конфигурация просит CUDA, но CUDA недоступна.")
    return requested


def split_pair_ids(n_pairs: int, fraction: float, seed: int) -> dict[int, str]:
    if n_pairs < 4:
        raise ValueError("Для baseline нужно не менее четырёх пар.")
    order = np.random.default_rng(seed).permutation(n_pairs)
    n_validation = min(max(round(n_pairs * fraction), 2), n_pairs - 2)
    validation = set(int(item) for item in order[:n_validation])
    return {
        pair_id: "validation" if pair_id in validation else "test"
        for pair_id in range(n_pairs)
    }


def score_image(image, pipe, text_embeddings, mask, target_patch,
                image_size: int, inference_steps: int) -> float:
    tensor = transform_img(image, target_size=image_size).unsqueeze(0)
    tensor = tensor.to(device=pipe.device, dtype=text_embeddings.dtype)
    with torch.inference_mode():
        latent = pipe.get_image_latents(tensor, sample=False)
        recovered = pipe.forward_diffusion(
            latents=latent,
            text_embeddings=text_embeddings,
            guidance_scale=1,
            num_inference_steps=inference_steps,
        ).float()
        recovered_fft = torch.fft.fftshift(
            torch.fft.fft2(recovered), dim=(-1, -2)
        )
        # Lower reconstruction error means stronger evidence for the watermark.
        error = torch.abs(recovered_fft[mask] - target_patch[mask]).mean()
    return float(error.item())


def threshold_at_target_fpr(y_true, scores, target_fpr: float) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, -scores, pos_label=1)
    valid = np.flatnonzero(fpr <= target_fpr)
    if not len(valid):
        raise RuntimeError("Не найден validation-порог при заданном FPR.")
    index = valid[np.argmax(tpr[valid])]
    # roc_curve thresholds are on -score; convert to raw error cutoff.
    return float(-thresholds[index])


def metrics_for(y, scores, cutoff: float, base_rate: float) -> dict:
    predicted = scores <= cutoff
    positives = y == 1
    negatives = y == 0
    tpr = float(np.mean(predicted[positives])) if positives.any() else float("nan")
    fpr = float(np.mean(predicted[negatives])) if negatives.any() else float("nan")
    ppv = (base_rate * tpr / (base_rate * tpr + (1 - base_rate) * fpr)
           if (base_rate * tpr + (1 - base_rate) * fpr) else 0.0)
    return {
        "roc_auc": float(roc_auc_score(y, -scores)),
        "pr_auc": float(average_precision_score(y, -scores)),
        "tpr_at_validation_threshold": tpr,
        "fpr_at_validation_threshold": fpr,
        "precision_balanced_test": float(np.mean(y[predicted] == 1)) if predicted.any() else 0.0,
        "precision_at_configured_base_rate": float(ppv),
    }


def bootstrap_ci(y, scores, cutoff: float, base_rate: float, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    values = {key: [] for key in (
        "roc_auc", "pr_auc", "tpr_at_validation_threshold",
        "fpr_at_validation_threshold", "precision_balanced_test",
        "precision_at_configured_base_rate",
    )}
    for _ in range(n_boot):
        sample = np.concatenate((
            rng.choice(neg, size=len(neg), replace=True),
            rng.choice(pos, size=len(pos), replace=True),
        ))
        try:
            current = metrics_for(y[sample], scores[sample], cutoff, base_rate)
        except ValueError:
            continue
        for name in values:
            values[name].append(current[name])
    result = {}
    alpha = 0.05
    for name, items in values.items():
        if items:
            result[name] = [float(x) for x in np.quantile(items, [alpha / 2, 1 - alpha / 2])]
        else:
            result[name] = [None, None]
    return result


def load_pipeline(config: dict, device: str):
    model = config["model"]
    scheduler = DDIMScheduler.from_pretrained(
        model["id"], revision=model["resolved_revision"], subfolder="scheduler",
        local_files_only=bool(model.get("local_files_only", False)),
    )
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = InversableStableDiffusionPipeline.from_pretrained(
        model["id"], revision=model["resolved_revision"], scheduler=scheduler,
        torch_dtype=dtype, safety_checker=None, requires_safety_checker=False,
        local_files_only=bool(model.get("local_files_only", False)),
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def pin_model_revision(config: dict) -> str:
    """Resolve a movable Hub ref once, then use and record its immutable SHA."""
    model = config["model"]
    revision = str(model["revision"])
    if len(revision) != 40:
        cache_root = Path(HF_HUB_CACHE) / (
            "models--" + model["id"].replace("/", "--")
        )
        ref_file = cache_root / "refs" / revision
        cached_revision = (
            ref_file.read_text(encoding="utf-8").strip()
            if ref_file.is_file() else ""
        )
        snapshot = cache_root / "snapshots" / cached_revision
        required = (
            "model_index.json", "scheduler/scheduler_config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        )
        if cached_revision and all((snapshot / path).exists() for path in required):
            revision = cached_revision
            model["local_files_only"] = True
        else:
            revision = HfApi().model_info(
                repo_id=model["id"], revision=revision, timeout=15
            ).sha
            model["local_files_only"] = False
    model["resolved_revision"] = revision
    return revision


def run_repeat(config: dict, repeat_seed: int, pipe, output_dir: Path) -> dict:
    exp = config["experiment"]
    model = config["model"]
    wm = config["watermark"]
    ev = config["evaluation"]
    n_pairs = int(exp["pairs_per_repeat"])
    split_by_pair = split_pair_ids(
        n_pairs, float(exp["validation_fraction"]),
        int(exp["split_seed"]) + repeat_seed,
    )
    args = SimpleNamespace(
        w_seed=int(wm["seed"]), w_pattern=wm["pattern"],
        w_mask_shape=wm["mask_shape"], w_radius=int(wm["radius"]),
        w_channel=int(wm["channel"]), w_injection=wm["injection"],
        w_measurement=wm["measurement"],
    )
    text_embeddings = pipe.get_text_embedding("")
    output_scores = output_dir / "image_scores.csv"
    output_runs = output_dir / "runs.csv"
    validation = []
    test = []
    prompts = config["prompts"]

    for pair_index in range(n_pairs):
        pair_id = f"seed{repeat_seed}_pair{pair_index:05d}"
        prompt_id = pair_index % len(prompts)
        prompt = prompts[prompt_id]
        split = split_by_pair[pair_index]
        run_id = str(uuid.uuid4())
        try:
            pair_seed = repeat_seed * 1_000_000 + pair_index
            set_random_seed(pair_seed)
            initial = pipe.get_random_latents(
                height=int(model["image_size"]), width=int(model["image_size"])
            )
            mask = get_watermarking_mask(initial, args, pipe.device)
            target = get_watermarking_pattern(
                pipe, args, pipe.device, shape=tuple(initial.shape)
            )
            marked = inject_watermark(initial.float().clone(), mask, target, args)
            marked = marked.to(dtype=initial.dtype)
            with torch.inference_mode():
                control_image = pipe(
                    prompt, height=int(model["image_size"]),
                    width=int(model["image_size"]),
                    num_inference_steps=int(model["inference_steps"]),
                    guidance_scale=float(model["guidance_scale"]),
                    latents=initial.clone(),
                ).images[0]
                marked_image = pipe(
                    prompt, height=int(model["image_size"]),
                    width=int(model["image_size"]),
                    num_inference_steps=int(model["inference_steps"]),
                    guidance_scale=float(model["guidance_scale"]),
                    latents=marked,
                ).images[0]
            control_score = score_image(
                control_image, pipe, text_embeddings, mask, target,
                int(model["image_size"]), int(model["inference_steps"]),
            )
            marked_score = score_image(
                marked_image, pipe, text_embeddings, mask, target,
                int(model["image_size"]), int(model["inference_steps"]),
            )
            for label, image, score in (
                (0, control_image, control_score),
                (1, marked_image, marked_score),
            ):
                append_csv(output_scores, SCORE_FIELDS, {
                    "repeat_seed": repeat_seed, "pair_id": pair_id,
                    "prompt_id": prompt_id, "split": split, "label": label,
                    "score": score, "image_sha256": image_sha256(image),
                })
                record = (label, score)
                (validation if split == "validation" else test).append(record)
            append_csv(output_runs, RUN_FIELDS, {
                "run_id": run_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "repeat_seed": repeat_seed, "pair_id": pair_id,
                "prompt_id": prompt_id, "split": split, "status": "completed",
            })
        except Exception:
            append_csv(output_runs, RUN_FIELDS, {
                "run_id": run_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "repeat_seed": repeat_seed, "pair_id": pair_id,
                "prompt_id": prompt_id, "split": split, "status": "failed",
                "error": traceback.format_exc(limit=8),
            })
            raise
        except KeyboardInterrupt:
            append_csv(output_runs, RUN_FIELDS, {
                "run_id": run_id, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "repeat_seed": repeat_seed, "pair_id": pair_id,
                "prompt_id": prompt_id, "split": split, "status": "interrupted",
                "error": "KeyboardInterrupt",
            })
            raise
        if (pair_index + 1) % 25 == 0 or pair_index + 1 == n_pairs:
            print(f"seed {repeat_seed}: {pair_index + 1}/{n_pairs} пар")

    y_val = np.asarray([row[0] for row in validation], dtype=int)
    s_val = np.asarray([row[1] for row in validation], dtype=float)
    y_test = np.asarray([row[0] for row in test], dtype=int)
    s_test = np.asarray([row[1] for row in test], dtype=float)
    cutoff = threshold_at_target_fpr(y_val, s_val, float(ev["target_fpr"]))
    point = metrics_for(y_test, s_test, cutoff, float(ev["precision_base_rate"]))
    intervals = bootstrap_ci(
        y_test, s_test, cutoff, float(ev["precision_base_rate"]),
        int(exp["bootstrap_replicates"]), int(exp["split_seed"]) + repeat_seed,
    )
    return {
        "repeat_seed": repeat_seed,
        "pairs": n_pairs,
        "validation_pairs": len(validation) // 2,
        "test_pairs": len(test) // 2,
        "target_fpr": float(ev["target_fpr"]),
        "validation_error_threshold": cutoff,
        **point,
        "bootstrap_ci95": intervals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output-root", default="results/baseline")
    args = parser.parse_args()
    config_path = (ROOT / args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    device = resolve_device(config["model"].get("device", "auto"))
    run_id = uuid.uuid4().hex[:12]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = ROOT / args.output_root / f"run_{stamp}_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {
        "run_id": run_id,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "device": device,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    }
    if device == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    (output_dir / "run_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metrics_path = output_dir / "metrics.csv"
    summary = []
    try:
        pin_model_revision(config)
    except Exception:
        error = traceback.format_exc(limit=12)
        for seed in config["experiment"]["seeds"]:
            append_csv(output_dir / "runs.csv", RUN_FIELDS, {
                "run_id": f"{run_id}-{seed}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "repeat_seed": seed, "status": "failed", "error": error,
            })
        (output_dir / "failure.txt").write_text(error, encoding="utf-8")
        raise
    metadata["config"] = config
    (output_dir / "run_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    try:
        pipe = load_pipeline(config, device)
    except KeyboardInterrupt:
        error = "Загрузка модели прервана пользователем (KeyboardInterrupt)."
        for seed in config["experiment"]["seeds"]:
            append_csv(output_dir / "runs.csv", RUN_FIELDS, {
                "run_id": f"{run_id}-{seed}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "repeat_seed": seed, "status": "interrupted", "error": error,
            })
        (output_dir / "failure.txt").write_text(error, encoding="utf-8")
        raise
    except Exception:
        error = traceback.format_exc(limit=12)
        for seed in config["experiment"]["seeds"]:
            row = {
                "run_id": f"{run_id}-{seed}",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "repeat_seed": seed, "pair_id": "", "prompt_id": "",
                "split": "", "status": "failed", "error": error,
            }
            append_csv(output_dir / "runs.csv", RUN_FIELDS, row)
        (output_dir / "failure.txt").write_text(error, encoding="utf-8")
        raise

    for seed in config["experiment"]["seeds"]:
        seed = int(seed)
        try:
            row = run_repeat(config, seed, pipe, output_dir)
            row["status"] = "completed"
            summary.append(row)
            append_csv(metrics_path, [
                "repeat_seed", "pairs", "validation_pairs", "test_pairs",
                "target_fpr", "validation_error_threshold", "roc_auc", "pr_auc",
                "tpr_at_validation_threshold", "fpr_at_validation_threshold",
                "precision_balanced_test", "precision_at_configured_base_rate",
                "bootstrap_ci95_json", "status", "error",
            ], {**row, "bootstrap_ci95_json": json.dumps(row["bootstrap_ci95"]), "error": ""})
        except Exception:
            error = traceback.format_exc(limit=12)
            append_csv(metrics_path, [
                "repeat_seed", "pairs", "validation_pairs", "test_pairs",
                "target_fpr", "validation_error_threshold", "roc_auc", "pr_auc",
                "tpr_at_validation_threshold", "fpr_at_validation_threshold",
                "precision_balanced_test", "precision_at_configured_base_rate",
                "bootstrap_ci95_json", "status", "error",
            ], {"repeat_seed": seed, "status": "failed", "error": error})
            summary.append({"repeat_seed": seed, "status": "failed", "error": error})
    del pipe
    result = {
        **metadata,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "repeats": summary,
        "successful_repeats": sum(item.get("status") == "completed" for item in summary),
        "failed_repeats": sum(item.get("status") == "failed" for item in summary),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Результаты: {output_dir}")


if __name__ == "__main__":
    main()

from pathlib import Path
import uuid
from src.reproducibility import set_seed
from src.results.journal import append_run, make_record


def run_dry(config: dict, results_dir: Path) -> None:
    journal = results_dir / "raw" / "runs.csv"
    seeds = config["reproducibility"]["seeds"]
    jobs = [
        ("h1_c2pa", "c2pa", "jpeg_chain"),
        ("h2_watermark", "tree_ring", "vae_attack"),
        ("h3_integrity", "cross_layer", "controlled_conflict"),
        ("h4_low_base_rate", "tree_ring", "base_rate_1pct"),
        ("mandatory_comparison", "tree_ring", "jpeg_chain"),
        ("mandatory_comparison", "tree_ring_plus_c2pa", "jpeg_chain"),
        ("mandatory_comparison", "tree_ring", "vae_attack"),
        ("mandatory_comparison", "tree_ring_plus_c2pa", "vae_attack"),
    ]
    for experiment, method, condition in jobs:
        for seed in seeds:
            run_id = str(uuid.uuid4())
            try:
                set_seed(seed, config["reproducibility"].get("deterministic", True))
                # Dry-run проверяет только конфигурацию и журналирование.
                # Здесь намеренно нет фиктивных метрик и результатов методов.
                append_run(journal, make_record(
                    run_id, experiment, method, condition, seed,
                    "planned", metrics={"dry_run": True}
                ))
            except Exception as exc:
                append_run(journal, make_record(
                    run_id, experiment, method, condition, seed,
                    "failed", error=repr(exc)
                ))
                raise

import argparse
from pathlib import Path
from src.config import load_config
from src.experiments.runner import run_dry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.dry_run:
        run_dry(config, Path("results"))
        print("Dry-run завершён. Записи добавлены в results/raw/runs.csv")
    else:
        raise SystemExit(
            "Полный запуск пока заблокирован: адаптеры C2PA/Tree-Ring и "
            "реальные манифесты данных ещё не подключены. Используйте --dry-run."
        )


if __name__ == "__main__":
    main()

"""Executa a auditoria do dataset e grava relatórios em CSV."""

import argparse
from pathlib import Path

from src.config import DATASET_ROOT, OUTPUT_ROOT
from src.dataset_audit import audit_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DATASET_ROOT,
        help="Pasta que contém Train, Validation e Test.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=OUTPUT_ROOT / "dataset_audit",
        help="Pasta de destino dos relatórios.",
    )
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="Não calcula SHA-256 nem procura duplicatas exatas.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    def show_progress(processed_count: int, _: Path) -> None:
        if processed_count % 5000 == 0:
            print(f"Imagens verificadas: {processed_count}")

    metadata = audit_dataset(
        dataset_root=args.dataset_root,
        output_directory=args.output_directory,
        compute_hashes=not args.skip_hashes,
        progress_callback=show_progress,
    )

    print("Auditoria concluída.")
    for key, value in metadata.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()


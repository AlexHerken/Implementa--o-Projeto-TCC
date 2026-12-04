"""Cria manifests deduplicados e balanceados sem alterar o dataset."""

import argparse
import json
from pathlib import Path

from src.config import (
    CLEAN_MANIFEST_ROOT,
    DATASET_ROOT,
    DEFAULT_SEED,
    OUTPUT_ROOT,
)
from src.dataset_manifests import build_clean_manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument(
        "--duplicate-report",
        type=Path,
        default=OUTPUT_ROOT / "dataset_audit" / "exact_duplicates.csv",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=CLEAN_MANIFEST_ROOT,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = build_clean_manifests(
        dataset_root=args.dataset_root,
        duplicate_report_path=args.duplicate_report,
        output_directory=args.output_directory,
        seed=args.seed,
    )
    print("Manifests limpos gerados.")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

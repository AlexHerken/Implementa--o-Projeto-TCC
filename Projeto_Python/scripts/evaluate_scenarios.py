"""Avalia um checkpoint no original e nos nove cenários degradados."""

import argparse
from pathlib import Path

from src.config import CLEAN_MANIFEST_ROOT, DATASET_ROOT, DEFAULT_SEED, OUTPUT_ROOT
from src.evaluation import evaluate_scenarios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--manifest-directory",
        type=Path,
        default=CLEAN_MANIFEST_ROOT,
    )
    parser.add_argument("--no-mixed-precision", action="store_true")
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=None,
        help="Limita cada classe somente para testes rápidos do fluxo.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = evaluate_scenarios(
        checkpoint_path=args.checkpoint,
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        mixed_precision=not args.no_mixed_precision,
        max_samples_per_class=args.max_samples_per_class,
        test_manifest_path=args.manifest_directory / "test_unique.csv",
    )
    print(f"Resultados salvos em: {output_path}")


if __name__ == "__main__":
    main()


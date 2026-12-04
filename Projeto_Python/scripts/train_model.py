"""Treina EfficientNetB0 ou ViT-B/16 nas imagens originais."""

import argparse
from pathlib import Path

from src.config import (
    CLEAN_MANIFEST_ROOT,
    DATASET_ROOT,
    DEFAULT_SEED,
    OUTPUT_ROOT,
    SPLIT_DIRECTORIES,
    TrainingConfig,
)
from src.dataset import FaceImageDataset, build_data_loader, build_preprocess_transform
from src.model_factory import SUPPORTED_MODELS, create_model
from src.reproducibility import set_global_seed
from src.training import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument(
        "--manifest-directory",
        type=Path,
        default=CLEAN_MANIFEST_ROOT,
    )
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-mixed-precision", action="store_true")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument(
        "--max-samples-per-class",
        type=int,
        default=None,
        help="Limita cada classe somente para testes rápidos do fluxo.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        patience=args.patience,
        seed=args.seed,
        mixed_precision=not args.no_mixed_precision,
        freeze_backbone=args.freeze_backbone,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    config.validate()
    set_global_seed(config.seed)

    transform = build_preprocess_transform()
    train_dataset = FaceImageDataset(
        args.dataset_root / SPLIT_DIRECTORIES["train"],
        transform=transform,
        max_samples_per_class=args.max_samples_per_class,
        manifest_path=args.manifest_directory / "train_balanced.csv",
    )
    validation_dataset = FaceImageDataset(
        args.dataset_root / SPLIT_DIRECTORIES["validation"],
        transform=transform,
        max_samples_per_class=args.max_samples_per_class,
        manifest_path=args.manifest_directory / "validation_unique.csv",
    )

    train_loader = build_data_loader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    validation_loader = build_data_loader(
        validation_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        seed=config.seed,
    )

    model = create_model(
        config.model_name,
        pretrained=True,
        freeze_backbone=config.freeze_backbone,
    )

    effective_batch_size = (
        config.batch_size * config.gradient_accumulation_steps
    )
    print(f"Batch físico: {config.batch_size}")
    print(f"Batch efetivo: {effective_batch_size}")
    print(f"Amostras de treino: {len(train_dataset)}")
    print(f"Amostras de validação: {len(validation_dataset)}")

    def show_epoch(row: dict[str, float | int]) -> None:
        print(
            f"Época {row['epoch']}: "
            f"loss treino={float(row['train_loss']):.4f}, "
            f"loss validação={float(row['validation_loss']):.4f}, "
            f"F1 validação={float(row['validation_f1_score']):.4f}, "
            f"tempo={float(row['epoch_time_seconds']):.1f}s"
        )

    result = train_model(
        model,
        train_loader,
        validation_loader,
        config=config,
        output_root=args.output_root,
        epoch_callback=show_epoch,
    )

    print("Treinamento encerrado.")
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()


"""Laços de treinamento e validação dos modelos."""

import csv
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch
import torchvision
from torch import nn
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader

from src.config import CLASSIFICATION_THRESHOLD, CLASS_TO_LABEL, TrainingConfig
from src.metrics import BinaryMetricsAccumulator
from src.reproducibility import set_global_seed


EpochCallback = Callable[[dict[str, float | int]], None]


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    *,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    mixed_precision: bool = True,
    threshold: float = CLASSIFICATION_THRESHOLD,
    gradient_accumulation_steps: int = 1,
) -> dict[str, float | int]:
    """Executa uma época de treino ou uma passagem de avaliação."""
    is_training = optimizer is not None
    model.train(is_training)

    metrics = BinaryMetricsAccumulator()
    accumulated_loss = 0.0
    sample_count = 0
    amp_enabled = mixed_precision and device.type == "cuda"
    total_batches = len(data_loader)

    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps deve ser maior que zero")

    for batch_index, batch in enumerate(data_loader):
        images, targets = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        starts_accumulation_group = batch_index % gradient_accumulation_steps == 0
        if is_training and starts_accumulation_group:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images).squeeze(1)
                loss = criterion(logits, targets)

            if is_training:
                if scaler is None:
                    raise ValueError("O treinamento requer um GradScaler")

                group_start = (
                    batch_index // gradient_accumulation_steps
                ) * gradient_accumulation_steps
                group_end = min(
                    group_start + gradient_accumulation_steps,
                    total_batches,
                )
                accumulation_group_size = group_end - group_start
                scaler.scale(loss / accumulation_group_size).backward()

                ends_accumulation_group = (
                    (batch_index + 1) % gradient_accumulation_steps == 0
                    or batch_index + 1 == total_batches
                )
                if ends_accumulation_group:
                    scaler.step(optimizer)
                    scaler.update()

        batch_size = targets.size(0)
        accumulated_loss += float(loss.detach()) * batch_size
        sample_count += batch_size

        probabilities = torch.sigmoid(logits.detach())
        predictions = (probabilities >= threshold).to(dtype=torch.int64)
        metrics.update(predictions, targets)

    if sample_count == 0:
        raise RuntimeError("O DataLoader não forneceu nenhuma amostra")

    result = metrics.compute()
    result["loss"] = accumulated_loss / sample_count
    return result


def _save_history(
    history: list[dict[str, float | int]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def _file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dataset_metadata(data_loader: DataLoader) -> dict[str, object]:
    dataset = data_loader.dataset
    manifest_path = getattr(dataset, "manifest_path", None)
    if manifest_path is not None:
        manifest_path = Path(manifest_path).resolve()

    class_counts: dict[str, int] = {}
    samples = getattr(dataset, "samples", None)
    if samples is not None:
        for sample in samples:
            label = str(sample.label)
            class_counts[label] = class_counts.get(label, 0) + 1

    return {
        "sample_count": len(dataset),
        "class_counts_by_label": class_counts,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "manifest_sha256": _file_sha256(manifest_path),
    }


def _environment_metadata(device: torch.device) -> dict[str, object]:
    metadata: dict[str, object] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": str(device),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        metadata.update(
            {
                "gpu_name": properties.name,
                "gpu_total_memory_mb": properties.total_memory / (1024**2),
                "gpu_compute_capability": [properties.major, properties.minor],
            }
        )
    return metadata


def _save_metadata(metadata: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)


def _synchronize_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _save_checkpoint(
    model: nn.Module,
    *,
    config: TrainingConfig,
    epoch: int,
    validation_metrics: dict[str, float | int],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    torch.save(
        {
            "model_name": config.model_name,
            "model_state_dict": cpu_state_dict,
            "training_config": asdict(config),
            "class_to_label": CLASS_TO_LABEL,
            "best_epoch": epoch,
            "validation_metrics": validation_metrics,
        },
        output_path,
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    config: TrainingConfig,
    output_root: Path,
    epoch_callback: EpochCallback | None = None,
) -> dict[str, object]:
    """Treina um modelo e preserva o checkpoint com maior F1 de validação."""
    config.validate()
    set_global_seed(config.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    trainable_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("O modelo não possui parâmetros treináveis")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(trainable_parameters, lr=config.learning_rate)
    amp_enabled = config.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    checkpoint_path = (
        Path(output_root)
        / "checkpoints"
        / config.model_name
        / "best.pt"
    )
    history_path = (
        Path(output_root)
        / "metrics"
        / f"{config.model_name}_training_history.csv"
    )
    metadata_path = (
        Path(output_root)
        / "metadata"
        / f"{config.model_name}_training_metadata.json"
    )

    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_validation_f1 = -1.0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0
    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    started_at = datetime.now(timezone.utc)
    _synchronize_cuda(device)
    training_start = time.perf_counter()
    maximum_gpu_allocated_mb = 0.0
    maximum_gpu_reserved_mb = 0.0
    stop_reason = "max_epochs"

    metadata: dict[str, object] = {
        "status": "running",
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": None,
        "total_training_time_seconds": None,
        "stop_reason": None,
        "requested_epochs": config.epochs,
        "epochs_completed": 0,
        "best_epoch": 0,
        "best_validation_f1": None,
        "best_validation_loss": None,
        "training_config": asdict(config),
        "effective_batch_size": (
            config.batch_size * config.gradient_accumulation_steps
        ),
        "optimizer": "Adam",
        "loss_function": "BCEWithLogitsLoss",
        "total_parameter_count": total_parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "train_dataset": _dataset_metadata(train_loader),
        "validation_dataset": _dataset_metadata(validation_loader),
        "environment": _environment_metadata(device),
        "command": sys.argv,
        "peak_gpu_memory_allocated_mb": None,
        "peak_gpu_memory_reserved_mb": None,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "history_path": str(history_path.resolve()),
        "checkpoint_sha256": None,
    }
    _save_metadata(metadata, metadata_path)

    for epoch in range(1, config.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        _synchronize_cuda(device)
        epoch_start = time.perf_counter()
        train_start = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            mixed_precision=config.mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
        )
        _synchronize_cuda(device)
        train_time_seconds = time.perf_counter() - train_start

        validation_start = time.perf_counter()
        validation_metrics = run_epoch(
            model,
            validation_loader,
            criterion=criterion,
            device=device,
            mixed_precision=config.mixed_precision,
        )
        _synchronize_cuda(device)
        validation_time_seconds = time.perf_counter() - validation_start
        epoch_time_seconds = time.perf_counter() - epoch_start

        row: dict[str, float | int] = {"epoch": epoch}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update(
            {f"validation_{key}": value for key, value in validation_metrics.items()}
        )
        row["train_time_seconds"] = train_time_seconds
        row["validation_time_seconds"] = validation_time_seconds
        row["epoch_time_seconds"] = epoch_time_seconds
        row["cumulative_time_seconds"] = time.perf_counter() - training_start
        row["train_samples_per_second"] = (
            int(train_metrics["sample_count"]) / train_time_seconds
        )
        row["validation_samples_per_second"] = (
            int(validation_metrics["sample_count"]) / validation_time_seconds
        )

        if device.type == "cuda":
            epoch_gpu_allocated_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
            epoch_gpu_reserved_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
            row["gpu_peak_memory_allocated_mb"] = epoch_gpu_allocated_mb
            row["gpu_peak_memory_reserved_mb"] = epoch_gpu_reserved_mb
            maximum_gpu_allocated_mb = max(
                maximum_gpu_allocated_mb,
                epoch_gpu_allocated_mb,
            )
            maximum_gpu_reserved_mb = max(
                maximum_gpu_reserved_mb,
                epoch_gpu_reserved_mb,
            )
        else:
            row["gpu_peak_memory_allocated_mb"] = 0.0
            row["gpu_peak_memory_reserved_mb"] = 0.0

        history.append(row)
        _save_history(history, history_path)

        validation_f1 = float(validation_metrics["f1_score"])
        validation_loss = float(validation_metrics["loss"])
        improved = (
            validation_f1 > best_validation_f1
            or (
                validation_f1 == best_validation_f1
                and validation_loss < best_validation_loss
            )
        )

        if improved:
            best_epoch = epoch
            best_validation_f1 = validation_f1
            best_validation_loss = validation_loss
            epochs_without_improvement = 0
            _save_checkpoint(
                model,
                config=config,
                epoch=epoch,
                validation_metrics=validation_metrics,
                output_path=checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epoch_callback is not None:
            epoch_callback(row)

        if (
            config.patience > 0
            and epochs_without_improvement >= config.patience
        ):
            stop_reason = "early_stopping"
            break

        metadata.update(
            {
                "epochs_completed": len(history),
                "best_epoch": best_epoch,
                "best_validation_f1": best_validation_f1,
                "best_validation_loss": best_validation_loss,
                "total_training_time_seconds": time.perf_counter() - training_start,
                "peak_gpu_memory_allocated_mb": maximum_gpu_allocated_mb,
                "peak_gpu_memory_reserved_mb": maximum_gpu_reserved_mb,
            }
        )
        _save_metadata(metadata, metadata_path)

    _synchronize_cuda(device)
    total_training_time_seconds = time.perf_counter() - training_start
    completed_at = datetime.now(timezone.utc)
    metadata.update(
        {
            "status": "completed",
            "completed_at_utc": completed_at.isoformat(),
            "total_training_time_seconds": total_training_time_seconds,
            "stop_reason": stop_reason,
            "epochs_completed": len(history),
            "best_epoch": best_epoch,
            "best_validation_f1": best_validation_f1,
            "best_validation_loss": best_validation_loss,
            "peak_gpu_memory_allocated_mb": maximum_gpu_allocated_mb,
            "peak_gpu_memory_reserved_mb": maximum_gpu_reserved_mb,
            "checkpoint_sha256": _file_sha256(checkpoint_path),
        }
    )
    _save_metadata(metadata, metadata_path)

    return {
        "device": str(device),
        "best_epoch": best_epoch,
        "best_validation_f1": best_validation_f1,
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
        "metadata_path": metadata_path,
        "epochs_completed": len(history),
        "stop_reason": stop_reason,
        "total_training_time_seconds": total_training_time_seconds,
        "peak_gpu_memory_allocated_mb": maximum_gpu_allocated_mb,
    }


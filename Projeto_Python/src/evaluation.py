"""Avaliação da referência original e dos nove cenários degradados."""

import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision
from torch import nn

from src.config import CLASSIFICATION_THRESHOLD, SPLIT_DIRECTORIES
from src.dataset import FaceImageDataset, build_data_loader, build_preprocess_transform
from src.degradations import build_evaluation_scenarios
from src.model_factory import create_model
from src.training import run_epoch


def _file_sha256(path: Path | None) -> str | None:
    """Calcula a identidade do arquivo usado na avaliação."""
    if path is None or not path.is_file():
        return None

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_trained_model(
    checkpoint_path: Path,
    *,
    device: torch.device,
) -> tuple[nn.Module, str]:
    """Reconstrói o modelo e carrega o checkpoint produzido pelo projeto."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model_name = checkpoint["model_name"]
    model = create_model(model_name, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, model_name


def evaluate_scenarios(
    *,
    checkpoint_path: Path,
    dataset_root: Path,
    output_root: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    mixed_precision: bool = True,
    max_samples_per_class: int | None = None,
    test_manifest_path: Path | None = None,
) -> Path:
    """Avalia o mesmo checkpoint na referência e nos nove cenários."""
    started_at = datetime.now(timezone.utc)
    evaluation_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, model_name = load_trained_model(checkpoint_path, device=device)
    criterion = nn.BCEWithLogitsLoss()
    transform = build_preprocess_transform()
    test_directory = Path(dataset_root) / SPLIT_DIRECTORIES["test"]

    results: list[dict[str, float | int | str | None]] = []
    for scenario in build_evaluation_scenarios():
        scenario_start = time.perf_counter()
        dataset = FaceImageDataset(
            test_directory,
            transform=transform,
            degradation=scenario,
            max_samples_per_class=max_samples_per_class,
            manifest_path=test_manifest_path,
        )
        loader = build_data_loader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            seed=seed,
        )
        metrics = run_epoch(
            model,
            loader,
            criterion=criterion,
            device=device,
            mixed_precision=mixed_precision,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        scenario_time_seconds = time.perf_counter() - scenario_start

        row: dict[str, float | int | str | None] = {
            "model": model_name,
            "scenario": scenario.name,
            "resolution": scenario.resolution,
            "jpeg_quality": scenario.jpeg_quality,
            "scenario_time_seconds": scenario_time_seconds,
            "samples_per_second": len(dataset) / scenario_time_seconds,
        }
        row.update(metrics)
        results.append(row)

    baseline_f1 = float(results[0]["f1_score"])
    for row in results:
        f1_score = float(row["f1_score"])
        f1_drop = baseline_f1 - f1_score
        row["f1_drop_absolute"] = f1_drop
        row["f1_drop_percent"] = (
            (f1_drop / baseline_f1) * 100 if baseline_f1 else 0.0
        )

    output_path = Path(output_root) / "metrics" / f"{model_name}_test_scenarios.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    completed_at = datetime.now(timezone.utc)
    total_evaluation_time_seconds = time.perf_counter() - evaluation_start
    metadata_path = (
        Path(output_root)
        / "metadata"
        / f"{model_name}_evaluation_metadata.json"
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    gpu_properties = (
        torch.cuda.get_device_properties(device)
        if device.type == "cuda"
        else None
    )
    metadata = {
        "status": "completed",
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "total_evaluation_time_seconds": total_evaluation_time_seconds,
        "model_name": model_name,
        "checkpoint_path": str(Path(checkpoint_path).resolve()),
        "checkpoint_sha256": _file_sha256(Path(checkpoint_path)),
        "dataset_root": str(Path(dataset_root).resolve()),
        "test_manifest_path": (
            str(Path(test_manifest_path).resolve())
            if test_manifest_path is not None
            else None
        ),
        "test_manifest_sha256": _file_sha256(test_manifest_path),
        "scenario_count": len(results),
        "samples_per_scenario": int(results[0]["sample_count"]),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "seed": seed,
        "mixed_precision": mixed_precision,
        "classification_threshold": CLASSIFICATION_THRESHOLD,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device": str(device),
        "gpu_name": gpu_properties.name if gpu_properties else None,
        "gpu_total_memory_mb": (
            gpu_properties.total_memory / (1024**2)
            if gpu_properties
            else None
        ),
        "peak_gpu_memory_allocated_mb": (
            torch.cuda.max_memory_allocated(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        ),
        "peak_gpu_memory_reserved_mb": (
            torch.cuda.max_memory_reserved(device) / (1024**2)
            if device.type == "cuda"
            else 0.0
        ),
        "results_path": str(output_path.resolve()),
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    return output_path


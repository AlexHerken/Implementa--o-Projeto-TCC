"""Auditoria de contagens, arquivos corrompidos e duplicatas exatas."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from PIL import Image

from src.config import CLASS_TO_LABEL, IMAGE_EXTENSIONS, SPLIT_DIRECTORIES


ProgressCallback = Callable[[int, Path], None]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def audit_dataset(
    *,
    dataset_root: Path,
    output_directory: Path,
    compute_hashes: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, object]:
    """Percorre todo o dataset e grava relatórios sem modificar as imagens."""
    dataset_root = Path(dataset_root)
    output_directory = Path(output_directory)

    summary_rows: list[dict[str, object]] = []
    corrupt_rows: list[dict[str, object]] = []
    property_rows: list[dict[str, object]] = []
    hashes: dict[str, list[dict[str, str]]] = defaultdict(list)
    processed_count = 0

    for split_key, split_name in SPLIT_DIRECTORIES.items():
        for class_name, label in CLASS_TO_LABEL.items():
            class_directory = dataset_root / split_name / class_name
            if not class_directory.is_dir():
                raise FileNotFoundError(f"Pasta não encontrada: {class_directory}")

            paths = sorted(
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            valid_count = 0
            corrupt_count = 0
            dimensions: Counter[str] = Counter()
            modes: Counter[str] = Counter()

            for path in paths:
                processed_count += 1
                try:
                    with Image.open(path) as image:
                        width, height = image.size
                        mode = image.mode
                        image.load()

                    valid_count += 1
                    dimensions[f"{width}x{height}"] += 1
                    modes[mode] += 1

                    if compute_hashes:
                        file_hash = _sha256(path)
                        hashes[file_hash].append(
                            {
                                "split": split_key,
                                "class": class_name,
                                "label": str(label),
                                "path": str(path),
                            }
                        )
                except Exception as error:  # Registra o arquivo e continua a auditoria.
                    corrupt_count += 1
                    corrupt_rows.append(
                        {
                            "split": split_key,
                            "class": class_name,
                            "path": str(path),
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )

                if progress_callback is not None:
                    progress_callback(processed_count, path)

            summary_rows.append(
                {
                    "split": split_key,
                    "class": class_name,
                    "label": label,
                    "file_count": len(paths),
                    "valid_count": valid_count,
                    "corrupt_count": corrupt_count,
                }
            )
            property_rows.append(
                {
                    "split": split_key,
                    "class": class_name,
                    "dimensions": json.dumps(dimensions, ensure_ascii=False, sort_keys=True),
                    "color_modes": json.dumps(modes, ensure_ascii=False, sort_keys=True),
                }
            )

    duplicate_rows: list[dict[str, object]] = []
    for file_hash, records in hashes.items():
        if len(records) < 2:
            continue

        splits = {record["split"] for record in records}
        classes = {record["class"] for record in records}
        for record in records:
            duplicate_rows.append(
                {
                    "sha256": file_hash,
                    "occurrences": len(records),
                    "cross_split": len(splits) > 1,
                    "cross_class": len(classes) > 1,
                    **record,
                }
            )

    _write_csv(
        output_directory / "dataset_summary.csv",
        summary_rows,
        ["split", "class", "label", "file_count", "valid_count", "corrupt_count"],
    )
    _write_csv(
        output_directory / "image_properties.csv",
        property_rows,
        ["split", "class", "dimensions", "color_modes"],
    )
    _write_csv(
        output_directory / "corrupt_files.csv",
        corrupt_rows,
        ["split", "class", "path", "error"],
    )
    _write_csv(
        output_directory / "exact_duplicates.csv",
        duplicate_rows,
        [
            "sha256",
            "occurrences",
            "cross_split",
            "cross_class",
            "split",
            "class",
            "label",
            "path",
        ],
    )

    metadata = {
        "dataset_root": str(dataset_root.resolve()),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "compute_hashes": compute_hashes,
        "processed_count": processed_count,
        "corrupt_count": len(corrupt_rows),
        "duplicate_file_records": len(duplicate_rows),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    with (output_directory / "audit_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    return metadata


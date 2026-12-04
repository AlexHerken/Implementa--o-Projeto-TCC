"""Geração reproduzível de listas limpas sem alterar o dataset original."""

import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from src.config import (
    CLASS_TO_LABEL,
    DEFAULT_SEED,
    IMAGE_EXTENSIONS,
    SPLIT_DIRECTORIES,
)


SPLIT_PRIORITY = {
    "test": 0,
    "validation": 1,
    "train": 2,
}
MANIFEST_FIELDS = ["split", "class", "label", "relative_path"]


@dataclass(frozen=True)
class ManifestSample:
    """Amostra registrada em um manifest portável."""

    split: str
    class_name: str
    label: int
    path: Path
    relative_path: str

    def as_row(self) -> dict[str, str | int]:
        return {
            "split": self.split,
            "class": self.class_name,
            "label": self.label,
            "relative_path": self.relative_path,
        }


def _path_key(path: Path) -> str:
    """Normaliza caminhos para comparação segura no Windows."""
    return str(path.resolve()).casefold()


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _collect_samples(dataset_root: Path) -> list[ManifestSample]:
    samples: list[ManifestSample] = []
    for split, split_directory_name in SPLIT_DIRECTORIES.items():
        for class_name, label in CLASS_TO_LABEL.items():
            class_directory = dataset_root / split_directory_name / class_name
            if not class_directory.is_dir():
                raise FileNotFoundError(f"Pasta não encontrada: {class_directory}")

            paths = sorted(
                path
                for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            samples.extend(
                ManifestSample(
                    split=split,
                    class_name=class_name,
                    label=label,
                    path=path.resolve(),
                    relative_path=path.resolve().relative_to(dataset_root).as_posix(),
                )
                for path in paths
            )
    return samples


def _read_duplicate_groups(
    duplicate_report_path: Path,
) -> dict[str, list[dict[str, str]]]:
    if not duplicate_report_path.is_file():
        raise FileNotFoundError(
            f"Relatório de duplicatas não encontrado: {duplicate_report_path}"
        )

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    with duplicate_report_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"sha256", "split", "class", "label", "path"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("O relatório de duplicatas não contém as colunas esperadas")
        for row in reader:
            groups[row["sha256"]].append(row)
    return groups


def _count_by_class(samples: list[ManifestSample]) -> dict[str, int]:
    counts = Counter(sample.class_name for sample in samples)
    return {
        class_name: counts[class_name]
        for class_name in CLASS_TO_LABEL
    }


def build_clean_manifests(
    *,
    dataset_root: Path,
    duplicate_report_path: Path,
    output_directory: Path,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Remove duplicatas logicamente e cria um treino balanceado."""
    dataset_root = Path(dataset_root).resolve()
    output_directory = Path(output_directory)
    duplicate_groups = _read_duplicate_groups(Path(duplicate_report_path))
    all_samples = _collect_samples(dataset_root)
    samples_by_key = {_path_key(sample.path): sample for sample in all_samples}

    duplicate_hash_by_path: dict[str, str] = {}
    kept_path_by_hash: dict[str, str] = {}

    for file_hash, records in duplicate_groups.items():
        classes = {record["class"] for record in records}
        if len(classes) != 1:
            raise ValueError(
                f"Duplicata com rótulos conflitantes detectada no hash {file_hash}"
            )

        for record in records:
            if record["split"] not in SPLIT_PRIORITY:
                raise ValueError(f"Divisão desconhecida: {record['split']}")
            path_key = _path_key(Path(record["path"]))
            if path_key not in samples_by_key:
                raise FileNotFoundError(
                    f"Arquivo do relatório não encontrado no dataset: {record['path']}"
                )
            duplicate_hash_by_path[path_key] = file_hash

        winner = min(
            records,
            key=lambda record: (
                SPLIT_PRIORITY[record["split"]],
                _path_key(Path(record["path"])),
            ),
        )
        kept_path_by_hash[file_hash] = _path_key(Path(winner["path"]))

    unique_by_split: dict[str, list[ManifestSample]] = {
        split: [] for split in SPLIT_DIRECTORIES
    }
    excluded_duplicates: list[dict[str, object]] = []

    for sample in all_samples:
        path_key = _path_key(sample.path)
        file_hash = duplicate_hash_by_path.get(path_key)
        if file_hash is None or kept_path_by_hash[file_hash] == path_key:
            unique_by_split[sample.split].append(sample)
            continue

        kept_sample = samples_by_key[kept_path_by_hash[file_hash]]
        reason = (
            "cross_split_duplicate"
            if sample.split != kept_sample.split
            else "within_split_duplicate"
        )
        excluded_duplicates.append(
            {
                "sha256": file_hash,
                "reason": reason,
                "excluded_split": sample.split,
                "excluded_class": sample.class_name,
                "excluded_relative_path": sample.relative_path,
                "kept_split": kept_sample.split,
                "kept_relative_path": kept_sample.relative_path,
            }
        )

    for split, samples in unique_by_split.items():
        samples.sort(key=lambda sample: sample.relative_path.casefold())
        _write_csv(
            output_directory / f"{split}_unique.csv",
            [sample.as_row() for sample in samples],
            MANIFEST_FIELDS,
        )

    train_by_class = {
        class_name: [
            sample
            for sample in unique_by_split["train"]
            if sample.class_name == class_name
        ]
        for class_name in CLASS_TO_LABEL
    }
    balanced_class_size = min(len(samples) for samples in train_by_class.values())
    random_generator = random.Random(seed)
    balanced_train: list[ManifestSample] = []
    excluded_for_balance: list[dict[str, object]] = []

    for class_name, samples in train_by_class.items():
        if len(samples) > balanced_class_size:
            selected = set(random_generator.sample(samples, balanced_class_size))
        else:
            selected = set(samples)

        balanced_train.extend(selected)
        excluded_for_balance.extend(
            {
                "class": sample.class_name,
                "label": sample.label,
                "relative_path": sample.relative_path,
                "seed": seed,
            }
            for sample in samples
            if sample not in selected
        )

    balanced_train.sort(key=lambda sample: sample.relative_path.casefold())
    excluded_for_balance.sort(
        key=lambda row: str(row["relative_path"]).casefold()
    )
    _write_csv(
        output_directory / "train_balanced.csv",
        [sample.as_row() for sample in balanced_train],
        MANIFEST_FIELDS,
    )
    _write_csv(
        output_directory / "excluded_duplicates.csv",
        excluded_duplicates,
        [
            "sha256",
            "reason",
            "excluded_split",
            "excluded_class",
            "excluded_relative_path",
            "kept_split",
            "kept_relative_path",
        ],
    )
    _write_csv(
        output_directory / "excluded_for_balance.csv",
        excluded_for_balance,
        ["class", "label", "relative_path", "seed"],
    )

    raw_by_split = {
        split: _count_by_class(
            [sample for sample in all_samples if sample.split == split]
        )
        for split in SPLIT_DIRECTORIES
    }
    unique_counts = {
        split: _count_by_class(samples)
        for split, samples in unique_by_split.items()
    }
    metadata: dict[str, object] = {
        "dataset_root": str(dataset_root),
        "duplicate_report": str(Path(duplicate_report_path).resolve()),
        "seed": seed,
        "split_priority": ["test", "validation", "train"],
        "raw_counts": raw_by_split,
        "unique_counts": unique_counts,
        "balanced_train_counts": _count_by_class(balanced_train),
        "excluded_duplicate_count": len(excluded_duplicates),
        "excluded_for_balance_count": len(excluded_for_balance),
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    with (output_directory / "manifest_metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    return metadata

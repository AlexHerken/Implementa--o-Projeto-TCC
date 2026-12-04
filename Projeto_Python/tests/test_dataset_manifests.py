"""Testes da deduplicação não destrutiva e do balanceamento."""

import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.dataset_manifests import build_clean_manifests


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DatasetManifestTests(unittest.TestCase):
    def test_manifests_protect_validation_and_balance_training(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_root = root / "DATASET"
            for split in ("Train", "Validation", "Test"):
                for class_name in ("Real", "Fake"):
                    (dataset_root / split / class_name).mkdir(parents=True)

            train_real = dataset_root / "Train" / "Real"
            train_fake = dataset_root / "Train" / "Fake"
            validation_real = dataset_root / "Validation" / "Real"
            validation_fake = dataset_root / "Validation" / "Fake"
            test_real = dataset_root / "Test" / "Real"
            test_fake = dataset_root / "Test" / "Fake"

            Image.new("RGB", (8, 8), color="red").save(train_real / "shared.jpg")
            shutil.copyfile(train_real / "shared.jpg", validation_real / "shared.jpg")

            Image.new("RGB", (8, 8), color="blue").save(train_real / "a.jpg")
            shutil.copyfile(train_real / "a.jpg", train_real / "b.jpg")
            Image.new("RGB", (8, 8), color="green").save(train_real / "unique.jpg")

            for index in range(4):
                Image.new("RGB", (8, 8), color=(index, index, index)).save(
                    train_fake / f"fake_{index}.jpg"
                )

            Image.new("RGB", (8, 8), color="yellow").save(
                validation_real / "unique.jpg"
            )
            for index in range(2):
                Image.new("RGB", (8, 8), color=(20 + index, 20, 20)).save(
                    validation_fake / f"fake_{index}.jpg"
                )
            Image.new("RGB", (8, 8), color="purple").save(test_real / "real.jpg")
            Image.new("RGB", (8, 8), color="orange").save(test_fake / "fake.jpg")

            duplicate_report = root / "exact_duplicates.csv"
            fieldnames = [
                "sha256",
                "occurrences",
                "cross_split",
                "cross_class",
                "split",
                "class",
                "label",
                "path",
            ]
            rows = []
            duplicate_sets = [
                [
                    ("train", train_real / "shared.jpg"),
                    ("validation", validation_real / "shared.jpg"),
                ],
                [
                    ("train", train_real / "a.jpg"),
                    ("train", train_real / "b.jpg"),
                ],
            ]
            for duplicate_set in duplicate_sets:
                file_hash = _sha256(duplicate_set[0][1])
                cross_split = len({split for split, _ in duplicate_set}) > 1
                for split, path in duplicate_set:
                    rows.append(
                        {
                            "sha256": file_hash,
                            "occurrences": 2,
                            "cross_split": cross_split,
                            "cross_class": False,
                            "split": split,
                            "class": "Real",
                            "label": 0,
                            "path": str(path),
                        }
                    )

            with duplicate_report.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            output_directory = root / "manifests"
            metadata = build_clean_manifests(
                dataset_root=dataset_root,
                duplicate_report_path=duplicate_report,
                output_directory=output_directory,
                seed=42,
            )

            self.assertEqual(metadata["unique_counts"]["train"], {"Real": 2, "Fake": 4})
            self.assertEqual(
                metadata["balanced_train_counts"],
                {"Real": 2, "Fake": 2},
            )
            self.assertEqual(
                metadata["unique_counts"]["validation"],
                {"Real": 2, "Fake": 2},
            )
            self.assertEqual(metadata["excluded_duplicate_count"], 2)
            self.assertEqual(metadata["excluded_for_balance_count"], 2)

            with (output_directory / "validation_unique.csv").open(
                "r", encoding="utf-8"
            ) as file:
                validation_rows = list(csv.DictReader(file))
            validation_paths = {row["relative_path"] for row in validation_rows}
            self.assertIn("Validation/Real/shared.jpg", validation_paths)

            with (output_directory / "manifest_metadata.json").open(
                "r", encoding="utf-8"
            ) as file:
                saved_metadata = json.load(file)
            self.assertEqual(saved_metadata["seed"], 42)


if __name__ == "__main__":
    unittest.main()

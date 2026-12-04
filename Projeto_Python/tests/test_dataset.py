"""Testes do mapeamento explícito das classes do dataset."""

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from torchvision import transforms

from src.dataset import FaceImageDataset


class FaceImageDatasetTests(unittest.TestCase):
    def test_real_is_zero_and_fake_is_one(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            split_directory = Path(temporary_directory)
            real_directory = split_directory / "Real"
            fake_directory = split_directory / "Fake"
            real_directory.mkdir()
            fake_directory.mkdir()

            Image.new("RGB", (8, 8), color="white").save(real_directory / "real.jpg")
            Image.new("RGB", (8, 8), color="black").save(fake_directory / "fake.jpg")

            dataset = FaceImageDataset(
                split_directory,
                transform=transforms.ToTensor(),
            )

            labels = [int(dataset[index][1].item()) for index in range(len(dataset))]
            self.assertEqual(labels, [0, 1])

    def test_manifest_controls_which_images_are_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            dataset_root = Path(temporary_directory) / "DATASET"
            split_directory = dataset_root / "Train"
            real_directory = split_directory / "Real"
            fake_directory = split_directory / "Fake"
            real_directory.mkdir(parents=True)
            fake_directory.mkdir()

            kept_real = real_directory / "kept.jpg"
            ignored_real = real_directory / "ignored.jpg"
            kept_fake = fake_directory / "kept.jpg"
            Image.new("RGB", (8, 8), color="white").save(kept_real)
            Image.new("RGB", (8, 8), color="gray").save(ignored_real)
            Image.new("RGB", (8, 8), color="black").save(kept_fake)

            manifest_path = Path(temporary_directory) / "train.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["split", "class", "label", "relative_path"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "split": "train",
                            "class": "Real",
                            "label": 0,
                            "relative_path": "Train/Real/kept.jpg",
                        },
                        {
                            "split": "train",
                            "class": "Fake",
                            "label": 1,
                            "relative_path": "Train/Fake/kept.jpg",
                        },
                    ]
                )

            dataset = FaceImageDataset(
                split_directory,
                transform=transforms.ToTensor(),
                manifest_path=manifest_path,
                return_path=True,
            )

            returned_paths = [Path(dataset[index][2]) for index in range(len(dataset))]
            self.assertEqual(returned_paths, [kept_real, kept_fake])
            self.assertNotIn(ignored_real, returned_paths)


if __name__ == "__main__":
    unittest.main()

